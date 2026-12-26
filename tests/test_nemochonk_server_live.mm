#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/http_server.hpp"
#include "hm/json.hpp"
#include "hm/nemochonk_engine.hpp"
#include "hm/nemochonk_server_backend.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/structured_output.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("hm_nc_live_" + tag + "_" + std::to_string(static_cast<long>(::getpid())) +
                "_" + std::to_string(now));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::filesystem::path optional_metallib_path() {
    if (const char* p = std::getenv("HM_METALLIB"); p && p[0] != '\0') {
        return std::filesystem::path(p);
    }
    return {};
}

// ============================================================================
// Minimal RFC-2083 Solid RGB PNG Generator + Base64 Encoder (Zero External Deps)
// ============================================================================

uint32_t png_crc32(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return ~crc;
}

uint32_t zlib_adler32(const uint8_t* data, size_t len) noexcept {
    uint32_t a = 1u, b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_png_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_off = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(out.data() + type_off, 4 + payload.size());
    push_be32(out, crc);
}

std::vector<uint8_t> make_solid_rgb_png(uint32_t width, uint32_t height, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, width);
    push_be32(ihdr, height);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type: RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    push_png_chunk(png, "IHDR", ihdr);

    // Raw scanlines: 1 filter byte (0) + width * 3 RGB bytes per row
    std::vector<uint8_t> raw;
    raw.reserve(height * (1 + width * 3));
    for (uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);
        for (uint32_t x = 0; x < width; ++x) {
            raw.push_back(r);
            raw.push_back(g);
            raw.push_back(b);
        }
    }

    // Zlib stream using uncompressed stored DEFLATE block (raw.size() <= 65535 for 56x56)
    std::vector<uint8_t> zstream;
    zstream.push_back(0x78); // CMF
    zstream.push_back(0x01); // FLG (no dict, fastest, FCHECK valid: (0x7801 % 31) == 0)
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t blk = std::min<size_t>(65535u, raw.size() - pos);
        const bool last = (pos + blk == raw.size());
        zstream.push_back(last ? 0x01 : 0x00);
        const uint16_t len16 = static_cast<uint16_t>(blk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zstream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zstream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        zstream.insert(zstream.end(), raw.begin() + static_cast<ptrdiff_t>(pos),
                       raw.begin() + static_cast<ptrdiff_t>(pos + blk));
        pos += blk;
    }
    push_be32(zstream, zlib_adler32(raw.data(), raw.size()));
    push_png_chunk(png, "IDAT", zstream);
    push_png_chunk(png, "IEND", {});
    return png;
}

std::string base64_encode(const std::vector<uint8_t>& in) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t b0 = in[i];
        const uint32_t b1 = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(tri >> 18) & 63u]);
        out.push_back(kTab[(tri >> 12) & 63u]);
        out.push_back((i + 1 < in.size()) ? kTab[(tri >> 6) & 63u] : '=');
        out.push_back((i + 2 < in.size()) ? kTab[tri & 63u] : '=');
    }
    return out;
}

// ============================================================================
// Loopback HTTP Client Helpers
// ============================================================================

struct HttpResp {
    int status = 0;
    std::string headers;
    std::string body;
    double elapsed_ms = 0.0;
};

HttpResp http_post_json(uint16_t port, const std::string& path, const std::string& json_body) {
    const auto t0 = std::chrono::steady_clock::now();
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("connect failed");
    }

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    const std::string s = req.str();
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[8192];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    HttpResp resp;
    resp.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const size_t sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos) {
        resp.headers = raw.substr(0, sep);
        resp.body = raw.substr(sep + 4);
        const size_t sp1 = resp.headers.find(' ');
        if (sp1 != std::string::npos) {
            resp.status = std::atoi(resp.headers.c_str() + sp1 + 1);
        }
    }
    return resp;
}

std::string decode_chunked_if_needed(const HttpResp& r) {
    if (r.headers.find("Transfer-Encoding: chunked") == std::string::npos) {
        return r.body;
    }
    std::string out;
    size_t pos = 0;
    while (pos < r.body.size()) {
        size_t crlf = r.body.find("\r\n", pos);
        if (crlf == std::string::npos) break;
        size_t len = std::strtoull(r.body.substr(pos, crlf - pos).c_str(), nullptr, 16);
        pos = crlf + 2;
        if (len == 0) break;
        if (pos + len > r.body.size()) break;
        out.append(r.body, pos, len);
        pos += len + 2;
    }
    return out;
}

hm::NemoChonkServerConfig make_live_cfg(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& cache_dir,
    uint32_t mtp_k = 2u,
    uint32_t max_slots = 4u,
    uint32_t max_seq = 8192u,
    uint32_t kv_pages = 256u,
    bool enable_prefix_cache = true
) {
    hm::NemoChonkServerConfig cfg;
    cfg.base.model_dir = model_dir;
    cfg.base.metallib_path = optional_metallib_path();
    cfg.base.model_id = "nemochonk-nano";
    cfg.base.max_slots = max_slots;
    cfg.base.max_seq_len = max_seq;
    cfg.base.prefill_chunk = 512u;
    cfg.base.kv_pool_pages = kv_pages;
    cfg.base.gdn_snapshot_budget = 8u;
    cfg.base.enable_prefix_cache = enable_prefix_cache;
    cfg.base.cache_dir = cache_dir;
    cfg.base.max_l2_bytes = 4ULL * 1024 * 1024 * 1024;
    cfg.base.warmup = true;
    cfg.kv_quant = hm::NemoChonkKvQuant::Q8_0_G64;
    cfg.mtp_k = mtp_k;
    cfg.preload_vision = false;
    return cfg;
}

} // namespace

int main() {
    const char* env_dir = std::getenv("HM_TEST_NEMOCHONK_DIR");
    if (!env_dir || env_dir[0] == '\0') {
        std::printf("[test_nemochonk_server_live] SKIPPED (HM_TEST_NEMOCHONK_DIR not set)\n");
        return 0;
    }

    const std::filesystem::path model_dir(env_dir);
    if (!std::filesystem::exists(model_dir / "manifest.json")) {
        std::fprintf(stderr, "[test_nemochonk_server_live] ERROR: manifest.json not found in %s\n", env_dir);
        return 1;
    }

    TempDir td_cache("l2");
    const auto l2_dir = td_cache.path / "kv_l2";
    std::filesystem::create_directories(l2_dir);

    // Build two distinct 56x56 solid PNG data URIs (Red & Blue) for Pixtral Vision tests
    const std::string red_b64 = base64_encode(make_solid_rgb_png(56, 56, 220, 20, 20));
    const std::string blue_b64 = base64_encode(make_solid_rgb_png(56, 56, 20, 40, 220));
    const std::string red_uri = "data:image/png;base64," + red_b64;
    const std::string blue_uri = "data:image/png;base64," + blue_b64;

    std::string k2_greedy_content;
    uint32_t k2_greedy_comp_tokens = 0;
    double k2_greedy_tok_s = 0.0;
    double k0_greedy_tok_s = 0.0;
    double k2_accept_rate = 0.0;
    double shutdown_drain_ms = 0.0;

    try {
        // ====================================================================
        // Boot live NemoChonkServerBackend (MTP K=2, Q8_0_G64, max_slots=4, lazy vision)
        // ====================================================================
        std::printf("[Live] Loading NemoChonkServerBackend (mtp_k=2, kv=q8_0, max_slots=4, preload_vision=false)...\n");
        const auto t_load0 = std::chrono::steady_clock::now();
        auto backend = std::make_shared<hm::NemoChonkServerBackend>(
            make_live_cfg(model_dir, l2_dir, /*mtp_k=*/2u, /*max_slots=*/4u));
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[Live] Loaded + warmed in %.1f ms | vision_loaded=%d\n",
                    load_ms, backend->engine().vision_loaded() ? 1 : 0);
        check(!backend->engine().vision_loaded(), "Lazy vision: vision.hmq NOT loaded before first image");

        hm::HttpServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0;
        scfg.num_threads = 8;
        scfg.access_log = false;

        hm::HttpServer server(backend, scfg);
        server.start();
        const uint16_t port = server.bound_port();
        check(port > 0, "Live HttpServer bound to loopback port");

        // ====================================================================
        // PART 1: OpenAI /v1/chat/completions (low/high/max/off, sync + SSE, [THINK], min_p)
        // ====================================================================
        std::printf("\n--- Part 1: OpenAI /v1/chat/completions (low/high/max/off, sync+SSE, min_p) ---\n");
        std::string k2_greedy_reasoning;
        {
            // 1a. Low effort sync (greedy, max_tokens=128) -> also serves as MTP K=2 greedy reference for Part 4!
            const std::string parity_body =
                R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":128,)"
                R"("messages":[{"role":"user","content":"List the first 8 prime numbers separated by commas, then briefly explain why 2 is the only even prime."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", parity_body);
            check(r.status == 200, "Part 1a: OpenAI low-effort sync returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& msg = j.at("choices").as_array().at(0).at("message");
            k2_greedy_content = msg.at("content").as_string();
            if (const auto* rc = msg.find("reasoning_content"); rc && rc->is_string()) {
                k2_greedy_reasoning = rc->as_string();
            }
            k2_greedy_comp_tokens = static_cast<uint32_t>(j.at("usage").at("completion_tokens").as_int());
            k2_greedy_tok_s = (r.elapsed_ms > 0.0) ? (1000.0 * k2_greedy_comp_tokens / r.elapsed_ms) : 0.0;
            const auto sm = backend->scheduler().metrics();
            k2_accept_rate = sm.mtp_accept_rate;
            std::printf("[Part 1a] low-effort K=2: %u tok in %.1f ms (%.1f tok/s e2e, mtp_accept=%.1f%%) -> \"%s\"\n",
                        k2_greedy_comp_tokens, r.elapsed_ms, k2_greedy_tok_s, k2_accept_rate * 100.0,
                        k2_greedy_content.substr(0, 120).c_str());
            check(!k2_greedy_content.empty(), "Part 1a: non-empty content");
            check(k2_greedy_content.find("2") != std::string::npos &&
                  k2_greedy_content.find("19") != std::string::npos,
                  "Part 1a: prime numbers answer contains 2 and 19");
            check(sm.total_mtp_drafted > 0, "Part 1a: native MTP K=2 drafted tokens");
        }
        {
            // 1a2. Explicit reasoning_effort="off" -> zero thinking tokens, immediate direct answer!
            const auto r = http_post_json(
                port, "/v1/chat/completions",
                R"({"model":"nemochonk-nano","reasoning_effort":"off","temperature":0,"max_tokens":32,)"
                R"("messages":[{"role":"user","content":"What is the capital of Italy? Reply in one sentence."}]})");
            check(r.status == 200, "Part 1a2: OpenAI effort=off sync returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& msg = j.at("choices").as_array().at(0).at("message");
            const std::string c = msg.at("content").as_string();
            const bool no_reasoning = !msg.find("reasoning_content") ||
                                      msg.at("reasoning_content").is_null() ||
                                      msg.at("reasoning_content").as_string().empty();
            std::printf("[Part 1a2] effort=off: no_reasoning=%d content=\"%s\" in %.1f ms\n",
                        no_reasoning ? 1 : 0, c.c_str(), r.elapsed_ms);
            check(no_reasoning, "Part 1a2: effort=off produces zero reasoning_content");
            check(c.find("Rome") != std::string::npos, "Part 1a2: effort=off immediately answers Rome");
        }
        {
            // 1b. High effort SSE streaming with [THINK] extraction + min_p sampling
            const auto r = http_post_json(
                port, "/v1/chat/completions",
                R"({"model":"nemochonk-nano","stream":true,"reasoning_effort":"high","temperature":0.6,"min_p":0.05,"seed":42,"max_tokens":96,)"
                R"("messages":[{"role":"user","content":"What is 17 * 23? Think briefly then state the exact number."}]})");
            check(r.status == 200, "Part 1b: OpenAI high-effort SSE + min_p returned 200");
            const std::string body = decode_chunked_if_needed(r);
            check(body.find("reasoning_content") != std::string::npos,
                  "Part 1b: high-effort SSE extracted [THINK] into reasoning_content");
            check(body.find("data: [DONE]") != std::string::npos, "Part 1b: SSE ended with [DONE]");
            std::printf("[Part 1b] high-effort SSE + min_p=0.05 completed in %.1f ms\n", r.elapsed_ms);
        }
        {
            // 1c. Max effort sync
            const auto r = http_post_json(
                port, "/v1/chat/completions",
                R"({"model":"nemochonk-nano","reasoning_effort":"max","temperature":0,"max_tokens":64,)"
                R"("messages":[{"role":"user","content":"Compute 13 + 29."}]})");
            check(r.status == 200, "Part 1c: OpenAI max-effort sync returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& msg = j.at("choices").as_array().at(0).at("message");
            const bool has_r = msg.find("reasoning_content") && !msg.at("reasoning_content").is_null() &&
                               !msg.at("reasoning_content").as_string().empty();
            const bool has_c = msg.find("content") && !msg.at("content").is_null() &&
                               !msg.at("content").as_string().empty();
            check(has_r || has_c, "Part 1c: max-effort emitted reasoning and/or content");
            std::printf("[Part 1c] max-effort sync: has_reasoning=%d has_content=%d in %.1f ms\n",
                        has_r ? 1 : 0, has_c ? 1 : 0, r.elapsed_ms);
        }

        // ====================================================================
        // PART 2: Anthropic /v1/messages (sync + SSE, thinking, tool_use, cache_control, image)
        // ====================================================================
        std::printf("\n--- Part 2: Anthropic /v1/messages (sync+SSE, thinking, tool_use, cache_control, image) ---\n");
        {
            // 2a. Sync Anthropic /v1/messages with output_config.effort=high + cache_control pinning
            std::string long_sys = "You are a concise scientific assistant. ";
            for (int i = 0; i < 16; ++i) {
                long_sys += "Always give accurate factual answers concisely without unnecessary filler text. ";
            }
            const std::string body1 =
                std::string(R"({"model":"nemochonk-nano","max_tokens":96,"temperature":0,"output_config":{"effort":"high"},)") +
                R"("system":[{"type":"text","text":")" + long_sys + R"(","cache_control":{"type":"ephemeral"}}],)" +
                R"("messages":[{"role":"user","content":"What is the chemical symbol for gold?"}]})";
            const auto r1 = http_post_json(port, "/v1/messages", body1);
            check(r1.status == 200, "Part 2a: Anthropic sync turn 1 returned 200");
            const auto j1 = hm::JsonValue::parse(r1.body);
            bool saw_think = false, saw_text = false;
            for (const auto& blk : j1.at("content").as_array()) {
                if (blk.at("type").as_string() == "thinking") saw_think = true;
                if (blk.at("type").as_string() == "text") saw_text = true;
            }
            check(saw_think || saw_text, "Part 2a: Anthropic response contains thinking/text blocks");

            // Turn 2 with identical pinned system prompt -> expect PrefixCache hit (cache_read_input_tokens > 0)!
            const std::string body2 =
                std::string(R"({"model":"nemochonk-nano","max_tokens":32,"temperature":0,"output_config":{"effort":"low"},)") +
                R"("system":[{"type":"text","text":")" + long_sys + R"(","cache_control":{"type":"ephemeral"}}],)" +
                R"("messages":[{"role":"user","content":"What is the chemical symbol for silver?"}]})";
            const auto r2 = http_post_json(port, "/v1/messages", body2);
            check(r2.status == 200, "Part 2a: Anthropic pinned follow-up returned 200");
            const auto j2 = hm::JsonValue::parse(r2.body);
            const auto& u2 = j2.at("usage");
            const int64_t cached2 = u2.find("cache_read_input_tokens")
                                        ? u2.at("cache_read_input_tokens").as_int()
                                        : 0;
            std::printf("[Part 2a] Anthropic sync: saw_think=%d saw_text=%d | pinned follow-up cache_read=%lld\n",
                        saw_think ? 1 : 0, saw_text ? 1 : 0, static_cast<long long>(cached2));
            check(cached2 >= 64, "Part 2a: cache_control pinned prefix hit on follow-up turn (>= 64 tok)");
        }
        {
            // 2b. Anthropic SSE streaming with tool_use + multimodal base64 image!
            const std::string body_sse =
                std::string(R"({"model":"nemochonk-nano","stream":true,"max_tokens":96,"temperature":0,)") +
                R"("output_config":{"effort":"low"},)" +
                R"("tools":[{"name":"report_color","description":"Report the dominant color of an image","input_schema":{"type":"object","properties":{"color":{"type":"string"}},"required":["color"]}}],)" +
                R"("tool_choice":{"type":"tool","name":"report_color"},)" +
                R"("messages":[{"role":"user","content":[)" +
                R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + red_b64 + R"("}},)" +
                R"({"type":"text","text":"Report the dominant color of this image using report_color."}]}]})";
            const auto r = http_post_json(port, "/v1/messages", body_sse);
            check(r.status == 200, "Part 2b: Anthropic SSE tool_use + image returned 200");
            const std::string body = decode_chunked_if_needed(r);
            check(body.find("event: message_start") != std::string::npos, "Part 2b: SSE has message_start");
            check(body.find("tool_use") != std::string::npos && body.find("report_color") != std::string::npos,
                  "Part 2b: SSE emitted tool_use block for report_color");
            check(body.find("event: message_stop") != std::string::npos, "Part 2b: SSE has message_stop");
            check(backend->engine().vision_loaded(),
                  "Part 2b: lazy Pixtral Vision loaded vision.hmq on first multimodal image!");
            std::printf("[Part 2b] Anthropic SSE tool_use + image passed in %.1f ms | vision_loaded=1\n", r.elapsed_ms);
        }

        // ====================================================================
        // PART 3: Structured Outputs (json_schema) + Real tool_choice
        // ====================================================================
        std::printf("\n--- Part 3: Structured json_schema + tool_choice (required/forced/none) ---\n");
        {
            const std::string schema_str =
                R"({"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"},"population_millions":{"type":"number"}},"required":["city","country","population_millions"],"additionalProperties":false})";
            const std::string body =
                std::string(R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":64,)") +
                R"("response_format":{"type":"json_schema","json_schema":{"name":"city_info","strict":true,"schema":)" +
                schema_str + R"(}},)" +
                R"("messages":[{"role":"user","content":"Return info for Tokyo, Japan."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3a: json_schema request returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const std::string content = j.at("choices").as_array().at(0).at("message").at("content").as_string();
            std::printf("[Part 3a] json_schema output: %s\n", content.c_str());

            hm::JsonSchemaConstraint validator = hm::JsonSchemaConstraint::from_schema(
                hm::JsonValue::parse(schema_str), /*strict=*/true);
            check(validator.validate_complete(content),
                  "Part 3a: output strictly validates against json_schema!");
        }
        {
            // Forced function tool_choice
            const std::string body =
                R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":64,)"
                R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],)"
                R"("tool_choice":{"type":"function","function":{"name":"get_weather"}},)"
                R"("messages":[{"role":"user","content":"Check the weather in Paris."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3b: forced tool_choice returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& ch = j.at("choices").as_array().at(0);
            check(ch.at("finish_reason").as_string() == "tool_calls", "Part 3b: finish_reason == tool_calls");
            const auto& tcs = ch.at("message").at("tool_calls").as_array();
            check(!tcs.empty() && tcs[0].at("function").at("name").as_string() == "get_weather",
                  "Part 3b: forced tool name == get_weather");
            bool valid_args = false;
            if (!tcs.empty()) {
                try {
                    const auto args = hm::JsonValue::parse(tcs[0].at("function").at("arguments").as_string());
                    valid_args = args.is_object();
                } catch (...) {}
            }
            check(valid_args, "Part 3b: forced tool_choice produced valid JSON object arguments");
            std::printf("[Part 3b] forced tool_choice: %s\n",
                        tcs.empty() ? "<none>" : tcs[0].dump().c_str());
        }
        {
            // Required tool_choice
            const std::string body =
                R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":64,)"
                R"("tools":[{"type":"function","function":{"name":"calc_sum","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}],)"
                R"("tool_choice":"required",)"
                R"("messages":[{"role":"user","content":"Add 7 and 9."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3c: required tool_choice returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& ch = j.at("choices").as_array().at(0);
            check(ch.at("finish_reason").as_string() == "tool_calls", "Part 3c: finish_reason == tool_calls");
            const auto& tcs = ch.at("message").at("tool_calls").as_array();
            check(!tcs.empty() && tcs[0].at("function").at("name").as_string() == "calc_sum",
                  "Part 3c: required tool_choice invoked calc_sum");
            std::printf("[Part 3c] required tool_choice: %s\n",
                        tcs.empty() ? "<none>" : tcs[0].dump().c_str());
        }
        {
            // Part 3d [P1-2]: max_thinking_tokens=8 + tool_choice="required" MUST NOT corrupt forced tool calls!
            const std::string body =
                R"({"model":"nemochonk-nano","reasoning_effort":"high","max_thinking_tokens":8,"temperature":0,"max_tokens":64,)"
                R"("tools":[{"type":"function","function":{"name":"calc_sum","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]}}}],)"
                R"("tool_choice":"required",)"
                R"("messages":[{"role":"user","content":"Add 11 and 13."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3d [P1-2]: max_thinking_tokens=8 + required tool_choice returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const auto& ch = j.at("choices").as_array().at(0);
            check(ch.at("finish_reason").as_string() == "tool_calls",
                  "Part 3d [P1-2]: finish_reason == tool_calls");
            const auto& tcs = ch.at("message").at("tool_calls").as_array();
            bool valid_args = false;
            if (!tcs.empty()) {
                try {
                    const auto args = hm::JsonValue::parse(tcs[0].at("function").at("arguments").as_string());
                    valid_args = args.is_object();
                } catch (...) {}
            }
            check(!tcs.empty() && tcs[0].at("function").at("name").as_string() == "calc_sum" && valid_args,
                  "Part 3d [P1-2]: max_thinking_tokens=8 + required tool_choice produced uncorrupted JSON args");
            std::printf("[Part 3d] max_thinking_tokens=8 + required tool_choice: %s\n",
                        tcs.empty() ? "<none>" : tcs[0].dump().c_str());
        }
        {
            // Part 3e [P1-2]: max_thinking_tokens=8 + direct/JSON answer (with/without [THINK])
            // MUST NEVER inject a stray [/THINK] into direct JSON output!
            const std::string schema_str =
                R"({"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"},"population_millions":{"type":"number"}},"required":["city","country","population_millions"],"additionalProperties":false})";
            const std::string body =
                std::string(R"({"model":"nemochonk-nano","reasoning_effort":"high","max_thinking_tokens":8,"temperature":0,"max_tokens":96,)") +
                R"("response_format":{"type":"json_schema","json_schema":{"name":"city_info","strict":true,"schema":)" +
                schema_str + R"(}},)" +
                R"("messages":[{"role":"user","content":"Output ONLY the JSON object immediately without any thinking for Rome, Italy (population 2.8 million)."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3e [P1-2]: max_thinking_tokens=8 + json_schema returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const std::string content = j.at("choices").as_array().at(0).at("message").at("content").as_string();
            std::printf("[Part 3e] max_thinking_tokens=8 + json_schema output: %s\n", content.c_str());
            hm::JsonSchemaConstraint validator = hm::JsonSchemaConstraint::from_schema(
                hm::JsonValue::parse(schema_str), /*strict=*/true);
            check(validator.validate_complete(content),
                  "Part 3e [P1-2]: max_thinking_tokens=8 + json_schema produced strictly valid JSON (no stray [/THINK]!)");
        }
        {
            // Part 3f [P1-4]: enable_thinking=false + reasoning_effort="low" accepted on live Mistral 5
            const std::string body =
                R"({"model":"nemochonk-nano","enable_thinking":false,"reasoning_effort":"low","temperature":0,"max_tokens":32,)"
                R"("messages":[{"role":"user","content":"What is 6 * 7? Reply with the number."}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 3f [P1-4]: enable_thinking=false + reasoning_effort=low returned 200");
            if (r.status == 200) {
                const auto j = hm::JsonValue::parse(r.body);
                const std::string content = j.at("choices").as_array().at(0).at("message").at("content").as_string();
                std::printf("[Part 3f] enable_thinking=false + low: \"%s\"\n", content.c_str());
                check(content.find("42") != std::string::npos,
                      "Part 3f [P1-4]: enable_thinking=false + low answered 42");
            }
        }

        // ====================================================================
        // PART 5: Multimodal Pixtral Vision Chat + Text & Multimodal Vision Jev /v1/decide
        // ====================================================================
        std::printf("\n--- Part 5: Multimodal Pixtral Vision Chat + Text & Vision Jev /v1/decide ---\n");
        {
            // 5a. OpenAI Vision chat with solid blue image (verifies Pixtral sees color!)
            const std::string body =
                std::string(R"({"model":"nemochonk-nano","reasoning_effort":"off","temperature":0,"max_tokens":24,)") +
                R"("messages":[{"role":"user","content":[)" +
                R"({"type":"image_url","image_url":{"url":")" + blue_uri + R"("}},)" +
                R"({"type":"text","text":"What single color fills this image? Reply in one word."}]}]})";
            const auto r = http_post_json(port, "/v1/chat/completions", body);
            check(r.status == 200, "Part 5a: OpenAI Vision chat returned 200");
            const auto j = hm::JsonValue::parse(r.body);
            const std::string content = j.at("choices").as_array().at(0).at("message").at("content").as_string();
            std::string lo = content;
            for (char& c : lo) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            std::printf("[Part 5a] Vision chat (blue image): \"%s\" in %.1f ms\n", content.c_str(), r.elapsed_ms);
            check(lo.find("blue") != std::string::npos, "Part 5a: Pixtral Vision correctly identified blue image!");
        }
        {
            // 5b. Text Jev /v1/decide: noul + choice + rating in ONE batched request (permute & prior calibration!)
            const auto r_batch = http_post_json(
                port, "/v1/decide",
                R"({
                    "model":"nemochonk-nano",
                    "calibrate":"permute",
                    "context":"Geography and physics facts: Paris is the capital of France. Mercury is the closest planet to the Sun. Pure water boils at 100 degrees Celsius at standard sea-level atmospheric pressure.",
                    "decisions":[
                        {"id":"capital_paris","type":"noul","question":"Is Paris the capital of France?"},
                        {"id":"closest_planet","type":"choice","question":"Which planet is closest to the Sun?","options":["Mars","Mercury","Jupiter"]},
                        {"id":"boil_accuracy","type":"rating","question":"Rate the factual accuracy of the statement that water boils at 100 C at sea level from 1 (false) to 5 (completely true).","min":1,"max":5}
                    ]
                })");
            check(r_batch.status == 200, "Part 5b: Text Jev batch(noul+choice+rating, permute) returned 200");
            const auto j_b = hm::JsonValue::parse(r_batch.body);
            const auto& results = j_b.at("results").as_array();
            check(results.size() == 3u, "Part 5b: Text Jev returned 3 decision results");
            if (results.size() == 3u) {
                const bool is_paris = results[0].at("value").as_bool();
                const double p_true = results[0].at("probs").at("true").as_double();
                const double lm0 = results[0].find("label_mass") ? results[0].at("label_mass").as_double() : -1.0;
                const std::string chosen = results[1].at("value").as_string();
                const double expected_rate = results[2].at("expected").as_double();
                std::printf("[Part 5b] Text Jev (permute) in %.1f ms: noul=%s (P=%.4f, lm=%.4f) | choice=%s | rating=%.3f\n",
                            r_batch.elapsed_ms, is_paris ? "true" : "false", p_true, lm0, chosen.c_str(), expected_rate);
                check(is_paris && p_true > 0.75, "Part 5b: Text Jev noul P(true) > 0.75");
                check(chosen == "Mercury", "Part 5b: Text Jev choice(permute) picked Mercury");
                check(expected_rate >= 3.5, "Part 5b: Text Jev rating >= 3.5");
            }

            // Also test calibrate="prior" on text Jev
            const auto r_prior = http_post_json(
                port, "/v1/decide",
                R"({
                    "model":"nemochonk-nano",
                    "calibrate":"prior",
                    "context":"The user says: 2 + 2 = 4.",
                    "decisions":[{"id":"math_ok","type":"noul","question":"Is the user's math statement correct?"}]
                })");
            check(r_prior.status == 200, "Part 5b: Text Jev calibrate=prior returned 200");
            if (r_prior.status == 200) {
                const auto j_p = hm::JsonValue::parse(r_prior.body);
                const bool math_ok = j_p.at("results").as_array().at(0).at("value").as_bool();
                std::printf("[Part 5b] Text Jev (prior) in %.1f ms: math_ok=%s\n",
                            r_prior.elapsed_ms, math_ok ? "true" : "false");
                check(math_ok, "Part 5b: Text Jev calibrate=prior judged 2+2=4 as true");
            }
        }
        {
            // 5c. Multimodal Pixtral Vision Jev /v1/decide (red image vs blue image, permute calibration)
            const std::string vis_jev_red =
                std::string(R"({"model":"nemochonk-nano","calibrate":"permute","context":"Inspect the attached solid-color square image.","images":[")") +
                red_uri + R"("],"decisions":[{"id":"color","type":"choice","question":"What color is this image?","options":["Red","Green","Blue"]}]})";
            const auto r_v1 = http_post_json(port, "/v1/decide", vis_jev_red);
            check(r_v1.status == 200, "Part 5c: Vision Jev red returned 200");
            const auto j_v1 = hm::JsonValue::parse(r_v1.body);
            const std::string ch_v1 = j_v1.at("results").as_array().at(0).at("value").as_string();
            const double lm_v1 = j_v1.at("results").as_array().at(0).find("label_mass")
                                     ? j_v1.at("results").as_array().at(0).at("label_mass").as_double()
                                     : -1.0;
            std::printf("[Part 5c] Vision Jev (red image): choice=\"%s\" (lm=%.4f) in %.1f ms\n",
                        ch_v1.c_str(), lm_v1, r_v1.elapsed_ms);
            check(ch_v1 == "Red", "Part 5c: Vision Jev correctly picked Red");

            const std::string vis_jev_blue =
                std::string(R"({"model":"nemochonk-nano","calibrate":"permute","context":"Inspect the attached solid-color square image.","images":[")") +
                blue_uri + R"("],"decisions":[{"id":"color","type":"choice","question":"What color is this image?","options":["Red","Green","Blue"]}]})";
            const auto r_v2 = http_post_json(port, "/v1/decide", vis_jev_blue);
            check(r_v2.status == 200, "Part 5c: Vision Jev blue returned 200");
            const auto j_v2 = hm::JsonValue::parse(r_v2.body);
            const std::string ch_v2 = j_v2.at("results").as_array().at(0).at("value").as_string();
            const double lm_v2 = j_v2.at("results").as_array().at(0).find("label_mass")
                                     ? j_v2.at("results").as_array().at(0).at("label_mass").as_double()
                                     : -1.0;
            std::printf("[Part 5c] Vision Jev (blue image): choice=\"%s\" (lm=%.4f) in %.1f ms\n",
                        ch_v2.c_str(), lm_v2, r_v2.elapsed_ms);
            check(ch_v2 == "Blue", "Part 5c: Vision Jev correctly picked Blue (zero image prefix collision!)");
        }

        // ====================================================================
        // PART 6: PrefixCache L1/L2 Save/Restore + Exact Continuation-Logit Equality
        //         on Collision Regression + L2 Reinitialization (`set_prefix_cache_config`)
        // ====================================================================
        std::printf("\n--- Part 6: PrefixCache L1/L2 + Exact Continuation-Logit Equality + L2 Reinit ---\n");
        {
            auto& batch_eng = backend->engine();
            auto& raw_eng = batch_eng.raw_engine();
            const auto& tok = batch_eng.tokenizer();
            const size_t V = tok.vocab_size();

            // Construct a >= 96-token shared prefix + two distinct suffixes A & B
            std::string shared_text;
            for (int i = 0; i < 12; ++i) {
                shared_text += "HeavyMetal Apple Silicon Metal 4.1 unified memory inference engine block " +
                               std::to_string(i) + ". ";
            }
            const auto shared_ids = tok.encode(shared_text, /*add_bos=*/true, false, false);
            check(shared_ids.size() >= 80u, "Part 6: shared prefix >= 80 tokens");

            // Truncate shared prefix to exact 64-token boundary for anchor capture/restore verification
            std::vector<int32_t> prefix64(shared_ids.begin(), shared_ids.begin() + 64);
            const auto sufA_ids = tok.encode(" Therefore the capital of France is", false, false, false);
            const auto sufB_ids = tok.encode(" Conversely the ocean depth reaches", false, false, false);

            std::vector<int32_t> promptA = prefix64;
            promptA.insert(promptA.end(), sufA_ids.begin(), sufA_ids.end());
            std::vector<int32_t> promptB = prefix64;
            promptB.insert(promptB.end(), sufB_ids.begin(), sufB_ids.end());

            const hm::Hash256 root = hm::compute_nemochonk_root_hash(
                "nemochonk-nano", static_cast<uint8_t>(hm::NemoChonkKvQuant::Q8_0_G64));

            // 6a. Reference continuation logits for Prompt A:
            //   (i) Same-boundary reference: prefill(prefix64) -> immediately prefill(sufA) (no restore)
            //   (ii) Unsplit cold prefill: prefill(prefix64 + sufA) in one single pass
            std::vector<float> ref_split_logits_A(V, 0.0f);
            int32_t ref_split_argmax_A = -1;
            std::vector<float> ref_cold_logits_A(V, 0.0f);
            int32_t ref_cold_argmax_A = -1;
            {
                auto* pc = batch_eng.prefix_cache();
                auto pages = pc->allocate_pages(2u);
                check(pages.size() == 2u, "Part 6a: allocated 2 L1 pages");
                raw_eng.reset_slot(0u);
                raw_eng.set_slot_page_table(0u, pages);
                raw_eng.prefill_slot(0u, prefix64);
                raw_eng.prefill_slot(0u, sufA_ids, {}, ref_split_logits_A.data(), nullptr, &ref_split_argmax_A);

                raw_eng.reset_slot(0u);
                raw_eng.set_slot_page_table(0u, pages);
                raw_eng.prefill_slot(0u, promptA, {}, ref_cold_logits_A.data(), nullptr, &ref_cold_argmax_A);

                raw_eng.clear_slot_page_table(0u);
                pc->free_uncommitted_pages(pages);
            }

            // 6b. Prefill prefix64, commit page 0 + GDP anchor to L1/L2, then collide with Prompt B on slot 1!
            {
                auto* pc = batch_eng.prefix_cache();
                auto p0 = pc->allocate_pages(1u);
                raw_eng.reset_slot(0u);
                raw_eng.set_slot_page_table(0u, p0);
                raw_eng.prefill_slot(0u, prefix64);
                const auto anchor64 = raw_eng.capture_anchor(0u);
                const auto cres = pc->commit_pages(root, 0u, prefix64, p0, {}, /*keep_ref=*/true, /*pin=*/false, /*verify_duplicates=*/true, /*write_l2=*/true);
                check(!cres.payload_conflict && cres.page_ids.size() == 1u,
                      "Part 6b: committed page 0 to PrefixCache cleanly");
                pc->save_anchor(cres.last_page_hash, 64u, anchor64, /*pin=*/true, /*write_l2=*/true);

                // Run Prompt B using matched prefix64 + private page 1 on slot 1 (collision test!)
                const auto matchB = pc->match_prefix(promptB, {}, root);
                check(matchB.matched_tokens == 64u && matchB.anchor_state != nullptr,
                      "Part 6b: Prompt B matched 64-token prefix in L1");
                auto pB_priv = pc->allocate_pages(1u);
                std::vector<uint32_t> pagesB = matchB.kv_page_ids;
                pagesB.push_back(pB_priv[0]);
                const bool ok_restB = batch_eng.restore_gdn_anchor(
                    1u, 64u, matchB.kv_page_ids, *matchB.anchor_state);
                check(ok_restB, "Part 6b: slot 1 restored anchor64 cleanly");
                raw_eng.set_slot_page_table(1u, pagesB);
                std::vector<float> logits_B(V, 0.0f);
                raw_eng.prefill_slot(1u, sufB_ids, {}, logits_B.data());

                // Negative transactional collision tests WHILE slot 1 holds writable page pB_priv[0]:
                // (i) Corrupted magic MUST fail and leave slot 0 untouched
                std::vector<uint8_t> bad_blob = anchor64;
                bad_blob[0] ^= 0xFFu;
                check(!batch_eng.restore_gdn_anchor(0u, 64u, matchB.kv_page_ids, bad_blob),
                      "Part 6b: corrupted anchor magic rejected atomically");
                // (ii) Wrong seq_len MUST fail
                check(!batch_eng.restore_gdn_anchor(0u, 128u, matchB.kv_page_ids, anchor64),
                      "Part 6b: seq_len mismatch rejected atomically");
                // (iii) Cross-slot writable page aliasing MUST fail (slot 0 trying to alias slot 1's writable tail!)
                check(!batch_eng.restore_gdn_anchor(0u, 64u, pagesB, anchor64),
                      "Part 6b: cross-slot writable page alias rejected atomically");

                // Clean up slot 0 & slot 1
                raw_eng.clear_slot_page_table(0u);
                raw_eng.clear_slot_page_table(1u);
                pc->free_uncommitted_pages(pB_priv);
                pc->release_pages(matchB.kv_page_ids);
                pc->release_pages(cres.page_ids);
            }

            // 6c. L2 PrefixCache Reinitialization (`set_prefix_cache_config`):
            //     Flushes L2 to disk, destroys L1 completely, reloads fresh PrefixCache from same L2 dir!
            {
                hm::PrefixCacheConfig reinit_cfg;
                reinit_cfg.max_l1_pages = batch_eng.raw_engine().kv_pool_pages();
                reinit_cfg.kv_page_bytes = batch_eng.raw_engine().kv_page_byte_size();
                reinit_cfg.gdn_snapshot_budget = 8u;
                reinit_cfg.anchor_interval = 4096u;
                reinit_cfg.enable_l2 = true;
                reinit_cfg.cache_dir = l2_dir;
                reinit_cfg.max_l2_bytes = 4ULL * 1024 * 1024 * 1024;
                backend->set_prefix_cache_config(reinit_cfg);

                auto* pc = batch_eng.prefix_cache();
                check(pc != nullptr && pc->l2_active(), "Part 6c: L2 active after set_prefix_cache_config");

                // Match Prompt A -> MUST promote from L2 NVMe into fresh L1!
                const auto matchA = pc->match_prefix(promptA, {}, root);
                check(matchA.matched_tokens == 64u && matchA.hit_l2 && matchA.anchor_state != nullptr,
                      "Part 6c: Prompt A promoted 64-token prefix + GDP anchor from L2 NVMe after reinit!");

                auto pA_priv = pc->allocate_pages(1u);
                std::vector<uint32_t> pagesA = matchA.kv_page_ids;
                pagesA.push_back(pA_priv[0]);

                check(batch_eng.restore_gdn_anchor(0u, 64u, matchA.kv_page_ids, *matchA.anchor_state),
                      "Part 6c: restored L2 anchor64 onto slot 0");
                raw_eng.set_slot_page_table(0u, pagesA);

                std::vector<float> restored_logits_A(V, 0.0f);
                int32_t restored_argmax_A = -1;
                raw_eng.prefill_slot(0u, sufA_ids, {}, restored_logits_A.data(), nullptr, &restored_argmax_A);

                float max_abs_diff = 0.0f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < V; ++i) {
                    max_abs_diff = std::max(max_abs_diff, std::fabs(ref_split_logits_A[i] - restored_logits_A[i]));
                    const double a = ref_cold_logits_A[i];
                    const double b = restored_logits_A[i];
                    dot += a * b; na += a * a; nb += b * b;
                }
                const double cos_cold = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                std::printf("[Part 6c] L2 Reinit + Restore exact continuation logits: max_abs_diff=%.6g | argmax split=%d cold=%d restored=%d | cos_vs_cold=%.6f\n",
                            max_abs_diff, ref_split_argmax_A, ref_cold_argmax_A, restored_argmax_A, cos_cold);
                check(restored_argmax_A == ref_split_argmax_A && restored_argmax_A == ref_cold_argmax_A,
                      "Part 6c: exact same continuation argmax after L2 restore & collision!");
                check(max_abs_diff == 0.0f,
                      "Part 6c: EXACT 0.0 continuation-logit equality after L2 reinit, collision & restore!");
                check(cos_cold > 0.999,
                      "Part 6c: restored logits cosine > 0.999 vs unsplit cold prefill!");

                raw_eng.clear_slot_page_table(0u);
                pc->free_uncommitted_pages(pA_priv);
                pc->release_pages(matchA.kv_page_ids);

                // Part 6d [P0-2]: Concurrency regression test hammering get_metrics() +
                // set_prefix_cache_config() concurrently (must NEVER UAF or lose L2 flock!)
                {
                    std::atomic<bool> stop_readers{false};
                    std::atomic<uint64_t> metric_calls{0};
                    std::atomic<uint64_t> reader_errors{0};
                    std::vector<std::thread> readers;
                    readers.reserve(4);
                    for (int t = 0; t < 4; ++t) {
                        readers.emplace_back([&]() {
                            while (!stop_readers.load(std::memory_order_acquire)) {
                                try {
                                    const auto ms = backend->get_metrics();
                                    (void)ms.l1_pages_used;
                                    (void)ms.l2_bytes;
                                    metric_calls.fetch_add(1, std::memory_order_relaxed);
                                } catch (...) {
                                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                        });
                    }
                    for (int iter = 0; iter < 6; ++iter) {
                        backend->set_prefix_cache_config(reinit_cfg);
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    stop_readers.store(true, std::memory_order_release);
                    for (auto& rt : readers) rt.join();

                    auto pc_post = batch_eng.snapshot_prefix_cache();
                    std::printf("[Part 6d] Concurrent get_metrics() x set_prefix_cache_config(): "
                                "%llu calls, %llu errors, l2_active=%d\n",
                                static_cast<unsigned long long>(metric_calls.load()),
                                static_cast<unsigned long long>(reader_errors.load()),
                                (pc_post && pc_post->l2_active()) ? 1 : 0);
                    check(reader_errors.load() == 0u,
                          "Part 6d [P0-2]: zero exceptions during concurrent get_metrics() + set_prefix_cache_config()");
                    check(metric_calls.load() >= 100u,
                          "Part 6d [P0-2]: concurrent get_metrics() storm executed >= 100 calls");
                    check(pc_post != nullptr && pc_post->l2_active(),
                          "Part 6d [P0-2]: L2 PrefixCache remains active after concurrent reinit storm");
                }

                // Part 6e [New P1-2]: Failed set_prefix_cache_config (cache_dir is a regular file!)
                // MUST throw, install a live L1-only fallback PrefixCache (never nullptr!), and
                // keep subsequent HTTP requests serving cleanly without bricking the backend!
                {
                    const auto bad_file = std::filesystem::path(l2_dir).parent_path() / "not_a_directory_blocker";
                    {
                        std::ofstream ofs(bad_file);
                        ofs << "regular file blocking create_directories";
                    }
                    hm::PrefixCacheConfig bad_cfg = reinit_cfg;
                    bad_cfg.enable_l2 = true;
                    bad_cfg.cache_dir = bad_file.string();

                    bool threw_on_bad_dir = false;
                    try {
                        backend->set_prefix_cache_config(bad_cfg);
                    } catch (const std::exception& e) {
                        threw_on_bad_dir = true;
                        std::printf("[Part 6e] Unwritable/file cache_dir threw as expected: %s\n", e.what());
                    }
                    check(threw_on_bad_dir,
                          "Part 6e [P1-2]: set_prefix_cache_config throws on regular-file cache_dir");

                    auto pc_fb = batch_eng.snapshot_prefix_cache();
                    check(pc_fb != nullptr && !pc_fb->l2_active(),
                          "Part 6e [P1-2]: L1-only fallback PrefixCache installed (non-null, l2_active=false)");
                    pc_fb.reset();

                    // Live HTTP request MUST still succeed cleanly on the L1-only fallback!
                    const std::string probe_body =
                        R"({"model":"nemochonk-nano","reasoning_effort":"off","temperature":0,"max_tokens":32,)"
                        R"("messages":[{"role":"user","content":"Reply with exactly one word: OK"}]})";
                    const auto r_fb = http_post_json(port, "/v1/chat/completions", probe_body);
                    std::printf("[Part 6e] Live HTTP probe after failed L2 reinit: status=%d\n", r_fb.status);
                    check(r_fb.status == 200,
                          "Part 6e [P1-2]: live HTTP request succeeds on L1-only fallback after failed reinit");

                    // Restore valid L2 config so Part 6f & Part 7 continue on a healthy L2 cache
                    backend->set_prefix_cache_config(reinit_cfg);
                    auto pc_restored = batch_eng.snapshot_prefix_cache();
                    check(pc_restored != nullptr && pc_restored->l2_active(),
                          "Part 6e [P1-2]: valid L2 reinit succeeds cleanly after L1 fallback recovery");
                }

                // Part 6f [Review #3 P1-1]: Multi-run (> 4 MiB) Parallel 8-thread L2->L1 Restore!
                // 20 pages x 337,920 B = 6.76 MiB > kMaxReadRunBytes (4 MiB), guaranteeing >= 2
                // concurrent ParallelIoPool worker threads calling NemoChonkEngine::write_kv_page_bytes()!
                {
                    constexpr uint32_t kMultiPages = 20u;
                    constexpr uint32_t kMultiTokens = kMultiPages * 64u;
                    const size_t page_bytes = raw_eng.kv_page_byte_size();
                    std::vector<int32_t> long_toks(kMultiTokens);
                    for (uint32_t i = 0; i < kMultiTokens; ++i) {
                        long_toks[i] = static_cast<int32_t>(1000u + (i * 37u) % 50000u);
                    }
                    std::vector<std::vector<uint8_t>> expected_pages(kMultiPages, std::vector<uint8_t>(page_bytes));
                    {
                        auto pc_w = batch_eng.snapshot_prefix_cache();
                        auto alloc = pc_w->allocate_pages(kMultiPages);
                        check(alloc.size() == kMultiPages,
                              "Part 6f [P1-1]: allocated 20 L1 pages (6.76 MiB > 4 MiB multi-run threshold)");
                        for (uint32_t p = 0; p < kMultiPages; ++p) {
                            auto& buf = expected_pages[p];
                            for (size_t b = 0; b < page_bytes; ++b) {
                                buf[b] = static_cast<uint8_t>((p * 73u + b * 19u + 11u) & 0xFFu);
                            }
                            check(raw_eng.write_kv_page_bytes(alloc[p], buf.data(), buf.size()),
                                  "Part 6f [P1-1]: seeded synthetic KV+indexer page bytes");
                        }
                        const auto cres = pc_w->commit_pages(
                            root, 0u, long_toks, alloc, {},
                            /*keep_ref=*/true, /*pin=*/false, /*verify_duplicates=*/false, /*write_l2=*/true);
                        check(!cres.payload_conflict && cres.page_ids.size() == kMultiPages,
                              "Part 6f [P1-1]: committed 20 pages to L1/L2");
                        std::vector<uint8_t> marker_anchor = {'M', 'U', 'L', 'T', 'I', 'R', 'U', 'N'};
                        pc_w->save_anchor(cres.last_page_hash, kMultiTokens, marker_anchor, /*pin=*/true, /*write_l2=*/true);
                        pc_w->release_pages(cres.page_ids);
                    }

                    // Wipe L1 completely and reload from L2 with l2_read_threads = 8!
                    hm::PrefixCacheConfig multi_cfg = reinit_cfg;
                    multi_cfg.l2_read_threads = 8u;
                    backend->set_prefix_cache_config(multi_cfg);

                    {
                        auto pc_r = batch_eng.snapshot_prefix_cache();
                        const auto m_long = pc_r->match_prefix(long_toks, {}, root);
                        check(m_long.matched_tokens == kMultiTokens && m_long.hit_l2 &&
                              m_long.kv_page_ids.size() == kMultiPages,
                              "Part 6f [P1-1]: 20-page (6.76 MiB) prefix promoted concurrently from L2 NVMe");

                        size_t total_byte_diffs = 0;
                        std::vector<uint8_t> got_buf(page_bytes);
                        for (uint32_t p = 0; p < kMultiPages && p < m_long.kv_page_ids.size(); ++p) {
                            if (!raw_eng.read_kv_page_bytes(m_long.kv_page_ids[p], got_buf.data(), got_buf.size())) {
                                total_byte_diffs += page_bytes;
                                continue;
                            }
                            if (std::memcmp(got_buf.data(), expected_pages[p].data(), page_bytes) != 0) {
                                for (size_t b = 0; b < page_bytes; ++b) {
                                    if (got_buf[b] != expected_pages[p][b]) ++total_byte_diffs;
                                }
                            }
                        }
                        std::printf("[Part 6f] Multi-run parallel 8-thread L2 restore: %u pages (%.2f MiB), byte_diffs=%zu\n",
                                    kMultiPages, double(kMultiPages * page_bytes) / (1024.0 * 1024.0), total_byte_diffs);
                        check(total_byte_diffs == 0u,
                              "Part 6f [P1-1]: 0 byte diffs across all 20 parallel-restored L2 pages");
                        pc_r->release_pages(m_long.kv_page_ids);
                    }

                    // Review #4 P2-1 regression: decode_verify_batch() upfront pre-validation MUST
                    // reject oversized draft_tokens (> 3) and duplicate slot_id cleanly with std::invalid_argument!
                    {
                        bool threw_oversized = false;
                        try {
                            const std::array<int32_t, 4> bad_drafts = {2, 3, 4, 5}; // K=4 > kNcServerMaxDraftK (3)
                            hm::DecodeVerifySlotInput bad_k;
                            bad_k.slot_id = 0u;
                            bad_k.committed_token = 1;
                            bad_k.draft_tokens = bad_drafts;
                            (void)batch_eng.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&bad_k, 1u));
                        } catch (const std::invalid_argument&) {
                            threw_oversized = true;
                        }
                        check(threw_oversized,
                              "Part 6f [Review #4 P2-1]: decode_verify_batch rejects draft_tokens.size() > 3");

                        bool threw_dup = false;
                        try {
                            std::array<hm::DecodeVerifySlotInput, 2> dup_in{};
                            dup_in[0].slot_id = 0u; dup_in[0].committed_token = 1;
                            dup_in[1].slot_id = 0u; dup_in[1].committed_token = 2;
                            (void)batch_eng.decode_verify_batch(dup_in);
                        } catch (const std::invalid_argument&) {
                            threw_dup = true;
                        }
                        check(threw_dup,
                              "Part 6f [Review #4 P2-1]: decode_verify_batch rejects duplicate slot_id in batch");
                    }
                }
            }
        }

        // ====================================================================
        // PART 7: Multi-slot Concurrent C=4 + Mixed Concurrent Shutdown Stress Test
        //         with Reentrant Callbacks
        // ====================================================================
        std::printf("\n--- Part 7: Multi-slot C=4 + Concurrent Shutdown Stress (Reentrant Callbacks) ---\n");
        {
            // 7a. 4 concurrent HTTP /v1/chat/completions requests simultaneously on max_slots=4
            const std::array<const char*, 4> prompts = {
                "What is the capital of Japan? Reply in one sentence.",
                "What is the capital of Germany? Reply in one sentence.",
                "What is the capital of Brazil? Reply in one sentence.",
                "What is the capital of Canada? Reply in one sentence."
            };
            const std::array<const char*, 4> expected = {"Tokyo", "Berlin", "Bras", "Ottawa"};
            std::array<std::string, 4> outputs;
            std::array<int, 4> statuses{};
            std::vector<std::thread> workers;
            const auto t_c4 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < 4; ++i) {
                workers.emplace_back([&, i]() {
                    const std::string body =
                        std::string(R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":128,)") +
                        R"("messages":[{"role":"user","content":")" + prompts[i] + R"("}]})";
                    const auto r = http_post_json(port, "/v1/chat/completions", body);
                    statuses[i] = r.status;
                    if (r.status == 200) {
                        const auto j = hm::JsonValue::parse(r.body);
                        outputs[i] = j.at("choices").as_array().at(0).at("message").at("content").as_string();
                    }
                });
            }
            for (auto& t : workers) t.join();
            const double c4_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_c4).count();
            for (size_t i = 0; i < 4; ++i) {
                std::printf("[Part 7a] C=4 slot %zu (status=%d): %s\n", i, statuses[i], outputs[i].c_str());
                check(statuses[i] == 200, "Part 7a: concurrent C=4 request returned 200");
                check(outputs[i].find(expected[i]) != std::string::npos,
                      "Part 7a: concurrent C=4 answer matches expected capital (zero cross-slot bleed!)");
            }
            std::printf("[Part 7a] C=4 batch completed in %.1f ms\n", c4_ms);
        }

        // Stop HTTP listener before direct backend concurrent-shutdown stress test
        server.stop();

        {
            // 7b. Mixed concurrent shutdown stress test with REENTRANT callback calling backend->shutdown()!
            std::atomic<bool> shutdown_triggered{false};
            std::atomic<int> completed_threads{0};
            std::atomic<double> drain_ms_val{0.0};

            std::vector<std::thread> stress;
            // 2 streaming chat threads (thread 0 triggers REENTRANT shutdown inside on_chunk!)
            for (int i = 0; i < 2; ++i) {
                stress.emplace_back([&, i]() {
                    hm::ChatCompletionRequest req;
                    req.request_id = "stress_chat_" + std::to_string(i);
                    req.model = "nemochonk-nano";
                    req.stream = true;
                    req.reasoning_effort = "low";
                    req.max_tokens = 256;
                    req.sampling.max_tokens = 256;
                    hm::JsonValue m = hm::JsonValue::object();
                    m.set("role", hm::JsonValue("user"));
                    m.set("content", hm::JsonValue("Write a detailed 150-word essay about prime numbers."));
                    req.messages.push_back(std::move(m));

                    std::atomic<bool> disc{false};
                    try {
                        backend->run_chat_completion(req, [&](const hm::StreamChunk& /*ch*/) {
                            if (i == 0 && !shutdown_triggered.exchange(true, std::memory_order_acq_rel)) {
                                const auto ts0 = std::chrono::steady_clock::now();
                                backend->shutdown(); // REENTRANT shutdown from inside on_chunk!
                                const double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - ts0).count();
                                drain_ms_val.store(ms, std::memory_order_release);
                            }
                        }, disc);
                    } catch (...) {}
                    completed_threads.fetch_add(1, std::memory_order_acq_rel);
                });
            }
            // 1 concurrent Jev /v1/decide thread
            stress.emplace_back([&]() {
                std::atomic<bool> disc{false};
                try {
                    (void)backend->score_decision_candidates(
                        "nemochonk-nano", "Question: Is 2+2=4?", "\nAnswer:", {},
                        {"Yes", "No"}, false, disc);
                } catch (...) {}
                completed_threads.fetch_add(1, std::memory_order_acq_rel);
            });
            // 1 concurrent set_prefix_cache_config() thread racing directly against shutdown() [New P1-1]!
            std::atomic<uint64_t> reinit_racing_attempts{0};
            std::atomic<uint64_t> reinit_racing_throws{0};
            stress.emplace_back([&]() {
                hm::PrefixCacheConfig race_cfg;
                race_cfg.max_l1_pages = backend->engine().raw_engine().kv_pool_pages();
                race_cfg.kv_page_bytes = backend->engine().raw_engine().kv_page_byte_size();
                race_cfg.gdn_snapshot_budget = 8u;
                race_cfg.anchor_interval = 4096u;
                race_cfg.enable_l2 = true;
                race_cfg.cache_dir = l2_dir;
                race_cfg.max_l2_bytes = 4ULL * 1024 * 1024 * 1024;
                for (int iter = 0; iter < 16; ++iter) {
                    reinit_racing_attempts.fetch_add(1, std::memory_order_relaxed);
                    try {
                        backend->set_prefix_cache_config(race_cfg);
                    } catch (...) {
                        reinit_racing_throws.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                completed_threads.fetch_add(1, std::memory_order_acq_rel);
            });
            // 1 concurrent external shutdown() caller racing with the reentrant callback & L2 reinit!
            stress.emplace_back([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                const auto ts0 = std::chrono::steady_clock::now();
                backend->shutdown();
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts0).count();
                if (!shutdown_triggered.exchange(true, std::memory_order_acq_rel)) {
                    drain_ms_val.store(ms, std::memory_order_release);
                }
                completed_threads.fetch_add(1, std::memory_order_acq_rel);
            });

            for (auto& t : stress) t.join();
            shutdown_drain_ms = drain_ms_val.load(std::memory_order_acquire);
            std::printf("[Part 7b] Mixed concurrent shutdown + reentrant callback + L2 reinit race drained cleanly in %.1f ms "
                        "(%d/5 threads joined, reinit_attempts=%llu, reinit_throws=%llu)\n",
                        shutdown_drain_ms, completed_threads.load(),
                        static_cast<unsigned long long>(reinit_racing_attempts.load()),
                        static_cast<unsigned long long>(reinit_racing_throws.load()));
            check(completed_threads.load() == 5,
                  "Part 7b [P1-1]: all 5 stress threads (incl. racing set_prefix_cache_config) joined without deadlock/hang");
            // Post-shutdown set_prefix_cache_config MUST immediately reject!
            bool post_shutdown_rejected = false;
            try {
                hm::PrefixCacheConfig post_cfg;
                post_cfg.enable_l2 = false;
                backend->set_prefix_cache_config(post_cfg);
            } catch (...) {
                post_shutdown_rejected = true;
            }
            check(post_shutdown_rejected,
                  "Part 7b [P1-1]: set_prefix_cache_config rejected cleanly after shutdown() completes");
        }

        // Release backend 1 completely before booting backend 2 (K=0) for Part 4 parity comparison!
        backend.reset();

        // ====================================================================
        // PART 4: MTP K=0 vs K=2 Exact Token-for-Token Greedy Parity + Throughput
        // ====================================================================
        std::printf("\n--- Part 4: MTP K=0 vs K=2 Exact Token-for-Token Greedy Parity + Live Throughput ---\n");
        {
            TempDir td_k0("k0");
            auto backend_k0 = std::make_shared<hm::NemoChonkServerBackend>(
                make_live_cfg(model_dir, td_k0.path / "l2", /*mtp_k=*/0u, /*max_slots=*/2u,
                              /*max_seq=*/4096u, /*kv_pages=*/128u, /*enable_prefix_cache=*/false));
            hm::HttpServer server_k0(backend_k0, scfg);
            server_k0.start();
            const uint16_t port_k0 = server_k0.bound_port();

            const std::string parity_body =
                R"({"model":"nemochonk-nano","reasoning_effort":"low","temperature":0,"max_tokens":128,)"
                R"("messages":[{"role":"user","content":"List the first 8 prime numbers separated by commas, then briefly explain why 2 is the only even prime."}]})";
            const auto r_k0 = http_post_json(port_k0, "/v1/chat/completions", parity_body);
            check(r_k0.status == 200, "Part 4: OpenAI K=0 sync returned 200");
            const auto j_k0 = hm::JsonValue::parse(r_k0.body);
            const auto& msg_k0 = j_k0.at("choices").as_array().at(0).at("message");
            const std::string k0_content = msg_k0.at("content").as_string();
            const std::string k0_reasoning =
                (msg_k0.find("reasoning_content") && msg_k0.at("reasoning_content").is_string())
                    ? msg_k0.at("reasoning_content").as_string()
                    : std::string{};
            const uint32_t k0_comp_tokens = static_cast<uint32_t>(j_k0.at("usage").at("completion_tokens").as_int());
            k0_greedy_tok_s = (r_k0.elapsed_ms > 0.0) ? (1000.0 * k0_comp_tokens / r_k0.elapsed_ms) : 0.0;

            std::printf("[Part 4] K=0: %u tok in %.1f ms (%.1f tok/s e2e)\n",
                        k0_comp_tokens, r_k0.elapsed_ms, k0_greedy_tok_s);
            std::printf("[Part 4] K=2: %u tok (%.1f tok/s e2e, speedup=%.2fx, accept=%.1f%%)\n",
                        k2_greedy_comp_tokens, k2_greedy_tok_s,
                        (k0_greedy_tok_s > 0.0) ? (k2_greedy_tok_s / k0_greedy_tok_s) : 0.0,
                        k2_accept_rate * 100.0);

            check(k0_comp_tokens == k2_greedy_comp_tokens,
                  "Part 4: EXACT completion token count parity between MTP K=0 and K=2");
            check(k0_reasoning == k2_greedy_reasoning,
                  "Part 4: EXACT [THINK] reasoning parity between MTP K=0 and K=2!");
            check(k0_content == k2_greedy_content,
                  "Part 4: EXACT string-for-string greedy parity between MTP K=0 and K=2!");
            if (k0_content != k2_greedy_content) {
                std::fprintf(stderr, "  K=0: [%s]\n  K=2: [%s]\n",
                             k0_content.c_str(), k2_greedy_content.c_str());
            }

            server_k0.stop();
            backend_k0->shutdown();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    std::printf("\n[test_nemochonk_server_live] SUMMARY: %d passed, %d failed | "
                "K=0=%.1f tok/s | K=2=%.1f tok/s (accept=%.1f%%) | shutdown_drain=%.1f ms\n",
                g_pass, g_fail, k0_greedy_tok_s, k2_greedy_tok_s, k2_accept_rate * 100.0, shutdown_drain_ms);
    return (g_fail == 0) ? 0 : 1;
}
