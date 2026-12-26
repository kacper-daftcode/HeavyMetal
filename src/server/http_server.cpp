#include "hm/anthropic_api.hpp"
#include "hm/auto_router.hpp"
#include "hm/http_server.hpp"
#include "hm/logging.hpp"
#include "hm/structured_output.hpp"
#include "hm/version.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace hm {
namespace {

std::once_flag g_sigpipe_once;
// One request at a time per worker. Reset even on a reused keep-alive socket.
thread_local bool response_started = false;

void ignore_sigpipe_once() {
    std::call_once(g_sigpipe_once, []() {
        std::signal(SIGPIPE, SIG_IGN);
    });
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    ScopedFd& operator=(ScopedFd&& o) noexcept {
        if (this != &o) {
            reset();
            fd = o.fd;
            o.fd = -1;
        }
        return *this;
    }
    void reset(int new_fd = -1) noexcept {
        if (fd >= 0) {
            ::close(fd);
        }
        fd = new_fd;
    }
    int release() noexcept {
        int out = fd;
        fd = -1;
        return out;
    }
};

inline char to_lower_ch(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(to_lower_ch(c));
    return out;
}

std::string_view trim_ascii(std::string_view s) noexcept {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

bool contains_ci(std::string_view haystack, std::string_view needle_lower) noexcept {
    if (needle_lower.empty()) return true;
    if (haystack.size() < needle_lower.size()) return false;
    for (size_t i = 0; i + needle_lower.size() <= haystack.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < needle_lower.size(); ++j) {
            if (to_lower_ch(haystack[i + j]) != needle_lower[j]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

std::string next_request_id(const char* prefix = "chatcmpl") {
    static std::atomic<uint64_t> counter{1};
    uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%s-%012llx%04llx",
                  prefix,
                  static_cast<unsigned long long>(now_us & 0xFFFFFFFFFFFFull),
                  static_cast<unsigned long long>(seq & 0xFFFFull));
    return std::string(buf);
}

uint64_t next_random_seed() {
    static const uint64_t base_entropy = []() -> uint64_t {
        std::random_device rd;
        uint64_t hi = static_cast<uint64_t>(rd());
        uint64_t lo = static_cast<uint64_t>(rd());
        return (hi << 32) ^ lo;
    }();
    static std::atomic<uint64_t> counter{1};
    uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    uint64_t now_ns = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    // SplitMix64 mixing so consecutive seedless requests get distinct, uncorrelated 64-bit seeds.
    uint64_t z = base_entropy ^ now_ns ^ (seq * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int64_t unix_timestamp_now() {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t query_rss_bytes_local() noexcept {
#ifdef __APPLE__
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.resident_size);
    }
#endif
    return 0;
}

bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    volatile unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

bool origin_matches_rule(std::string_view origin, std::string_view rule) noexcept {
    if (rule == "*") return true;
    if (origin == rule) return true;
    if (rule.size() >= 2 && rule.ends_with(":*")) {
        std::string_view base = rule.substr(0, rule.size() - 2);
        if (origin == base) return true;
        if (origin.size() > base.size() + 1 && origin.starts_with(base) && origin[base.size()] == ':') {
            std::string_view port_sv = origin.substr(base.size() + 1);
            for (char c : port_sv) {
                if (c < '0' || c > '9') return false;
            }
            return !port_sv.empty();
        }
    }
    return false;
}

std::string decode_query_component(std::string_view value) {
    std::string out;
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '%') {
            unsigned byte = 0;
            const auto digits = value.substr(i + 1, 2);
            if (digits.size() != 2 ||
                std::from_chars(digits.data(), digits.data() + 2, byte, 16).ptr != digits.data() + 2) {
                throw std::invalid_argument("Invalid percent escape in query");
            }
            out.push_back(static_cast<char>(byte));
            i += 2;
        } else {
            out.push_back(value[i] == '+' ? ' ' : value[i]);
        }
    }
    return out;
}

std::string lifecycle_target(std::string_view query, std::string_view body) {
    std::string target;
    auto set_target = [&](const std::string& model) {
        if (trim_ascii(model).empty() || !is_valid_utf8(model) || is_auto_model_name(model)) {
            throw std::invalid_argument("'model' must name a concrete model");
        }
        if (!target.empty() && target != model) {
            throw std::invalid_argument("Conflicting model names");
        }
        target = model;
    };
    while (!query.empty()) {
        const auto amp = query.find('&');
        const auto pair = query.substr(0, amp);
        const auto eq = pair.find('=');
        if (decode_query_component(pair.substr(0, eq)) == "model") {
            if (eq == std::string_view::npos) throw std::invalid_argument("Missing model name");
            set_target(decode_query_component(pair.substr(eq + 1)));
        }
        if (amp == std::string_view::npos) break;
        query.remove_prefix(amp + 1);
    }
    if (!body.empty()) {
        JsonValue obj;
        try {
            obj = JsonValue::parse(body);
        } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("Invalid JSON body: ") + e.what());
        }
        if (!obj.is_object()) throw std::invalid_argument("Expected a JSON object");
        if (const auto* model = obj.find("model")) {
            if (!model->is_string()) throw std::invalid_argument("'model' must be a string");
            set_target(model->as_string());
        } else if (target.empty() && !obj.as_object().empty()) {
            throw std::invalid_argument("Expected 'model' or an empty object");
        }
    }
    return target;
}

std::string escape_prom_label(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool query_has_param(std::string_view query, std::string_view key, std::string_view value) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string_view::npos) amp = query.size();
        std::string_view pair = query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string_view::npos) {
            if (pair.substr(0, eq) == key && pair.substr(eq + 1) == value) {
                return true;
            }
        }
        pos = amp + 1;
    }
    return false;
}

JsonValue build_usage_json(const UsageStats& u) {
    JsonValue usage = JsonValue::object();
    usage.set("prompt_tokens", JsonValue(static_cast<int64_t>(u.prompt_tokens)));
    usage.set("completion_tokens", JsonValue(static_cast<int64_t>(u.completion_tokens)));
    usage.set("total_tokens", JsonValue(static_cast<int64_t>(u.total_tokens())));
    JsonValue details = JsonValue::object();
    details.set("cached_tokens", JsonValue(static_cast<int64_t>(u.cached_tokens)));
    usage.set("prompt_tokens_details", std::move(details));
    return usage;
}

JsonValue build_model_object(const std::string& id, int64_t created) {
    JsonValue m = JsonValue::object();
    m.set("id", JsonValue(id));
    m.set("object", JsonValue("model"));
    m.set("created", JsonValue(created));
    m.set("owned_by", JsonValue("heavymetal"));
    m.set("permission", JsonValue::array());
    m.set("root", JsonValue(id));
    m.set("parent", JsonValue(nullptr));
    return m;
}

JsonValue build_sse_chunk(
    const std::string& req_id,
    int64_t created,
    const std::string& model,
    JsonValue delta,
    const std::optional<std::string>& finish_reason,
    bool include_usage_field
) {
    JsonValue chunk = JsonValue::object();
    chunk.set("id", JsonValue(req_id));
    chunk.set("object", JsonValue("chat.completion.chunk"));
    chunk.set("created", JsonValue(created));
    chunk.set("model", JsonValue(model));

    JsonValue choice = JsonValue::object();
    choice.set("index", JsonValue(0));
    choice.set("delta", std::move(delta));
    choice.set("logprobs", JsonValue(nullptr));
    if (finish_reason.has_value()) {
        choice.set("finish_reason", JsonValue(*finish_reason));
    } else {
        choice.set("finish_reason", JsonValue(nullptr));
    }

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));
    chunk.set("choices", std::move(choices));

    if (include_usage_field) {
        chunk.set("usage", JsonValue(nullptr));
    }
    return chunk;
}

JsonValue build_sse_usage_chunk(
    const std::string& req_id,
    int64_t created,
    const std::string& model,
    const UsageStats& usage
) {
    JsonValue chunk = JsonValue::object();
    chunk.set("id", JsonValue(req_id));
    chunk.set("object", JsonValue("chat.completion.chunk"));
    chunk.set("created", JsonValue(created));
    chunk.set("model", JsonValue(model));
    chunk.set("choices", JsonValue::array());
    chunk.set("usage", build_usage_json(usage));
    return chunk;
}

JsonValue build_completion_sse_chunk(
    const std::string& req_id,
    int64_t created,
    const std::string& model,
    const std::string& text,
    const std::optional<std::string>& finish_reason,
    bool include_usage_field
) {
    JsonValue chunk = JsonValue::object();
    chunk.set("id", JsonValue(req_id));
    chunk.set("object", JsonValue("text_completion"));
    chunk.set("created", JsonValue(created));
    chunk.set("model", JsonValue(model));

    JsonValue choice = JsonValue::object();
    choice.set("text", JsonValue(text));
    choice.set("index", JsonValue(0));
    choice.set("logprobs", JsonValue(nullptr));
    if (finish_reason.has_value()) {
        choice.set("finish_reason", JsonValue(*finish_reason));
    } else {
        choice.set("finish_reason", JsonValue(nullptr));
    }

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));
    chunk.set("choices", std::move(choices));

    if (include_usage_field) {
        chunk.set("usage", JsonValue(nullptr));
    }
    return chunk;
}

bool set_nonblocking(int fd) noexcept {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void validate_image_uris_policy(const std::vector<JsonValue>& messages, bool allow_local_files) {
    if (allow_local_files) return;
    for (const auto& msg : messages) {
        if (!msg.is_object()) continue;
        const auto* content = msg.find("content");
        if (!content || !content->is_array()) continue;
        for (const auto& part : content->as_array()) {
            if (!part.is_object()) continue;
            const auto* ptype_val = part.find("type");
            if (!ptype_val || !ptype_val->is_string()) continue;
            const std::string& ptype = ptype_val->as_string();
            if (ptype != "image" && ptype != "image_url") continue;

            std::string uri;
            if (const auto* iu = part.find("image_url")) {
                if (iu->is_string()) {
                    uri = iu->as_string();
                } else if (iu->is_object()) {
                    if (const auto* u = iu->find("url"); u && u->is_string()) {
                        uri = u->as_string();
                    }
                }
            }
            if (uri.empty()) {
                if (const auto* u = part.find("url"); u && u->is_string()) {
                    uri = u->as_string();
                } else if (const auto* im = part.find("image"); im && im->is_string()) {
                    uri = im->as_string();
                }
            }
            if (uri.empty()) continue;

            if (uri.starts_with("/") ||
                (uri.size() >= 7 && lower_ascii(std::string_view(uri).substr(0, 7)) == "file://")) {
                throw std::invalid_argument("Local file image URLs are disabled on this server");
            }
        }
    }
}

bool is_safe_tool_identifier(std::string_view s) noexcept {
    if (s.empty() || s.size() > 128u) return false;
    for (unsigned char c : s) {
        const bool ok =
            (c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') ||
            c == '_' || c == '.' || c == '-' || c == ':';
        if (!ok) return false;
    }
    return true;
}

void validate_tool_identifiers(
    const std::vector<JsonValue>& tools,
    const std::vector<JsonValue>& messages
) {
    for (const auto& raw_tool : tools) {
        if (!raw_tool.is_object()) {
            throw std::invalid_argument("Each entry in 'tools' must be a JSON object");
        }
        const JsonValue* spec = &raw_tool;
        if (const auto* fn = raw_tool.find("function"); fn && fn->is_object()) {
            spec = fn;
        }
        const auto* name_val = spec->find("name");
        if (!name_val || !name_val->is_string() || !is_safe_tool_identifier(name_val->as_string())) {
            throw std::invalid_argument(
                "Invalid tool function name: must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
        }
        const auto validate_schema_props = [&](const JsonValue* schema) {
            if (!schema || !schema->is_object()) return;
            if (const auto* props = schema->find("properties"); props && props->is_object()) {
                for (const auto& [param_name, _] : props->as_object()) {
                    if (!is_safe_tool_identifier(param_name)) {
                        throw std::invalid_argument(
                            "Invalid tool parameter name in function '" + name_val->as_string() +
                            "': must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                    }
                }
            }
        };
        validate_schema_props(spec->find("parameters"));
        validate_schema_props(spec->find("input_schema"));
    }

    for (const auto& msg : messages) {
        if (!msg.is_object()) continue;
        const auto* tcs = msg.find("tool_calls");
        if (!tcs || !tcs->is_array()) continue;
        for (const auto& tc_item : tcs->as_array()) {
            if (!tc_item.is_object()) continue;
            const JsonValue* tc = &tc_item;
            if (const auto* fn = tc->find("function"); fn && fn->is_object()) {
                tc = fn;
            }
            const auto* name_val = tc->find("name");
            if (!name_val || !name_val->is_string() || !is_safe_tool_identifier(name_val->as_string())) {
                throw std::invalid_argument(
                    "Invalid tool_call function name: must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
            }
            if (const auto* av = tc->find("arguments"); av && !av->is_null()) {
                if (av->is_object()) {
                    for (const auto& [ak, _] : av->as_object()) {
                        if (!is_safe_tool_identifier(ak)) {
                            throw std::invalid_argument(
                                "Invalid tool_call parameter name in function '" + name_val->as_string() +
                                "': must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                        }
                    }
                } else if (av->is_string()) {
                    const std::string_view sv = trim_ascii(av->as_string());
                    if (!sv.empty() && sv.front() == '{') {
                        try {
                            JsonValue parsed_args = JsonValue::parse(sv);
                            if (parsed_args.is_object()) {
                                for (const auto& [ak, _] : parsed_args.as_object()) {
                                    if (!is_safe_tool_identifier(ak)) {
                                        throw std::invalid_argument(
                                            "Invalid tool_call parameter name in function '" + name_val->as_string() +
                                            "': must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                                    }
                                }
                            }
                        } catch (const std::invalid_argument&) {
                            throw;
                        } catch (...) {
                            // Leave non-JSON argument handling to backend chat renderer (strict vs lenient).
                        }
                    }
                }
            }
        }
    }
}

bool parse_hex_size(std::string_view sv, size_t& out) noexcept {
    sv = trim_ascii(sv);
    if (sv.empty()) return false;
    size_t val = 0;
    for (char c : sv) {
        size_t digit = 0;
        if (c >= '0' && c <= '9') digit = static_cast<size_t>(c - '0');
        else if (c >= 'a' && c <= 'f') digit = static_cast<size_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') digit = static_cast<size_t>(10 + (c - 'A'));
        else return false;
        if (val > (std::numeric_limits<size_t>::max() >> 4)) return false;
        val = (val << 4) | digit;
    }
    out = val;
    return true;
}

bool parse_dec_size(std::string_view sv, size_t& out) noexcept {
    sv = trim_ascii(sv);
    if (sv.empty()) return false;
    size_t val = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        size_t digit = static_cast<size_t>(c - '0');
        if (val > (std::numeric_limits<size_t>::max() - digit) / 10) return false;
        val = val * 10 + digit;
    }
    out = val;
    return true;
}

} // namespace

// ============================================================================
// HttpRequest Helper
// ============================================================================

std::optional<std::string_view> HttpServer::HttpRequest::header(std::string_view lower_name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (k == lower_name) return std::string_view(v);
    }
    return std::nullopt;
}

// ============================================================================
// Request Parser (POST /v1/chat/completions)
// ============================================================================

ChatCompletionRequest HttpServer::parse_chat_completion_request(
    const JsonValue& body,
    const std::string& default_model_id,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    if (!body.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }

    ChatCompletionRequest req;
    req.request_id = next_request_id();
    req.raw_body = body;
    req.model = default_model_id;
    req.allow_local_file_images = allow_local_files;
    req.max_local_image_bytes = max_local_image_bytes;

    // Default Qwen4 sampling settings (aligned with generation_config.json)
    req.sampling.temperature = 1.0f;
    req.sampling.top_p = 0.95f;
    req.sampling.top_k = 20;
    req.sampling.presence_penalty = 0.0f;
    req.sampling.repetition_penalty = 1.0f;
    req.sampling.max_tokens = 4096;

    if (const auto* m = body.find("model"); m && !m->is_null()) {
        if (!m->is_string()) throw std::invalid_argument("'model' must be a string");
        if (!m->as_string().empty()) req.model = m->as_string();
    }

    const auto* msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        throw std::invalid_argument("'messages' must be a non-empty array");
    }
    req.messages = msgs->as_array();

    if (const auto* tools = body.find("tools"); tools && !tools->is_null()) {
        if (!tools->is_array()) throw std::invalid_argument("'tools' must be an array");
        req.tools = tools->as_array();
    }

    if (const auto* tc = body.find("tool_choice")) {
        req.tool_choice = *tc;
    }

    if (const auto* rf = body.find("response_format")) {
        req.response_format = *rf;
    }

    if (const auto* s = body.find("stream"); s && !s->is_null()) {
        if (!s->is_bool()) throw std::invalid_argument("'stream' must be a boolean");
        req.stream = s->as_bool();
    }

    if (const auto* so = body.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) throw std::invalid_argument("'stream_options' must be an object");
        if (const auto* iu = so->find("include_usage"); iu && !iu->is_null()) {
            if (!iu->is_bool()) throw std::invalid_argument("'stream_options.include_usage' must be a boolean");
            req.stream_include_usage = iu->as_bool();
        }
    }

    // max_completion_tokens takes precedence over deprecated max_tokens
    const JsonValue* max_tok_val = body.find("max_completion_tokens");
    if (!max_tok_val || max_tok_val->is_null()) {
        max_tok_val = body.find("max_tokens");
    }
    if (max_tok_val && !max_tok_val->is_null()) {
        if (!max_tok_val->is_int()) {
            throw std::invalid_argument("'max_tokens' / 'max_completion_tokens' must be an integer");
        }
        int64_t v = max_tok_val->as_int();
        if (v <= 0 || v > 1048576) {
            throw std::invalid_argument("'max_tokens' must be in [1, 1048576]");
        }
        req.max_tokens = static_cast<uint32_t>(v);
        req.sampling.max_tokens = static_cast<uint32_t>(v);
    }

    if (const auto* t = body.find("temperature"); t && !t->is_null()) {
        if (!t->is_number()) throw std::invalid_argument("'temperature' must be a number");
        double v = t->as_double();
        if (!std::isfinite(v) || v < 0.0 || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'temperature' must be a finite number >= 0");
        }
        req.sampling.temperature = static_cast<float>(v);
    }

    if (const auto* tp = body.find("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) throw std::invalid_argument("'top_p' must be a number");
        double v = tp->as_double();
        if (!std::isfinite(v) || v <= 0.0 || v > 1.0) {
            throw std::invalid_argument("'top_p' must be a finite number in (0, 1]");
        }
        req.sampling.top_p = static_cast<float>(v);
    }

    if (const auto* mp = body.find("min_p"); mp && !mp->is_null()) {
        if (!mp->is_number()) throw std::invalid_argument("'min_p' must be a number");
        double v = mp->as_double();
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
            throw std::invalid_argument("'min_p' must be a finite number in [0, 1]");
        }
        req.sampling.min_p = static_cast<float>(v);
    }

    if (const auto* tk = body.find("top_k"); tk && !tk->is_null()) {
        if (!tk->is_int()) throw std::invalid_argument("'top_k' must be an integer");
        int64_t v = tk->as_int();
        if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("'top_k' must be in [0, 2147483647]");
        }
        req.sampling.top_k = static_cast<int32_t>(v);
        req.has_top_k = true;
    }

    if (const auto* pp = body.find("presence_penalty"); pp && !pp->is_null()) {
        if (!pp->is_number()) throw std::invalid_argument("'presence_penalty' must be a number");
        double v = pp->as_double();
        if (!std::isfinite(v) || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'presence_penalty' must be a finite number");
        }
        req.sampling.presence_penalty = static_cast<float>(v);
    }

    if (const auto* rp = body.find("repetition_penalty"); rp && !rp->is_null()) {
        if (!rp->is_number()) throw std::invalid_argument("'repetition_penalty' must be a number");
        double v = rp->as_double();
        if (!std::isfinite(v) || v <= 0.0 || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'repetition_penalty' must be a finite number > 0");
        }
        req.sampling.repetition_penalty = static_cast<float>(v);
    }

    if (const auto* seed = body.find("seed"); seed && !seed->is_null()) {
        if (!seed->is_int()) throw std::invalid_argument("'seed' must be an integer");
        req.sampling.seed = static_cast<uint64_t>(seed->as_int());
        req.has_seed = true;
    } else {
        req.sampling.seed = next_random_seed();
        req.has_seed = false;
    }

    if (const auto* stop = body.find("stop"); stop && !stop->is_null()) {
        if (stop->is_string()) {
            if (!stop->as_string().empty()) req.stop.push_back(stop->as_string());
        } else if (stop->is_array()) {
            for (const auto& item : stop->as_array()) {
                if (!item.is_string()) throw std::invalid_argument("'stop' elements must be strings");
                if (!item.as_string().empty()) req.stop.push_back(item.as_string());
            }
        } else {
            throw std::invalid_argument("'stop' must be a string or array of strings");
        }
    }

    // Thinking controls: check top-level first, then chat_template_kwargs overrides.
    auto parse_thinking_budget_fields = [](const JsonValue& obj, std::string_view prefix,
                                           std::optional<uint32_t>& dst) {
        std::optional<uint32_t> mtt;
        std::optional<uint32_t> tb;
        if (const auto* v = obj.find("max_thinking_tokens"); v && !v->is_null()) {
            if (!v->is_int()) {
                throw std::invalid_argument("'" + std::string(prefix) + "max_thinking_tokens' must be an integer");
            }
            int64_t n = v->as_int();
            if (n < 0 || n > 1048576) {
                throw std::invalid_argument("'" + std::string(prefix) + "max_thinking_tokens' must be in [0, 1048576]");
            }
            mtt = static_cast<uint32_t>(n);
        }
        if (const auto* v = obj.find("thinking_budget"); v && !v->is_null()) {
            if (!v->is_int()) {
                throw std::invalid_argument("'" + std::string(prefix) + "thinking_budget' must be an integer");
            }
            int64_t n = v->as_int();
            if (n < 0 || n > 1048576) {
                throw std::invalid_argument("'" + std::string(prefix) + "thinking_budget' must be in [0, 1048576]");
            }
            tb = static_cast<uint32_t>(n);
        }
        if (mtt.has_value() && tb.has_value() && *mtt != *tb) {
            throw std::invalid_argument(
                "conflicting '" + std::string(prefix) + "max_thinking_tokens' and '" +
                std::string(prefix) + "thinking_budget' values");
        }
        if (mtt.has_value()) dst = *mtt;
        else if (tb.has_value()) dst = *tb;
    };

    auto parse_force_empty_think_fields = [](const JsonValue& obj, std::string_view prefix, bool& dst) {
        std::optional<bool> fet;
        std::optional<bool> st;
        if (const auto* v = obj.find("force_empty_think"); v && !v->is_null()) {
            if (!v->is_bool()) {
                throw std::invalid_argument("'" + std::string(prefix) + "force_empty_think' must be a boolean");
            }
            fet = v->as_bool();
        }
        if (const auto* v = obj.find("skip_thinking"); v && !v->is_null()) {
            if (!v->is_bool()) {
                throw std::invalid_argument("'" + std::string(prefix) + "skip_thinking' must be a boolean");
            }
            st = v->as_bool();
        }
        if (fet.has_value() && st.has_value() && *fet != *st) {
            throw std::invalid_argument(
                "conflicting '" + std::string(prefix) + "force_empty_think' and '" +
                std::string(prefix) + "skip_thinking' values");
        }
        if (fet.has_value()) dst = *fet;
        else if (st.has_value()) dst = *st;
    };

    if (const auto* et = body.find("enable_thinking"); et && !et->is_null()) {
        if (!et->is_bool()) throw std::invalid_argument("'enable_thinking' must be a boolean");
        req.enable_thinking = et->as_bool();
    }
    if (const auto* re = body.find("reasoning_effort"); re && !re->is_null()) {
        if (!re->is_string()) throw std::invalid_argument("'reasoning_effort' must be a string");
        req.reasoning_effort = re->as_string();
    }
    if (const auto* pp = body.find("pin_prefix"); pp && !pp->is_null()) {
        if (!pp->is_bool()) throw std::invalid_argument("'pin_prefix' must be a boolean");
        req.pin_prefix = pp->as_bool();
    }
    if (const auto* cc = body.find("cache_control"); cc && !cc->is_null()) {
        if (!cc->is_object()) throw std::invalid_argument("'cache_control' must be an object");
        req.pin_prefix = true;
    }
    if (const auto* pr = body.find("priority"); pr && !pr->is_null()) {
        if (!pr->is_string()) {
            throw std::invalid_argument("'priority' must be one of 'interactive', 'normal', 'background'");
        }
        std::string pmode = pr->as_string();
        for (char& ch : pmode) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (pmode != "interactive" && pmode != "normal" && pmode != "background") {
            throw std::invalid_argument(
                "Invalid 'priority' '" + pr->as_string() +
                "': must be one of 'interactive', 'normal', 'background'");
        }
        req.priority = std::move(pmode);
    }
    if (const auto* pc = body.find("persist_cache"); pc && !pc->is_null()) {
        if (!pc->is_bool()) throw std::invalid_argument("'persist_cache' must be a boolean");
        req.persist_cache = pc->as_bool();
    }
    if (const auto* nw = body.find("no_wake"); nw && !nw->is_null()) {
        if (!nw->is_bool()) throw std::invalid_argument("'no_wake' must be a boolean");
        req.no_wake = nw->as_bool();
    }
    if (const auto* nti = body.find("no_touch_idle"); nti && !nti->is_null()) {
        if (!nti->is_bool()) throw std::invalid_argument("'no_touch_idle' must be a boolean");
        req.no_touch_idle = nti->as_bool();
    }
    parse_thinking_budget_fields(body, "", req.max_thinking_tokens);
    parse_force_empty_think_fields(body, "", req.force_empty_think);

    auto parse_num_loops_field = [&](const JsonValue& container, std::string_view label) {
        const auto* v = container.find("num_loops");
        if (!v || v->is_null()) return;
        if (!v->is_int()) {
            throw std::invalid_argument("'" + std::string(label) + "' must be an integer in [1, 4]");
        }
        const int64_t lv = v->as_int();
        if (lv < 1 || lv > 4) {
            throw std::invalid_argument("'" + std::string(label) + "' must be in [1, 4]");
        }
        const int ilv = static_cast<int>(lv);
        if (req.num_loops.has_value() && *req.num_loops != ilv) {
            throw std::invalid_argument("Conflicting 'num_loops' values in request");
        }
        req.num_loops = ilv;
    };

    auto parse_chat_template_kwargs_obj = [&](const JsonValue& ctk, std::string_view prefix) {
        if (const auto* et = ctk.find("enable_thinking"); et && !et->is_null()) {
            if (!et->is_bool()) throw std::invalid_argument("'" + std::string(prefix) + "enable_thinking' must be a boolean");
            req.enable_thinking = et->as_bool();
        }
        if (const auto* re = ctk.find("reasoning_effort"); re && !re->is_null()) {
            if (!re->is_string()) throw std::invalid_argument("'" + std::string(prefix) + "reasoning_effort' must be a string");
            req.reasoning_effort = re->as_string();
        }
        if (const auto* pt = ctk.find("preserve_thinking"); pt && !pt->is_null()) {
            if (!pt->is_bool()) throw std::invalid_argument("'" + std::string(prefix) + "preserve_thinking' must be a boolean");
            req.preserve_thinking = pt->as_bool();
        }
        if (const auto* me = ctk.find("medium_effort"); me && !me->is_null()) {
            if (!me->is_bool()) throw std::invalid_argument("'" + std::string(prefix) + "medium_effort' must be a boolean");
            req.medium_effort = me->as_bool();
        }
        if (const auto* tht = ctk.find("truncate_history_thinking"); tht && !tht->is_null()) {
            if (!tht->is_bool()) {
                throw std::invalid_argument("'" + std::string(prefix) + "truncate_history_thinking' must be a boolean");
            }
            req.truncate_history_thinking = tht->as_bool();
        }
        parse_num_loops_field(ctk, std::string(prefix) + "num_loops");
        parse_thinking_budget_fields(ctk, prefix, req.max_thinking_tokens);
        parse_force_empty_think_fields(ctk, prefix, req.force_empty_think);
    };

    if (const auto* me = body.find("medium_effort"); me && !me->is_null()) {
        if (!me->is_bool()) throw std::invalid_argument("'medium_effort' must be a boolean");
        req.medium_effort = me->as_bool();
    }
    parse_num_loops_field(body, "num_loops");
    if (const auto* vx = body.find("vllm_xargs"); vx && !vx->is_null()) {
        if (!vx->is_object()) throw std::invalid_argument("'vllm_xargs' must be an object");
        parse_num_loops_field(*vx, "vllm_xargs.num_loops");
    }
    if (const auto* eb = body.find("extra_body"); eb && !eb->is_null()) {
        if (!eb->is_object()) throw std::invalid_argument("'extra_body' must be an object");
        parse_num_loops_field(*eb, "extra_body.num_loops");
        if (const auto* vx = eb->find("vllm_xargs"); vx && !vx->is_null()) {
            if (!vx->is_object()) throw std::invalid_argument("'extra_body.vllm_xargs' must be an object");
            parse_num_loops_field(*vx, "extra_body.vllm_xargs.num_loops");
        }
        if (const auto* e_ctk = eb->find("chat_template_kwargs"); e_ctk && !e_ctk->is_null()) {
            if (!e_ctk->is_object()) throw std::invalid_argument("'extra_body.chat_template_kwargs' must be an object");
            parse_chat_template_kwargs_obj(*e_ctk, "extra_body.chat_template_kwargs.");
        }
    }
    if (const auto* ctk = body.find("chat_template_kwargs"); ctk && !ctk->is_null()) {
        if (!ctk->is_object()) throw std::invalid_argument("'chat_template_kwargs' must be an object");
        parse_chat_template_kwargs_obj(*ctk, "chat_template_kwargs.");
    }

    // Normalize reasoning_effort to lowercase and validate the valid superset across
    // Qwen4 / Dory2 / Mistral5 upfront (rejecting unknown strings & universal conflicts).
    // Architecture-specific validation (e.g., Qwen4/Dory2 rejecting enable_thinking=false + "low"
    // or Qwen4 rejecting "medium"/"minimal"/"max") runs post-routing after target resolution.
    if (req.reasoning_effort.has_value()) {
        for (char& ch : *req.reasoning_effort) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    {
        const bool mistral_superset_case =
            req.reasoning_effort.has_value() &&
            (*req.reasoning_effort == "minimal" ||
             (*req.reasoning_effort == "low" &&
              req.enable_thinking.has_value() && !*req.enable_thinking));
        if (mistral_superset_case) {
            req.effective_reasoning_effort = Mistral5ChatRenderer::normalize_reasoning_effort(
                req.enable_thinking, req.reasoning_effort);
        } else {
            const Dory2ThinkingControls pre_ctrl = Dory2ChatRenderer::normalize_thinking_controls(
                req.enable_thinking, req.reasoning_effort, req.medium_effort);
            req.effective_reasoning_effort = pre_ctrl.effective_reasoning_effort;
        }
    }
    ResponseFormatSpec rf_spec;
    if (!req.response_format.is_null()) {
        rf_spec = parse_response_format(req.response_format);
    }
    ToolChoiceSpec tc_spec;
    if (!req.tool_choice.is_null()) {
        tc_spec = parse_tool_choice(req.tool_choice, req.tools.empty() ? nullptr : &req.tools);
    }
    if (rf_spec.active() &&
        (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::ForcedFunction)) {
        throw std::invalid_argument(
            "Conflicting request parameters: 'response_format' (json_object/json_schema) "
            "cannot be combined with 'tool_choice' ('required' or forced function)");
    }
    (void)Qwen4ChatRenderer::normalize_messages(req.messages, req.preserve_thinking, false);
    validate_image_uris_policy(req.messages, allow_local_files);
    validate_tool_identifiers(req.tools, req.messages);

    return req;
}

CompletionRequest HttpServer::parse_completion_request(
    const JsonValue& body,
    const std::string& default_model_id
) {
    if (!body.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }

    CompletionRequest req;
    req.request_id = next_request_id("cmpl");
    req.raw_body = body;
    req.model = default_model_id;

    req.sampling.temperature = 1.0f;
    req.sampling.top_p = 0.95f;
    req.sampling.top_k = 20;
    req.sampling.presence_penalty = 0.0f;
    req.sampling.repetition_penalty = 1.0f;
    req.sampling.max_tokens = 512;

    if (const auto* m = body.find("model"); m && !m->is_null()) {
        if (!m->is_string()) throw std::invalid_argument("'model' must be a string");
        if (!m->as_string().empty()) req.model = m->as_string();
    }

    const auto* pr = body.find("prompt");
    if (!pr || pr->is_null()) {
        throw std::invalid_argument("'prompt' is required");
    }
    if (pr->is_string()) {
        req.prompt = pr->as_string();
    } else if (pr->is_array() && pr->as_array().size() == 1 && pr->as_array()[0].is_string()) {
        req.prompt = pr->as_array()[0].as_string();
    } else {
        throw std::invalid_argument("'prompt' must be a string (or single-element array of strings)");
    }
    if (req.prompt.empty()) {
        throw std::invalid_argument("'prompt' must not be empty");
    }

    if (const auto* s = body.find("stream"); s && !s->is_null()) {
        if (!s->is_bool()) throw std::invalid_argument("'stream' must be a boolean");
        req.stream = s->as_bool();
    }
    if (const auto* so = body.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) throw std::invalid_argument("'stream_options' must be an object");
        if (const auto* iu = so->find("include_usage"); iu && !iu->is_null()) {
            if (!iu->is_bool()) throw std::invalid_argument("'stream_options.include_usage' must be a boolean");
            req.stream_include_usage = iu->as_bool();
        }
    }
    if (const auto* ec = body.find("echo"); ec && !ec->is_null()) {
        if (!ec->is_bool()) throw std::invalid_argument("'echo' must be a boolean");
        req.echo = ec->as_bool();
    }

    if (const auto* mt = body.find("max_tokens"); mt && !mt->is_null()) {
        if (!mt->is_int()) throw std::invalid_argument("'max_tokens' must be an integer");
        int64_t v = mt->as_int();
        if (v <= 0 || v > 1048576) {
            throw std::invalid_argument("'max_tokens' must be in [1, 1048576]");
        }
        req.max_tokens = static_cast<uint32_t>(v);
        req.sampling.max_tokens = static_cast<uint32_t>(v);
    }

    if (const auto* t = body.find("temperature"); t && !t->is_null()) {
        if (!t->is_number()) throw std::invalid_argument("'temperature' must be a number");
        double v = t->as_double();
        if (!std::isfinite(v) || v < 0.0 || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'temperature' must be a finite number >= 0");
        }
        req.sampling.temperature = static_cast<float>(v);
    }
    if (const auto* tp = body.find("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) throw std::invalid_argument("'top_p' must be a number");
        double v = tp->as_double();
        if (!std::isfinite(v) || v <= 0.0 || v > 1.0) {
            throw std::invalid_argument("'top_p' must be a finite number in (0, 1]");
        }
        req.sampling.top_p = static_cast<float>(v);
    }

    if (const auto* mp = body.find("min_p"); mp && !mp->is_null()) {
        if (!mp->is_number()) throw std::invalid_argument("'min_p' must be a number");
        double v = mp->as_double();
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
            throw std::invalid_argument("'min_p' must be a finite number in [0, 1]");
        }
        req.sampling.min_p = static_cast<float>(v);
    }
    if (const auto* tk = body.find("top_k"); tk && !tk->is_null()) {
        if (!tk->is_int()) throw std::invalid_argument("'top_k' must be an integer");
        int64_t v = tk->as_int();
        if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("'top_k' must be in [0, 2147483647]");
        }
        req.sampling.top_k = static_cast<int32_t>(v);
        req.has_top_k = true;
    }
    if (const auto* pp = body.find("presence_penalty"); pp && !pp->is_null()) {
        if (!pp->is_number()) throw std::invalid_argument("'presence_penalty' must be a number");
        double v = pp->as_double();
        if (!std::isfinite(v) || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'presence_penalty' must be a finite number");
        }
        req.sampling.presence_penalty = static_cast<float>(v);
    }
    if (const auto* rp = body.find("repetition_penalty"); rp && !rp->is_null()) {
        if (!rp->is_number()) throw std::invalid_argument("'repetition_penalty' must be a number");
        double v = rp->as_double();
        if (!std::isfinite(v) || v <= 0.0 || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'repetition_penalty' must be a finite number > 0");
        }
        req.sampling.repetition_penalty = static_cast<float>(v);
    }
    if (const auto* seed = body.find("seed"); seed && !seed->is_null()) {
        if (!seed->is_int()) throw std::invalid_argument("'seed' must be an integer");
        req.sampling.seed = static_cast<uint64_t>(seed->as_int());
        req.has_seed = true;
    } else {
        req.sampling.seed = next_random_seed();
        req.has_seed = false;
    }
    if (const auto* stop = body.find("stop"); stop && !stop->is_null()) {
        if (stop->is_string()) {
            if (!stop->as_string().empty()) req.stop.push_back(stop->as_string());
        } else if (stop->is_array()) {
            for (const auto& item : stop->as_array()) {
                if (!item.is_string()) throw std::invalid_argument("'stop' elements must be strings");
                if (!item.as_string().empty()) req.stop.push_back(item.as_string());
            }
        } else {
            throw std::invalid_argument("'stop' must be a string or array of strings");
        }
    }

    auto parse_cmpl_num_loops = [&](const JsonValue& container, std::string_view label) {
        const auto* v = container.find("num_loops");
        if (!v || v->is_null()) return;
        if (!v->is_int()) {
            throw std::invalid_argument("'" + std::string(label) + "' must be an integer in [1, 4]");
        }
        const int64_t lv = v->as_int();
        if (lv < 1 || lv > 4) {
            throw std::invalid_argument("'" + std::string(label) + "' must be in [1, 4]");
        }
        const int ilv = static_cast<int>(lv);
        if (req.num_loops.has_value() && *req.num_loops != ilv) {
            throw std::invalid_argument("Conflicting 'num_loops' values in request");
        }
        req.num_loops = ilv;
    };
    parse_cmpl_num_loops(body, "num_loops");
    if (const auto* vx = body.find("vllm_xargs"); vx && !vx->is_null()) {
        if (!vx->is_object()) throw std::invalid_argument("'vllm_xargs' must be an object");
        parse_cmpl_num_loops(*vx, "vllm_xargs.num_loops");
    }
    if (const auto* eb = body.find("extra_body"); eb && !eb->is_null()) {
        if (!eb->is_object()) throw std::invalid_argument("'extra_body' must be an object");
        parse_cmpl_num_loops(*eb, "extra_body.num_loops");
        if (const auto* vx = eb->find("vllm_xargs"); vx && !vx->is_null()) {
            if (!vx->is_object()) throw std::invalid_argument("'extra_body.vllm_xargs' must be an object");
            parse_cmpl_num_loops(*vx, "extra_body.vllm_xargs.num_loops");
        }
    }

    return req;
}

// ============================================================================
// HttpServer Lifecycle
// ============================================================================

HttpServer::HttpServer(std::shared_ptr<InferenceBackend> backend, HttpServerConfig cfg)
    : backend_(std::move(backend)), cfg_(std::move(cfg)) {
    if (!backend_) {
        throw std::invalid_argument("HttpServer requires a non-null InferenceBackend");
    }
    if (cfg_.num_threads == 0) {
        cfg_.num_threads = 4;
    }
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::start() {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    if (running_.load(std::memory_order_acquire)) {
        return;
    }

    ignore_sigpipe_once();

    // Create self-pipe for immediate wakeup on stop().
    if (::pipe(wakeup_pipe_) != 0) {
        throw std::runtime_error(std::string("pipe() failed: ") + std::strerror(errno));
    }
    set_nonblocking(wakeup_pipe_[0]);
    set_nonblocking(wakeup_pipe_[1]);

    auto cleanup_fds = [&](std::vector<ScopedFd>& fds) {
        fds.clear();
        ::close(wakeup_pipe_[0]);
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
    };

    auto bind_ipv4 = [&](uint32_t addr_host_order, uint16_t port, bool use_raw, in_addr raw_addr,
                         uint16_t& out_port) -> ScopedFd {
        ScopedFd lfd(::socket(AF_INET, SOCK_STREAM, 0));
        if (lfd.fd < 0) {
            throw std::runtime_error(std::string("socket(AF_INET) failed: ") + std::strerror(errno));
        }
        int one = 1;
        ::setsockopt(lfd.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        set_nonblocking(lfd.fd);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (use_raw) {
            addr.sin_addr = raw_addr;
        } else {
            addr.sin_addr.s_addr = htonl(addr_host_order);
        }
        if (::bind(lfd.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("bind(" + cfg_.host + ":" + std::to_string(port) +
                                     ") failed: " + std::strerror(errno));
        }
        if (::listen(lfd.fd, cfg_.listen_backlog) != 0) {
            throw std::runtime_error(std::string("listen() failed: ") + std::strerror(errno));
        }
        sockaddr_in actual{};
        socklen_t actual_len = sizeof(actual);
        if (::getsockname(lfd.fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
            out_port = ntohs(actual.sin_port);
        } else {
            out_port = port;
        }
        return lfd;
    };

    auto bind_ipv6 = [&](const in6_addr& addr6, uint16_t port, bool v6only, uint16_t& out_port) -> ScopedFd {
        ScopedFd lfd(::socket(AF_INET6, SOCK_STREAM, 0));
        if (lfd.fd < 0) {
            throw std::runtime_error(std::string("socket(AF_INET6) failed: ") + std::strerror(errno));
        }
        int one = 1;
        ::setsockopt(lfd.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        int v6flag = v6only ? 1 : 0;
        ::setsockopt(lfd.fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6flag, sizeof(v6flag));
        set_nonblocking(lfd.fd);

        sockaddr_in6 addr{};
        addr.sin6_family = AF_INET6;
        addr.sin6_port = htons(port);
        addr.sin6_addr = addr6;
        if (::bind(lfd.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("bind([" + cfg_.host + "]:" + std::to_string(port) +
                                     ") failed: " + std::strerror(errno));
        }
        if (::listen(lfd.fd, cfg_.listen_backlog) != 0) {
            throw std::runtime_error(std::string("listen(AF_INET6) failed: ") + std::strerror(errno));
        }
        sockaddr_in6 actual{};
        socklen_t actual_len = sizeof(actual);
        if (::getsockname(lfd.fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
            out_port = ntohs(actual.sin6_port);
        } else {
            out_port = port;
        }
        return lfd;
    };

    std::vector<ScopedFd> bound_fds;
    uint16_t actual_port = cfg_.port;
    try {
        if (cfg_.host.empty() || cfg_.host == "0.0.0.0" || cfg_.host == "*") {
            bound_fds.push_back(bind_ipv4(INADDR_ANY, cfg_.port, false, in_addr{}, actual_port));
        } else if (cfg_.host == "localhost") {
            bound_fds.push_back(bind_ipv4(INADDR_LOOPBACK, cfg_.port, false, in_addr{}, actual_port));
            try {
                uint16_t v6_port = actual_port;
                bound_fds.push_back(bind_ipv6(in6addr_loopback, actual_port, true, v6_port));
            } catch (...) {
            }
        } else if (cfg_.host == "::") {
            bound_fds.push_back(bind_ipv6(in6addr_any, cfg_.port, false, actual_port));
        } else if (cfg_.host.find(':') != std::string::npos) {
            in6_addr raw6{};
            if (::inet_pton(AF_INET6, cfg_.host.c_str(), &raw6) != 1) {
                throw std::invalid_argument("Invalid bind host IPv6 address: " + cfg_.host);
            }
            bound_fds.push_back(bind_ipv6(raw6, cfg_.port, true, actual_port));
        } else {
            in_addr raw4{};
            if (::inet_pton(AF_INET, cfg_.host.c_str(), &raw4) != 1) {
                throw std::invalid_argument("Invalid bind host IP address: " + cfg_.host);
            }
            bound_fds.push_back(bind_ipv4(0, cfg_.port, true, raw4, actual_port));
        }
    } catch (...) {
        cleanup_fds(bound_fds);
        throw;
    }

    bound_port_.store(actual_port, std::memory_order_release);
    listen_fds_.clear();
    listen_fds_.reserve(bound_fds.size());
    for (auto& f : bound_fds) {
        listen_fds_.push_back(f.release());
    }
    start_time_ = std::chrono::steady_clock::now();
    created_epoch_ = unix_timestamp_now();
    stopping_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> st_lk(state_mu_);
        accept_exited_ = false;
    }
    running_.store(true, std::memory_order_release);

    workers_.reserve(cfg_.num_threads);
    for (uint32_t i = 0; i < cfg_.num_threads; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
    accept_thread_ = std::thread([this]() { accept_loop(); });
}

void HttpServer::serve_forever() {
    start();
    {
        std::unique_lock<std::mutex> lk(state_mu_);
        state_cv_.wait(lk, [this]() {
            return stopping_.load(std::memory_order_acquire) || accept_exited_;
        });
    }
    stop();
}

void HttpServer::stop() {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    stopping_.store(true, std::memory_order_release);

    if (wakeup_pipe_[1] >= 0) {
        char byte = 1;
        ssize_t r = ::write(wakeup_pipe_[1], &byte, 1);
        (void)r;
    }

    {
        std::lock_guard<std::mutex> st_lk(state_mu_);
        state_cv_.notify_all();
    }

    if (accept_thread_.joinable() && std::this_thread::get_id() != accept_thread_.get_id()) {
        accept_thread_.join();
    }

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        queue_cv_.notify_all();
    }

    for (auto& w : workers_) {
        if (w.joinable() && std::this_thread::get_id() != w.get_id()) {
            w.join();
        }
    }
    workers_.clear();

    // Close any unserved queued client sockets.
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_fds_.empty()) {
            ::close(pending_fds_.front());
            pending_fds_.pop_front();
        }
    }

    for (int fd : listen_fds_) {
        if (fd >= 0) ::close(fd);
    }
    listen_fds_.clear();
    if (wakeup_pipe_[0] >= 0) {
        ::close(wakeup_pipe_[0]);
        wakeup_pipe_[0] = -1;
    }
    if (wakeup_pipe_[1] >= 0) {
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[1] = -1;
    }

    {
        std::lock_guard<std::mutex> st_lk(state_mu_);
        accept_exited_ = true;
    }
    state_cv_.notify_all();

    bound_port_.store(0, std::memory_order_release);
    running_.store(false, std::memory_order_release);
}

// ============================================================================
// Accept & Worker Loops
// ============================================================================

void HttpServer::accept_loop() {
    struct AcceptExitGuard {
        HttpServer* self;
        ~AcceptExitGuard() {
            {
                std::lock_guard<std::mutex> st_lk(self->state_mu_);
                self->accept_exited_ = true;
            }
            self->state_cv_.notify_all();
        }
    } exit_guard{this};

    while (!stopping_.load(std::memory_order_acquire)) {
        std::vector<pollfd> pfds(listen_fds_.size() + 1);
        for (size_t i = 0; i < listen_fds_.size(); ++i) {
            pfds[i].fd = listen_fds_[i];
            pfds[i].events = POLLIN;
        }
        const size_t wake_idx = listen_fds_.size();
        pfds[wake_idx].fd = wakeup_pipe_[0];
        pfds[wake_idx].events = POLLIN;

        int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 250);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) continue;
        if (pfds[wake_idx].revents & POLLIN) break;

        for (size_t li = 0; li < listen_fds_.size(); ++li) {
            if (!(pfds[li].revents & POLLIN)) continue;
            for (;;) {
                sockaddr_storage peer{};
                socklen_t peer_len = sizeof(peer);
                int cfd = ::accept(listen_fds_[li], reinterpret_cast<sockaddr*>(&peer), &peer_len);
                if (cfd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    break;
                }
                set_nonblocking(cfd);
                const int snd_ms = cfg_.write_timeout_ms > 0 ? cfg_.write_timeout_ms : 5000;
                timeval tv{};
                tv.tv_sec = snd_ms / 1000;
                tv.tv_usec = (snd_ms % 1000) * 1000;
                ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                int one = 1;
                ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
                ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
                bool overloaded = false;
                {
                    std::lock_guard<std::mutex> lk(queue_mu_);
                    if (stopping_.load(std::memory_order_acquire)) {
                        ::close(cfd);
                        break;
                    }
                    if (cfg_.max_pending_connections > 0 &&
                        pending_fds_.size() >= cfg_.max_pending_connections) {
                        overloaded = true;
                    } else {
                        pending_fds_.push_back(cfd);
                    }
                }
                if (overloaded) {
                    http_errors_5xx_.fetch_add(1, std::memory_order_relaxed);
                    static constexpr std::string_view k503Body =
                        R"({"error":{"message":"Server overloaded","type":"server_error","code":503}})";
                    static constexpr std::string_view k503Resp =
                        "HTTP/1.1 503 Service Unavailable\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: 74\r\n"
                        "Connection: close\r\n"
                        "\r\n"
                        R"({"error":{"message":"Server overloaded","type":"server_error","code":503}})";
                    static_assert(k503Body.size() == 74 && k503Resp.ends_with(k503Body));
                    (void)k503Body;
                    int flags = 0;
#ifdef MSG_NOSIGNAL
                    flags |= MSG_NOSIGNAL;
#endif
#ifdef MSG_DONTWAIT
                    flags |= MSG_DONTWAIT;
#endif
                    ssize_t r = ::send(cfd, k503Resp.data(), k503Resp.size(), flags);
                    (void)r;
                    ::close(cfd);
                    continue;
                }
                queue_cv_.notify_one();
            }
        }
    }
}

void HttpServer::worker_loop() {
    for (;;) {
        int cfd = -1;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [this]() {
                return stopping_.load(std::memory_order_acquire) || !pending_fds_.empty();
            });
            if (stopping_.load(std::memory_order_acquire) && pending_fds_.empty()) {
                break;
            }
            if (pending_fds_.empty()) continue;
            cfd = pending_fds_.front();
            pending_fds_.pop_front();
        }
        ScopedFd guard(cfd);
        active_workers_.fetch_add(1, std::memory_order_acq_rel);
        struct ActiveGuard {
            std::atomic<uint32_t>& cnt;
            ~ActiveGuard() { cnt.fetch_sub(1, std::memory_order_acq_rel); }
        } ag{active_workers_};
        auto unexpected = [&](std::string_view message) noexcept {
            try {
                log_error("http", message);
                if (!response_started) {
                    send_openai_error(cfd, 500, "Internal server error", "server_error", false);
                }
            } catch (...) {
                // Even logging or allocating an error response can fail. ScopedFd still closes.
            }
        };
        try {
            handle_connection(guard.fd);
        } catch (const std::exception& e) {
            unexpected(e.what());
        } catch (...) {
            unexpected("Unknown exception while handling HTTP connection");
        }
    }
}

// ============================================================================
// Socket I/O & HTTP/1.1 Framing
// ============================================================================

int HttpServer::poll_read_or_wakeup(int fd, int timeout_ms) {
    pollfd pfds[2]{};
    pfds[0].fd = fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = wakeup_pipe_[0];
    pfds[1].events = POLLIN;

    int rc = ::poll(pfds, 2, timeout_ms);
    if (rc < 0) {
        if (errno == EINTR) return 0;
        return -1;
    }
    if (rc == 0) return -2; // timeout
    if (pfds[1].revents & POLLIN) return -3; // server stopping
    if (pfds[0].revents & (POLLERR | POLLNVAL)) return -1;
    if (pfds[0].revents & (POLLIN | POLLHUP)) return 1;
    return 0;
}

bool HttpServer::send_all(int client_fd, const char* data, size_t len, std::atomic<bool>* disconnected) {
    using Clock = std::chrono::steady_clock;
    const int write_timeout_ms = cfg_.write_timeout_ms > 0 ? cfg_.write_timeout_ms : 5000;
    auto last_progress = Clock::now();
    size_t sent = 0;
    while (sent < len) {
        if (stopping_.load(std::memory_order_acquire)) {
            if (disconnected) {
                disconnected->store(true, std::memory_order_release);
            }
            return false;
        }
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
#ifdef MSG_DONTWAIT
        flags |= MSG_DONTWAIT;
#endif
        ssize_t n = ::send(client_fd, data + sent, len - sent, flags);
        if (n > 0) {
            response_started = true;
            sent += static_cast<size_t>(n);
            last_progress = Clock::now();
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  Clock::now() - last_progress)
                                  .count();
            if (elapsed_ms >= write_timeout_ms) {
                if (disconnected) {
                    disconnected->store(true, std::memory_order_release);
                }
                return false;
            }
            int wait_ms = static_cast<int>(std::min<int64_t>(write_timeout_ms - elapsed_ms, 1000));
            if (wait_ms <= 0) wait_ms = 1;
            pollfd pfds[2]{};
            pfds[0].fd = client_fd;
            pfds[0].events = POLLOUT;
            pfds[1].fd = wakeup_pipe_[0];
            pfds[1].events = POLLIN;
            int rc = ::poll(pfds, 2, wait_ms);
            if (rc < 0) {
                if (errno == EINTR) continue;
            } else if (rc == 0) {
                if (!stopping_.load(std::memory_order_acquire)) continue;
            } else if (!(pfds[1].revents & POLLIN) &&
                       !(pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) &&
                       (pfds[0].revents & POLLOUT)) {
                continue;
            }
        }
        if (disconnected) {
            disconnected->store(true, std::memory_order_release);
        }
        return false;
    }
    return true;
}

bool HttpServer::send_chunked(int client_fd, std::string_view payload, std::atomic<bool>* disconnected) {
    if (payload.empty()) return true;
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    if (hlen <= 0) return false;
    std::string framed;
    framed.reserve(static_cast<size_t>(hlen) + payload.size() + 2);
    framed.append(hdr, static_cast<size_t>(hlen));
    framed.append(payload.data(), payload.size());
    framed.append("\r\n", 2);
    return send_all(client_fd, framed.data(), framed.size(), disconnected);
}

bool HttpServer::read_http_request(
    int client_fd,
    std::string& read_buf,
    HttpRequest& out_req,
    int& out_error_status,
    std::string& out_error_msg,
    bool first_request
) {
    out_req = HttpRequest{};
    out_error_status = 0;
    out_error_msg.clear();

    using Clock = std::chrono::steady_clock;
    const int req_timeout_ms = cfg_.read_timeout_ms > 0 ? cfg_.read_timeout_ms : 30000;
    const int idle_timeout_ms = cfg_.keep_alive_timeout_ms > 0 ? cfg_.keep_alive_timeout_ms : 5000;
    auto deadline = Clock::now() + std::chrono::milliseconds(req_timeout_ms);
    bool deadline_started = first_request || !read_buf.empty();
    bool aborted_stopping = false;

    auto remaining_timeout_ms = [&]() -> int {
        if (!deadline_started) {
            return idle_timeout_ms;
        }
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                       deadline - Clock::now())
                       .count();
        if (rem <= 0) return 0;
        return static_cast<int>(std::min<int64_t>(rem, std::numeric_limits<int>::max()));
    };

    // 1. Read until end of HTTP headers ("\r\n\r\n"), enforcing total request read deadline.
    size_t hdr_end = std::string::npos;
    char tmp[8192];
    while ((hdr_end = read_buf.find("\r\n\r\n")) == std::string::npos) {
        if (read_buf.size() > cfg_.max_header_bytes) {
            out_error_status = 431;
            out_error_msg = "Request header fields too large";
            return false;
        }
        int wait_ms = remaining_timeout_ms();
        if (deadline_started && wait_ms <= 0) {
            if (!read_buf.empty()) {
                out_error_status = 408;
                out_error_msg = "Request header timeout";
            }
            return false;
        }
        int pr = poll_read_or_wakeup(client_fd, wait_ms);
        if (pr == 0) continue; // EINTR
        if (pr < 0) {
            if (pr == -2 && deadline_started && !read_buf.empty()) {
                out_error_status = 408;
                out_error_msg = "Request header timeout";
            }
            return false; // clean EOF, idle timeout, or shutdown
        }
        ssize_t n = ::recv(client_fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) {
            return false; // client closed connection cleanly
        }
        if (!deadline_started) {
            deadline_started = true;
            deadline = Clock::now() + std::chrono::milliseconds(req_timeout_ms);
        }
        read_buf.append(tmp, static_cast<size_t>(n));
    }
    if (hdr_end > cfg_.max_header_bytes) {
        out_error_status = 431;
        out_error_msg = "Request header fields too large";
        return false;
    }
    if (!deadline_started) {
        deadline_started = true;
        deadline = Clock::now() + std::chrono::milliseconds(req_timeout_ms);
    }

    // 2. Parse request line & headers.
    std::string_view header_block(read_buf.data(), hdr_end);
    size_t line_end = header_block.find("\r\n");
    std::string_view req_line = (line_end == std::string_view::npos)
                                    ? header_block
                                    : header_block.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 == sp1 + 1) {
        out_error_status = 400;
        out_error_msg = "Malformed HTTP request line";
        return false;
    }
    out_req.method = std::string(req_line.substr(0, sp1));
    out_req.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    out_req.version = std::string(req_line.substr(sp2 + 1));
    if (out_req.version != "HTTP/1.0" && out_req.version != "HTTP/1.1") {
        out_error_status = 400;
        out_error_msg = "Invalid HTTP version";
        return false;
    }

    size_t qpos = out_req.target.find('?');
    if (qpos == std::string::npos) {
        out_req.path = out_req.target;
    } else {
        out_req.path = out_req.target.substr(0, qpos);
        out_req.query = out_req.target.substr(qpos + 1);
    }

    if (line_end != std::string_view::npos) {
        size_t pos = line_end + 2;
        while (pos < header_block.size()) {
            size_t next = header_block.find("\r\n", pos);
            if (next == std::string_view::npos) next = header_block.size();
            std::string_view line = header_block.substr(pos, next - pos);
            size_t colon = line.find(':');
            constexpr std::string_view token_chars =
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_`|~";
            if (colon == std::string_view::npos || colon == 0 ||
                line.substr(0, colon).find_first_not_of(token_chars) != std::string_view::npos ||
                line.find_first_of("\r\n") != std::string_view::npos) {
                out_error_status = 400;
                out_error_msg = "Malformed HTTP header";
                return false;
            }
            out_req.headers.emplace_back(lower_ascii(line.substr(0, colon)), trim_ascii(line.substr(colon + 1)));
            pos = next + 2;
        }
    }

    // Consume headers + "\r\n\r\n"
    read_buf.erase(0, hdr_end + 4);

    // 3. Determine framing: Transfer-Encoding: chunked vs Content-Length (RFC 9112 §6.3).
    bool is_chunked = false;
    for (const auto& [hk, hv] : out_req.headers) {
        if (hk != "transfer-encoding") continue;
        std::string_view remaining(hv);
        for (;;) {
            const size_t comma = remaining.find(',');
            const auto coding = trim_ascii(remaining.substr(0, comma));
            if (out_req.version != "HTTP/1.1" || is_chunked || lower_ascii(coding) != "chunked") {
                out_error_status = 400;
                out_error_msg = "Unsupported or malformed Transfer-Encoding";
                return false;
            }
            is_chunked = true;
            if (comma == std::string_view::npos) break;
            remaining.remove_prefix(comma + 1);
        }
    }

    size_t content_length = 0;
    bool has_content_length = false;
    for (const auto& [hk, hv] : out_req.headers) {
        if (hk != "content-length") continue;
        if (hv.empty() || hv.back() == ',') {
            out_error_status = 400;
            out_error_msg = "Invalid Content-Length header";
            return false;
        }
        size_t pos = 0;
        while (pos < hv.size()) {
            size_t comma = hv.find(',', pos);
            std::string_view part = (comma == std::string::npos)
                                        ? std::string_view(hv).substr(pos)
                                        : std::string_view(hv).substr(pos, comma - pos);
            size_t parsed_cl = 0;
            if (!parse_dec_size(part, parsed_cl)) {
                out_error_status = 400;
                out_error_msg = "Invalid Content-Length header";
                return false;
            }
            if (has_content_length && parsed_cl != content_length) {
                out_error_status = 400;
                out_error_msg = "Conflicting duplicate Content-Length headers";
                return false;
            }
            content_length = parsed_cl;
            has_content_length = true;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    if (is_chunked && has_content_length) {
        out_error_status = 400;
        out_error_msg = "Conflicting Transfer-Encoding and Content-Length headers";
        return false;
    }

    if (!is_chunked && has_content_length && content_length > cfg_.max_body_bytes) {
        out_error_status = 413;
        out_error_msg = "Request payload exceeds maximum allowed size";
        return false;
    }

    // Handle "Expect: 100-continue" for large POST payloads (e.g. curl)
    if (auto exp = out_req.header("expect"); exp && contains_ci(*exp, "100-continue")) {
        static constexpr std::string_view kContinue = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all(client_fd, kContinue.data(), kContinue.size())) {
            return false;
        }
        // Interim 100 response does not commit the final status line; allow worker 500 fallback later.
        response_started = false;
    }

    // 4. Read request body under the same total request deadline.
    if (is_chunked) {
        auto ensure_bytes = [&](size_t needed) -> bool {
            while (read_buf.size() < needed) {
                int wait_ms = remaining_timeout_ms();
                if (wait_ms <= 0) {
                    out_error_status = 408;
                    out_error_msg = "Request body timeout";
                    return false;
                }
                int pr = poll_read_or_wakeup(client_fd, wait_ms);
                if (pr == 0) continue;
                if (pr < 0) {
                    if (pr == -2) {
                        out_error_status = 408;
                        out_error_msg = "Request body timeout";
                    } else if (pr == -3) {
                        aborted_stopping = true;
                    }
                    return false;
                }
                ssize_t n = ::recv(client_fd, tmp, sizeof(tmp), 0);
                if (n < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    return false;
                }
                if (n == 0) return false;
                read_buf.append(tmp, static_cast<size_t>(n));
            }
            return true;
        };

        auto read_crlf_line = [&](std::string& line) -> bool {
            for (;;) {
                size_t eol = read_buf.find("\r\n");
                if (eol != std::string::npos) {
                    if (eol > 4096) return false;
                    line.assign(read_buf.data(), eol);
                    read_buf.erase(0, eol + 2);
                    return true;
                }
                if (read_buf.size() > 4096) return false;
                int wait_ms = remaining_timeout_ms();
                if (wait_ms <= 0) {
                    out_error_status = 408;
                    out_error_msg = "Request body timeout";
                    return false;
                }
                int pr = poll_read_or_wakeup(client_fd, wait_ms);
                if (pr == 0) continue;
                if (pr < 0) {
                    if (pr == -2) {
                        out_error_status = 408;
                        out_error_msg = "Request body timeout";
                    } else if (pr == -3) {
                        aborted_stopping = true;
                    }
                    return false;
                }
                ssize_t n = ::recv(client_fd, tmp, sizeof(tmp), 0);
                if (n < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    return false;
                }
                if (n == 0) return false;
                read_buf.append(tmp, static_cast<size_t>(n));
            }
        };

        for (;;) {
            std::string size_line;
            if (!read_crlf_line(size_line)) {
                if (out_error_status == 0 && !aborted_stopping) {
                    out_error_status = 400;
                    out_error_msg = "Malformed chunked transfer encoding";
                }
                return false;
            }
            // Strip optional chunk extensions (";...")
            size_t semi = size_line.find(';');
            std::string_view hex_part = (semi == std::string::npos)
                                            ? std::string_view(size_line)
                                            : std::string_view(size_line).substr(0, semi);
            size_t chunk_sz = 0;
            if (!parse_hex_size(hex_part, chunk_sz)) {
                out_error_status = 400;
                out_error_msg = "Invalid chunk size in Transfer-Encoding: chunked";
                return false;
            }
            if (chunk_sz == 0) {
                // Consume optional trailer headers until blank line ("\r\n"), bounded to prevent DoS.
                static constexpr size_t kMaxTrailerLines = 64;
                static constexpr size_t kMaxTrailerBytes = 16ull * 1024ull;
                size_t trailer_lines = 0;
                size_t trailer_bytes = 0;
                std::string trailer;
                for (;;) {
                    if (!read_crlf_line(trailer)) {
                        if (out_error_status == 0 && !aborted_stopping) {
                            out_error_status = 400;
                            out_error_msg = "Unterminated chunked transfer trailer";
                        }
                        return false;
                    }
                    if (trailer.empty()) break;
                    ++trailer_lines;
                    trailer_bytes += trailer.size() + 2;
                    if (trailer_lines > kMaxTrailerLines || trailer_bytes > kMaxTrailerBytes) {
                        out_error_status = 431;
                        out_error_msg = "Chunked transfer trailers too large";
                        return false;
                    }
                }
                break;
            }
            // Check overflow-safely BEFORE adding chunk_sz to out_req.body.size() or computing chunk_sz + 2.
            if (chunk_sz > cfg_.max_body_bytes ||
                chunk_sz > cfg_.max_body_bytes - out_req.body.size() ||
                chunk_sz > std::numeric_limits<size_t>::max() - 2) {
                out_error_status = 413;
                out_error_msg = "Chunked request payload exceeds maximum allowed size";
                return false;
            }
            if (!ensure_bytes(chunk_sz + 2)) {
                if (out_error_status == 0 && !aborted_stopping) {
                    out_error_status = 400;
                    out_error_msg = "Truncated chunked request body";
                }
                return false;
            }
            if (read_buf[chunk_sz] != '\r' || read_buf[chunk_sz + 1] != '\n') {
                out_error_status = 400;
                out_error_msg = "Missing CRLF after chunk payload";
                return false;
            }
            out_req.body.append(read_buf.data(), chunk_sz);
            read_buf.erase(0, chunk_sz + 2);
        }
    } else if (has_content_length && content_length > 0) {
        out_req.body.resize(content_length);
        size_t have = std::min(read_buf.size(), content_length);
        if (have > 0) {
            std::memcpy(out_req.body.data(), read_buf.data(), have);
            read_buf.erase(0, have);
        }
        while (have < content_length) {
            int wait_ms = remaining_timeout_ms();
            if (wait_ms <= 0) {
                out_error_status = 408;
                out_error_msg = "Request body timeout";
                return false;
            }
            int pr = poll_read_or_wakeup(client_fd, wait_ms);
            if (pr == 0) continue;
            if (pr < 0) {
                if (pr == -2) {
                    out_error_status = 408;
                    out_error_msg = "Request body timeout";
                } else if (pr != -3) {
                    out_error_status = 400;
                    out_error_msg = "Incomplete request body";
                }
                return false;
            }
            size_t want = content_length - have;
            ssize_t n = ::recv(client_fd, out_req.body.data() + have, want, 0);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                out_error_status = 400;
                out_error_msg = "Socket read error while reading body";
                return false;
            }
            if (n == 0) {
                out_error_status = 400;
                out_error_msg = "Unexpected EOF while reading body";
                return false;
            }
            have += static_cast<size_t>(n);
        }
    }

    return true;
}

void HttpServer::handle_connection(int client_fd) {
    std::string read_buf;
    bool first_request = true;

    while (!stopping_.load(std::memory_order_acquire)) {
        response_started = false;
        HttpRequest req;
        int err_status = 0;
        std::string err_msg;
        if (!read_http_request(client_fd, read_buf, req, err_status, err_msg, first_request)) {
            if (err_status > 0) {
                send_openai_error(client_fd, err_status, err_msg, "invalid_request_error", false);
            }
            break;
        }
        first_request = false;

        bool keep_alive = true;
        if (req.version == "HTTP/1.0") {
            keep_alive = false;
            if (auto conn = req.header("connection"); conn && contains_ci(*conn, "keep-alive")) {
                keep_alive = true;
            }
        } else {
            if (auto conn = req.header("connection"); conn && contains_ci(*conn, "close")) {
                keep_alive = false;
            }
        }

        if (keep_alive) {
            const uint32_t busy = active_workers_.load(std::memory_order_acquire);
            if (busy >= cfg_.num_threads || (cfg_.num_threads >= 4 && busy * 4u >= cfg_.num_threads * 3u)) {
                keep_alive = false;
            }
        }

        bool stay_open = handle_request(client_fd, req, keep_alive);
        if (!stay_open || !keep_alive) {
            break;
        }
    }
}

// ============================================================================
// HTTP Response Helpers
// ============================================================================

bool HttpServer::check_auth(const HttpRequest& req) const {
    if (cfg_.api_key.empty()) return true;
    if (auto xkey = req.header("x-api-key")) {
        if (constant_time_equals(trim_ascii(*xkey), cfg_.api_key)) {
            return true;
        }
    }
    auto auth = req.header("authorization");
    if (!auth) return false;
    std::string_view sv = trim_ascii(*auth);
    if (sv.size() < 7) return false;
    std::string prefix = lower_ascii(sv.substr(0, 7));
    if (prefix != "bearer ") return false;
    std::string_view token = trim_ascii(sv.substr(7));
    return constant_time_equals(token, cfg_.api_key);
}

std::string HttpServer::build_cors_headers(const HttpRequest& req) const {
    if (cfg_.cors_allowed_origins.empty()) return {};
    for (const auto& rule : cfg_.cors_allowed_origins) {
        if (rule == "*") {
            return "Access-Control-Allow-Origin: *\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                   "Access-Control-Allow-Headers: Authorization, x-api-key, anthropic-version, anthropic-beta, Content-Type, X-Requested-With, Accept, Origin, X-Request-Timeout-Ms\r\n"
                   "Access-Control-Expose-Headers: X-HeavyMetal-Routed-Model, X-HeavyMetal-Route-Reason\r\n";
        }
    }
    auto origin = req.header("origin");
    if (!origin || origin->empty()) return {};
    for (const auto& rule : cfg_.cors_allowed_origins) {
        if (origin_matches_rule(*origin, rule)) {
            return "Access-Control-Allow-Origin: " + std::string(*origin) + "\r\n"
                   "Vary: Origin\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                   "Access-Control-Allow-Headers: Authorization, x-api-key, anthropic-version, anthropic-beta, Content-Type, X-Requested-With, Accept, Origin, X-Request-Timeout-Ms\r\n"
                   "Access-Control-Expose-Headers: X-HeavyMetal-Routed-Model, X-HeavyMetal-Route-Reason\r\n";
        }
    }
    return {};
}

bool HttpServer::send_response(
    int client_fd,
    int status,
    std::string_view status_text,
    std::string_view content_type,
    std::string_view body,
    bool keep_alive,
    std::string_view extra_headers
) {
    if (status >= 400 && status < 500) {
        http_errors_4xx_.fetch_add(1, std::memory_order_relaxed);
    } else if (status >= 500) {
        http_errors_5xx_.fetch_add(1, std::memory_order_relaxed);
    }

    std::string hdr;
    hdr.reserve(320 + extra_headers.size());
    hdr += "HTTP/1.1 ";
    hdr += std::to_string(status);
    hdr.push_back(' ');
    hdr.append(status_text.data(), status_text.size());
    hdr += "\r\n";
    if (!content_type.empty()) {
        hdr += "Content-Type: ";
        hdr.append(content_type.data(), content_type.size());
        hdr += "\r\n";
    }
    hdr += "Content-Length: ";
    hdr += std::to_string(body.size());
    hdr += "\r\n";
    if (!extra_headers.empty()) {
        hdr.append(extra_headers.data(), extra_headers.size());
    }
    hdr += keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    hdr += "\r\n";

    if (!send_all(client_fd, hdr.data(), hdr.size())) return false;
    if (!body.empty() && !send_all(client_fd, body.data(), body.size())) return false;
    return true;
}

bool HttpServer::send_openai_error(
    int client_fd,
    int status,
    std::string_view message,
    std::string_view error_type,
    bool keep_alive,
    std::string_view extra_headers,
    std::string_view error_code
) {
    std::string_view status_text = "Internal Server Error";
    switch (status) {
        case 400: status_text = "Bad Request"; break;
        case 401: status_text = "Unauthorized"; break;
        case 403: status_text = "Forbidden"; break;
        case 404: status_text = "Not Found"; break;
        case 405: status_text = "Method Not Allowed"; break;
        case 408: status_text = "Request Timeout"; break;
        case 413: status_text = "Payload Too Large"; break;
        case 429: status_text = "Too Many Requests"; break;
        case 431: status_text = "Request Header Fields Too Large"; break;
        case 500: status_text = "Internal Server Error"; break;
        case 503: status_text = "Service Unavailable"; break;
        case 504: status_text = "Gateway Timeout"; break;
        default: break;
    }

    JsonValue err = JsonValue::object();
    err.set("message", JsonValue(std::string(message)));
    err.set("type", JsonValue(std::string(error_type)));
    err.set("param", JsonValue(nullptr));
    if (!error_code.empty()) {
        err.set("code", JsonValue(std::string(error_code)));
    } else {
        err.set("code", JsonValue(nullptr));
    }

    JsonValue root = JsonValue::object();
    root.set("error", std::move(err));

    std::string body = dump_json_compact(root);
    return send_response(client_fd, status, status_text, "application/json", body, keep_alive, extra_headers);
}

bool HttpServer::send_anthropic_error(
    int client_fd,
    int status,
    std::string_view error_type,
    std::string_view message,
    bool keep_alive,
    std::string_view extra_headers
) {
    std::string_view status_text = "Internal Server Error";
    switch (status) {
        case 400: status_text = "Bad Request"; break;
        case 401: status_text = "Unauthorized"; break;
        case 403: status_text = "Forbidden"; break;
        case 404: status_text = "Not Found"; break;
        case 405: status_text = "Method Not Allowed"; break;
        case 429: status_text = "Too Many Requests"; break;
        case 500: status_text = "Internal Server Error"; break;
        case 503: status_text = "Service Unavailable"; break;
        case 504: status_text = "Gateway Timeout"; break;
        default: break;
    }
    JsonValue root = build_anthropic_error_response(error_type, message);
    return send_response(client_fd, status, status_text, "application/json",
                         dump_json_compact(root), keep_alive, extra_headers);
}

// ============================================================================
// Endpoint Router & Handlers
// ============================================================================

bool HttpServer::handle_request(int client_fd, const HttpRequest& req, bool keep_alive) {
    const std::string cors = build_cors_headers(req);

    // CORS preflight
    if (req.method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n" +
            cors +
            (cors.empty() ? std::string{} : std::string("Access-Control-Max-Age: 86400\r\n")) +
            "Content-Length: 0\r\n" +
            std::string(keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
            "\r\n";
        return send_all(client_fd, resp.data(), resp.size());
    }

    if (req.path == "/health" || req.path == "/healthz") {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive, cors);
        }
        return handle_health(client_fd, req, keep_alive);
    }

    if (!check_auth(req)) {
        std::string extra = cors + "WWW-Authenticate: Bearer\r\n";
        if (cfg_.access_log) {
            Logger::instance().log_access(AccessLogEntry{"", req.method, req.path, "", 401, false, 0.0, 0, 0, 0, "unauthorized", ""});
        }
        if (req.path == "/v1/messages") {
            return send_anthropic_error(client_fd, 401, "authentication_error",
                                        "Missing or invalid API key", keep_alive, extra);
        }
        return send_openai_error(client_fd, 401, "Missing or invalid Bearer API key",
                                 "authentication_error", keep_alive, extra, "invalid_api_key");
    }

    if (req.path == "/v1/models" || req.path.starts_with("/v1/models/")) {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive, cors);
        }
        std::string_view sub = (req.path.size() > 11) ? std::string_view(req.path).substr(11) : std::string_view{};
        return handle_models(client_fd, req, sub, keep_alive);
    }

    if (req.path == "/metrics") {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive, cors);
        }
        return handle_metrics(client_fd, req, req.query, keep_alive);
    }

    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive, cors);
        }
        return handle_chat_completions(client_fd, req, keep_alive);
    }

    if (req.path == "/v1/completions") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive, cors);
        }
        return handle_completions(client_fd, req, keep_alive);
    }

    if (req.path == "/v1/messages") {
        if (req.method != "POST") {
            return send_anthropic_error(client_fd, 405, "invalid_request_error", "Method not allowed; use POST", keep_alive, cors);
        }
        return handle_anthropic_messages(client_fd, req, keep_alive);
    }

    if (req.path == "/v1/decide") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive, cors);
        }
        return handle_decide(client_fd, req, keep_alive);
    }

    if (req.path == "/wake" || req.path == "/v1/wake") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive, cors);
        }
        return handle_lifecycle(client_fd, req, keep_alive, true);
    }

    if (req.path == "/unload" || req.path == "/v1/unload") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive, cors);
        }
        return handle_lifecycle(client_fd, req, keep_alive, false);
    }

    return send_openai_error(client_fd, 404, "Unknown endpoint: " + req.path, "not_found_error", keep_alive, cors);
}

bool HttpServer::handle_health(int client_fd, const HttpRequest& req, bool keep_alive) {
    const std::string cors = build_cors_headers(req);
    const bool loaded = backend_->is_loaded();
    const IdleStatus idle = backend_->idle_status();
    const MetricsSnapshot m = backend_->get_metrics();
    const auto statuses = backend_->model_statuses();
    const double idle_sec = std::round(std::max(0.0, idle.idle_seconds) * 1000.0) / 1000.0;

    JsonValue resp = JsonValue::object();
    resp.set("status", JsonValue("ok"));
    resp.set("version", JsonValue(std::string(kVersion)));
    resp.set("engine_loaded", JsonValue(loaded));
    resp.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(idle.idle_timeout_sec)));
    resp.set("idle_seconds", JsonValue(idle_sec));
    resp.set("gpu_allocated_bytes", JsonValue(static_cast<int64_t>(m.gpu_allocated_bytes)));
    resp.set("rss_bytes", JsonValue(static_cast<int64_t>(query_rss_bytes_local())));

    JsonValue models_arr = JsonValue::array();
    for (const auto& ms : statuses) {
        JsonValue mo = JsonValue::object();
        mo.set("id", JsonValue(ms.id));
        if (!ms.aliases.empty()) {
            JsonValue al = JsonValue::array();
            for (const auto& a : ms.aliases) al.push_back(JsonValue(a));
            mo.set("aliases", std::move(al));
        }
        if (!ms.arch.empty()) mo.set("arch", JsonValue(ms.arch));
        mo.set("loaded", JsonValue(ms.loaded));
        mo.set("active_slots", JsonValue(static_cast<int64_t>(ms.active_slots)));
        mo.set("queued", JsonValue(static_cast<int64_t>(ms.queued)));
        mo.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(ms.idle_timeout_sec)));
        mo.set("idle_seconds", JsonValue(std::round(std::max(0.0, ms.idle_seconds) * 1000.0) / 1000.0));
        models_arr.push_back(std::move(mo));
    }
    resp.set("models", std::move(models_arr));

    if (auto pwr = backend_->power_snapshot(); pwr.has_value()) {
        JsonValue po = JsonValue::object();
        po.set("on_battery", JsonValue(pwr->on_battery));
        po.set("has_battery", JsonValue(pwr->has_battery));
        po.set("battery_percent", JsonValue(static_cast<int64_t>(pwr->battery_percent)));
        po.set("low_power_mode", JsonValue(pwr->low_power_mode));
        po.set("thermal_state", JsonValue(std::string(thermal_state_name(pwr->thermal_state))));
        po.set("sleep_assertion_active", JsonValue(pwr->sleep_assertion_active));
        resp.set("power", std::move(po));
    }
    if (auto pol = backend_->power_policy(); pol.has_value()) {
        JsonValue eo = JsonValue::object();
        eo.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(pol->idle_timeout_sec)));
        eo.set("max_slots_cap", JsonValue(static_cast<int64_t>(pol->max_slots_cap)));
        eo.set("prefer_eco_model", JsonValue(pol->prefer_eco_model));
        eo.set("disable_speculative_mtp", JsonValue(pol->disable_speculative_mtp));
        resp.set("effective_policy", std::move(eo));
    }
    return send_response(client_fd, 200, "OK", "application/json", dump_json_compact(resp), keep_alive, cors);
}

bool HttpServer::handle_lifecycle(int client_fd, const HttpRequest& req, bool keep_alive, bool wake) {
    const auto start = std::chrono::steady_clock::now();
    const std::string cors = build_cors_headers(req);
    AccessLogEntry entry;
    entry.method = req.method;
    entry.path = req.path;
    auto log = [&](int status, std::string_view error = {}) {
        if (!cfg_.access_log) return;
        entry.status = status;
        entry.error = error;
        entry.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        Logger::instance().log_access(entry);
    };
    auto fail = [&](int status, std::string_view message, std::string_view type) {
        log(status, message);
        return send_openai_error(client_fd, status, message, type, keep_alive, cors,
                                 status == 404 ? "model_not_found" : "");
    };

    JsonValue resp = JsonValue::object();
    bool busy = false;
    std::string target;
    try {
        target = lifecycle_target(req.query, req.body);
    } catch (const std::invalid_argument& e) {
        return fail(400, e.what(), "invalid_request_error");
    }
    try {
        entry.model = target.empty() ? (wake ? backend_->model_id() : "*") : target;
        if (!target.empty() && !backend_->has_model(target)) {
            return fail(404, "Model not found: " + target, "not_found_error");
        }
        if (!target.empty()) resp.set("model", JsonValue(target));
        if (wake) {
            const auto wr = target.empty() ? backend_->wake() : backend_->wake_model(target);
            entry.detail = wr.was_loaded ? "was_loaded=1" : "was_loaded=0";
            const auto idle = backend_->idle_status();
            resp.set("status", JsonValue("awake"));
            resp.set("engine_loaded", JsonValue(wr.engine_loaded));
            resp.set("was_loaded", JsonValue(wr.was_loaded));
            resp.set("wake_ms", JsonValue(std::round(std::max(0.0, wr.wake_ms) * 1000.0) / 1000.0));
            resp.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(idle.idle_timeout_sec)));
            resp.set("idle_seconds", JsonValue(std::round(std::max(0.0, idle.idle_seconds) * 1000.0) / 1000.0));
        } else {
            const bool ok = target.empty() ? backend_->unload_if_idle() : backend_->unload_model_if_idle(target);
            entry.detail = ok ? "unloaded=1" : "unloaded=0";
            busy = !ok;
            resp.set("status", JsonValue(ok ? "unloaded" : "busy"));
            resp.set("engine_loaded", JsonValue(busy || backend_->is_loaded()));
        }
    } catch (const std::exception& e) {
        return fail(500, e.what(), "server_error");
    } catch (...) {
        log(500, "Unknown lifecycle exception");
        throw;
    }
    log(busy ? 409 : 200, busy ? "busy" : "");
    return send_response(client_fd, busy ? 409 : 200, busy ? "Conflict" : "OK",
                         "application/json", dump_json_compact(resp), keep_alive, cors);
}

bool HttpServer::handle_models(int client_fd, const HttpRequest& req, std::string_view model_subpath, bool keep_alive) {
    const std::string cors = build_cors_headers(req);
    std::vector<std::string> mids = backend_->model_ids();
    if (mids.empty()) {
        mids.push_back(backend_->model_id());
    }
    if (!model_subpath.empty()) {
        for (const auto& mid : mids) {
            if (model_subpath == mid) {
                std::string body = dump_json_compact(build_model_object(mid, created_epoch_));
                return send_response(client_fd, 200, "OK", "application/json", body, keep_alive, cors);
            }
        }
        return send_openai_error(client_fd, 404, "Model not found: " + std::string(model_subpath),
                                 "not_found_error", keep_alive, cors, "model_not_found");
    }

    JsonValue data = JsonValue::array();
    for (const auto& mid : mids) {
        data.push_back(build_model_object(mid, created_epoch_));
    }

    JsonValue resp = JsonValue::object();
    resp.set("object", JsonValue("list"));
    resp.set("data", std::move(data));

    std::string body = dump_json_compact(resp);
    return send_response(client_fd, 200, "OK", "application/json", body, keep_alive, cors);
}

bool HttpServer::handle_metrics(int client_fd, const HttpRequest& req, std::string_view query, bool keep_alive) {
    const std::string cors = build_cors_headers(req);
    MetricsSnapshot m = backend_->get_metrics();
    if (m.uptime_sec <= 0.0) {
        m.uptime_sec = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start_time_)
                           .count();
    }
    if (m.total_requests == 0) {
        m.total_requests = total_requests_.load(std::memory_order_relaxed);
    }
    if (m.total_prompt_tokens == 0) {
        m.total_prompt_tokens = total_prompt_tokens_.load(std::memory_order_relaxed);
    }
    if (m.total_completion_tokens == 0) {
        m.total_completion_tokens = total_completion_tokens_.load(std::memory_order_relaxed);
    }

    const bool engine_loaded = backend_->is_loaded();
    const uint64_t rss_bytes = query_rss_bytes_local();
    const uint64_t err_4xx = http_errors_4xx_.load(std::memory_order_relaxed);
    const uint64_t err_5xx = http_errors_5xx_.load(std::memory_order_relaxed);
    const auto statuses = backend_->model_statuses();

    if (query_has_param(query, "format", "json")) {
        JsonValue obj = JsonValue::object();
        obj.set("active_slots", JsonValue(static_cast<int64_t>(m.active_slots)));
        obj.set("queued", JsonValue(static_cast<int64_t>(m.queued)));
        obj.set("tok_s", JsonValue(m.tok_s));
        obj.set("prefill_tok_s", JsonValue(m.prefill_tok_s));
        obj.set("prefix_cache_hit_rate", JsonValue(m.prefix_cache_hit_rate));
        obj.set("l1_pages_used", JsonValue(static_cast<int64_t>(m.l1_pages_used)));
        obj.set("l2_bytes", JsonValue(static_cast<int64_t>(m.l2_bytes)));
        obj.set("mtp_accept_rate", JsonValue(m.mtp_accept_rate));
        obj.set("uptime_sec", JsonValue(m.uptime_sec));
        obj.set("total_requests", JsonValue(static_cast<int64_t>(m.total_requests)));
        obj.set("total_prompt_tokens", JsonValue(static_cast<int64_t>(m.total_prompt_tokens)));
        obj.set("total_completion_tokens", JsonValue(static_cast<int64_t>(m.total_completion_tokens)));
        obj.set("engine_loaded", JsonValue(engine_loaded));
        obj.set("gpu_allocated_bytes", JsonValue(static_cast<int64_t>(m.gpu_allocated_bytes)));
        obj.set("rss_bytes", JsonValue(static_cast<int64_t>(rss_bytes)));
        obj.set("http_errors_4xx", JsonValue(static_cast<int64_t>(err_4xx)));
        obj.set("http_errors_5xx", JsonValue(static_cast<int64_t>(err_5xx)));
        if (auto pwr = backend_->power_snapshot(); pwr.has_value()) {
            JsonValue po = JsonValue::object();
            po.set("on_battery", JsonValue(pwr->on_battery));
            po.set("has_battery", JsonValue(pwr->has_battery));
            po.set("battery_percent", JsonValue(static_cast<int64_t>(pwr->battery_percent)));
            po.set("low_power_mode", JsonValue(pwr->low_power_mode));
            po.set("thermal_state", JsonValue(std::string(thermal_state_name(pwr->thermal_state))));
            po.set("sleep_assertion_active", JsonValue(pwr->sleep_assertion_active));
            obj.set("power", std::move(po));
        }

        return send_response(client_fd, 200, "OK", "application/json", dump_json_compact(obj), keep_alive, cors);
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "# HELP heavymetal_active_slots Number of active inference batch slots\n"
        << "# TYPE heavymetal_active_slots gauge\n"
        << "heavymetal_active_slots " << m.active_slots << "\n"
        << "# HELP heavymetal_queued_requests Number of queued inference requests\n"
        << "# TYPE heavymetal_queued_requests gauge\n"
        << "heavymetal_queued_requests " << m.queued << "\n"
        << "# HELP heavymetal_decode_tokens_per_second Current decode throughput in tokens/sec\n"
        << "# TYPE heavymetal_decode_tokens_per_second gauge\n"
        << "heavymetal_decode_tokens_per_second " << m.tok_s << "\n"
        << "# HELP heavymetal_prefill_tokens_per_second Current prefill throughput in tokens/sec\n"
        << "# TYPE heavymetal_prefill_tokens_per_second gauge\n"
        << "heavymetal_prefill_tokens_per_second " << m.prefill_tok_s << "\n"
        << "# HELP heavymetal_prefix_cache_hit_rate Prefix cache hit ratio [0, 1]\n"
        << "# TYPE heavymetal_prefix_cache_hit_rate gauge\n"
        << "heavymetal_prefix_cache_hit_rate " << m.prefix_cache_hit_rate << "\n"
        << "# HELP heavymetal_l1_pages_used Prefix cache L1 pages currently in use\n"
        << "# TYPE heavymetal_l1_pages_used gauge\n"
        << "heavymetal_l1_pages_used " << m.l1_pages_used << "\n"
        << "# HELP heavymetal_l2_bytes Prefix cache L2 disk bytes currently stored\n"
        << "# TYPE heavymetal_l2_bytes gauge\n"
        << "heavymetal_l2_bytes " << m.l2_bytes << "\n"
        << "# HELP heavymetal_mtp_accept_rate Multi-token prediction speculative acceptance rate [0, 1]\n"
        << "# TYPE heavymetal_mtp_accept_rate gauge\n"
        << "heavymetal_mtp_accept_rate " << m.mtp_accept_rate << "\n"
        << "# HELP heavymetal_uptime_seconds Server uptime in seconds\n"
        << "# TYPE heavymetal_uptime_seconds gauge\n"
        << "heavymetal_uptime_seconds " << m.uptime_sec << "\n"
        << "# HELP heavymetal_requests_total Total chat completion requests served\n"
        << "# TYPE heavymetal_requests_total counter\n"
        << "heavymetal_requests_total " << m.total_requests << "\n"
        << "# HELP heavymetal_prompt_tokens_total Total prompt tokens processed\n"
        << "# TYPE heavymetal_prompt_tokens_total counter\n"
        << "heavymetal_prompt_tokens_total " << m.total_prompt_tokens << "\n"
        << "# HELP heavymetal_completion_tokens_total Total completion tokens generated\n"
        << "# TYPE heavymetal_completion_tokens_total counter\n"
        << "heavymetal_completion_tokens_total " << m.total_completion_tokens << "\n"
        << "# HELP heavymetal_engine_loaded Whether the inference engine model is currently loaded (1=loaded, 0=unloaded)\n"
        << "# TYPE heavymetal_engine_loaded gauge\n"
        << "heavymetal_engine_loaded " << (engine_loaded ? 1 : 0) << "\n"
        << "# HELP heavymetal_gpu_allocated_bytes Metal GPU memory currently allocated in bytes\n"
        << "# TYPE heavymetal_gpu_allocated_bytes gauge\n"
        << "heavymetal_gpu_allocated_bytes " << m.gpu_allocated_bytes << "\n"
        << "# HELP heavymetal_process_rss_bytes Resident set size of server process in bytes\n"
        << "# TYPE heavymetal_process_rss_bytes gauge\n"
        << "heavymetal_process_rss_bytes " << rss_bytes << "\n"
        << "# HELP heavymetal_http_errors_total Total HTTP error responses by class\n"
        << "# TYPE heavymetal_http_errors_total counter\n"
        << "heavymetal_http_errors_total{class=\"4xx\"} " << err_4xx << "\n"
        << "heavymetal_http_errors_total{class=\"5xx\"} " << err_5xx << "\n";

    if (!statuses.empty()) {
        oss << "# HELP heavymetal_model_loaded Whether a specific registered model is loaded (1=yes, 0=no)\n"
            << "# TYPE heavymetal_model_loaded gauge\n";
        for (const auto& st : statuses) {
            oss << "heavymetal_model_loaded{model=\"" << escape_prom_label(st.id) << "\"} "
                << (st.loaded ? 1 : 0) << "\n";
        }
        oss << "# HELP heavymetal_model_active_slots Active inference slots per model\n"
            << "# TYPE heavymetal_model_active_slots gauge\n";
        for (const auto& st : statuses) {
            oss << "heavymetal_model_active_slots{model=\"" << escape_prom_label(st.id) << "\"} "
                << st.active_slots << "\n";
        }
    }

    if (auto pwr = backend_->power_snapshot(); pwr.has_value()) {
        oss << "# HELP heavymetal_on_battery Whether host Mac is currently running on battery power (1=battery, 0=AC)\n"
            << "# TYPE heavymetal_on_battery gauge\n"
            << "heavymetal_on_battery " << (pwr->on_battery ? 1 : 0) << "\n"
            << "# HELP heavymetal_battery_percent Current host battery charge percentage (-1 if unavailable)\n"
            << "# TYPE heavymetal_battery_percent gauge\n"
            << "heavymetal_battery_percent " << pwr->battery_percent << "\n"
            << "# HELP heavymetal_low_power_mode Whether macOS Low Power Mode is enabled (1=yes, 0=no)\n"
            << "# TYPE heavymetal_low_power_mode gauge\n"
            << "heavymetal_low_power_mode " << (pwr->low_power_mode ? 1 : 0) << "\n"
            << "# HELP heavymetal_thermal_state macOS thermal state (0=nominal, 1=fair, 2=serious, 3=critical)\n"
            << "# TYPE heavymetal_thermal_state gauge\n"
            << "heavymetal_thermal_state " << static_cast<int>(pwr->thermal_state) << "\n"
            << "# HELP heavymetal_sleep_assertion_active Whether IOPM idle-sleep prevention assertion is active\n"
            << "# TYPE heavymetal_sleep_assertion_active gauge\n"
            << "heavymetal_sleep_assertion_active " << (pwr->sleep_assertion_active ? 1 : 0) << "\n";
    }

    return send_response(client_fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", oss.str(), keep_alive, cors);
}

static bool log_completion_result(
    bool sent, bool access_log, const std::string& id, const std::string& method,
    const std::string& path, const std::string& model, std::chrono::steady_clock::time_point start,
    const UsageStats& usage, int status = 200, const std::string& error = {}
) {
    if (access_log) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        Logger::instance().log_access(AccessLogEntry{
            id, method, path, model, sent ? status : 499, false, ms,
            usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens,
            sent ? error : "client_disconnected", ""});
    }
    return sent;
}

bool HttpServer::handle_chat_completions(int client_fd, const HttpRequest& req, bool keep_alive) {
    const auto t_req_start = std::chrono::steady_clock::now();
    const std::string cors = build_cors_headers(req);
    JsonValue body_json;
    try {
        body_json = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, std::string("Invalid JSON body: ") + e.what(),
                                 "invalid_request_error", keep_alive, cors);
    }

    ChatCompletionRequest parsed;
    try {
        parsed = parse_chat_completion_request(
            body_json, backend_->model_id(),
            cfg_.allow_local_file_images, cfg_.max_local_image_bytes);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive, cors);
    }

    if (cfg_.strict_model_validation && !backend_->has_model(parsed.model)) {
        return send_openai_error(client_fd, 404, "Model not found: " + parsed.model,
                                 "invalid_request_error", keep_alive, cors, "model_not_found");
    }

    std::string extra_hdr = cors;
    {
        std::string route_reason;
        const std::string requested_model = parsed.model;
        std::string resolved_model = backend_->resolve_model_for_request(parsed, &route_reason);
        if (!resolved_model.empty() && resolved_model != requested_model) {
            parsed.model = resolved_model;
            extra_hdr += "X-HeavyMetal-Routed-Model: " + resolved_model + "\r\n";
            if (!route_reason.empty()) {
                extra_hdr += "X-HeavyMetal-Route-Reason: " + route_reason + "\r\n";
            }
        }
    }

    // Apply target-model-specific thinking/effort validation AFTER model resolution (including "auto"):
    // Mistral5 accepts ("off"/"none"/"minimal"/"low" -> "low", "medium"/"high"/"on" -> "high", "xhigh"/"max" -> "max");
    // Dory2 accepts "medium" (mapping to medium_effort=true); Qwen4 strictly rejects "medium"/"minimal" with HTTP 400.
    const bool is_mistral5 = backend_->uses_mistral5_format_for_model(parsed.model);
    try {
        if (is_mistral5) {
            parsed.effective_reasoning_effort = Mistral5ChatRenderer::normalize_reasoning_effort(
                parsed.enable_thinking, parsed.reasoning_effort);
        } else if (backend_->supports_medium_effort_for_model(parsed.model)) {
            const Dory2ThinkingControls ctrl = Dory2ChatRenderer::normalize_thinking_controls(
                parsed.enable_thinking, parsed.reasoning_effort, parsed.medium_effort);
            parsed.effective_reasoning_effort = ctrl.effective_reasoning_effort;
            parsed.medium_effort = ctrl.medium_effort;
        } else {
            parsed.effective_reasoning_effort = Qwen4ChatRenderer::normalize_thinking_controls(
                parsed.enable_thinking, parsed.reasoning_effort);
        }
    } catch (const std::invalid_argument& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive, cors);
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    const int64_t created = unix_timestamp_now();

    std::unique_ptr<Qwen4StreamParser> qwen_parser;
    std::unique_ptr<Mistral5StreamParser> mistral_parser;
    if (is_mistral5) {
        Mistral5StreamParserConfig mcfg;
        mcfg.start_in_thinking = false; // Mistral 5 emits explicit [THINK]...[/THINK] tokens
        mcfg.call_id_prefix = "call_";
        mistral_parser = std::make_unique<Mistral5StreamParser>(std::move(mcfg));
    } else {
        StreamParserConfig pcfg;
        pcfg.start_in_thinking = (parsed.effective_reasoning_effort != "off") && !parsed.effective_force_empty_think();
        pcfg.tools = parsed.tools;
        pcfg.call_id_prefix = "call_";
        pcfg.bailing_tool_format = backend_->uses_bailing_tool_format_for_model(parsed.model);
        qwen_parser = std::make_unique<Qwen4StreamParser>(std::move(pcfg));
    }
    auto feed_raw_stream = [&](std::string_view raw) -> StreamDelta {
        return mistral_parser ? mistral_parser->feed(raw) : qwen_parser->feed(raw);
    };
    auto finish_raw_stream = [&]() -> StreamDelta {
        return mistral_parser ? mistral_parser->finish() : qwen_parser->finish();
    };
    auto raw_stream_has_tools = [&]() -> bool {
        return mistral_parser ? mistral_parser->has_tool_calls() : qwen_parser->has_tool_calls();
    };

    std::atomic<bool> client_disconnected{false};
    parsed.poll_disconnected = [client_fd, this, &client_disconnected]() -> bool {
        if (stopping_.load(std::memory_order_acquire) ||
            client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        pollfd pfd{};
        pfd.fd = client_fd;
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int rc = ::poll(&pfd, 1, 0);
        if (rc > 0) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                client_disconnected.store(true, std::memory_order_release);
                return true;
            }
            if (pfd.revents & POLLIN) {
                char probe = 0;
                ssize_t n = ::recv(client_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    client_disconnected.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    };

    UsageStats final_usage{};
    std::string final_finish_reason;
    std::string backend_error;
    bool has_any_tool_calls = false;
    int32_t direct_tool_index = 0;

    if (parsed.stream) {
        bool headers_sent = false;
        bool role_sent = false;

        auto ensure_sse_started = [&]() -> bool {
            if (headers_sent) return true;
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Transfer-Encoding: chunked\r\n" +
                std::string(keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
                "X-Accel-Buffering: no\r\n" +
                extra_hdr +
                "\r\n";
            if (!send_all(client_fd, hdr.data(), hdr.size(), &client_disconnected)) {
                return false;
            }
            headers_sent = true;
            if (!role_sent) {
                JsonValue delta = JsonValue::object();
                delta.set("role", JsonValue("assistant"));
                JsonValue chunk = build_sse_chunk(
                    parsed.request_id, created, parsed.model, std::move(delta),
                    std::nullopt, parsed.stream_include_usage);
                std::string frame = "data: " + dump_json_compact(chunk) + "\n\n";
                if (!send_chunked(client_fd, frame, &client_disconnected)) {
                    return false;
                }
                role_sent = true;
            }
            return true;
        };

        auto emit_sse_delta = [&](const StreamDelta& d) {
            if (d.empty()) return;
            if (client_disconnected.load(std::memory_order_acquire) ||
                stopping_.load(std::memory_order_acquire)) {
                client_disconnected.store(true, std::memory_order_release);
                return;
            }
            if (!ensure_sse_started()) return;

            if (!d.reasoning_content.empty()) {
                JsonValue delta = JsonValue::object();
                delta.set("reasoning_content", JsonValue(d.reasoning_content));
                JsonValue chunk = build_sse_chunk(
                    parsed.request_id, created, parsed.model, std::move(delta),
                    std::nullopt, parsed.stream_include_usage);
                std::string frame = "data: " + dump_json_compact(chunk) + "\n\n";
                if (!send_chunked(client_fd, frame, &client_disconnected)) return;
            }

            if (!d.content.empty()) {
                JsonValue delta = JsonValue::object();
                delta.set("content", JsonValue(d.content));
                JsonValue chunk = build_sse_chunk(
                    parsed.request_id, created, parsed.model, std::move(delta),
                    std::nullopt, parsed.stream_include_usage);
                std::string frame = "data: " + dump_json_compact(chunk) + "\n\n";
                if (!send_chunked(client_fd, frame, &client_disconnected)) return;
            }

            if (!d.tool_calls.empty()) {
                has_any_tool_calls = true;
                for (const auto& tc : d.tool_calls) {
                    JsonValue fn = JsonValue::object();
                    fn.set("name", JsonValue(tc.name));
                    fn.set("arguments", JsonValue(tc.arguments_json));

                    JsonValue tc_obj = JsonValue::object();
                    tc_obj.set("index", JsonValue(tc.index));
                    tc_obj.set("id", JsonValue(tc.id));
                    tc_obj.set("type", JsonValue("function"));
                    tc_obj.set("function", std::move(fn));

                    JsonValue tc_arr = JsonValue::array();
                    tc_arr.push_back(std::move(tc_obj));

                    JsonValue delta = JsonValue::object();
                    delta.set("tool_calls", std::move(tc_arr));

                    JsonValue chunk = build_sse_chunk(
                        parsed.request_id, created, parsed.model, std::move(delta),
                        std::nullopt, parsed.stream_include_usage);
                    std::string frame = "data: " + dump_json_compact(chunk) + "\n\n";
                    if (!send_chunked(client_fd, frame, &client_disconnected)) return;
                }
            }
        };

        auto on_chunk = [&](const StreamChunk& sc) {
            if (!backend_error.empty()) {
                return;
            }
            if (stopping_.load(std::memory_order_acquire)) {
                client_disconnected.store(true, std::memory_order_release);
                return;
            }
            if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
            if (!sc.error_message.empty()) {
                backend_error = sc.error_message;
                return;
            }
            if (!sc.raw_text.empty()) {
                StreamDelta d = feed_raw_stream(sc.raw_text);
                emit_sse_delta(d);
            } else if (!sc.reasoning_delta.empty() || !sc.content_delta.empty() || !sc.tool_calls.empty()) {
                StreamDelta d;
                d.reasoning_content = sc.reasoning_delta;
                d.content = sc.content_delta;
                for (auto tc : sc.tool_calls) {
                    if (tc.id.empty()) {
                        tc.index = direct_tool_index++;
                        tc.id = "call_" + std::to_string(tc.index);
                    }
                    d.tool_calls.push_back(std::move(tc));
                }
                emit_sse_delta(d);
            }
            if (sc.is_final) {
                if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
            }
        };

        bool model_sleeping = false;
        bool invalid_req = false;
        try {
            backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
        } catch (const ModelSleepingError& e) {
            model_sleeping = true;
            backend_error = e.what();
        } catch (const std::invalid_argument& e) {
            invalid_req = true;
            backend_error = e.what();
        } catch (const std::exception& e) {
            backend_error = e.what();
        }

        if (!backend_error.empty()) {
            const int status_code = model_sleeping ? 503 : (invalid_req ? 400 : 500);
            if (cfg_.access_log) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
                Logger::instance().log_access(AccessLogEntry{
                    parsed.request_id, req.method, req.path, parsed.model, status_code, true, ms,
                    final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens, backend_error, ""});
            }
            if (!headers_sent) {
                const bool can_keep_alive = (model_sleeping || invalid_req) ? keep_alive : false;
                send_openai_error(
                    client_fd,
                    status_code,
                    backend_error,
                    model_sleeping ? "model_sleeping" : (invalid_req ? "invalid_request_error" : "server_error"),
                    can_keep_alive,
                    cors,
                    model_sleeping ? "model_sleeping" : "");
                return can_keep_alive;
            }
            if (!client_disconnected.load(std::memory_order_acquire)) {
                JsonValue err = JsonValue::object();
                err.set("message", JsonValue(backend_error));
                err.set("type", JsonValue("server_error"));
                err.set("param", JsonValue(nullptr));
                err.set("code", JsonValue(nullptr));
                JsonValue root = JsonValue::object();
                root.set("error", std::move(err));
                std::string frame = "event: error\ndata: " + dump_json_compact(root) + "\n\n";
                if (send_chunked(client_fd, frame, &client_disconnected)) {
                    static constexpr std::string_view kTerm = "0\r\n\r\n";
                    send_all(client_fd, kTerm.data(), kTerm.size(), &client_disconnected);
                }
            }
            ::shutdown(client_fd, SHUT_WR);
            return false;
        }

        if (!client_disconnected.load(std::memory_order_acquire)) {
            StreamDelta tail = finish_raw_stream();
            emit_sse_delta(tail);
        }

        if (raw_stream_has_tools()) {
            has_any_tool_calls = true;
        }

        total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
        total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

        bool chunked_closed_cleanly = false;
        if (!client_disconnected.load(std::memory_order_acquire) && ensure_sse_started()) {
            std::string reason = final_finish_reason;
            if (has_any_tool_calls && (reason.empty() || reason == "stop")) {
                reason = "tool_calls";
            } else if (reason.empty()) {
                reason = "stop";
            }

            JsonValue finish_chunk = build_sse_chunk(
                parsed.request_id, created, parsed.model, JsonValue::object(),
                reason, parsed.stream_include_usage);
            std::string frame = "data: " + dump_json_compact(finish_chunk) + "\n\n";
            if (send_chunked(client_fd, frame, &client_disconnected)) {
                bool ok = true;
                if (parsed.stream_include_usage) {
                    JsonValue usage_chunk = build_sse_usage_chunk(
                        parsed.request_id, created, parsed.model, final_usage);
                    std::string uframe = "data: " + dump_json_compact(usage_chunk) + "\n\n";
                    ok = send_chunked(client_fd, uframe, &client_disconnected);
                }
                if (ok) {
                    static constexpr std::string_view kDone = "data: [DONE]\n\n";
                    if (send_chunked(client_fd, kDone, &client_disconnected)) {
                        static constexpr std::string_view kTerm = "0\r\n\r\n";
                        chunked_closed_cleanly = send_all(client_fd, kTerm.data(), kTerm.size(), &client_disconnected);
                    }
                }
            }
        }
        if (cfg_.access_log) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            const bool disc = client_disconnected.load(std::memory_order_acquire);
            Logger::instance().log_access(AccessLogEntry{
                parsed.request_id, req.method, req.path, parsed.model, disc ? 499 : 200, true, ms,
                final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens,
                disc ? "client_disconnected" : "", ""});
        }
        // RFC 9112: Properly terminated chunked SSE stream supports keep-alive reuse!
        if (keep_alive && chunked_closed_cleanly && !client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        ::shutdown(client_fd, SHUT_WR);
        return false;
    }

    // Non-streaming (stream: false)
    std::string acc_reasoning;
    std::string acc_content;
    std::vector<ToolCall> acc_tools;

    auto append_delta = [&](StreamDelta&& d) {
        acc_reasoning += d.reasoning_content;
        acc_content += d.content;
        for (auto& tc : d.tool_calls) {
            acc_tools.push_back(std::move(tc));
        }
    };

    auto on_chunk = [&](const StreamChunk& sc) {
        if (!backend_error.empty()) {
            return;
        }
        if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
        if (!sc.error_message.empty()) {
            backend_error = sc.error_message;
            return;
        }
        if (!sc.raw_text.empty()) {
            append_delta(feed_raw_stream(sc.raw_text));
        } else {
            acc_reasoning += sc.reasoning_delta;
            acc_content += sc.content_delta;
            for (auto tc : sc.tool_calls) {
                if (tc.id.empty()) {
                    tc.index = direct_tool_index++;
                    tc.id = "call_" + std::to_string(tc.index);
                }
                acc_tools.push_back(std::move(tc));
            }
        }
        if (sc.is_final) {
            if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
        }
    };

    bool model_sleeping = false;
    bool invalid_req = false;
    try {
        backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
    } catch (const ModelSleepingError& e) {
        model_sleeping = true;
        backend_error = e.what();
    } catch (const std::invalid_argument& e) {
        invalid_req = true;
        backend_error = e.what();
    } catch (const std::exception& e) {
        backend_error = e.what();
    }

    if (!backend_error.empty()) {
        const int status_code = model_sleeping ? 503 : (invalid_req ? 400 : 500);
        const bool sent = !client_disconnected.load() &&
            send_openai_error(client_fd, status_code, backend_error,
                              model_sleeping ? "model_sleeping" : (invalid_req ? "invalid_request_error" : "server_error"),
                              keep_alive, cors,
                              model_sleeping ? "model_sleeping" : "");
        return log_completion_result(sent, cfg_.access_log, parsed.request_id, req.method, req.path,
                                     parsed.model, t_req_start, final_usage, status_code, backend_error);
    }

    append_delta(finish_raw_stream());

    total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
    total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

    if (!acc_tools.empty() && (final_finish_reason.empty() || final_finish_reason == "stop")) {
        final_finish_reason = "tool_calls";
    } else if (final_finish_reason.empty()) {
        final_finish_reason = "stop";
    }

    JsonValue message = JsonValue::object();
    message.set("role", JsonValue("assistant"));
    if (acc_content.empty() && !acc_tools.empty()) {
        message.set("content", JsonValue(nullptr));
    } else {
        message.set("content", JsonValue(acc_content));
    }
    if (!acc_reasoning.empty()) {
        message.set("reasoning_content", JsonValue(acc_reasoning));
    }
    if (!acc_tools.empty()) {
        JsonValue tc_arr = JsonValue::array();
        for (const auto& tc : acc_tools) {
            JsonValue fn = JsonValue::object();
            fn.set("name", JsonValue(tc.name));
            fn.set("arguments", JsonValue(tc.arguments_json));

            JsonValue tc_obj = JsonValue::object();
            tc_obj.set("id", JsonValue(tc.id));
            tc_obj.set("type", JsonValue("function"));
            tc_obj.set("function", std::move(fn));
            tc_arr.push_back(std::move(tc_obj));
        }
        message.set("tool_calls", std::move(tc_arr));
    }

    JsonValue choice = JsonValue::object();
    choice.set("index", JsonValue(0));
    choice.set("message", std::move(message));
    choice.set("logprobs", JsonValue(nullptr));
    choice.set("finish_reason", JsonValue(final_finish_reason));

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));

    JsonValue resp = JsonValue::object();
    resp.set("id", JsonValue(parsed.request_id));
    resp.set("object", JsonValue("chat.completion"));
    resp.set("created", JsonValue(created));
    resp.set("model", JsonValue(parsed.model));
    resp.set("choices", std::move(choices));
    resp.set("usage", build_usage_json(final_usage));

    const bool sent = !client_disconnected.load() &&
        send_response(client_fd, 200, "OK", "application/json", dump_json_compact(resp), keep_alive, extra_hdr);
    return log_completion_result(sent, cfg_.access_log, parsed.request_id, req.method, req.path,
                                 parsed.model, t_req_start, final_usage);
}

// Raw completions must preserve literal chat markers. Buffer only an incomplete
// UTF-8 suffix, replacing invalid sequences before encoding an SSE JSON string.
static std::string drain_completion_utf8(std::string& pending, bool eof) {
    std::string text;
    text.reserve(pending.size());
    size_t i = 0;
    while (i < pending.size()) {
        const auto lead = static_cast<unsigned char>(pending[i]);
        const size_t width = lead < 0xc2 || lead > 0xf4 ? 1 :
                             lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        if (width > pending.size() - i && !eof) break;
        const auto seq = std::string_view(pending).substr(i, width);
        if (is_valid_utf8(seq)) {
            text.append(seq);
            i += width;
        } else {
            text += "\xef\xbf\xbd";
            ++i;
        }
    }
    pending.erase(0, i);
    return text;
}

bool HttpServer::handle_completions(int client_fd, const HttpRequest& req, bool keep_alive) {
    const auto t_req_start = std::chrono::steady_clock::now();
    const std::string cors = build_cors_headers(req);
    JsonValue body_json;
    try {
        body_json = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, std::string("Invalid JSON body: ") + e.what(),
                                 "invalid_request_error", keep_alive, cors);
    }

    CompletionRequest parsed;
    try {
        parsed = parse_completion_request(body_json, backend_->model_id());
        if (is_auto_model_name(parsed.model)) parsed.model = backend_->model_id();
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive, cors);
    }

    if (cfg_.strict_model_validation && !backend_->has_model(parsed.model)) {
        return send_openai_error(client_fd, 404, "Model not found: " + parsed.model,
                                 "invalid_request_error", keep_alive, cors, "model_not_found");
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    const int64_t created = unix_timestamp_now();

    std::atomic<bool> client_disconnected{false};
    parsed.poll_disconnected = [client_fd, this, &client_disconnected]() -> bool {
        if (stopping_.load(std::memory_order_acquire) ||
            client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        pollfd pfd{};
        pfd.fd = client_fd;
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int rc = ::poll(&pfd, 1, 0);
        if (rc > 0) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                client_disconnected.store(true, std::memory_order_release);
                return true;
            }
            if (pfd.revents & POLLIN) {
                char probe = 0;
                ssize_t n = ::recv(client_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    client_disconnected.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    };

    UsageStats final_usage{};
    std::string final_finish_reason;
    std::string backend_error;

    if (parsed.stream) {
        bool headers_sent = false;
        auto ensure_sse_started = [&]() -> bool {
            if (headers_sent) return true;
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Transfer-Encoding: chunked\r\n" +
                std::string(keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
                "X-Accel-Buffering: no\r\n" +
                cors +
                "\r\n";
            if (!send_all(client_fd, hdr.data(), hdr.size(), &client_disconnected)) {
                return false;
            }
            headers_sent = true;
            if (parsed.echo && !parsed.prompt.empty()) {
                JsonValue chunk = build_completion_sse_chunk(
                    parsed.request_id, created, parsed.model, parsed.prompt,
                    std::nullopt, parsed.stream_include_usage);
                std::string frame = "data: " + dump_json_compact(chunk) + "\n\n";
                if (!send_chunked(client_fd, frame, &client_disconnected)) {
                    return false;
                }
            }
            return true;
        };

        std::string pending;
        auto emit_text = [&](const std::string& piece) {
            if (piece.empty() || client_disconnected.load() || !ensure_sse_started()) return;
            const auto chunk = build_completion_sse_chunk(
                parsed.request_id, created, parsed.model, piece, std::nullopt, parsed.stream_include_usage);
            send_chunked(client_fd, "data: " + dump_json_compact(chunk) + "\n\n", &client_disconnected);
        };

        auto on_chunk = [&](const StreamChunk& sc) {
            if (!backend_error.empty()) return;
            if (stopping_.load(std::memory_order_acquire)) {
                client_disconnected.store(true, std::memory_order_release);
                return;
            }
            if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
            if (!sc.error_message.empty()) {
                backend_error = sc.error_message;
                return;
            }
            pending += !sc.raw_text.empty() ? sc.raw_text : sc.content_delta;
            emit_text(drain_completion_utf8(pending, false));
            if (sc.is_final) {
                if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
            }
        };

        try {
            backend_->run_completion(parsed, on_chunk, client_disconnected);
        } catch (const std::exception& e) {
            backend_error = e.what();
        }

        if (!backend_error.empty()) {
            if (cfg_.access_log) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
                Logger::instance().log_access(AccessLogEntry{
                    parsed.request_id, req.method, req.path, parsed.model, 500, true, ms,
                    final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens, backend_error, ""});
            }
            if (!headers_sent) {
                send_openai_error(client_fd, 500, backend_error, "server_error", false, cors);
                return false;
            }
            if (!client_disconnected.load()) {
                JsonValue error = JsonValue::object();
                error.set("type", JsonValue("server_error"));
                error.set("message", JsonValue(backend_error));
                JsonValue event = JsonValue::object();
                event.set("error", std::move(error));
                const auto frame = "event: error\ndata: " + dump_json_compact(event) + "\n\n";
                if (send_chunked(client_fd, frame, &client_disconnected) &&
                    send_chunked(client_fd, "data: [DONE]\n\n", &client_disconnected)) {
                    send_all(client_fd, "0\r\n\r\n", 5, &client_disconnected);
                }
            }
            ::shutdown(client_fd, SHUT_WR);
            return false;
        }

        emit_text(drain_completion_utf8(pending, true));
        total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
        total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

        bool chunked_closed_cleanly = false;
        if (!client_disconnected.load(std::memory_order_acquire) && ensure_sse_started()) {
            std::string reason = final_finish_reason.empty() ? "stop" : final_finish_reason;
            JsonValue finish_chunk = build_completion_sse_chunk(
                parsed.request_id, created, parsed.model, "",
                reason, parsed.stream_include_usage);
            std::string frame = "data: " + dump_json_compact(finish_chunk) + "\n\n";
            if (send_chunked(client_fd, frame, &client_disconnected)) {
                bool ok = true;
                if (parsed.stream_include_usage) {
                    JsonValue usage_chunk = JsonValue::object();
                    usage_chunk.set("id", JsonValue(parsed.request_id));
                    usage_chunk.set("object", JsonValue("text_completion"));
                    usage_chunk.set("created", JsonValue(created));
                    usage_chunk.set("model", JsonValue(parsed.model));
                    usage_chunk.set("choices", JsonValue::array());
                    usage_chunk.set("usage", build_usage_json(final_usage));
                    std::string uframe = "data: " + dump_json_compact(usage_chunk) + "\n\n";
                    ok = send_chunked(client_fd, uframe, &client_disconnected);
                }
                if (ok) {
                    static constexpr std::string_view kDone = "data: [DONE]\n\n";
                    if (send_chunked(client_fd, kDone, &client_disconnected)) {
                        static constexpr std::string_view kTerm = "0\r\n\r\n";
                        chunked_closed_cleanly = send_all(client_fd, kTerm.data(), kTerm.size(), &client_disconnected);
                    }
                }
            }
        }
        if (cfg_.access_log) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            const bool disc = client_disconnected.load(std::memory_order_acquire);
            Logger::instance().log_access(AccessLogEntry{
                parsed.request_id, req.method, req.path, parsed.model, disc ? 499 : 200, true, ms,
                final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens,
                disc ? "client_disconnected" : "", ""});
        }
        if (keep_alive && chunked_closed_cleanly && !client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        ::shutdown(client_fd, SHUT_WR);
        return false;
    }

    // Non-streaming POST /v1/completions
    std::string acc_text = parsed.echo ? parsed.prompt : std::string{};
    auto on_chunk = [&](const StreamChunk& sc) {
        if (!backend_error.empty()) return;
        if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
        if (!sc.error_message.empty()) {
            backend_error = sc.error_message;
            return;
        }
        if (!sc.raw_text.empty()) acc_text += sc.raw_text;
        else if (!sc.content_delta.empty()) acc_text += sc.content_delta;
        if (sc.is_final) {
            if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
        }
    };

    try {
        backend_->run_completion(parsed, on_chunk, client_disconnected);
    } catch (const std::exception& e) {
        backend_error = e.what();
    }

    if (!backend_error.empty()) {
        const bool sent = !client_disconnected.load() &&
            send_openai_error(client_fd, 500, backend_error, "server_error", keep_alive, cors);
        return log_completion_result(sent, cfg_.access_log, parsed.request_id, req.method, req.path,
                                     parsed.model, t_req_start, final_usage, 500, backend_error);
    }

    total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
    total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

    if (final_finish_reason.empty()) final_finish_reason = "stop";

    JsonValue choice = JsonValue::object();
    choice.set("text", JsonValue(drain_completion_utf8(acc_text, true)));
    choice.set("index", JsonValue(0));
    choice.set("logprobs", JsonValue(nullptr));
    choice.set("finish_reason", JsonValue(final_finish_reason));

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));

    JsonValue resp = JsonValue::object();
    resp.set("id", JsonValue(parsed.request_id));
    resp.set("object", JsonValue("text_completion"));
    resp.set("created", JsonValue(created));
    resp.set("model", JsonValue(parsed.model));
    resp.set("choices", std::move(choices));
    resp.set("usage", build_usage_json(final_usage));

    const bool sent = !client_disconnected.load() &&
        send_response(client_fd, 200, "OK", "application/json", dump_json_compact(resp), keep_alive, cors);
    return log_completion_result(sent, cfg_.access_log, parsed.request_id, req.method, req.path,
                                 parsed.model, t_req_start, final_usage);
}

bool HttpServer::handle_anthropic_messages(int client_fd, const HttpRequest& req, bool keep_alive) {
    const auto t_req_start = std::chrono::steady_clock::now();
    const std::string cors = build_cors_headers(req);

    JsonValue body_json;
    try {
        body_json = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
        return send_anthropic_error(client_fd, 400, "invalid_request_error",
                                    std::string("Invalid JSON body: ") + e.what(), keep_alive, cors);
    }

    AnthropicRequest areq;
    ChatCompletionRequest parsed;
    try {
        areq = parse_anthropic_messages_request(body_json, backend_->model_id());
        parsed = anthropic_to_chat_completion_request(
            areq, cfg_.allow_local_file_images, cfg_.max_local_image_bytes);
        parsed.pin_prefix = areq.has_cache_control;
        validate_tool_identifiers(parsed.tools, parsed.messages);
    } catch (const std::exception& e) {
        return send_anthropic_error(client_fd, 400, "invalid_request_error", e.what(), keep_alive, cors);
    }

    if (cfg_.strict_model_validation && !backend_->has_model(parsed.model)) {
        return send_anthropic_error(client_fd, 404, "not_found_error",
                                    "Model not found: " + parsed.model, keep_alive, cors);
    }

    std::string extra_hdr = cors;
    {
        std::string route_reason;
        const std::string requested_model = parsed.model;
        std::string resolved_model = backend_->resolve_model_for_request(parsed, &route_reason);
        if (!resolved_model.empty() && resolved_model != requested_model) {
            parsed.model = resolved_model;
            extra_hdr += "X-HeavyMetal-Routed-Model: " + resolved_model + "\r\n";
            if (!route_reason.empty()) {
                extra_hdr += "X-HeavyMetal-Route-Reason: " + route_reason + "\r\n";
            }
        }
    }

    const bool is_mistral5 = backend_->uses_mistral5_format_for_model(parsed.model);
    try {
        if (is_mistral5) {
            parsed.effective_reasoning_effort = Mistral5ChatRenderer::normalize_reasoning_effort(
                parsed.enable_thinking, parsed.reasoning_effort);
        } else if (backend_->supports_medium_effort_for_model(parsed.model)) {
            const Dory2ThinkingControls ctrl = Dory2ChatRenderer::normalize_thinking_controls(
                parsed.enable_thinking, parsed.reasoning_effort, parsed.medium_effort);
            parsed.effective_reasoning_effort = ctrl.effective_reasoning_effort;
            parsed.medium_effort = ctrl.medium_effort;
        } else {
            parsed.effective_reasoning_effort = Qwen4ChatRenderer::normalize_thinking_controls(
                parsed.enable_thinking, parsed.reasoning_effort);
        }
    } catch (const std::invalid_argument& e) {
        return send_anthropic_error(client_fd, 400, "invalid_request_error", e.what(), keep_alive, cors);
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);

    std::unique_ptr<Qwen4StreamParser> qwen_parser;
    std::unique_ptr<Mistral5StreamParser> mistral_parser;
    if (is_mistral5) {
        Mistral5StreamParserConfig mcfg;
        mcfg.start_in_thinking = false;
        mcfg.call_id_prefix = "toolu_";
        mistral_parser = std::make_unique<Mistral5StreamParser>(std::move(mcfg));
    } else {
        StreamParserConfig pcfg;
        pcfg.start_in_thinking = (parsed.effective_reasoning_effort != "off") && !parsed.effective_force_empty_think();
        pcfg.tools = parsed.tools;
        pcfg.call_id_prefix = "toolu_";
        pcfg.bailing_tool_format = backend_->uses_bailing_tool_format_for_model(parsed.model);
        qwen_parser = std::make_unique<Qwen4StreamParser>(std::move(pcfg));
    }
    auto feed_raw_stream = [&](std::string_view raw) -> StreamDelta {
        return mistral_parser ? mistral_parser->feed(raw) : qwen_parser->feed(raw);
    };
    auto finish_raw_stream = [&]() -> StreamDelta {
        return mistral_parser ? mistral_parser->finish() : qwen_parser->finish();
    };

    std::atomic<bool> client_disconnected{false};
    parsed.poll_disconnected = [client_fd, this, &client_disconnected]() -> bool {
        if (stopping_.load(std::memory_order_acquire) ||
            client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        pollfd pfd{};
        pfd.fd = client_fd;
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int rc = ::poll(&pfd, 1, 0);
        if (rc > 0) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                client_disconnected.store(true, std::memory_order_release);
                return true;
            }
            if (pfd.revents & POLLIN) {
                char probe = 0;
                ssize_t n = ::recv(client_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    client_disconnected.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    };

    UsageStats final_usage{};
    std::string final_finish_reason;
    std::string backend_error;
    int32_t direct_tool_index = 0;

    if (areq.stream) {
        bool headers_sent = false;
        AnthropicSseFormatter sse(areq.request_id, parsed.model);

        auto ensure_sse_started = [&]() -> bool {
            if (headers_sent) return true;
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Transfer-Encoding: chunked\r\n" +
                std::string(keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
                "X-Accel-Buffering: no\r\n" +
                extra_hdr +
                "\r\n";
            if (!send_all(client_fd, hdr.data(), hdr.size(), &client_disconnected)) {
                return false;
            }
            headers_sent = true;
            std::string start_evt = sse.start();
            if (!start_evt.empty() && !send_chunked(client_fd, start_evt, &client_disconnected)) {
                return false;
            }
            return true;
        };

        auto emit_delta = [&](const StreamDelta& d) {
            if (d.empty()) return;
            if (client_disconnected.load(std::memory_order_acquire) ||
                stopping_.load(std::memory_order_acquire)) {
                client_disconnected.store(true, std::memory_order_release);
                return;
            }
            if (!ensure_sse_started()) return;
            std::string frames = sse.feed_delta(d);
            if (!frames.empty()) {
                (void)send_chunked(client_fd, frames, &client_disconnected);
            }
        };

        auto on_chunk = [&](const StreamChunk& sc) {
            if (!backend_error.empty()) return;
            if (stopping_.load(std::memory_order_acquire)) {
                client_disconnected.store(true, std::memory_order_release);
                return;
            }
            if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
            if (!sc.error_message.empty()) {
                backend_error = sc.error_message;
                return;
            }
            if (!sc.raw_text.empty()) {
                emit_delta(feed_raw_stream(sc.raw_text));
            } else if (!sc.reasoning_delta.empty() || !sc.content_delta.empty() || !sc.tool_calls.empty()) {
                StreamDelta d;
                d.reasoning_content = sc.reasoning_delta;
                d.content = sc.content_delta;
                for (auto tc : sc.tool_calls) {
                    if (tc.id.empty()) {
                        tc.index = direct_tool_index++;
                        tc.id = "toolu_" + std::to_string(tc.index);
                    }
                    d.tool_calls.push_back(std::move(tc));
                }
                emit_delta(d);
            }
            if (sc.is_final) {
                if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
            }
        };

        bool invalid_req = false;
        try {
            backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
        } catch (const std::invalid_argument& e) {
            invalid_req = true;
            backend_error = e.what();
        } catch (const std::exception& e) {
            backend_error = e.what();
        }

        if (!backend_error.empty()) {
            const int status_code = invalid_req ? 400 : 500;
            if (cfg_.access_log) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
                Logger::instance().log_access(AccessLogEntry{
                    areq.request_id, req.method, req.path, parsed.model, status_code, true, ms,
                    final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens, backend_error, ""});
            }
            if (!headers_sent) {
                send_anthropic_error(client_fd, status_code,
                                     invalid_req ? "invalid_request_error" : "api_error",
                                     backend_error, invalid_req ? keep_alive : false, cors);
                return invalid_req ? keep_alive : false;
            }
            if (!client_disconnected.load(std::memory_order_acquire)) {
                std::string err_evt = AnthropicSseFormatter::format_error_event("api_error", backend_error);
                if (send_chunked(client_fd, err_evt, &client_disconnected)) {
                    static constexpr std::string_view kTerm = "0\r\n\r\n";
                    send_all(client_fd, kTerm.data(), kTerm.size(), &client_disconnected);
                }
            }
            ::shutdown(client_fd, SHUT_WR);
            return false;
        }

        if (!client_disconnected.load(std::memory_order_acquire)) {
            emit_delta(finish_raw_stream());
        }

        total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
        total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

        bool chunked_closed_cleanly = false;
        if (!client_disconnected.load(std::memory_order_acquire) && ensure_sse_started()) {
            std::string fin_frames = sse.finish(final_finish_reason, final_usage);
            if (fin_frames.empty() || send_chunked(client_fd, fin_frames, &client_disconnected)) {
                static constexpr std::string_view kTerm = "0\r\n\r\n";
                chunked_closed_cleanly = send_all(client_fd, kTerm.data(), kTerm.size(), &client_disconnected);
            }
        }
        if (cfg_.access_log) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            const bool disc = client_disconnected.load(std::memory_order_acquire);
            Logger::instance().log_access(AccessLogEntry{
                areq.request_id, req.method, req.path, parsed.model, disc ? 499 : 200, true, ms,
                final_usage.prompt_tokens, final_usage.completion_tokens, final_usage.cached_tokens,
                disc ? "client_disconnected" : "", ""});
        }
        if (keep_alive && chunked_closed_cleanly && !client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        ::shutdown(client_fd, SHUT_WR);
        return false;
    }

    // Non-streaming POST /v1/messages
    std::string acc_reasoning;
    std::string acc_content;
    std::vector<ToolCall> acc_tools;

    auto append_delta = [&](StreamDelta&& d) {
        acc_reasoning += d.reasoning_content;
        acc_content += d.content;
        for (auto& tc : d.tool_calls) {
            acc_tools.push_back(std::move(tc));
        }
    };

    auto on_chunk = [&](const StreamChunk& sc) {
        if (!backend_error.empty()) return;
        if (sc.is_final || !sc.error_message.empty()) final_usage = sc.usage;
        if (!sc.error_message.empty()) {
            backend_error = sc.error_message;
            return;
        }
        if (!sc.raw_text.empty()) {
            append_delta(feed_raw_stream(sc.raw_text));
        } else {
            acc_reasoning += sc.reasoning_delta;
            acc_content += sc.content_delta;
            for (auto tc : sc.tool_calls) {
                if (tc.id.empty()) {
                    tc.index = direct_tool_index++;
                    tc.id = "toolu_" + std::to_string(tc.index);
                }
                acc_tools.push_back(std::move(tc));
            }
        }
        if (sc.is_final) {
            if (!sc.finish_reason.empty()) final_finish_reason = sc.finish_reason;
        }
    };

    bool invalid_req = false;
    try {
        backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
    } catch (const std::invalid_argument& e) {
        invalid_req = true;
        backend_error = e.what();
    } catch (const std::exception& e) {
        backend_error = e.what();
    }

    if (!backend_error.empty()) {
        const int status_code = invalid_req ? 400 : 500;
        const bool sent = !client_disconnected.load() &&
            send_anthropic_error(client_fd, status_code,
                                 invalid_req ? "invalid_request_error" : "api_error",
                                 backend_error, keep_alive, cors);
        return log_completion_result(sent, cfg_.access_log, areq.request_id, req.method, req.path,
                                     parsed.model, t_req_start, final_usage, status_code, backend_error);
    }

    append_delta(finish_raw_stream());

    total_prompt_tokens_.fetch_add(final_usage.prompt_tokens, std::memory_order_relaxed);
    total_completion_tokens_.fetch_add(final_usage.completion_tokens, std::memory_order_relaxed);

    JsonValue resp = build_anthropic_message_response(
        areq.request_id, parsed.model, acc_reasoning, acc_content, acc_tools,
        final_finish_reason, final_usage);

    const bool sent = !client_disconnected.load() &&
        send_response(client_fd, 200, "OK", "application/json", dump_json_compact(resp), keep_alive, extra_hdr);
    return log_completion_result(sent, cfg_.access_log, areq.request_id, req.method, req.path,
                                 parsed.model, t_req_start, final_usage);
}

bool HttpServer::handle_decide(int client_fd, const HttpRequest& req, bool keep_alive) {
    const auto t_req_start = std::chrono::steady_clock::now();
    const std::string cors = build_cors_headers(req);

    JsonValue body_json;
    try {
        body_json = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, std::string("Invalid JSON body: ") + e.what(),
                                 "invalid_request_error", keep_alive, cors);
    }

    JevDecisionRequest jreq;
    try {
        jreq = parse_jev_decision_request(body_json, "auto", cfg_.allow_local_file_images);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive, cors);
    }

    if (cfg_.strict_model_validation) {
        if (!is_auto_model_name(jreq.model) && !backend_->has_model(jreq.model)) {
            return send_openai_error(client_fd, 404, "Model not found: " + jreq.model,
                                     "invalid_request_error", keep_alive, cors, "model_not_found");
        }
        if (!jreq.escalate_model.empty() && !is_auto_model_name(jreq.escalate_model) &&
            !backend_->has_model(jreq.escalate_model)) {
            return send_openai_error(client_fd, 404, "Escalation model not found: " + jreq.escalate_model,
                                     "invalid_request_error", keep_alive, cors, "model_not_found");
        }
    }

    std::vector<std::string> concrete_models;
    for (const auto& mid : backend_->model_ids()) {
        if (!is_auto_model_name(mid)) {
            concrete_models.push_back(mid);
        }
    }
    const JevModelPair models = resolve_jev_models(jreq, concrete_models, backend_->model_id());
    if (models.primary.empty()) {
        return send_openai_error(client_fd, 500, "No model available for /v1/decide",
                                 "server_error", keep_alive, cors);
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    std::atomic<bool> client_disconnected{false};
    std::atomic<bool> timed_out{false};

    bool has_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    for (const auto& [name, value] : req.headers) {
        if (name != "x-request-timeout-ms") continue;
        size_t ms = 0;
        if (has_deadline || !parse_dec_size(value, ms) || ms == 0 || ms > 3600000) {
            return send_openai_error(client_fd, 400, "Expected one X-Request-Timeout-Ms in [1, 3600000]",
                                     "invalid_request_error", keep_alive, cors);
        }
        has_deadline = true;
        deadline = t_req_start + std::chrono::milliseconds(ms);
    }

    auto poll_disconnected = [client_fd, this, &client_disconnected, &timed_out, has_deadline, deadline]() -> bool {
        if (stopping_.load(std::memory_order_acquire) ||
            client_disconnected.load(std::memory_order_acquire)) {
            return true;
        }
        if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
            timed_out.store(true, std::memory_order_release);
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        pollfd pfd{};
        pfd.fd = client_fd;
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int rc = ::poll(&pfd, 1, 0);
        if (rc > 0) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                client_disconnected.store(true, std::memory_order_release);
                return true;
            }
            if (pfd.revents & POLLIN) {
                char probe = 0;
                ssize_t n = ::recv(client_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    client_disconnected.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    };

    const JevScoreOptions score_opts{
        jreq.priority,
        jreq.persist_cache,
        jreq.no_wake,
        jreq.no_touch_idle,
        poll_disconnected,
        jreq.num_loops,
    };

    auto score_fn = [&](const std::string& model,
                        const std::string& prefix,
                        const std::string& suffix,
                        const std::vector<std::string>& images,
                        const std::vector<std::string>& labels) -> JevScoreOutput {
        if (poll_disconnected()) {
            throw std::runtime_error(timed_out.load(std::memory_order_acquire)
                                         ? "Request deadline exceeded during /v1/decide"
                                         : "Client disconnected during /v1/decide");
        }
        return backend_->score_decision_candidates_ex(
            model, prefix, suffix, images, labels, jreq.allow_local_file_images, client_disconnected, score_opts);
    };

    JevProgressStats progress;
    JevDecisionResponse resp;
    try {
        resp = jev_runner_.run(jreq, models.primary, models.escalate, score_fn,
                               /*parallel_scoring=*/true, poll_disconnected, &progress);
        if (timed_out.load() || (has_deadline && std::chrono::steady_clock::now() >= deadline)) {
            timed_out.store(true);
            throw std::runtime_error("Request deadline exceeded during /v1/decide");
        }
        if (poll_disconnected()) throw std::runtime_error("Client disconnected during /v1/decide");
    } catch (const ModelSleepingError& e) {
        if (cfg_.access_log) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            Logger::instance().log_access(AccessLogEntry{
                jreq.request_id, req.method, req.path, models.primary, 503, false, ms,
                progress.prompt_tokens.load(), 0, progress.cached_tokens.load(), e.what(), ""});
        }
        return send_openai_error(
            client_fd, 503, e.what(), "model_sleeping", keep_alive, cors, "model_sleeping");
    } catch (const std::invalid_argument& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive, cors);
    } catch (const std::exception& e) {
        const bool was_timeout = timed_out.load(std::memory_order_acquire);
        const bool was_disc = client_disconnected.load(std::memory_order_acquire);
        const int err_status = was_timeout ? 504 : (was_disc ? 499 : 500);
        if (cfg_.access_log) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
            Logger::instance().log_access(AccessLogEntry{
                jreq.request_id, req.method, req.path, models.primary, err_status, false, ms,
                progress.prompt_tokens.load(), 0, progress.cached_tokens.load(),
                was_timeout ? "request_timeout" : (was_disc ? "client_disconnected" : e.what()),
                "decisions=" + std::to_string(jreq.decisions.size())});
        }
        if (was_timeout) {
            return send_openai_error(client_fd, 504, "Request deadline exceeded during /v1/decide",
                                     "timeout_error", keep_alive, cors, "request_timeout");
        }
        if (was_disc) {
            ::shutdown(client_fd, SHUT_WR);
            return false;
        }
        return send_openai_error(client_fd, 500, e.what(), "server_error", keep_alive, cors);
    }

    total_prompt_tokens_.fetch_add(resp.prompt_tokens, std::memory_order_relaxed);
    std::string extra_hdr = cors;
    if (!resp.model_used.empty()) {
        extra_hdr += "X-HeavyMetal-Routed-Model: " + resp.model_used + "\r\n";
    }

    if (cfg_.access_log) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        std::string det = "decisions=" + std::to_string(resp.results.size());
        if (!jreq.images.empty()) {
            det += " images=" + std::to_string(jreq.images.size());
        }
        if (resp.any_escalated && !resp.escalated_model.empty()) {
            det += " escalated=" + resp.escalated_model;
        }
        Logger::instance().log_access(AccessLogEntry{
            resp.request_id, req.method, req.path, resp.model_used, 200, false, ms,
            resp.prompt_tokens, 0, resp.cached_tokens, "", std::move(det)});
    }
    return send_response(client_fd, 200, "OK", "application/json",
                         dump_json_compact(serialize_jev_response(resp)), keep_alive, extra_hdr);
}

} // namespace hm
