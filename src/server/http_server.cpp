#include "hm/http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace hm {
namespace {

std::once_flag g_sigpipe_once;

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

std::string next_request_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    char buf[48];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%012llx%04llx",
                  static_cast<unsigned long long>(now_us & 0xFFFFFFFFFFFFull),
                  static_cast<unsigned long long>(seq & 0xFFFFull));
    return std::string(buf);
}

int64_t unix_timestamp_now() {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

std::string cors_headers_block() {
    return "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Authorization, Content-Type, X-Requested-With, Accept, Origin\r\n";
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

    if (const auto* tk = body.find("top_k"); tk && !tk->is_null()) {
        if (!tk->is_int()) throw std::invalid_argument("'top_k' must be an integer");
        int64_t v = tk->as_int();
        if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("'top_k' must be in [0, 2147483647]");
        }
        req.sampling.top_k = static_cast<int32_t>(v);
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
    if (const auto* et = body.find("enable_thinking"); et && !et->is_null()) {
        if (!et->is_bool()) throw std::invalid_argument("'enable_thinking' must be a boolean");
        req.enable_thinking = et->as_bool();
    }
    if (const auto* re = body.find("reasoning_effort"); re && !re->is_null()) {
        if (!re->is_string()) throw std::invalid_argument("'reasoning_effort' must be a string");
        req.reasoning_effort = re->as_string();
    }

    if (const auto* ctk = body.find("chat_template_kwargs"); ctk && !ctk->is_null()) {
        if (!ctk->is_object()) throw std::invalid_argument("'chat_template_kwargs' must be an object");
        if (const auto* et = ctk->find("enable_thinking"); et && !et->is_null()) {
            if (!et->is_bool()) throw std::invalid_argument("'chat_template_kwargs.enable_thinking' must be a boolean");
            req.enable_thinking = et->as_bool();
        }
        if (const auto* re = ctk->find("reasoning_effort"); re && !re->is_null()) {
            if (!re->is_string()) throw std::invalid_argument("'chat_template_kwargs.reasoning_effort' must be a string");
            req.reasoning_effort = re->as_string();
        }
        if (const auto* pt = ctk->find("preserve_thinking"); pt && !pt->is_null()) {
            if (!pt->is_bool()) throw std::invalid_argument("'chat_template_kwargs.preserve_thinking' must be a boolean");
            req.preserve_thinking = pt->as_bool();
        }
    }

    // Validate thinking settings, message structure & image URI policy upfront so invalid requests get HTTP 400.
    req.effective_reasoning_effort = Qwen4ChatRenderer::normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort);
    (void)Qwen4ChatRenderer::normalize_messages(req.messages, req.preserve_thinking, false);
    validate_image_uris_policy(req.messages, allow_local_files);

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

    ScopedFd lfd(::socket(AF_INET, SOCK_STREAM, 0));
    if (lfd.fd < 0) {
        ::close(wakeup_pipe_[0]);
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
        throw std::runtime_error(std::string("socket() failed: ") + std::strerror(errno));
    }

    int one = 1;
    ::setsockopt(lfd.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_nonblocking(lfd.fd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0" || cfg_.host == "*") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (cfg_.host == "localhost") {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(wakeup_pipe_[0]);
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
        throw std::invalid_argument("Invalid bind host IPv4 address: " + cfg_.host);
    }

    if (::bind(lfd.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        int err = errno;
        ::close(wakeup_pipe_[0]);
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
        throw std::runtime_error("bind(" + cfg_.host + ":" + std::to_string(cfg_.port) +
                                 ") failed: " + std::strerror(err));
    }

    if (::listen(lfd.fd, cfg_.listen_backlog) != 0) {
        int err = errno;
        ::close(wakeup_pipe_[0]);
        ::close(wakeup_pipe_[1]);
        wakeup_pipe_[0] = wakeup_pipe_[1] = -1;
        throw std::runtime_error(std::string("listen() failed: ") + std::strerror(err));
    }

    sockaddr_in actual{};
    socklen_t actual_len = sizeof(actual);
    if (::getsockname(lfd.fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
        bound_port_.store(ntohs(actual.sin_port), std::memory_order_release);
    } else {
        bound_port_.store(cfg_.port, std::memory_order_release);
    }

    listen_fd_ = lfd.release();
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

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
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
        pollfd pfds[2]{};
        pfds[0].fd = listen_fd_;
        pfds[0].events = POLLIN;
        pfds[1].fd = wakeup_pipe_[0];
        pfds[1].events = POLLIN;

        int rc = ::poll(pfds, 2, 250);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) continue;
        if (pfds[1].revents & POLLIN) break;

        if (pfds[0].revents & POLLIN) {
            for (;;) {
                sockaddr_in peer{};
                socklen_t peer_len = sizeof(peer);
                int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
                if (cfd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    break;
                }
                // Keep accepted client sockets non-blocking so send()/recv() never stall
                // worker threads or HttpServer::stop(); send_all() and read_http_request()
                // poll with wakeup_pipe_ and enforce deadlines.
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
        handle_connection(guard.fd);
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
            if (colon != std::string_view::npos && colon > 0) {
                std::string name = lower_ascii(trim_ascii(line.substr(0, colon)));
                std::string value(trim_ascii(line.substr(colon + 1)));
                out_req.headers.emplace_back(std::move(name), std::move(value));
            }
            pos = next + 2;
        }
    }

    // Consume headers + "\r\n\r\n"
    read_buf.erase(0, hdr_end + 4);

    // 3. Determine framing: Transfer-Encoding: chunked vs Content-Length (RFC 9112 §6.3).
    bool is_chunked = false;
    for (const auto& [hk, hv] : out_req.headers) {
        if (hk == "transfer-encoding" && contains_ci(hv, "chunked")) {
            is_chunked = true;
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

        bool stay_open = handle_request(client_fd, req, keep_alive);
        if (!stay_open || !keep_alive) {
            break;
        }
    }
}

// ============================================================================
// HTTP Response Helpers
// ============================================================================

bool HttpServer::send_response(
    int client_fd,
    int status,
    std::string_view status_text,
    std::string_view content_type,
    std::string_view body,
    bool keep_alive
) {
    std::string hdr;
    hdr.reserve(320);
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
    hdr += cors_headers_block();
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
    bool keep_alive
) {
    std::string_view status_text = "Internal Server Error";
    switch (status) {
        case 400: status_text = "Bad Request"; break;
        case 404: status_text = "Not Found"; break;
        case 405: status_text = "Method Not Allowed"; break;
        case 408: status_text = "Request Timeout"; break;
        case 413: status_text = "Payload Too Large"; break;
        case 431: status_text = "Request Header Fields Too Large"; break;
        case 500: status_text = "Internal Server Error"; break;
        case 503: status_text = "Service Unavailable"; break;
        default: break;
    }

    JsonValue err = JsonValue::object();
    err.set("message", JsonValue(std::string(message)));
    err.set("type", JsonValue(std::string(error_type)));
    err.set("param", JsonValue(nullptr));
    err.set("code", JsonValue(nullptr));

    JsonValue root = JsonValue::object();
    root.set("error", std::move(err));

    std::string body = dump_json_compact(root);
    return send_response(client_fd, status, status_text, "application/json", body, keep_alive);
}

// ============================================================================
// Endpoint Router & Handlers
// ============================================================================

bool HttpServer::handle_request(int client_fd, const HttpRequest& req, bool keep_alive) {
    // CORS preflight
    if (req.method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n" +
            cors_headers_block() +
            "Access-Control-Max-Age: 86400\r\n"
            "Content-Length: 0\r\n" +
            std::string(keep_alive ? "Connection: keep-alive\r\n" : "Connection: close\r\n") +
            "\r\n";
        return send_all(client_fd, resp.data(), resp.size());
    }

    if (req.path == "/health" || req.path == "/healthz") {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive);
        }
        return handle_health(client_fd, keep_alive);
    }

    if (req.path == "/v1/models" || req.path.starts_with("/v1/models/")) {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive);
        }
        std::string_view sub = (req.path.size() > 11) ? std::string_view(req.path).substr(11) : std::string_view{};
        return handle_models(client_fd, sub, keep_alive);
    }

    if (req.path == "/metrics") {
        if (req.method != "GET") {
            return send_openai_error(client_fd, 405, "Method not allowed", "invalid_request_error", keep_alive);
        }
        return handle_metrics(client_fd, req.query, keep_alive);
    }

    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive);
        }
        return handle_chat_completions(client_fd, req, keep_alive);
    }

    if (req.path == "/unload" || req.path == "/v1/unload") {
        if (req.method != "POST") {
            return send_openai_error(client_fd, 405, "Method not allowed; use POST", "invalid_request_error", keep_alive);
        }
        const bool ok = backend_->unload_if_idle();
        if (ok) {
            return send_response(client_fd, 200, "OK", "application/json",
                                 R"({"status":"unloaded","engine_loaded":false})", keep_alive);
        }
        return send_response(client_fd, 409, "Conflict", "application/json",
                             R"({"status":"busy","engine_loaded":true})", keep_alive);
    }

    return send_openai_error(client_fd, 404, "Unknown endpoint: " + req.path, "not_found_error", keep_alive);
}

bool HttpServer::handle_health(int client_fd, bool keep_alive) {
    const std::string body = backend_->is_loaded()
        ? R"({"status":"ok","engine_loaded":true})"
        : R"({"status":"ok","engine_loaded":false})";
    return send_response(client_fd, 200, "OK", "application/json", body, keep_alive);
}

bool HttpServer::handle_models(int client_fd, std::string_view model_subpath, bool keep_alive) {
    const std::string mid = backend_->model_id();
    if (!model_subpath.empty()) {
        if (model_subpath != mid) {
            return send_openai_error(client_fd, 404, "Model not found: " + std::string(model_subpath),
                                     "not_found_error", keep_alive);
        }
        std::string body = dump_json_compact(build_model_object(mid, created_epoch_));
        return send_response(client_fd, 200, "OK", "application/json", body, keep_alive);
    }

    JsonValue data = JsonValue::array();
    data.push_back(build_model_object(mid, created_epoch_));

    JsonValue resp = JsonValue::object();
    resp.set("object", JsonValue("list"));
    resp.set("data", std::move(data));

    std::string body = dump_json_compact(resp);
    return send_response(client_fd, 200, "OK", "application/json", body, keep_alive);
}

bool HttpServer::handle_metrics(int client_fd, std::string_view query, bool keep_alive) {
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

        return send_response(client_fd, 200, "OK", "application/json", dump_json_compact(obj), keep_alive);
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
        << "heavymetal_engine_loaded " << (engine_loaded ? 1 : 0) << "\n";

    return send_response(client_fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", oss.str(), keep_alive);
}

bool HttpServer::handle_chat_completions(int client_fd, const HttpRequest& req, bool keep_alive) {
    JsonValue body_json;
    try {
        body_json = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, std::string("Invalid JSON body: ") + e.what(),
                                 "invalid_request_error", keep_alive);
    }

    ChatCompletionRequest parsed;
    try {
        parsed = parse_chat_completion_request(
            body_json, backend_->model_id(),
            cfg_.allow_local_file_images, cfg_.max_local_image_bytes);
    } catch (const std::exception& e) {
        return send_openai_error(client_fd, 400, e.what(), "invalid_request_error", keep_alive);
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    const int64_t created = unix_timestamp_now();

    StreamParserConfig pcfg;
    pcfg.start_in_thinking = (parsed.effective_reasoning_effort != "off");
    pcfg.tools = parsed.tools;
    pcfg.call_id_prefix = "call_";
    Qwen4StreamParser stream_parser(std::move(pcfg));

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
                cors_headers_block() +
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
            if (!sc.error_message.empty()) {
                backend_error = sc.error_message;
                return;
            }
            if (!sc.raw_text.empty()) {
                StreamDelta d = stream_parser.feed(sc.raw_text);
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
                final_usage = sc.usage;
            }
        };

        try {
            backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
        } catch (const std::exception& e) {
            backend_error = e.what();
        }

        if (!backend_error.empty()) {
            if (!headers_sent) {
                send_openai_error(client_fd, 500, backend_error, "server_error", false);
                return false;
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
            StreamDelta tail = stream_parser.finish();
            emit_sse_delta(tail);
        }

        if (stream_parser.has_tool_calls()) {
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
        if (!sc.error_message.empty()) {
            backend_error = sc.error_message;
            return;
        }
        if (!sc.raw_text.empty()) {
            append_delta(stream_parser.feed(sc.raw_text));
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
            final_usage = sc.usage;
        }
    };

    try {
        backend_->run_chat_completion(parsed, on_chunk, client_disconnected);
    } catch (const std::exception& e) {
        backend_error = e.what();
    }

    if (!backend_error.empty()) {
        return send_openai_error(client_fd, 500, backend_error, "server_error", keep_alive);
    }

    append_delta(stream_parser.finish());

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

    return send_response(client_fd, 200, "OK", "application/json", dump_json_compact(resp), keep_alive);
}

} // namespace hm
