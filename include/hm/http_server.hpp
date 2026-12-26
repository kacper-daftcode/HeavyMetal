#pragma once

#include "hm/chat_template.hpp"
#include "hm/jev_engine.hpp"
#include "hm/json.hpp"
#include "hm/power_monitor.hpp"
#include "hm/sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace hm {

// Runtime telemetry snapshot returned by InferenceBackend::get_metrics().
struct MetricsSnapshot {
    uint32_t active_slots = 0;
    uint32_t queued = 0;
    double tok_s = 0.0;
    double prefill_tok_s = 0.0;
    double prefix_cache_hit_rate = 0.0; // [0.0, 1.0]
    uint64_t l1_pages_used = 0;
    uint64_t l2_bytes = 0;
    double mtp_accept_rate = 0.0;       // [0.0, 1.0]
    double uptime_sec = 0.0;

    // Optional cumulative counters (if left 0, HttpServer fills its own totals).
    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t gpu_allocated_bytes = 0;
};

// Per-model status snapshot for /health and /metrics in multi-model servers.
struct ModelRuntimeStatus {
    std::string id;
    std::vector<std::string> aliases;
    std::string arch;
    bool loaded = false;
    uint32_t active_slots = 0;
    uint32_t queued = 0;
    uint32_t idle_timeout_sec = 0;
    double idle_seconds = 0.0;
    double tok_s = 0.0;
    uint64_t estimated_memory_bytes = 0;
};

// Result returned by InferenceBackend::wake().
struct WakeResult {
    bool engine_loaded = true;
    bool was_loaded = true;        // true if already loaded before this wake() call
    double wake_ms = 0.0;          // 0.0 when already loaded; reload latency in ms when woken from idle
};

// Idle timer metadata returned by InferenceBackend::idle_status() for GET /health.
struct IdleStatus {
    uint32_t idle_timeout_sec = 0; // configured auto-unload timeout in seconds (0 = disabled)
    double idle_seconds = 0.0;     // seconds since last activity (0.0 when busy or unloaded)
};

// Token usage statistics for OpenAI `usage` responses.
struct UsageStats {
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_tokens = 0;

    uint32_t total_tokens() const noexcept {
        return prompt_tokens + completion_tokens;
    }
};

// Thrown when a request sets `no_wake=true` and the target model is currently unloaded.
struct ModelSleepingError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Parsed OpenAI POST /v1/chat/completions request.
struct ChatCompletionRequest {
    std::string request_id;                       // e.g. "chatcmpl-<hex>"
    std::string model;
    std::vector<JsonValue> messages;
    std::vector<JsonValue> tools;
    JsonValue tool_choice;                        // null, string, or object
    JsonValue response_format;                    // null, {"type":"text"|"json_object"|"json_schema", ...}
    bool pin_prefix = false;                      // Pin prompt prefix in L1/L2 PrefixCache (e.g. cache_control / pin_prefix)
    std::optional<std::string> priority;          // Optional: "interactive" | "normal" | "background"
    bool persist_cache = true;                    // If false, skip turn-boundary GDN anchor persistence
    bool no_wake = false;                         // If true, fail fast with HTTP 503 when model is unloaded
    bool no_touch_idle = false;                   // If true, do not reset model idle timer
    bool stream = false;
    bool stream_include_usage = false;

    std::optional<uint32_t> max_tokens;           // populated from max_completion_tokens or max_tokens
    SamplingParams sampling;                      // temperature, top_p, top_k, presence_penalty, seed, max_tokens
    bool has_seed = false;
    bool has_top_k = false;                       // Distinguishes explicit top_k from Qwen4 default 20
    std::vector<std::string> stop;

    std::optional<bool> enable_thinking;          // from chat_template_kwargs or top-level
    std::optional<std::string> reasoning_effort;  // "xhigh" | "high" | "medium" (Dory2) | "low" | "off"
    bool force_empty_think = false;               // from force_empty_think / skip_thinking (keeps msgs[0] effort & KV cache)
    std::optional<uint32_t> max_thinking_tokens;  // from max_thinking_tokens / thinking_budget (0 = force empty think)
    bool preserve_thinking = true;
    std::optional<int> num_loops;                 // Per-request Dory2 recurrent loop count override [1..4]
    std::optional<bool> medium_effort;            // Dory2 chat_template_kwargs.medium_effort
    std::optional<bool> truncate_history_thinking;// Dory2 chat_template_kwargs.truncate_history_thinking
    std::string effective_reasoning_effort = "high";

    JsonValue raw_body;                           // original parsed JSON body

    // Optional non-blocking socket-liveness probe provided by HttpServer so
    // backends can detect client disconnect even during prefill or buffering.
    std::function<bool()> poll_disconnected;

    bool allow_local_file_images = false;
    size_t max_local_image_bytes = 32ull * 1024ull * 1024ull;

    // True when thinking is explicitly bypassed at generation prompt without altering msgs[0].
    bool effective_force_empty_think() const noexcept {
        return force_empty_think || (max_thinking_tokens.has_value() && *max_thinking_tokens == 0u);
    }

    // Build a ChatTemplateRequest ready for Qwen4 / Dory2 / Mistral5 ChatRenderer::render_tokens().
    ChatTemplateRequest to_chat_template_request(bool add_generation_prompt = true) const {
        ChatTemplateRequest r;
        r.messages = messages;
        r.tools = tools;
        r.add_generation_prompt = add_generation_prompt;
        r.enable_thinking = enable_thinking;
        r.reasoning_effort = reasoning_effort;
        r.force_empty_think = effective_force_empty_think();
        r.preserve_thinking = preserve_thinking;
        r.medium_effort = medium_effort;
        r.truncate_history_thinking = truncate_history_thinking;
        if (!response_format.is_null()) {
            r.response_format = response_format;
        }
        r.allow_local_file_images = allow_local_file_images;
        r.max_local_image_bytes = max_local_image_bytes;
        return r;
    }
};

// Parsed OpenAI POST /v1/completions request (raw text completion, zero chat-template overhead).
struct CompletionRequest {
    std::string request_id;                       // e.g. "cmpl-<hex>"
    std::string model;
    std::string prompt;
    bool stream = false;
    bool stream_include_usage = false;
    bool echo = false;

    std::optional<uint32_t> max_tokens;
    SamplingParams sampling;
    bool has_seed = false;
    bool has_top_k = false;
    std::optional<int> num_loops;
    std::vector<std::string> stop;

    JsonValue raw_body;
    std::function<bool()> poll_disconnected;
};

// Incremental chunk delivered from InferenceBackend::run_chat_completion() to HttpServer.
struct StreamChunk {
    // Raw incremental output bytes (e.g. tokenizer.token_bytes(token_id)).
    // When non-empty, HttpServer feeds these bytes into Qwen4StreamParser,
    // automatically splitting <think> / content / XML <tool_call> and guaranteeing valid UTF-8.
    std::string raw_text;

    // Pre-parsed structured deltas (used directly when raw_text is empty).
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCall> tool_calls;

    // Terminal metadata (set on final chunk).
    bool is_final = false;
    std::string finish_reason; // "stop", "length", "tool_calls", or "" (defaults to "stop"/"tool_calls")
    UsageStats usage;

    // Optional error message if backend fails before/during generation.
    std::string error_message;
};

using StreamCallback = std::function<void(const StreamChunk&)>;

// Pure C++20 backend interface decoupling HTTP/SSE serving from Metal/ObjC++ Qwen4Engine.
class InferenceBackend {
public:
    virtual ~InferenceBackend() = default;

    virtual std::string model_id() = 0;
    // All exposed model IDs for GET /v1/models (e.g. {"qwen4-35b-a3b", "qwen4-35b-a3b-lite"}).
    virtual std::vector<std::string> model_ids() { return {model_id()}; }
    virtual bool has_model(const std::string& id) {
        const auto ids = model_ids();
        for (const auto& m : ids) {
            if (m == id) return true;
        }
        return id == model_id();
    }
    virtual bool uses_bailing_tool_format() const noexcept { return false; }
    virtual bool uses_bailing_tool_format_for_model(const std::string& /*model*/) const noexcept {
        return uses_bailing_tool_format();
    }
    // Mistral 5 (`nemochonk`) uses [THINK]/[/THINK] & [TOOL_CALLS]name[ARGS]{...} with
    // reasoning_effort in ("low", "high", "max").
    virtual bool uses_mistral5_format() const noexcept { return false; }
    virtual bool uses_mistral5_format_for_model(const std::string& model) {
        if (uses_mistral5_format()) return true;
        const std::string target = model.empty() ? model_id() : model;
        for (const auto& st : model_statuses()) {
            if (st.id == target ||
                std::find(st.aliases.begin(), st.aliases.end(), target) != st.aliases.end()) {
                return st.arch == "nemochonk";
            }
        }
        return false;
    }
    // Dory 2.0 accepts reasoning_effort="medium" (efficient thinking); Qwen4 strictly rejects it.
    virtual bool supports_medium_effort() const noexcept { return false; }
    virtual bool supports_medium_effort_for_model(const std::string& model) {
        if (supports_medium_effort()) return true;
        const std::string target = model.empty() ? model_id() : model;
        for (const auto& st : model_statuses()) {
            if (st.id == target ||
                std::find(st.aliases.begin(), st.aliases.end(), target) != st.aliases.end()) {
                return st.arch == "dory2";
            }
        }
        return false;
    }
    // Resolve virtual model IDs such as "auto" to a concrete registered model ID.
    virtual std::string resolve_model_for_request(
        const ChatCompletionRequest& req,
        std::string* out_reason = nullptr
    ) {
        if (out_reason) out_reason->clear();
        return req.model;
    }
    // Optional macOS battery/thermal telemetry & effective power policy for /health & /metrics.
    virtual std::optional<PowerSnapshot> power_snapshot() const { return std::nullopt; }
    virtual std::optional<EffectivePowerPolicy> power_policy() const { return std::nullopt; }
    // Optional single-pass zero-AR Jev logit extraction for POST /v1/decide.
    virtual JevScoreOutput score_decision_candidates(
        const std::string& /*model*/,
        const std::string& /*prefix*/,
        const std::string& /*suffix*/,
        const std::vector<std::string>& /*images*/,
        const std::vector<std::string>& /*candidate_labels*/,
        bool /*allow_local_file_images*/,
        std::atomic<bool>& /*client_disconnected*/
    ) {
        throw std::runtime_error("Single-pass decision scoring (/v1/decide) is not supported by this backend");
    }
    virtual JevScoreOutput score_decision_candidates_ex(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected,
        const JevScoreOptions& /*opts*/
    ) {
        return score_decision_candidates(
            model, prefix, suffix, images, candidate_labels, allow_local_file_images, client_disconnected);
    }
    virtual MetricsSnapshot get_metrics() = 0;

    // Optional lifecycle hooks: wake/keep-alive, idle status, per-model status, and idle unload.
    virtual WakeResult wake() {
        const bool loaded = is_loaded();
        return WakeResult{loaded, loaded, 0.0};
    }
    virtual WakeResult wake_model(const std::string& /*model*/) {
        return wake();
    }
    virtual IdleStatus idle_status() const noexcept {
        return IdleStatus{0, 0.0};
    }
    virtual bool unload_if_idle() { return false; }
    virtual bool unload_model_if_idle(const std::string& /*model*/) {
        return unload_if_idle();
    }
    virtual bool is_loaded() const noexcept { return true; }
    virtual std::vector<ModelRuntimeStatus> model_statuses() {
        ModelRuntimeStatus st;
        st.id = model_id();
        for (const auto& mid : model_ids()) {
            if (mid != st.id) st.aliases.push_back(mid);
        }
        st.loaded = is_loaded();
        const IdleStatus is = idle_status();
        st.idle_timeout_sec = is.idle_timeout_sec;
        st.idle_seconds = is.idle_seconds;
        const MetricsSnapshot ms = get_metrics();
        st.active_slots = ms.active_slots;
        st.queued = ms.queued;
        st.tok_s = ms.tok_s;
        return {std::move(st)};
    }

    // Execute one chat completion request. Calls `on_chunk` for each generated piece and
    // once with `is_final = true` at completion. Poll `client_disconnected.load()` to abort
    // generation immediately when a streaming client closes its connection.
    virtual void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) = 0;

    // Execute one raw text completion request (POST /v1/completions).
    // Default implementation wraps the prompt into a non-thinking chat request so mocks keep working.
    virtual void run_completion(
        const CompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) {
        ChatCompletionRequest creq;
        creq.request_id = req.request_id;
        creq.model = req.model;
        creq.stream = req.stream;
        creq.stream_include_usage = req.stream_include_usage;
        creq.max_tokens = req.max_tokens;
        creq.sampling = req.sampling;
        creq.has_seed = req.has_seed;
        creq.stop = req.stop;
        creq.enable_thinking = false;
        creq.effective_reasoning_effort = "off";
        creq.raw_body = req.raw_body;
        creq.poll_disconnected = req.poll_disconnected;
        JsonValue msg = JsonValue::object();
        msg.set("role", JsonValue("user"));
        msg.set("content", JsonValue(req.prompt));
        creq.messages.push_back(std::move(msg));
        run_chat_completion(creq, on_chunk, client_disconnected);
    }
};

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;                              // 0 = bind ephemeral OS port
    uint32_t num_threads = 8;                          // worker thread pool size
    size_t max_body_bytes = 64ull * 1024ull * 1024ull; // 64 MiB (base64 images + 1M-token prompts)
    size_t max_header_bytes = 64ull * 1024ull;         // 64 KiB
    int keep_alive_timeout_ms = 5000;                  // idle timeout between keep-alive requests
    int read_timeout_ms = 30000;                       // total header+body deadline while reading an active request
    int write_timeout_ms = 5000;                       // send progress stall timeout
    int listen_backlog = 128;
    size_t max_pending_connections = 256;              // cap on queued accepted sockets
    bool allow_local_file_images = false;              // LFI protection: disable file:// and /path over HTTP by default
    size_t max_local_image_bytes = 32ull * 1024ull * 1024ull; // 32 MiB cap for local image files
    std::string api_key;                               // Optional Bearer token; empty disables auth
    std::vector<std::string> cors_allowed_origins = {"*"}; // Empty = disable CORS; {"*"} = wildcard; or explicit list
    bool strict_model_validation = false;              // Return 404 when requested model is not registered
    bool access_log = false;                           // Emit structured access log entries via hm::Logger
};

// Native C++20 multi-threaded POSIX TCP HTTP/1.1 + SSE OpenAI-compatible server.
class HttpServer {
public:
    HttpServer(std::shared_ptr<InferenceBackend> backend, HttpServerConfig cfg = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind socket, spawn worker pool & accept thread, and return immediately.
    // Throws std::runtime_error on bind/listen failure.
    void start();

    // Start (if not already running) and block until stop() is called.
    void serve_forever();

    // Gracefully stop accept loop, wake idle connections, drain/join workers, and close all fds.
    void stop();

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    const HttpServerConfig& config() const noexcept { return cfg_; }

    // Parse & validate an OpenAI POST /v1/chat/completions JSON body (also exposed for testing).
    static ChatCompletionRequest parse_chat_completion_request(
        const JsonValue& body,
        const std::string& default_model_id,
        bool allow_local_files = true,
        size_t max_local_image_bytes = 32ull * 1024ull * 1024ull
    );

    // Parse & validate an OpenAI POST /v1/completions JSON body (also exposed for testing).
    static CompletionRequest parse_completion_request(
        const JsonValue& body,
        const std::string& default_model_id
    );

private:
    struct HttpRequest {
        std::string method;
        std::string target; // raw path + optional query
        std::string path;
        std::string query;
        std::string version;
        std::vector<std::pair<std::string, std::string>> headers; // lowercased header names
        std::string body;

        std::optional<std::string_view> header(std::string_view lower_name) const noexcept;
    };

    void accept_loop();
    void worker_loop();
    void handle_connection(int client_fd);
    bool read_http_request(int client_fd, std::string& read_buf, HttpRequest& out_req,
                           int& out_error_status, std::string& out_error_msg, bool first_request);
    bool handle_request(int client_fd, const HttpRequest& req, bool keep_alive);

    bool handle_health(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_lifecycle(int client_fd, const HttpRequest& req, bool keep_alive, bool wake);
    bool handle_models(int client_fd, const HttpRequest& req, std::string_view model_subpath, bool keep_alive);
    bool handle_metrics(int client_fd, const HttpRequest& req, std::string_view query, bool keep_alive);
    bool handle_chat_completions(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_completions(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_anthropic_messages(int client_fd, const HttpRequest& req, bool keep_alive);
    bool handle_decide(int client_fd, const HttpRequest& req, bool keep_alive);

    bool check_auth(const HttpRequest& req) const;
    std::string build_cors_headers(const HttpRequest& req) const;

    bool send_response(int client_fd, int status, std::string_view status_text,
                       std::string_view content_type, std::string_view body, bool keep_alive,
                       std::string_view extra_headers = {});
    bool send_openai_error(int client_fd, int status, std::string_view message,
                           std::string_view error_type, bool keep_alive,
                           std::string_view extra_headers = {},
                           std::string_view error_code = {});
    bool send_anthropic_error(int client_fd, int status, std::string_view error_type,
                              std::string_view message, bool keep_alive,
                              std::string_view extra_headers = {});
    bool send_all(int client_fd, const char* data, size_t len, std::atomic<bool>* disconnected = nullptr);
    bool send_chunked(int client_fd, std::string_view payload, std::atomic<bool>* disconnected = nullptr);
    int poll_read_or_wakeup(int fd, int timeout_ms);

    std::shared_ptr<InferenceBackend> backend_;
    HttpServerConfig cfg_;
    JevRunner jev_runner_{kJevDefaultPriorCacheCapacity};

    std::vector<int> listen_fds_;
    int wakeup_pipe_[2] = {-1, -1};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<uint32_t> active_workers_{0};

    std::chrono::steady_clock::time_point start_time_;
    int64_t created_epoch_ = 0;

    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_completion_tokens_{0};
    std::atomic<uint64_t> http_errors_4xx_{0};
    std::atomic<uint64_t> http_errors_5xx_{0};

    std::mutex lifecycle_mu_;
    std::mutex state_mu_;
    std::condition_variable state_cv_;
    bool accept_exited_ = true;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<int> pending_fds_;

    std::thread accept_thread_;
    std::vector<std::thread> workers_;
};

} // namespace hm
