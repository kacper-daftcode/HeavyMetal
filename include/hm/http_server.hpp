#pragma once

#include "hm/chat_template.hpp"
#include "hm/json.hpp"
#include "hm/sampler.hpp"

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

// Parsed OpenAI POST /v1/chat/completions request.
struct ChatCompletionRequest {
    std::string request_id;                       // e.g. "chatcmpl-<hex>"
    std::string model;
    std::vector<JsonValue> messages;
    std::vector<JsonValue> tools;
    JsonValue tool_choice;                        // null, string, or object
    bool stream = false;
    bool stream_include_usage = false;

    std::optional<uint32_t> max_tokens;           // populated from max_completion_tokens or max_tokens
    SamplingParams sampling;                      // temperature, top_p, top_k, presence_penalty, seed, max_tokens
    bool has_seed = false;
    std::vector<std::string> stop;

    std::optional<bool> enable_thinking;          // from chat_template_kwargs or top-level
    std::optional<std::string> reasoning_effort;  // "xhigh" | "high" | "low" | "off"
    bool preserve_thinking = true;
    std::string effective_reasoning_effort = "high";

    JsonValue raw_body;                           // original parsed JSON body

    // Optional non-blocking socket-liveness probe provided by HttpServer so
    // backends can detect client disconnect even during prefill or buffering.
    std::function<bool()> poll_disconnected;

    bool allow_local_file_images = false;
    size_t max_local_image_bytes = 32ull * 1024ull * 1024ull;

    // Build a ChatTemplateRequest ready for Qwen4ChatRenderer::render_tokens().
    ChatTemplateRequest to_chat_template_request(bool add_generation_prompt = true) const {
        ChatTemplateRequest r;
        r.messages = messages;
        r.tools = tools;
        r.add_generation_prompt = add_generation_prompt;
        r.enable_thinking = enable_thinking;
        r.reasoning_effort = reasoning_effort;
        r.preserve_thinking = preserve_thinking;
        r.allow_local_file_images = allow_local_file_images;
        r.max_local_image_bytes = max_local_image_bytes;
        return r;
    }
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
    virtual MetricsSnapshot get_metrics() = 0;

    // Optional lifecycle hook: unload model & GPU buffers if idle (returns true if unloaded or already idle).
    virtual bool unload_if_idle() { return false; }
    virtual bool is_loaded() const noexcept { return true; }

    // Execute one chat completion request. Calls `on_chunk` for each generated piece and
    // once with `is_final = true` at completion. Poll `client_disconnected.load()` to abort
    // generation immediately when a streaming client closes its connection.
    virtual void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) = 0;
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

    bool handle_health(int client_fd, bool keep_alive);
    bool handle_models(int client_fd, std::string_view model_subpath, bool keep_alive);
    bool handle_metrics(int client_fd, std::string_view query, bool keep_alive);
    bool handle_chat_completions(int client_fd, const HttpRequest& req, bool keep_alive);

    bool send_response(int client_fd, int status, std::string_view status_text,
                       std::string_view content_type, std::string_view body, bool keep_alive);
    bool send_openai_error(int client_fd, int status, std::string_view message,
                           std::string_view error_type, bool keep_alive);
    bool send_all(int client_fd, const char* data, size_t len, std::atomic<bool>* disconnected = nullptr);
    bool send_chunked(int client_fd, std::string_view payload, std::atomic<bool>* disconnected = nullptr);
    int poll_read_or_wakeup(int fd, int timeout_ms);

    std::shared_ptr<InferenceBackend> backend_;
    HttpServerConfig cfg_;

    int listen_fd_ = -1;
    int wakeup_pipe_[2] = {-1, -1};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stopping_{false};

    std::chrono::steady_clock::time_point start_time_;
    int64_t created_epoch_ = 0;

    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_completion_tokens_{0};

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
