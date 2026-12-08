#pragma once

#include "hm/chat_template.hpp"
#include "hm/http_server.hpp"
#include "hm/json.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hm {

// Generate a unique Anthropic message ID ("msg_<hex>").
std::string generate_anthropic_message_id();

// Map an OpenAI / HeavyMetal finish_reason ("stop", "length", "tool_calls", "stop_sequence", "")
// to an Anthropic stop_reason ("end_turn", "max_tokens", "tool_use", "stop_sequence").
std::string map_finish_reason_to_anthropic(
    std::string_view finish_reason,
    bool has_tool_calls = false
);

// Parsed Anthropic POST /v1/messages request.
struct AnthropicRequest {
    std::string request_id;                       // e.g. "msg_<hex>"
    std::string model;
    uint32_t max_tokens = 4096;
    bool has_max_tokens = false;

    std::string system_text;                      // Flattened text from string or text-block array
    std::vector<JsonValue> system_blocks;         // Preserved system blocks when provided
    std::vector<JsonValue> messages;              // Original Anthropic messages array
    std::vector<JsonValue> tools;                 // Original Anthropic tool specs
    JsonValue tool_choice;                        // Original Anthropic tool_choice object or null
    bool disable_parallel_tool_use = false;

    // Thinking controls mapped from Anthropic `thinking: {"type":"enabled","budget_tokens":N}` / `{"type":"disabled"}`
    std::optional<bool> enable_thinking;
    std::optional<uint32_t> max_thinking_tokens;

    // Optional sampling overrides
    std::optional<float> temperature;
    std::optional<float> top_p;
    std::optional<int32_t> top_k;
    std::vector<std::string> stop_sequences;

    bool stream = false;
    JsonValue metadata;                           // Optional metadata object (e.g. {"user_id": "..."})

    // True whenever any top-level, system, message content, tool_result, or tool block
    // carries a non-null `"cache_control"` field so the server can pin its prefix in PrefixCache.
    bool has_cache_control = false;
    uint32_t cache_control_count = 0;

    JsonValue raw_body;                           // Original parsed JSON request body
};

// Parse and validate an Anthropic POST /v1/messages JSON body.
// Throws std::invalid_argument on malformed/invalid fields.
AnthropicRequest parse_anthropic_messages_request(
    const JsonValue& body,
    const std::string& default_model_id = ""
);

// Translate a parsed AnthropicRequest into a ChatCompletionRequest suitable for
// Qwen4ChatRenderer / BailingChatRenderer / InferenceBackend::run_chat_completion().
// Converts system blocks, multimodal base64/URL images, assistant thinking + tool_use,
// user tool_result -> role:"tool", Anthropic tools -> OpenAI function tools,
// tool_choice, thinking budget, and sampling parameters.
ChatCompletionRequest anthropic_to_chat_completion_request(
    const AnthropicRequest& areq,
    bool allow_local_files = false,
    size_t max_local_image_bytes = 32ull * 1024ull * 1024ull
);

// Build a complete non-streaming Anthropic Messages API response JSON object:
//   {"id":"msg_...","type":"message","role":"assistant","content":[...],
//    "model":"...","stop_reason":"...","stop_sequence":null,"usage":{...}}
JsonValue build_anthropic_message_response(
    const std::string& message_id,
    const std::string& model,
    std::string_view reasoning_content,
    std::string_view content_text,
    const std::vector<ToolCall>& tool_calls,
    std::string_view finish_reason,
    const UsageStats& usage,
    const std::optional<std::string>& stop_sequence = std::nullopt
);

JsonValue build_anthropic_message_response(
    const std::string& message_id,
    const std::string& model,
    const ParsedAssistantMessage& parsed,
    std::string_view finish_reason,
    const UsageStats& usage,
    const std::optional<std::string>& stop_sequence = std::nullopt
);

// Build an Anthropic-formatted error response JSON object:
//   {"type":"error","error":{"type":"<error_type>","message":"<message>"}}
JsonValue build_anthropic_error_response(
    std::string_view error_type,
    std::string_view message
);

// Stateful SSE event emitter converting incremental StreamDelta chunks into exact
// Anthropic Messages API SSE frames:
//   event: message_start
//   event: content_block_start   (thinking / text / tool_use)
//   event: content_block_delta   (thinking_delta / text_delta / input_json_delta)
//   event: content_block_stop
//   event: message_delta
//   event: message_stop
class AnthropicSseFormatter {
public:
    AnthropicSseFormatter(
        std::string message_id,
        std::string model,
        uint32_t initial_input_tokens = 0,
        uint32_t initial_cache_read_tokens = 0
    );

    // Optional: set prompt/cache usage before start() or first feed_delta().
    void set_input_usage(uint32_t input_tokens, uint32_t cache_read_input_tokens = 0) noexcept;

    // Emit `event: message_start` once. Safe to call explicitly or lazily via feed_delta()/finish().
    std::string start();

    // Emit SSE event frames corresponding to one StreamDelta from Qwen4StreamParser.
    std::string feed_delta(const StreamDelta& delta);

    // Close any open content block and emit `message_delta` + `message_stop`.
    // Calling finish() more than once returns an empty string.
    std::string finish(
        std::string_view finish_reason,
        const UsageStats& usage,
        const std::optional<std::string>& stop_sequence = std::nullopt
    );

    // Format a mid-stream Anthropic SSE error event.
    static std::string format_error_event(std::string_view error_type, std::string_view message);

    // Format an Anthropic SSE ping keep-alive event.
    static std::string format_ping_event();

    bool started() const noexcept { return started_; }
    bool finished() const noexcept { return finished_; }
    bool has_tool_calls() const noexcept { return has_tool_calls_; }
    int32_t next_block_index() const noexcept { return next_block_index_; }
    const std::string& message_id() const noexcept { return message_id_; }
    const std::string& model() const noexcept { return model_; }

private:
    enum class ActiveBlock : uint8_t {
        None = 0,
        Thinking = 1,
        Text = 2,
    };

    static void append_sse_event(std::string& out, std::string_view event_name, const JsonValue& payload);
    void ensure_started(std::string& out);
    void close_active_block(std::string& out);
    void open_thinking_block(std::string& out);
    void open_text_block(std::string& out);

    std::string message_id_;
    std::string model_;
    uint32_t initial_input_tokens_ = 0;
    uint32_t initial_cache_read_tokens_ = 0;

    bool started_ = false;
    bool finished_ = false;
    bool has_tool_calls_ = false;
    ActiveBlock active_block_ = ActiveBlock::None;
    int32_t active_block_index_ = -1;
    int32_t next_block_index_ = 0;
    int32_t generated_tool_seq_ = 0;
};

} // namespace hm
