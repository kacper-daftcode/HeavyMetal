#include "hm/anthropic_api.hpp"
#include "hm/chat_template.hpp"
#include "hm/json.hpp"
#include "hm/sampler.hpp"
#include "hm/structured_output.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "] " #cond << "\n";            \
            ++g_tests_failed;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define CHECK_THROWS(expr)                                                                         \
    do {                                                                                           \
        bool threw = false;                                                                        \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const std::invalid_argument&) {                                                   \
            threw = true;                                                                          \
        }                                                                                          \
        if (!threw) {                                                                              \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__                                   \
                      << "] expected std::invalid_argument from: " #expr << "\n";                  \
            ++g_tests_failed;                                                                      \
            return;                                                                                \
        }                                                                                          \
    } while (0)

struct SseEvent {
    std::string event;
    hm::JsonValue data;
};

std::vector<SseEvent> parse_sse_frames(std::string_view sse) {
    std::vector<SseEvent> out;
    size_t pos = 0;
    while (pos < sse.size()) {
        size_t sep = sse.find("\n\n", pos);
        if (sep == std::string_view::npos) sep = sse.size();
        std::string_view block = sse.substr(pos, sep - pos);
        pos = (sep < sse.size()) ? sep + 2 : sse.size();
        if (block.empty()) continue;

        SseEvent ev;
        std::string data_str;
        size_t lpos = 0;
        while (lpos < block.size()) {
            size_t nl = block.find('\n', lpos);
            if (nl == std::string_view::npos) nl = block.size();
            std::string_view line = block.substr(lpos, nl - lpos);
            lpos = (nl < block.size()) ? nl + 1 : block.size();
            if (line.starts_with("event: ")) {
                ev.event = std::string(line.substr(7));
            } else if (line.starts_with("data: ")) {
                if (!data_str.empty()) data_str += "\n";
                data_str += std::string(line.substr(6));
            }
        }
        if (!data_str.empty()) {
            ev.data = hm::JsonValue::parse(data_str);
            out.push_back(std::move(ev));
        }
    }
    return out;
}

void run_test(const char* name, void (*fn)()) {
    ++g_tests_run;
    const int before = g_tests_failed;
    try {
        fn();
    } catch (const std::exception& e) {
        std::cerr << "FAIL [" << name << "] uncaught exception: " << e.what() << "\n";
        ++g_tests_failed;
    }
    if (g_tests_failed == before) {
        std::cout << "PASS: " << name << "\n";
    } else {
        std::cerr << "FAILED: " << name << "\n";
    }
}

// ============================================================================
// Part A: Anthropic Messages API Tests
// ============================================================================

void test_anthropic_basic_parse_and_translate() {
    hm::JsonValue body = hm::JsonValue::parse(R"({
        "model": "qwen4-35b-a3b",
        "max_tokens": 1024,
        "system": "You are a concise assistant.",
        "messages": [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": [{"type": "text", "text": "2+2?"}]}
        ],
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 40,
        "stop_sequences": ["DONE", "\n\nHuman:"],
        "stream": true,
        "metadata": {"user_id": "u_42"}
    })");

    hm::AnthropicRequest areq = hm::parse_anthropic_messages_request(body, "default-model");
    CHECK(areq.request_id.starts_with("msg_"));
    CHECK(areq.model == "qwen4-35b-a3b");
    CHECK(areq.max_tokens == 1024u);
    CHECK(areq.has_max_tokens);
    CHECK(areq.system_text == "You are a concise assistant.");
    CHECK(!areq.has_cache_control);
    CHECK(areq.cache_control_count == 0u);
    CHECK(areq.stream);
    CHECK(areq.temperature.has_value() && std::fabs(*areq.temperature - 0.4f) < 1e-5f);
    CHECK(areq.top_p.has_value() && std::fabs(*areq.top_p - 0.9f) < 1e-5f);
    CHECK(areq.top_k.has_value() && *areq.top_k == 40);
    CHECK(areq.stop_sequences.size() == 2);
    CHECK(areq.stop_sequences[0] == "DONE");
    CHECK(areq.stop_sequences[1] == "\n\nHuman:");
    CHECK(areq.metadata.is_object());
    CHECK(areq.metadata.at("user_id").as_string() == "u_42");

    hm::ChatCompletionRequest creq = hm::anthropic_to_chat_completion_request(areq);
    CHECK(creq.request_id == areq.request_id);
    CHECK(creq.model == "qwen4-35b-a3b");
    CHECK(creq.stream);
    CHECK(creq.stream_include_usage);
    CHECK(creq.max_tokens.has_value() && *creq.max_tokens == 1024u);
    CHECK(creq.sampling.max_tokens == 1024u);
    CHECK(std::fabs(creq.sampling.temperature - 0.4f) < 1e-5f);
    CHECK(std::fabs(creq.sampling.top_p - 0.9f) < 1e-5f);
    CHECK(creq.sampling.top_k == 40);
    CHECK(creq.stop.size() == 2);
    // System message prepended + 3 conversation messages = 4
    CHECK(creq.messages.size() == 4);
    CHECK(creq.messages[0].at("role").as_string() == "system");
    CHECK(creq.messages[0].at("content").as_string() == "You are a concise assistant.");
    CHECK(creq.messages[1].at("role").as_string() == "user");
    CHECK(creq.messages[1].at("content").as_string() == "Hello!");
    CHECK(creq.messages[2].at("role").as_string() == "assistant");
    CHECK(creq.messages[2].at("content").as_string() == "Hi there!");
    CHECK(creq.messages[3].at("role").as_string() == "user");
    CHECK(creq.messages[3].at("content").as_string() == "2+2?");
}

void test_anthropic_system_blocks_and_cache_control() {
    hm::JsonValue body = hm::JsonValue::parse(R"({
        "max_tokens": 512,
        "system": [
            {"type": "text", "text": "Part 1"},
            {"type": "text", "text": "Part 2", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                "cache_control": {"type": "ephemeral"}
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect main.cpp", "cache_control": {"type": "ephemeral"}}
                ]
            }
        ]
    })");

    hm::AnthropicRequest areq = hm::parse_anthropic_messages_request(body, "fallback-model");
    CHECK(areq.model == "fallback-model");
    CHECK(areq.system_text == "Part 1\n\nPart 2");
    CHECK(areq.system_blocks.size() == 2);
    CHECK(areq.has_cache_control);
    CHECK(areq.cache_control_count == 3u);

    hm::ChatCompletionRequest creq = hm::anthropic_to_chat_completion_request(areq);
    CHECK(creq.tools.size() == 1);
    CHECK(creq.tools[0].at("type").as_string() == "function");
    CHECK(creq.tools[0].at("function").at("name").as_string() == "read_file");
    CHECK(creq.tools[0].at("function").at("description").as_string() == "Read a file");
    CHECK(creq.tools[0].at("function").at("parameters").at("type").as_string() == "object");
}

void test_anthropic_images_and_local_policy() {
    // Base64 "Hello" -> "SGVsbG8="
    hm::JsonValue body = hm::JsonValue::parse(R"({
        "model": "qwen4-vl",
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe:"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "SGVsbG8="
                        }
                    }
                ]
            }
        ]
    })");

    hm::AnthropicRequest areq = hm::parse_anthropic_messages_request(body);
    hm::ChatCompletionRequest creq = hm::anthropic_to_chat_completion_request(areq, false);
    CHECK(creq.messages.size() == 1);
    const auto& parts = creq.messages[0].at("content").as_array();
    CHECK(parts.size() == 2);
    CHECK(parts[0].at("type").as_string() == "text");
    CHECK(parts[1].at("type").as_string() == "image_url");
    CHECK(parts[1].at("image_url").at("url").as_string() == "data:image/png;base64,SGVsbG8=");

    // End-to-end check with Qwen4ChatRenderer image extraction!
    std::vector<hm::ExtractedImage> imgs;
    std::string rendered = hm::Qwen4ChatRenderer::render_string(creq.to_chat_template_request(), &imgs);
    CHECK(imgs.size() == 1);
    CHECK(imgs[0].mime_type == "image/png");
    CHECK(std::string(imgs[0].bytes.begin(), imgs[0].bytes.end()) == "Hello");
    CHECK(rendered.find("<|vision_start|><|image_pad|><|vision_end|>") != std::string::npos);

    // Local file URL blocked when allow_local_files == false
    hm::JsonValue local_body = hm::JsonValue::parse(R"({
        "model": "qwen4-vl",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "file:///etc/passwd"}}
                ]
            }
        ]
    })");
    hm::AnthropicRequest local_req = hm::parse_anthropic_messages_request(local_body);
    CHECK_THROWS(hm::anthropic_to_chat_completion_request(local_req, false));
}

void test_anthropic_tools_thinking_and_multiturn() {
    hm::JsonValue body = hm::JsonValue::parse(R"({
        "model": "qwen4-35b-a3b",
        "max_tokens": 2048,
        "thinking": {"type": "enabled", "budget_tokens": 512},
        "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "Weather in Warsaw?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Need to call get_weather for Warsaw."},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "Checking..."},
                    {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Warsaw"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [
                            {"type": "text", "text": "{\"temp_c\": 21}", "cache_control": {"type": "ephemeral"}}
                        ]
                    },
                    {"type": "text", "text": "Give me the answer in Fahrenheit too."}
                ]
            }
        ]
    })");

    hm::AnthropicRequest areq = hm::parse_anthropic_messages_request(body);
    CHECK(areq.enable_thinking.has_value() && *areq.enable_thinking == true);
    CHECK(areq.max_thinking_tokens.has_value() && *areq.max_thinking_tokens == 512u);
    CHECK(areq.disable_parallel_tool_use);
    CHECK(areq.has_cache_control);

    hm::ChatCompletionRequest creq = hm::anthropic_to_chat_completion_request(areq);
    CHECK(creq.enable_thinking.has_value() && *creq.enable_thinking == true);
    CHECK(creq.max_thinking_tokens.has_value() && *creq.max_thinking_tokens == 512u);
    CHECK(creq.effective_reasoning_effort == "high");
    CHECK(creq.tool_choice.is_object());
    CHECK(creq.tool_choice.at("type").as_string() == "function");
    CHECK(creq.tool_choice.at("function").at("name").as_string() == "get_weather");

    // Messages: user, assistant(reasoning+content+tool_calls), tool(tool_call_id=toolu_01), user(followup)
    CHECK(creq.messages.size() == 4);
    CHECK(creq.messages[1].at("role").as_string() == "assistant");
    CHECK(creq.messages[1].at("reasoning_content").as_string() == "Need to call get_weather for Warsaw.");
    CHECK(creq.messages[1].at("content").as_string() == "Checking...");
    const auto& tcs = creq.messages[1].at("tool_calls").as_array();
    CHECK(tcs.size() == 1);
    CHECK(tcs[0].at("id").as_string() == "toolu_01");
    CHECK(tcs[0].at("function").at("name").as_string() == "get_weather");
    CHECK(tcs[0].at("function").at("arguments").as_string() == R"({"city":"Warsaw"})");

    CHECK(creq.messages[2].at("role").as_string() == "tool");
    CHECK(creq.messages[2].at("tool_call_id").as_string() == "toolu_01");
    CHECK(creq.messages[2].at("content").as_string() == R"({"temp_c": 21})");

    CHECK(creq.messages[3].at("role").as_string() == "user");
    CHECK(creq.messages[3].at("content").as_string() == "Give me the answer in Fahrenheit too.");

    // Verify both Qwen4 and Bailing renderers accept the translated request cleanly!
    std::string qwen_prompt = hm::Qwen4ChatRenderer::render_string(creq.to_chat_template_request());
    CHECK(qwen_prompt.find("<function=get_weather>") != std::string::npos);
    CHECK(qwen_prompt.find("<|im_start|>tool\n") != std::string::npos);

    std::string bailing_prompt = hm::BailingChatRenderer::render_string(creq.to_chat_template_request());
    CHECK(bailing_prompt.find("<tool_call>get_weather\n") != std::string::npos);
    CHECK(bailing_prompt.find("<role>OBSERVATION</role>") != std::string::npos);

    // Verify thinking: disabled & tool_choice: any / none / auto
    hm::JsonValue disabled_body = hm::JsonValue::parse(R"({
        "model": "qwen4",
        "max_tokens": 100,
        "thinking": {"type": "disabled"},
        "tools": [{"name": "get_weather"}],
        "tool_choice": {"type": "any"},
        "messages": [{"role": "user", "content": "hi"}]
    })");
    auto areq2 = hm::parse_anthropic_messages_request(disabled_body);
    auto creq2 = hm::anthropic_to_chat_completion_request(areq2);
    CHECK(creq2.enable_thinking.has_value() && *creq2.enable_thinking == false);
    CHECK(creq2.effective_reasoning_effort == "off");
    CHECK(creq2.tool_choice.is_string() && creq2.tool_choice.as_string() == "required");
}

void test_anthropic_validation_errors() {
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"tools":[],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"tools":[],"tool_choice":{"type":"tool","name":"x"},"messages":[{"role":"user","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"([])"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"messages":[]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"messages":[{"role":"system","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"max_tokens":0,"messages":[{"role":"user","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"tool_choice":{"type":"tool"},"messages":[{"role":"user","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"thinking":{"type":"bogus"},"messages":[{"role":"user","content":"x"}]})"), "m"));
    CHECK_THROWS(hm::parse_anthropic_messages_request(hm::JsonValue::parse(R"({"tools":[{"description":"no name"}],"messages":[{"role":"user","content":"x"}]})"), "m"));
}

void test_anthropic_non_streaming_response_builder() {
    hm::ToolCall tc;
    tc.id = "toolu_abc";
    tc.index = 0;
    tc.name = "search";
    tc.arguments_json = R"({"query": "HeavyMetal", "limit": 5})";

    hm::UsageStats u{};
    u.prompt_tokens = 120;
    u.completion_tokens = 45;
    u.cached_tokens = 96;

    hm::JsonValue resp = hm::build_anthropic_message_response(
        "msg_deadbeef", "qwen4-35b-a3b",
        "Let me search for that.",
        "Searching now.",
        {tc},
        "tool_calls",
        u
    );

    CHECK(resp.at("id").as_string() == "msg_deadbeef");
    CHECK(resp.at("type").as_string() == "message");
    CHECK(resp.at("role").as_string() == "assistant");
    CHECK(resp.at("model").as_string() == "qwen4-35b-a3b");
    CHECK(resp.at("stop_reason").as_string() == "tool_use");
    CHECK(resp.at("stop_sequence").is_null());

    const auto& content = resp.at("content").as_array();
    CHECK(content.size() == 3);
    CHECK(content[0].at("type").as_string() == "thinking");
    CHECK(content[0].at("thinking").as_string() == "Let me search for that.");
    CHECK(content[1].at("type").as_string() == "text");
    CHECK(content[1].at("text").as_string() == "Searching now.");
    CHECK(content[2].at("type").as_string() == "tool_use");
    CHECK(content[2].at("id").as_string() == "toolu_abc");
    CHECK(content[2].at("name").as_string() == "search");
    CHECK(content[2].at("input").is_object());
    CHECK(content[2].at("input").at("query").as_string() == "HeavyMetal");
    CHECK(content[2].at("input").at("limit").as_int() == 5);

    const auto& usage = resp.at("usage");
    CHECK(usage.at("input_tokens").as_int() == 120);
    CHECK(usage.at("output_tokens").as_int() == 45);
    CHECK(usage.at("cache_read_input_tokens").as_int() == 96);

    // Stop reason mappings
    CHECK(hm::map_finish_reason_to_anthropic("stop", false) == "end_turn");
    CHECK(hm::map_finish_reason_to_anthropic("length", false) == "max_tokens");
    CHECK(hm::map_finish_reason_to_anthropic("tool_calls", true) == "tool_use");
    CHECK(hm::map_finish_reason_to_anthropic("stop", true) == "tool_use");
    CHECK(hm::map_finish_reason_to_anthropic("stop_sequence", false) == "stop_sequence");
}

void test_anthropic_sse_formatter_full_stream() {
    hm::StreamParserConfig pcfg;
    pcfg.start_in_thinking = true;
    pcfg.call_id_prefix = "toolu_";
    hm::Qwen4StreamParser parser(pcfg);

    hm::AnthropicSseFormatter fmt("msg_stream1", "qwen4-35b-a3b", 200, 128);

    const std::string raw =
        "Plan step 1. Plan step 2.</think>"
        "I'll check the weather."
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";

    std::string wire;
    // Feed in awkward 7-byte chunks to stress tag & block transitions
    for (size_t i = 0; i < raw.size(); i += 7) {
        hm::StreamDelta d = parser.feed(std::string_view(raw).substr(i, std::min<size_t>(7, raw.size() - i)));
        wire += fmt.feed_delta(d);
    }
    wire += fmt.feed_delta(parser.finish());

    hm::UsageStats u{};
    u.prompt_tokens = 200;
    u.completion_tokens = 38;
    u.cached_tokens = 128;
    wire += fmt.finish("stop", u);
    // Calling finish() twice must be a no-op
    CHECK(fmt.finish("stop", u).empty());

    auto events = parse_sse_frames(wire);
    CHECK(events.size() >= 10);

    // First event: message_start
    CHECK(events[0].event == "message_start");
    CHECK(events[0].data.at("type").as_string() == "message_start");
    CHECK(events[0].data.at("message").at("id").as_string() == "msg_stream1");
    CHECK(events[0].data.at("message").at("usage").at("input_tokens").as_int() == 200);
    CHECK(events[0].data.at("message").at("usage").at("cache_read_input_tokens").as_int() == 128);

    // Reassemble content blocks from SSE stream to verify exact protocol compliance
    std::string acc_thinking;
    std::string acc_text;
    std::string tool_name;
    std::string tool_id;
    std::string acc_tool_json;
    int block_starts = 0;
    int block_stops = 0;
    int32_t open_index = -1;

    for (const auto& ev : events) {
        if (ev.event == "content_block_start") {
            CHECK(open_index == -1); // Previous block MUST have been stopped!
            open_index = static_cast<int32_t>(ev.data.at("index").as_int());
            CHECK(open_index == block_starts);
            ++block_starts;
            const auto& cb = ev.data.at("content_block");
            if (cb.at("type").as_string() == "tool_use") {
                tool_id = cb.at("id").as_string();
                tool_name = cb.at("name").as_string();
            }
        } else if (ev.event == "content_block_delta") {
            CHECK(open_index == static_cast<int32_t>(ev.data.at("index").as_int()));
            const auto& d = ev.data.at("delta");
            const std::string& dt = d.at("type").as_string();
            if (dt == "thinking_delta") acc_thinking += d.at("thinking").as_string();
            else if (dt == "text_delta") acc_text += d.at("text").as_string();
            else if (dt == "input_json_delta") acc_tool_json += d.at("partial_json").as_string();
            else CHECK(false);
        } else if (ev.event == "content_block_stop") {
            CHECK(open_index == static_cast<int32_t>(ev.data.at("index").as_int()));
            open_index = -1;
            ++block_stops;
        }
    }

    CHECK(open_index == -1);
    CHECK(block_starts == 3);
    CHECK(block_stops == 3);
    CHECK(acc_thinking == "Plan step 1. Plan step 2.");
    CHECK(acc_text == "I'll check the weather.");
    CHECK(tool_id == "toolu_0");
    CHECK(tool_name == "get_weather");
    hm::JsonValue parsed_tool_args = hm::JsonValue::parse(acc_tool_json);
    CHECK(parsed_tool_args.at("city").as_string() == "Tokyo");

    // Final two events: message_delta + message_stop
    const auto& last_delta = events[events.size() - 2];
    const auto& last_stop = events[events.size() - 1];
    CHECK(last_delta.event == "message_delta");
    CHECK(last_delta.data.at("delta").at("stop_reason").as_string() == "tool_use");
    CHECK(last_delta.data.at("usage").at("output_tokens").as_int() == 38);
    CHECK(last_stop.event == "message_stop");
    CHECK(last_stop.data.at("type").as_string() == "message_stop");

    // Error & ping helpers
    auto err_ev = parse_sse_frames(hm::AnthropicSseFormatter::format_error_event("api_error", "boom"));
    CHECK(err_ev.size() == 1);
    CHECK(err_ev[0].event == "error");
    CHECK(err_ev[0].data.at("error").at("message").as_string() == "boom");

    auto ping_ev = parse_sse_frames(hm::AnthropicSseFormatter::format_ping_event());
    CHECK(ping_ev.size() == 1 && ping_ev[0].event == "ping");
}

// ============================================================================
// Part B: Structured Outputs & tool_choice Tests
// ============================================================================

void test_parse_response_format_and_tool_choice() {
    auto rf_null = hm::parse_response_format(hm::JsonValue(nullptr));
    CHECK(rf_null.type == hm::ResponseFormatType::Text && !rf_null.active());

    auto rf_text = hm::parse_response_format(hm::JsonValue::parse(R"({"type":"text"})"));
    CHECK(rf_text.type == hm::ResponseFormatType::Text);

    auto rf_obj = hm::parse_response_format(hm::JsonValue::parse(R"({"type":"json_object"})"));
    CHECK(rf_obj.type == hm::ResponseFormatType::JsonObject && rf_obj.active());

    auto rf_schema = hm::parse_response_format(hm::JsonValue::parse(R"({
        "type": "json_schema",
        "json_schema": {
            "name": "person",
            "strict": true,
            "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        }
    })"));
    CHECK(rf_schema.type == hm::ResponseFormatType::JsonSchema);
    CHECK(rf_schema.schema_name == "person");
    CHECK(rf_schema.strict);

    CHECK_THROWS(hm::parse_response_format(hm::JsonValue::parse(R"({"type":"xml"})")));
    CHECK_THROWS(hm::parse_response_format(hm::JsonValue::parse(R"({"type":"json_schema"})")));

    std::vector<hm::JsonValue> tools = {
        hm::JsonValue::parse(R"({"type":"function","function":{"name":"get_weather"}})")
    };
    CHECK(hm::parse_tool_choice(hm::JsonValue("auto"), &tools).mode == hm::ToolChoiceMode::Auto);
    CHECK(hm::parse_tool_choice(hm::JsonValue("none"), &tools).mode == hm::ToolChoiceMode::None);
    CHECK(hm::parse_tool_choice(hm::JsonValue("required"), &tools).mode == hm::ToolChoiceMode::Required);

    auto tc_fn = hm::parse_tool_choice(
        hm::JsonValue::parse(R"({"type":"function","function":{"name":"get_weather"}})"),
        &tools);
    CHECK(tc_fn.mode == hm::ToolChoiceMode::ForcedFunction);
    CHECK(tc_fn.forced_function_name == "get_weather");

    // Unknown function rejected when tools list provided
    CHECK_THROWS(hm::parse_tool_choice(
        hm::JsonValue::parse(R"({"type":"function","function":{"name":"nonexistent"}})"),
        &tools));
    std::vector<hm::JsonValue> empty_tools;
    CHECK_THROWS(hm::parse_tool_choice(hm::JsonValue("required"), &empty_tools));
}

void test_json_object_constraint_grammar() {
    auto c = hm::JsonSchemaConstraint::json_object();

    CHECK(c.validate_complete(R"({})"));
    CHECK(c.validate_complete(R"(  { "a" : 1, "b": [true, false, null, -3.14e+2], "c": {"nested": "ok\n\u0041"} }  )"));
    CHECK(!c.validate_complete(R"([])"));
    CHECK(!c.validate_complete(R"("just a string")"));
    CHECK(!c.validate_complete(R"(42)"));
    CHECK(!c.validate_complete(R"(Sure! {"a": 1})"));
    CHECK(!c.validate_complete(R"({"a": 1} extra)"));
    CHECK(!c.validate_complete(R"({"a": 01})"));
    CHECK(!c.validate_complete(R"({"a": 1.})"));
    CHECK(!c.validate_complete(R"({"a": 1,})"));
    CHECK(!c.validate_complete(R"({"a": 1, "a": 2})")); // duplicate key rejected
    CHECK(!c.validate_complete("{\"a\": \"line1\nline2\"}")); // unescaped newline rejected
    CHECK(!c.validate_complete(R"({"a": "\x20"})")); // invalid escape

    // Incremental UTF-8 multi-byte split across tokens (😀 = F0 9F 98 80)
    c.reset();
    CHECK(c.accept_bytes(R"({"emoji":")"));
    CHECK(c.accept_bytes(std::string_view("\xF0\x9F", 2)));
    CHECK(!c.can_accept_bytes("\"")); // cannot close string mid-codepoint!
    CHECK(c.accept_bytes(std::string_view("\x98\x80", 2)));
    CHECK(c.accept_bytes(R"("})"));
    CHECK(c.is_complete());

    // Surrogate pair in JSON string
    CHECK(c.validate_complete(R"({"s":"\uD83D\uDE00"})"));
    CHECK(!c.validate_complete(R"({"s":"\uD83D"})"));      // unpaired high surrogate
    CHECK(!c.validate_complete(R"({"s":"\uD83Dabc"})"));   // missing low surrogate
    CHECK(!c.validate_complete(R"({"s":"\uDE00"})"));      // unpaired low surrogate
}

void test_json_schema_properties_types_enums_and_bounds() {
    hm::JsonValue schema = hm::JsonValue::parse(R"({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 5},
            "age": {"type": "integer", "minimum": 0, "maximum": 120},
            "color": {"type": "string", "enum": ["red", "green", "blue"]},
            "rating": {"type": "number", "minimum": 0.0, "maximum": 5.0},
            "active": {"type": "boolean"},
            "note": {"type": ["string", "null"]},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
        },
        "required": ["name", "age", "color"],
        "additionalProperties": false
    })");

    auto c = hm::JsonSchemaConstraint::from_schema(schema, true);

    // Valid complete objects (any key order!)
    CHECK(c.validate_complete(R"({"name":"Ada","age":36,"color":"blue"})"));
    CHECK(c.validate_complete(
        R"({"color":"green","age":0,"name":"Bob","rating":4.5,"active":true,"note":null,"tags":["ml","gpu"]})"));
    CHECK(c.validate_complete(R"({"name":"Jo","age":120,"color":"red","note":"hi"})"));

    // Missing required keys rejected
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36})"));
    CHECK(!c.validate_complete(R"({})"));

    // Additional property rejected
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36,"color":"red","extra":1})"));

    // Type violations rejected
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36.5,"color":"red"})")); // float for integer
    CHECK(!c.validate_complete(R"({"name":"Ada","age":"36","color":"red"})"));
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36,"color":"yellow"})")); // not in enum
    CHECK(!c.validate_complete(R"({"name":"A","age":36,"color":"red"})"));      // minLength 2
    CHECK(!c.validate_complete(R"({"name":"Toolong","age":36,"color":"red"})")); // maxLength 5
    CHECK(!c.validate_complete(R"({"name":"Ada","age":-1,"color":"red"})"));     // minimum 0
    CHECK(!c.validate_complete(R"({"name":"Ada","age":121,"color":"red"})"));    // maximum 120
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36,"color":"red","rating":5.5})"));
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36,"color":"red","tags":[]})"));           // minItems 1
    CHECK(!c.validate_complete(R"({"name":"Ada","age":36,"color":"red","tags":["a","b","c"]})")); // maxItems 2

    // Incremental prefix pruning checks
    c.reset();
    CHECK(c.accept_bytes(R"({"n)"));
    CHECK(c.can_accept_bytes("ame\""));   // matches "name"
    CHECK(!c.can_accept_bytes("ope\""));  // neither "name" nor "note" starts with "nope"
    CHECK(c.accept_bytes(R"(ame":"Ada","age":)"));
    CHECK(!c.can_accept_bytes("-"));      // minimum: 0 immediately blocks '-'
    CHECK(c.accept_bytes("12"));
    CHECK(c.can_accept_bytes("0"));       // 120 <= 120 OK
    CHECK(!c.can_accept_bytes("1"));      // 121 > 120 pruned immediately!
    CHECK(c.accept_bytes(R"(0,"color":")"));
    CHECK(c.can_accept_bytes("r"));       // prefix of "red"
    CHECK(c.can_accept_bytes("gr"));      // prefix of "green"
    CHECK(!c.can_accept_bytes("y"));      // no enum starts with 'y'
    CHECK(c.accept_bytes("re"));
    CHECK(!c.can_accept_bytes("\""));     // "re" is not complete enum item
    CHECK(c.accept_bytes("d\"}"));
    CHECK(c.is_complete());
    CHECK(!c.can_accept_bytes(","));      // root is complete!
}

void test_json_schema_unions_and_recursive_refs() {
    // 1. Discriminated union via anyOf + $defs/$ref
    hm::JsonValue union_schema = hm::JsonValue::parse(R"({
        "$defs": {
            "Circle": {
                "type": "object",
                "properties": {
                    "kind": {"const": "circle"},
                    "radius": {"type": "number", "exclusiveMinimum": 0}
                },
                "required": ["kind", "radius"],
                "additionalProperties": false
            },
            "Rect": {
                "type": "object",
                "properties": {
                    "kind": {"const": "rect"},
                    "w": {"type": "integer", "minimum": 1},
                    "h": {"type": "integer", "minimum": 1}
                },
                "required": ["kind", "w", "h"],
                "additionalProperties": false
            }
        },
        "anyOf": [
            {"$ref": "#/$defs/Circle"},
            {"$ref": "#/$defs/Rect"}
        ]
    })");

    auto uc = hm::JsonSchemaConstraint::from_schema(union_schema, true);
    CHECK(uc.validate_complete(R"({"kind":"circle","radius":2.5})"));
    CHECK(uc.validate_complete(R"({"kind":"rect","w":10,"h":20})"));
    CHECK(!uc.validate_complete(R"({"kind":"circle","radius":0})"));         // exclusiveMinimum 0
    CHECK(!uc.validate_complete(R"({"kind":"circle","w":10,"h":20})"));      // mixed fields rejected
    CHECK(!uc.validate_complete(R"({"kind":"triangle","radius":1})"));

    // 2. Self-recursive tree schema via $ref
    hm::JsonValue tree_schema = hm::JsonValue::parse(R"({
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "children": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Node"}
                    }
                },
                "required": ["val"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/Node"
    })");

    auto tc = hm::JsonSchemaConstraint::from_schema(tree_schema, true);
    CHECK(tc.validate_complete(R"({"val":1,"children":[{"val":2},{"val":3,"children":[{"val":4}]}]})"));
    CHECK(!tc.validate_complete(R"({"val":1,"children":[{"val":"bad"}]})"));

    // 3. Integer enum prefix pruning
    hm::JsonValue enum_schema = hm::JsonValue::parse(R"({"enum": [1, 2, 10, null]})");
    auto ec = hm::JsonSchemaConstraint::from_schema(enum_schema);
    CHECK(ec.validate_complete("1"));
    CHECK(ec.validate_complete("2"));
    CHECK(ec.validate_complete("10"));
    CHECK(ec.validate_complete("null"));
    CHECK(!ec.validate_complete("3"));
    CHECK(!ec.validate_complete("11"));
    CHECK(!ec.validate_complete("1.0"));
}

void test_constrained_sampling_adversarial_logits() {
    // Realistic strict JSON schema
    hm::JsonValue schema = hm::JsonValue::parse(R"({
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "error"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 9},
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
        },
        "required": ["status", "count", "items"],
        "additionalProperties": false
    })");

    auto constraint = hm::JsonSchemaConstraint::from_schema(schema, true);

    // Synthetic BPE vocabulary with prose decoys, multi-char JSON tokens, single chars, and EOS
    const std::vector<std::string> vocab = {
        "<|im_end|>",    // 0: EOS
        "Sure! Here is", // 1: prose decoy
        "```json\n",     // 2: markdown fence decoy
        "{",             // 3
        "}",             // 4
        "[",             // 5
        "]",             // 6
        ":",             // 7
        ",",             // 8
        "\"",            // 9
        "\"status\":\"", // 10: multi-char token!
        "ok\"",          // 11: multi-char token!
        "bad\"",         // 12: invalid enum decoy!
        ",\"count\":",   // 13: multi-char token!
        "5",             // 14
        "0",             // 15: invalid (< minimum 1)
        "99",            // 16: invalid (> maximum 9)
        ",\"items\":[",  // 17: multi-char token!
        "\"alpha\"",     // 18
        "\"beta\"",      // 19
        ",\"extra\":1",  // 20: forbidden additional property!
        " ",             // 21
    };
    const int32_t eos_id = 0;
    const std::vector<int32_t> eos_ids = {eos_id};

    // Adversarial base logits: decoys and premature EOS have HUGE logits (+100), valid tokens lower
    std::vector<float> base_logits(vocab.size(), 0.0f);
    base_logits[0]  = 100.0f; // EOS (must be blocked until complete!)
    base_logits[1]  = 95.0f;  // prose decoy
    base_logits[2]  = 90.0f;  // markdown fence decoy
    base_logits[12] = 85.0f;  // "bad\"" decoy
    base_logits[15] = 84.0f;  // "0" decoy
    base_logits[16] = 83.0f;  // "99" decoy
    base_logits[20] = 82.0f;  // ",\"extra\":1" decoy
    // Valid preferred path (lower than all decoys!)
    base_logits[3]  = 10.0f;  // {
    base_logits[10] = 9.0f;   // "status":"
    base_logits[11] = 8.0f;   // ok"
    base_logits[13] = 7.0f;   // ,"count":
    base_logits[14] = 6.0f;   // 5
    base_logits[17] = 5.0f;   // ,"items":[
    base_logits[18] = 4.0f;   // "alpha"
    base_logits[6]  = 3.0f;   // ]
    base_logits[4]  = 2.0f;   // }
    base_logits[21] = -5.0f;  // space (avoid infinite leading spaces)

    hm::Sampler sampler(42);
    hm::SamplingParams sp{};
    sp.temperature = 0.0f; // greedy

    std::string generated;
    bool hit_eos = false;
    for (int step = 0; step < 32; ++step) {
        std::vector<float> logits = base_logits;
        size_t allowed = constraint.mask_logits(logits, vocab, eos_ids);
        CHECK(allowed > 0);

        // Verify EOS is masked out whenever incomplete
        if (!constraint.is_complete()) {
            CHECK(std::isinf(logits[eos_id]) && logits[eos_id] < 0.0f);
        } else {
            CHECK(std::isfinite(logits[eos_id]));
        }

        int32_t tok = sampler.sample(logits.data(), logits.size(), sp);
        if (tok == eos_id) {
            hit_eos = true;
            break;
        }
        CHECK(constraint.accept_bytes(vocab[static_cast<size_t>(tok)]));
        generated += vocab[static_cast<size_t>(tok)];
    }

    CHECK(hit_eos);
    CHECK(constraint.is_complete());
    hm::JsonValue parsed = hm::JsonValue::parse(generated);
    CHECK(parsed.is_object());
    CHECK(parsed.at("status").as_string() == "ok");
    CHECK(parsed.at("count").as_int() == 5);
    CHECK(parsed.at("items").as_array().size() == 1);
    CHECK(parsed.at("items").as_array()[0].as_string() == "alpha");
}

void test_structured_constraint_tool_choice_and_thinking() {
    std::vector<hm::JsonValue> tools = {
        hm::JsonValue::parse(R"({"type":"function","function":{"name":"get_weather"}})"),
        hm::JsonValue::parse(R"({"type":"function","function":{"name":"calc"}})")
    };

    // 1. Forced function prefixes (Qwen4 & Bailing)
    {
        hm::JsonValue req = hm::JsonValue::parse(R"({
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
        })");
        auto sc_q = hm::StructuredConstraint::from_request(req, &tools, hm::ToolCallFormat::Qwen4);
        CHECK(sc_q.forced_prefix() == "<tool_call>\n<function=get_weather>\n");
        CHECK(sc_q.forced_prefix(hm::ToolCallFormat::Bailing) == "<tool_call>get_weather\n");
        CHECK(!sc_q.should_forbid_tool_calls());

        // Without mark_prefix_injected, forces prefix token-by-token and blocks EOS until </tool_call>
        const std::vector<std::string> vocab = {
            "<|im_end|>",
            "Hello",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>",
        };
        const std::vector<int32_t> eos = {0};
        std::vector<uint8_t> mask;
        sc_q.build_allowed_token_mask(vocab, mask, eos);
        CHECK(mask[0] == 0); // EOS forbidden
        CHECK(mask[1] == 0); // "Hello" forbidden
        CHECK(mask[2] == 1); // "<tool_call>\n" allowed!
        CHECK(mask[3] == 0); // out-of-order forbidden

        CHECK(sc_q.accept_bytes(vocab[2]));
        sc_q.build_allowed_token_mask(vocab, mask, eos);
        CHECK(mask[3] == 1);
        CHECK(mask[0] == 0);

        CHECK(sc_q.accept_bytes(vocab[3]));
        CHECK(!sc_q.is_complete());
        CHECK(sc_q.accept_bytes(vocab[4]));
        CHECK(sc_q.is_complete());
        sc_q.build_allowed_token_mask(vocab, mask, eos);
        CHECK(mask[0] == 1); // EOS now allowed!
    }

    // 2. tool_choice == "required"
    {
        hm::JsonValue req = hm::JsonValue::parse(R"({"tool_choice": "required"})");
        auto sc_q = hm::StructuredConstraint::from_request(req, &tools, hm::ToolCallFormat::Qwen4);
        CHECK(sc_q.forced_prefix() == "<tool_call>\n<function=");
        CHECK(sc_q.forced_prefix(hm::ToolCallFormat::Bailing) == "<tool_call>");
        sc_q.mark_prefix_injected();
        CHECK(!sc_q.is_complete());
        CHECK(sc_q.accept_bytes("calc>\n</function>\n</tool_call>"));
        CHECK(sc_q.is_complete());
    }

    // 3. tool_choice == "none" -> forbid_tool_call_tokens + cross-boundary blocking
    {
        hm::JsonValue req = hm::JsonValue::parse(R"({"tool_choice": "none"})");
        auto sc = hm::StructuredConstraint::from_request(req, &tools, hm::ToolCallFormat::Qwen4);
        CHECK(sc.should_forbid_tool_calls());
        CHECK(sc.forced_prefix().empty());

        const std::vector<std::string> vocab = {
            "<|im_end|>",
            "Hello ",
            "<tool_call>",
            "</tool_call>",
            "\n<tool_call>\n",
            "<tool",
            "_call>",
        };
        auto forbidden = sc.forbid_tool_call_tokens(vocab);
        CHECK(forbidden.size() == 3);
        CHECK(forbidden[0] == 2 && forbidden[1] == 3 && forbidden[2] == 4);

        // Even spelling "<tool" + "_call>" across two tokens is caught!
        CHECK(sc.accept_bytes("Hello "));
        CHECK(sc.accept_bytes("<tool"));
        CHECK(!sc.can_accept_bytes("_call>"));
        std::vector<uint8_t> mask;
        sc.build_allowed_token_mask(vocab, mask, std::vector<int32_t>{0});
        CHECK(mask[0] == 1); // EOS allowed
        CHECK(mask[2] == 0); // <tool_call> forbidden
        CHECK(mask[6] == 0); // "_call>" forbidden because tail is "<tool"!
    }

    // 4. Thinking prefix + strict json_schema: free thinking until </think>, then strict JSON!
    {
        hm::JsonValue req = hm::JsonValue::parse(R"({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"ans": {"type": "integer"}},
                        "required": ["ans"],
                        "additionalProperties": false
                    }
                }
            }
        })");
        auto sc = hm::StructuredConstraint::from_request(req, nullptr, hm::ToolCallFormat::Qwen4, true);
        CHECK(sc.in_thinking());
        CHECK(!sc.is_complete());
        CHECK(sc.accept_bytes("Let me compute 2+2 = 4 in plain English! "));
        CHECK(sc.in_thinking());
        CHECK(!sc.can_accept_bytes("</think>NotJson")); // post-</think> validated immediately!
        CHECK(sc.accept_bytes("</think>\n{\"ans\":"));
        CHECK(!sc.in_thinking());
        CHECK(!sc.is_complete());
        CHECK(!sc.can_accept_bytes("\"four\""));
        CHECK(sc.accept_bytes("4}"));
        CHECK(sc.is_complete());
    }
}

void test_integer_interval_reachability_and_extra_schemas() {
    // 1. Tight positive integer range [15, 25] -> dead-end-free prefix pruning
    {
        hm::JsonValue schema = hm::JsonValue::parse(R"({"type": "integer", "minimum": 15, "maximum": 25})");
        auto c = hm::JsonSchemaConstraint::from_schema(schema);
        CHECK(!c.can_accept_bytes("-"));
        CHECK(!c.can_accept_bytes("0"));
        CHECK(c.can_accept_bytes("1"));
        CHECK(c.can_accept_bytes("2"));
        CHECK(!c.can_accept_bytes("3"));  // 3..39 cannot reach [15, 25]
        CHECK(!c.can_accept_bytes("14")); // 140..149 > 25
        CHECK(c.can_accept_bytes("15"));
        CHECK(c.validate_complete("15"));
        CHECK(c.validate_complete("25"));
        CHECK(!c.validate_complete("14"));
        CHECK(!c.validate_complete("26"));
    }

    // 2. Tight negative integer range [-25, -15]
    {
        hm::JsonValue schema = hm::JsonValue::parse(R"({"type": "integer", "minimum": -25, "maximum": -15})");
        auto c = hm::JsonSchemaConstraint::from_schema(schema);
        CHECK(c.can_accept_bytes("-"));
        CHECK(!c.can_accept_bytes("0"));
        CHECK(!c.can_accept_bytes("1"));
        CHECK(c.accept_bytes("-"));
        CHECK(!c.can_accept_bytes("0"));
        CHECK(c.can_accept_bytes("1"));
        CHECK(c.can_accept_bytes("2"));
        CHECK(!c.can_accept_bytes("3"));
        CHECK(c.validate_complete("-15"));
        CHECK(c.validate_complete("-25"));
        CHECK(!c.validate_complete("-14"));
        CHECK(!c.validate_complete("-26"));
    }

    // 3. Map / dictionary schema via additionalProperties sub-schema
    {
        hm::JsonValue schema = hm::JsonValue::parse(R"({
            "type": "object",
            "additionalProperties": {"type": "integer", "minimum": 0}
        })");
        auto c = hm::JsonSchemaConstraint::from_schema(schema);
        CHECK(c.validate_complete(R"({})"));
        CHECK(c.validate_complete(R"({"apples": 3, "pears": 10})"));
        CHECK(!c.validate_complete(R"({"apples": -1})"));
        CHECK(!c.validate_complete(R"({"apples": "three"})"));
    }

    // 4. Empty-array-only schema (maxItems: 0) & strict:true default closed properties
    {
        hm::JsonValue s_arr = hm::JsonValue::parse(R"({"type": "array", "maxItems": 0})");
        auto ca = hm::JsonSchemaConstraint::from_schema(s_arr);
        CHECK(ca.validate_complete("[]"));
        CHECK(!ca.validate_complete("[1]"));

        hm::JsonValue s_strict = hm::JsonValue::parse(R"({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"]
        })");
        auto cs = hm::JsonSchemaConstraint::from_schema(s_strict, /*strict=*/true);
        CHECK(cs.validate_complete(R"({"ok":true})"));
        CHECK(!cs.validate_complete(R"({"ok":true,"extra":1})"));
    }

    // 5. Combined response_format: json_object + tool_choice: none
    {
        hm::JsonValue body = hm::JsonValue::parse(R"({
            "response_format": {"type": "json_object"},
            "tool_choice": "none"
        })");
        auto sc = hm::StructuredConstraint::from_request(body);
        CHECK(sc.has_json_constraint());
        CHECK(sc.should_forbid_tool_calls());
        CHECK(sc.accept_bytes(R"({"msg":")"));
        CHECK(!sc.can_accept_bytes("<tool_call>")); // blocked even inside JSON string!
        CHECK(sc.accept_bytes(R"(safe"})"));
        CHECK(sc.is_complete());
    }
}

void test_anthropic_sse_edge_cases() {
    // 1. Text-only stream ending with max_tokens
    {
        hm::AnthropicSseFormatter fmt("raw_id_1", "qwen4");
        CHECK(fmt.message_id() == "msg_raw_id_1");
        hm::StreamDelta d1;
        d1.content = "Partial ";
        hm::StreamDelta d2;
        d2.content = "answer";
        std::string wire = fmt.feed_delta(d1) + fmt.feed_delta(d2);
        hm::UsageStats u{50, 10, 0};
        wire += fmt.finish("length", u);

        auto evs = parse_sse_frames(wire);
        CHECK(evs.size() == 7); // message_start, block_start, 2x delta, block_stop, message_delta, message_stop
        CHECK(evs[0].event == "message_start");
        CHECK(evs[1].event == "content_block_start");
        CHECK(evs[1].data.at("content_block").at("type").as_string() == "text");
        CHECK(evs[5].event == "message_delta");
        CHECK(evs[5].data.at("delta").at("stop_reason").as_string() == "max_tokens");
        CHECK(evs[6].event == "message_stop");
    }

    // 2. Empty response (finish called immediately with no deltas)
    {
        hm::AnthropicSseFormatter fmt("msg_empty", "qwen4");
        hm::UsageStats u{12, 0, 8};
        std::string wire = fmt.finish("stop", u);
        auto evs = parse_sse_frames(wire);
        CHECK(evs.size() == 3); // message_start, message_delta, message_stop
        CHECK(evs[0].data.at("message").at("usage").at("input_tokens").as_int() == 12);
        CHECK(evs[0].data.at("message").at("usage").at("cache_read_input_tokens").as_int() == 8);
        CHECK(evs[1].data.at("delta").at("stop_reason").as_string() == "end_turn");
    }

    // 3. Multiple parallel tool calls in a single StreamDelta
    {
        hm::AnthropicSseFormatter fmt("msg_multi_tc", "qwen4");
        hm::StreamDelta d;
        d.tool_calls.push_back(hm::ToolCall{"toolu_a", 0, "fn_a", R"({"x":1})"});
        d.tool_calls.push_back(hm::ToolCall{"toolu_b", 1, "fn_b", R"({"y":"two"})"});
        std::string wire = fmt.feed_delta(d) + fmt.finish("tool_calls", hm::UsageStats{10, 20, 0});
        auto evs = parse_sse_frames(wire);
        // message_start + 2*(start+delta+stop) + message_delta + message_stop = 9
        CHECK(evs.size() == 9);
        CHECK(evs[1].data.at("index").as_int() == 0);
        CHECK(evs[4].data.at("index").as_int() == 1);
        CHECK(evs[4].data.at("content_block").at("name").as_string() == "fn_b");
        CHECK(evs[7].data.at("delta").at("stop_reason").as_string() == "tool_use");
    }
}

void test_mask_performance_10k_vocab() {
    hm::JsonValue schema = hm::JsonValue::parse(R"({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "score": {"type": "integer", "minimum": 0, "maximum": 100}
        },
        "required": ["title", "score"],
        "additionalProperties": false
    })");
    auto c = hm::JsonSchemaConstraint::from_schema(schema, true);

    std::vector<std::string> storage;
    storage.reserve(10000);
    storage.push_back("{");
    storage.push_back("\"title\":\"");
    storage.push_back("\",\"score\":");
    storage.push_back("}");
    for (int i = 0; i < 9996; ++i) {
        storage.push_back("tok_" + std::to_string(i));
    }
    std::vector<std::string_view> views;
    views.reserve(storage.size());
    for (const auto& s : storage) views.emplace_back(s);

    std::vector<uint8_t> mask;
    const auto t0 = std::chrono::steady_clock::now();
    // Step 1: structural position (expect '{')
    size_t a1 = c.build_allowed_token_mask(views, mask);
    CHECK(a1 == 1);
    CHECK(c.accept_bytes("{\"title\":\""));
    // Step 2: free-text string fastpath (almost all tokens allowed)
    size_t a2 = c.build_allowed_token_mask(views, mask);
    CHECK(a2 >= 9996);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  [perf] 2x 10K-vocab masks completed in " << ms << " ms\n";
    CHECK(ms < 500.0);
}

} // namespace

int main() {
    run_test("anthropic_basic_parse_and_translate", test_anthropic_basic_parse_and_translate);
    run_test("anthropic_system_blocks_and_cache_control", test_anthropic_system_blocks_and_cache_control);
    run_test("anthropic_images_and_local_policy", test_anthropic_images_and_local_policy);
    run_test("anthropic_tools_thinking_and_multiturn", test_anthropic_tools_thinking_and_multiturn);
    run_test("anthropic_validation_errors", test_anthropic_validation_errors);
    run_test("anthropic_non_streaming_response_builder", test_anthropic_non_streaming_response_builder);
    run_test("anthropic_sse_formatter_full_stream", test_anthropic_sse_formatter_full_stream);
    run_test("parse_response_format_and_tool_choice", test_parse_response_format_and_tool_choice);
    run_test("json_object_constraint_grammar", test_json_object_constraint_grammar);
    run_test("json_schema_properties_types_enums_and_bounds", test_json_schema_properties_types_enums_and_bounds);
    run_test("json_schema_unions_and_recursive_refs", test_json_schema_unions_and_recursive_refs);
    run_test("constrained_sampling_adversarial_logits", test_constrained_sampling_adversarial_logits);
    run_test("structured_constraint_tool_choice_and_thinking", test_structured_constraint_tool_choice_and_thinking);
    run_test("integer_interval_reachability_and_extra_schemas", test_integer_interval_reachability_and_extra_schemas);
    run_test("anthropic_sse_edge_cases", test_anthropic_sse_edge_cases);
    run_test("mask_performance_10k_vocab", test_mask_performance_10k_vocab);

    std::cout << "\nSummary: " << (g_tests_run - g_tests_failed) << "/" << g_tests_run << " passed\n";
    return g_tests_failed == 0 ? 0 : 1;
}
