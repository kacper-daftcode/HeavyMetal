#pragma once

#include "hm/bailing_tokenizer.hpp"
#include "hm/json.hpp"
#include "hm/pixtral_preprocess.hpp"
#include "hm/tekken_tokenizer.hpp"
#include "hm/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hm {

// Canonical Qwen4 control-token strings (matching encoding_qwen4.py).
inline constexpr std::string_view kImStart = "<|im_start|>";
inline constexpr std::string_view kImEnd = "<|im_end|>";
inline constexpr std::string_view kToolCallOpen = "<tool_call>";
inline constexpr std::string_view kToolCallClose = "</tool_call>";
inline constexpr std::string_view kToolResponseOpen = "<tool_response>";
inline constexpr std::string_view kToolResponseClose = "</tool_response>";
inline constexpr std::string_view kThinkOpen = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";
inline constexpr std::string_view kVisionStart = "<|vision_start|>";
inline constexpr std::string_view kVisionEnd = "<|vision_end|>";
inline constexpr std::string_view kImagePad = "<|image_pad|>";
inline constexpr std::string_view kVideoPad = "<|video_pad|>";
inline constexpr std::string_view kAudioStart = "<|audio_start|>";
inline constexpr std::string_view kAudioEnd = "<|audio_end|>";
inline constexpr std::string_view kAudioPad = "<|audio_pad|>";
inline constexpr int32_t kIgnoreIndex = -100;

// Canonical Mistral 5 (Tekken v15) control-token strings.
inline constexpr std::string_view kMistralBos = "<s>";
inline constexpr std::string_view kMistralEos = "</s>";
inline constexpr std::string_view kMistralInstOpen = "[INST]";
inline constexpr std::string_view kMistralInstClose = "[/INST]";
inline constexpr std::string_view kMistralToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kMistralToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kMistralToolResultsOpen = "[TOOL_RESULTS]";
inline constexpr std::string_view kMistralToolResultsClose = "[/TOOL_RESULTS]";
inline constexpr std::string_view kMistralToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kMistralImg = "[IMG]";
inline constexpr std::string_view kMistralImgBreak = "[IMG_BREAK]";
inline constexpr std::string_view kMistralImgEnd = "[IMG_END]";
inline constexpr std::string_view kMistralSystemOpen = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kMistralSystemClose = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kMistralArgs = "[ARGS]";
inline constexpr std::string_view kMistralCallId = "[CALL_ID]";
inline constexpr std::string_view kMistralThinkOpen = "[THINK]";
inline constexpr std::string_view kMistralThinkClose = "[/THINK]";
inline constexpr std::string_view kMistralModelSettingsOpen = "[MODEL_SETTINGS]";
inline constexpr std::string_view kMistralModelSettingsClose = "[/MODEL_SETTINGS]";

// One contiguous chunk of a rendered Qwen4 conversation.
// Only protocol scaffolding sets allow_special=true; user/tool/assistant data
// uses allow_special=false so untrusted text can never inject control tokens.
struct EncodeSegment {
    std::string text;
    bool allow_special = false;
    bool trainable = false;
    std::string tag;
};

// Raw image bytes extracted from OpenAI multimodal content items
// (`data:image/...;base64,...`, `file://...`, or `/abs/path`).
// Preserves 1-to-1 order with emitted `<|vision_start|><|image_pad|><|vision_end|>` markers.
struct ExtractedImage {
    std::vector<uint8_t> bytes;
    std::string mime_type;
    std::string source_uri;
};

// Input parameters for Qwen4ChatRenderer (exact match to encoding_qwen4.Qwen4ChatEncoder.encode).
struct ChatTemplateRequest {
    std::vector<JsonValue> messages;
    std::vector<JsonValue> tools;
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;          // unset -> default ("high") unless reasoning_effort set
    std::optional<std::string> reasoning_effort;  // "xhigh" | "high" | "low" | "off" | unset
    bool force_empty_think = false;               // append </think> at generation prompt without altering msgs[0] effort
    bool preserve_thinking = true;
    std::optional<bool> medium_effort;            // Dory2: appends "\n\n{reasoning effort: efficient}" to last user turn
    std::optional<bool> truncate_history_thinking;// Dory2: strips prior turns' <think>...</think> (defaults to true)
    bool strict_arguments = true;
    bool reorder_tool_results = true;
    bool allow_local_file_images = true;
    size_t max_local_image_bytes = 32ull * 1024ull * 1024ull;
    // Appended fields for Mistral 5 v15:
    std::optional<JsonValue> response_format;     // OpenAI response_format (text / json_object / json_schema)
    std::optional<JsonValue> json_schema;         // Direct Draft-7 JSON schema for [MODEL_SETTINGS]
    bool continue_final_message = false;          // Sets prefix=true on final assistant turn (omits trailing </s>)
};

// Result of Mistral5ChatRenderer::render_tokens: exact v15 token IDs + extracted & preprocessed Pixtral images.
struct Mistral5RenderedTokens {
    std::vector<int32_t> token_ids;
    std::vector<ExtractedImage> extracted_images;
    std::vector<PixtralPreprocessedImage> preprocessed_images;
    std::string effective_reasoning_effort; // normalized Mistral 5 effort: "low" | "high" | "max"
};

// Result of Qwen4ChatRenderer::render_tokens: exact token IDs + extracted images.
struct RenderedTokens {
    std::vector<int32_t> token_ids;
    std::vector<ExtractedImage> extracted_images;
    std::string effective_reasoning_effort; // normalized: "xhigh" | "high" | "low" | "off"
};

// OpenAI-formatted parsed tool call emitted by Qwen4StreamParser.
struct ToolCall {
    std::string id;
    int32_t index = 0;
    std::string name;
    std::string arguments_json;
};

// Incremental delta produced by Qwen4StreamParser::feed() / finish().
// All emitted strings are guaranteed to be valid UTF-8.
struct StreamDelta {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;

    bool empty() const noexcept {
        return reasoning_content.empty() && content.empty() && tool_calls.empty();
    }
};

// Complete parsed assistant turn returned by Qwen4StreamParser::parse_complete().
struct ParsedAssistantMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Configuration for Qwen4StreamParser.
struct StreamParserConfig {
    // True when the generation prompt ended with `<think>` (reasoning_effort != "off"),
    // so assistant generation begins directly inside the reasoning block until `</think>`.
    // False when the prompt ended with `<think></think>` (reasoning_effort == "off") or
    // when parsing standalone text that includes explicit `<think>...</think>`.
    bool start_in_thinking = false;

    // Optional OpenAI tool specs used for JSON-Schema type-aware parameter decoding
    // (exact port of qwen4_detector.py).
    std::vector<JsonValue> tools;

    // Prefix for generated tool call IDs (e.g. "call_" -> "call_0", "call_1", ...).
    std::string call_id_prefix = "call_";

    // When true, parse Edge0 / BailingMoeV3 XML tool calls:
    //   <tool_call>{fn}\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>
    // instead of Qwen4's <tool_call>\n<function=...>...</function>\n</tool_call>.
    bool bailing_tool_format = false;
};

// ============================================================================
// Qwen4ChatRenderer: exact C++20 port of encoding_qwen4.py (Qwen4ChatEncoder)
// ============================================================================
class Qwen4ChatRenderer {
public:
    // Validate and normalize (enable_thinking, reasoning_effort) ->
    // one of "xhigh", "high", "low", "off". Throws std::invalid_argument on conflict.
    static std::string normalize_thinking_controls(
        std::optional<bool> enable_thinking,
        const std::optional<std::string>& reasoning_effort
    );

    // Apply role/reasoning normalization, optional thinking pruning, and tool-result reordering.
    static std::vector<JsonValue> normalize_messages(
        const std::vector<JsonValue>& messages,
        bool preserve_thinking = true,
        bool reorder_tool_results = true
    );

    // Render OpenAI messages + tools into ordered EncodeSegments (and optionally extract images).
    static std::vector<EncodeSegment> encode(
        const ChatTemplateRequest& req,
        std::vector<ExtractedImage>* out_images = nullptr
    );

    // Render concatenated string (for debugging / string parity verification).
    static std::string render_string(
        const ChatTemplateRequest& req,
        std::vector<ExtractedImage>* out_images = nullptr
    );

    // Tokenize pre-built segments respecting each segment's allow_special flag.
    static std::vector<int32_t> to_tokens(
        const Qwen4Tokenizer& tokenizer,
        const std::vector<EncodeSegment>& segments
    );

    // End-to-end render + per-segment anti-injection tokenization + multimodal image extraction.
    static RenderedTokens render_tokens(
        const Qwen4Tokenizer& tokenizer,
        const ChatTemplateRequest& req
    );
};

// ============================================================================
// BailingChatRenderer: exact C++20 port of Edge0 / BailingMoeV3 chat_template.jinja
// ============================================================================
class BailingChatRenderer {
public:
    static std::vector<EncodeSegment> encode(const ChatTemplateRequest& req);
    static std::string render_string(const ChatTemplateRequest& req);
    static std::vector<int32_t> to_tokens(
        const BailingTokenizer& tokenizer,
        const std::vector<EncodeSegment>& segments
    );
    static RenderedTokens render_tokens(
        const BailingTokenizer& tokenizer,
        const ChatTemplateRequest& req
    );
};

// Normalized thinking/effort controls for Dory 2.0.
struct Dory2ThinkingControls {
    bool enable_thinking = true;
    bool medium_effort = false;
    std::string effective_reasoning_effort = "high"; // "off" | "low" | "medium" | "high" | "xhigh"
};

// ============================================================================
// Dory2ChatRenderer: exact C++20 port of NVIDIA Dory 2.0 chat_template.jinja
// ============================================================================
class Dory2ChatRenderer {
public:
    // Validate and normalize Dory 2.0 thinking controls:
    //   - "off" / "none"         -> enable_thinking=false, medium_effort=false ("off")
    //   - "medium" / "efficient" -> enable_thinking=true,  medium_effort=true  ("medium")
    //   - "high" / "max" / "on"  -> enable_thinking=true,  medium_effort=false ("high")
    //   - "xhigh"                -> enable_thinking=true,  medium_effort=false ("xhigh")
    //   - "low"                  -> enable_thinking=true,  medium_effort=false ("low")
    // Explicit `medium_effort_override` overrides the derived `medium_effort` boolean.
    // Throws std::invalid_argument on unsupported effort strings or conflicting enable_thinking.
    static Dory2ThinkingControls normalize_thinking_controls(
        std::optional<bool> enable_thinking,
        const std::optional<std::string>& reasoning_effort,
        std::optional<bool> medium_effort_override = std::nullopt
    );

    static std::vector<EncodeSegment> encode(const ChatTemplateRequest& req);
    static std::string render_string(const ChatTemplateRequest& req);

    // Tokenize pre-built segments.
    // When literal_untrusted=true (default, anti-injection mode), untrusted data segments
    // (allow_special=false) are coalesced and encoded with BailingTokenizer::encode_literal(),
    // preventing untrusted text from injecting protocol tokens (including non-special added
    // tokens 12..17: <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>)
    // while remaining 100% bit-exact with HuggingFace tokenization on clean inputs.
    static std::vector<int32_t> to_tokens(
        const BailingTokenizer& tokenizer,
        const std::vector<EncodeSegment>& segments,
        bool literal_untrusted = true
    );

    static RenderedTokens render_tokens(
        const BailingTokenizer& tokenizer,
        const ChatTemplateRequest& req,
        bool literal_untrusted = true
    );
};

// ============================================================================
// Mistral5ChatRenderer: exact C++20 port of mistral_common 2.0.0rc1 InstructTokenizerV15
// ============================================================================
class Mistral5ChatRenderer {
public:
    // Map OpenAI/Anthropic/Mistral reasoning controls to Mistral 5's native effort set:
    //   - "off" / "none" / "minimal" / "low" (or enable_thinking=false) -> "low"
    //   - "medium" / "high" / "on" / unset (default)                    -> "high"
    //   - "xhigh" / "max"                                               -> "max"
    // Throws std::invalid_argument on unsupported effort strings or conflicting enable_thinking.
    static std::string normalize_reasoning_effort(
        std::optional<bool> enable_thinking,
        const std::optional<std::string>& reasoning_effort
    );

    // Render OpenAI messages + tools + model_settings (+ optional multimodal images) into
    // ordered EncodeSegments matching mistral_common 2.0.0rc1 InstructTokenizerV15.
    // All untrusted text uses allow_special=false so user/tool data can never inject control tokens.
    static std::vector<EncodeSegment> encode(
        const ChatTemplateRequest& req,
        std::vector<ExtractedImage>* out_images = nullptr,
        std::vector<PixtralPreprocessedImage>* out_preprocessed = nullptr,
        const PixtralImageConfig& img_cfg = {}
    );

    // Render concatenated string (KEEP special-token representation for debugging / parity checks).
    static std::string render_string(
        const ChatTemplateRequest& req,
        std::vector<ExtractedImage>* out_images = nullptr,
        std::vector<PixtralPreprocessedImage>* out_preprocessed = nullptr,
        const PixtralImageConfig& img_cfg = {}
    );

    // Tokenize pre-built segments with anti-injection literal encoding on untrusted spans.
    static std::vector<int32_t> to_tokens(
        const TekkenTokenizer& tokenizer,
        const std::vector<EncodeSegment>& segments
    );

    // End-to-end v15 render + anti-injection Tekken tokenization + Pixtral image preprocessing.
    static Mistral5RenderedTokens render_tokens(
        const TekkenTokenizer& tokenizer,
        const ChatTemplateRequest& req
    );
};

// Configuration for Mistral5StreamParser.
struct Mistral5StreamParserConfig {
    // False by default for Mistral 5 v15 (the model emits [THINK]...[/THINK] itself after [/INST]).
    // Set true when continuing generation from an unclosed [THINK] prefix.
    bool start_in_thinking = false;

    // Prefix for auto-generated tool call IDs when [CALL_ID] is not emitted (v13/v15).
    std::string call_id_prefix = "call_";
};

// ============================================================================
// Mistral5StreamParser: streaming + complete [THINK] / [TOOL_CALLS]...[ARGS]... parser
// ============================================================================
class Mistral5StreamParser {
public:
    explicit Mistral5StreamParser(Mistral5StreamParserConfig cfg = {});

    // Feed arbitrary raw UTF-8/partial bytes (from KEEP-mode decoded text, even 1 byte at a time).
    // Buffers incomplete multi-byte UTF-8 sequences and partial control tags across calls.
    StreamDelta feed(std::string_view chunk_bytes);

    // Feed a single Tekken token ID directly. Distinguishes real special control tokens
    // ([THINK], [/THINK], [TOOL_CALLS], [CALL_ID], [ARGS], </s>) from literal ASCII text
    // inside JSON arguments or content with zero false positives.
    StreamDelta feed_token(int32_t token_id, const TekkenTokenizer& tokenizer);

    // Flush any remaining buffered bytes / pending tool call at end-of-generation.
    StreamDelta finish();

    // Reset state for a new assistant turn.
    void reset();

    bool has_tool_calls() const noexcept { return emitted_tool_count_ > 0; }
    int32_t tool_call_count() const noexcept { return emitted_tool_count_; }

    // Non-streaming convenience wrappers.
    static ParsedAssistantMessage parse_complete(
        std::string_view full_text,
        const Mistral5StreamParserConfig& cfg = {}
    );
    static ParsedAssistantMessage parse_tokens(
        const std::vector<int32_t>& token_ids,
        const TekkenTokenizer& tokenizer,
        const Mistral5StreamParserConfig& cfg = {}
    );

private:
    enum class Phase {
        ThinkingStart,
        InThinking,
        Content,
        ToolName,
        ToolCallId,
        ToolArgs,
        Done
    };

    void drain_utf8(std::string_view incoming, bool is_eof, std::string& out_valid);
    void process_valid_utf8(std::string_view text, StreamDelta& delta);
    void flush_token_bytes_as_literal(bool is_eof, StreamDelta& delta);
    void append_literal_to_phase(std::string_view text, StreamDelta& delta);
    void finalize_current_tool_call(StreamDelta& delta);
    void handle_control_transition(std::string_view tag, StreamDelta& delta);

    Mistral5StreamParserConfig cfg_;
    Phase phase_ = Phase::Content;
    std::string utf8_pending_;
    std::string buf_;
    std::string cur_tool_name_;
    std::string cur_tool_call_id_;
    std::string cur_tool_args_;
    int32_t emitted_tool_count_ = 0;
    bool finished_ = false;
};

// ============================================================================
// Qwen4StreamParser: streaming + complete <think> / XML <tool_call> / UTF-8 parser
// ============================================================================
class Qwen4StreamParser {
public:
    explicit Qwen4StreamParser(StreamParserConfig cfg = {});

    // Feed an arbitrary chunk of raw model output bytes (even 1 byte at a time).
    // Buffers incomplete UTF-8 multi-byte codepoints and partial protocol tags
    // across calls so every returned delta contains only valid UTF-8 and clean splits.
    StreamDelta feed(std::string_view chunk_bytes);

    // Flush any remaining buffered text/UTF-8 at end-of-generation.
    StreamDelta finish();

    // Reset state to parse a new assistant turn with the same configuration.
    void reset();

    bool has_tool_calls() const noexcept { return emitted_tool_count_ > 0; }
    int32_t tool_call_count() const noexcept { return emitted_tool_count_; }

    // Non-streaming convenience wrapper: parses a full assistant response string.
    static ParsedAssistantMessage parse_complete(
        std::string_view full_text,
        const StreamParserConfig& cfg = {}
    );

    // Exact port of qwen4_detector.py's JSON-Schema type-aware _decode_value().
    static JsonValue decode_tool_value(
        std::string_view raw,
        const JsonValue* schema = nullptr
    );

private:
    enum class Phase {
        Initial,          // Checking if output starts with "<think>" (when !start_in_thinking)
        ThinkingStart,    // At offset 0 of prefilled thinking: checks redundant "<think>" or immediate "</think>"
        InThinking,       // Inside <think>...</think>, scanning for "</think>"
        Content,          // Normal assistant content, scanning for "<tool_call>"
        ToolCalls         // After first "<tool_call>", extracting complete XML tool calls
    };

    enum class ToolParseStep {
        NeedMoreData,
        RejectedNotToolCall,
        ConsumedToolCall
    };

    void drain_utf8(std::string_view incoming, bool is_eof, std::string& out_valid);
    void process_valid_utf8(std::string_view text, StreamDelta& delta);
    void process_thinking(std::string_view text, StreamDelta& delta);
    void process_content(std::string_view text, StreamDelta& delta);
    void extract_tool_calls(StreamDelta& delta);
    ToolParseStep step_tool_call(StreamDelta& delta);
    std::string_view remaining_content_view() const noexcept;
    void consume_content(size_t n);
    void flush_post_tool_ws(StreamDelta& delta);
    void reset_tool_scan_state() noexcept;

    StreamParserConfig cfg_;
    Phase phase_ = Phase::Initial;
    std::string utf8_pending_;
    std::string tag_buf_;      // Pending partial tag buffer for Initial / ThinkingStart / InThinking
    std::string content_buf_;  // Pending normal tail (<= 10 bytes) or active tool-call XML buffer
    size_t content_offset_ = 0;
    std::string post_tool_ws_;
    bool after_tool_call_ = false;
    bool tool_header_matched_ = false;
    size_t tool_name_start_ = 0;
    size_t tool_name_end_ = 0;
    size_t tool_body_start_ = 0;
    size_t tool_scan_pos_ = 0;
    int32_t emitted_tool_count_ = 0;
    bool finished_ = false;
};

// ============================================================================
// Shared Encoding & JSON Formatting Utilities
// ============================================================================

// Serialize JsonValue matching Python's `json.dumps(v, ensure_ascii=False)`
// (single-line, ", " and ": " separators, whole-number floats with ".0").
std::string dump_json_python(const JsonValue& val);

// Serialize JsonValue as strict compact single-line RFC-8259 JSON (no extra spaces/newlines).
std::string dump_json_compact(const JsonValue& val);

// Base64 decode (accepts standard +/ and URL-safe -_, ignores ASCII whitespace).
// Throws std::invalid_argument on malformed input.
std::vector<uint8_t> base64_decode(std::string_view input);

// Base64 encode (standard alphabet with '=' padding).
std::string base64_encode(const uint8_t* data, size_t size);

// Validate strict RFC-3629 UTF-8.
bool is_valid_utf8(std::string_view s) noexcept;

} // namespace hm
