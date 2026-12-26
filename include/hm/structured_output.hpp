#pragma once

#include "hm/json.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hm {

// ============================================================================
// Response Format & Tool Choice Specifications
// ============================================================================

enum class ResponseFormatType : uint8_t {
    Text = 0,
    JsonObject = 1,
    JsonSchema = 2,
};

struct ResponseFormatSpec {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string schema_name;
    std::string schema_description;
    JsonValue schema;
    bool strict = false;

    bool active() const noexcept { return type != ResponseFormatType::Text; }
};

enum class ToolChoiceMode : uint8_t {
    Auto = 0,
    None = 1,
    Required = 2,
    ForcedFunction = 3,
};

struct ToolChoiceSpec {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string forced_function_name; // non-empty when mode == ForcedFunction
};

enum class ToolCallFormat : uint8_t {
    Qwen4 = 0,    // <tool_call>\n<function=NAME>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
    Bailing = 1,  // <tool_call>NAME\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>
    Mistral5 = 2, // [TOOL_CALLS]NAME[ARGS]{...} (with [THINK]...[/THINK] reasoning tags)
};

// Parse OpenAI `response_format` JSON value:
//   null / {"type":"text"}
//   {"type":"json_object"}
//   {"type":"json_schema","json_schema":{"name":"...","schema":{...},"strict":true}}
// Throws std::invalid_argument on malformed input.
ResponseFormatSpec parse_response_format(const JsonValue& rf);

// Parse OpenAI (or Anthropic) `tool_choice` JSON value:
//   null / "auto" / "none" / "required"
//   {"type":"function","function":{"name":"..."}}
//   {"type":"auto"|"any"|"none"|"tool","name":"..."}
// If `tools` is non-null, validates that ForcedFunction references a declared tool
// and that Required is not used with an empty tools list.
// Throws std::invalid_argument on malformed input.
ToolChoiceSpec parse_tool_choice(
    const JsonValue& tc,
    const std::vector<JsonValue>* tools = nullptr
);

// ============================================================================
// JsonSchemaConstraint: Zero-Dependency Incremental JSON + JSON-Schema PDA/DFA
// ============================================================================

class JsonSchemaConstraint {
public:
    // Default: accepts any valid RFC-8259 JSON document.
    JsonSchemaConstraint();

    // Compile constraint from a JSON Schema object (or boolean schema).
    explicit JsonSchemaConstraint(const JsonValue& schema, bool strict = false);

    // Copyable & movable (compiled schema is shared via immutable shared_ptr).
    JsonSchemaConstraint(const JsonSchemaConstraint&);
    JsonSchemaConstraint& operator=(const JsonSchemaConstraint&);
    JsonSchemaConstraint(JsonSchemaConstraint&&) noexcept;
    JsonSchemaConstraint& operator=(JsonSchemaConstraint&&) noexcept;
    ~JsonSchemaConstraint();

    // Construct a constraint matching OpenAI `{"type":"json_object"}` (root must be an object).
    static JsonSchemaConstraint json_object();

    // Construct a constraint from a JSON Schema object.
    static JsonSchemaConstraint from_schema(const JsonValue& schema, bool strict = false);

    // Construct from a parsed ResponseFormatSpec (throws if type == Text).
    static JsonSchemaConstraint from_response_format(const ResponseFormatSpec& spec);

    // Reset incremental parser state back to empty prefix.
    void reset();

    // Test whether `piece` can validly extend the JSON text generated so far (does not mutate).
    bool can_accept_bytes(std::string_view piece) const;

    // Advance parser state by `piece`. Returns false (leaving state unchanged) if invalid.
    bool accept_bytes(std::string_view piece);

    // Convenience: validate a complete JSON document against this schema without mutating state.
    bool validate_complete(std::string_view full_json) const;

    // True iff the bytes fed so far form a complete, schema-valid JSON document.
    bool is_complete() const noexcept;

    // Compute per-token binary mask (1 = allowed, 0 = forbidden) across `vocab_pieces`.
    // If `eos_token_ids` is non-empty, each EOS token is allowed iff `is_complete()`.
    // Returns the number of allowed tokens.
    size_t build_allowed_token_mask(
        std::span<const std::string_view> vocab_pieces,
        std::vector<uint8_t>& out_mask,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t build_allowed_token_mask(
        const std::vector<std::string>& vocab_pieces,
        std::vector<uint8_t>& out_mask,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    // Mask FP32 logits in-place: disallowed tokens are set to -infinity.
    // Returns the number of allowed tokens.
    size_t mask_logits(
        float* logits,
        size_t vocab_size,
        std::span<const std::string_view> vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t mask_logits(
        std::vector<float>& logits,
        const std::vector<std::string>& vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t mask_logits(
        std::vector<float>& logits,
        std::span<const std::string_view> vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    struct CompiledSchema;
    struct StateSet;

private:
    explicit JsonSchemaConstraint(std::shared_ptr<const CompiledSchema> schema);

    std::shared_ptr<const CompiledSchema> schema_;
    std::unique_ptr<StateSet> state_;
};

// ============================================================================
// StructuredConstraint: Unified response_format + tool_choice Constraint Engine
// ============================================================================

class StructuredConstraint {
public:
    StructuredConstraint() = default;

    // Parse `response_format` and `tool_choice` directly from an OpenAI/Anthropic request body.
    static StructuredConstraint from_request(
        const JsonValue& raw_body,
        const std::vector<JsonValue>* tools = nullptr,
        ToolCallFormat tool_format = ToolCallFormat::Qwen4,
        bool start_in_thinking = false
    );

    // Construct from pre-parsed specs.
    static StructuredConstraint create(
        ResponseFormatSpec response_format,
        ToolChoiceSpec tool_choice = {},
        ToolCallFormat tool_format = ToolCallFormat::Qwen4,
        bool start_in_thinking = false,
        const std::vector<JsonValue>* tools = nullptr
    );

    const ResponseFormatSpec& response_format() const noexcept { return response_format_; }
    const ToolChoiceSpec& tool_choice() const noexcept { return tool_choice_; }
    ToolCallFormat tool_format() const noexcept { return tool_format_; }

    bool has_json_constraint() const noexcept { return json_constraint_.has_value(); }
    bool has_tool_constraint() const noexcept { return tool_choice_.mode != ToolChoiceMode::Auto; }
    bool is_active() const noexcept { return has_json_constraint() || has_tool_constraint(); }
    bool in_thinking() const noexcept { return in_thinking_; }

    const JsonSchemaConstraint* json_constraint() const noexcept {
        return json_constraint_ ? &(*json_constraint_) : nullptr;
    }

    // Return the forced XML tool-call prefix for ForcedFunction / Required tool_choice,
    // or empty string for Auto / None:
    //   Qwen4   ForcedFunction("fn") -> "<tool_call>\n<function=fn>\n"
    //   Qwen4   Required             -> "<tool_call>\n<function="
    //   Bailing ForcedFunction("fn") -> "<tool_call>fn\n"
    //   Bailing Required             -> "<tool_call>"
    std::string forced_prefix() const { return forced_prefix(tool_format_); }
    std::string forced_prefix(ToolCallFormat fmt) const;

    // True when tool_choice == "none".
    bool should_forbid_tool_calls() const noexcept {
        return tool_choice_.mode == ToolChoiceMode::None;
    }

    // Return token IDs in `vocab_pieces` that introduce or close `<tool_call>` when
    // tool_choice == "none" (empty vector otherwise).
    std::vector<int32_t> forbid_tool_call_tokens(
        std::span<const std::string_view> vocab_pieces
    ) const;

    std::vector<int32_t> forbid_tool_call_tokens(
        const std::vector<std::string>& vocab_pieces
    ) const;

    // Reset incremental tracking state to the beginning of assistant generation.
    void reset();

    // Inform the constraint that `forced_prefix()` has already been appended to the prompt
    // tokens so generation continues directly after the forced prefix.
    void mark_prefix_injected();

    // Incremental byte-level validation and advancement.
    bool can_accept_bytes(std::string_view piece) const;
    bool accept_bytes(std::string_view piece);
    bool is_complete() const noexcept;

    // Unified vocab mask & logit masking combining response_format, tool_choice,
    // and optional `<think>...</think>` prefix bypass.
    size_t build_allowed_token_mask(
        std::span<const std::string_view> vocab_pieces,
        std::vector<uint8_t>& out_mask,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t build_allowed_token_mask(
        const std::vector<std::string>& vocab_pieces,
        std::vector<uint8_t>& out_mask,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t mask_logits(
        float* logits,
        size_t vocab_size,
        std::span<const std::string_view> vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t mask_logits(
        std::vector<float>& logits,
        const std::vector<std::string>& vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

    size_t mask_logits(
        std::vector<float>& logits,
        std::span<const std::string_view> vocab_pieces,
        std::span<const int32_t> eos_token_ids = {}
    ) const;

private:
    bool can_accept_post_thinking(std::string_view piece) const;
    bool accept_post_thinking(std::string_view piece);

    ResponseFormatSpec response_format_;
    ToolChoiceSpec tool_choice_;
    ToolCallFormat tool_format_ = ToolCallFormat::Qwen4;
    bool start_in_thinking_ = false;
    bool in_thinking_ = false;
    std::string think_tail_;

    std::optional<JsonSchemaConstraint> json_constraint_;

    std::string forced_prefix_cached_;
    size_t prefix_pos_ = 0;
    bool saw_tool_call_close_ = false;
    std::string tool_tail_;

    // Mistral 5 extensions (active only when tool_format_ == ToolCallFormat::Mistral5):
    // - mistral_think_pending_: when start_in_thinking_ == true, allows optional leading [THINK]
    //   (prompt ends at [/INST]) before entering post-thinking JSON/tool constraints.
    // - mistral_saw_args_ / mistral_args_json_: tracks [TOOL_CALLS]name[ARGS]{...} JSON closure.
    bool mistral_think_pending_ = false;
    bool mistral_saw_args_ = false;
    bool mistral_saw_name_char_ = false;
    std::string mistral_tool_name_buf_;
    std::vector<std::string> allowed_tool_names_;
    std::optional<JsonSchemaConstraint> mistral_args_json_;
};

} // namespace hm
