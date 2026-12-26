#include "hm/structured_output.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace hm {
namespace {

constexpr uint8_t kTypeNull   = 1u << 0;
constexpr uint8_t kTypeBool   = 1u << 1;
constexpr uint8_t kTypeInt    = 1u << 2;
constexpr uint8_t kTypeNumber = 1u << 3;
constexpr uint8_t kTypeString = 1u << 4;
constexpr uint8_t kTypeArray  = 1u << 5;
constexpr uint8_t kTypeObject = 1u << 6;
constexpr uint8_t kTypeAny    = 0x7Fu;

constexpr uint32_t kAnySchemaId = 0;
constexpr size_t kMaxNestingDepth = 64;
constexpr size_t kMaxParallelStates = 24;
constexpr size_t kMaxNumberLength = 64;

constexpr std::string_view kThinkCloseTag = "</think>";
constexpr std::string_view kToolCallOpenTag = "<tool_call>";
constexpr std::string_view kToolCallCloseTag = "</tool_call>";

constexpr std::string_view kMistralThinkOpenTag = "[THINK]";
constexpr std::string_view kMistralThinkCloseTag = "[/THINK]";
constexpr std::string_view kMistralToolCallsTag = "[TOOL_CALLS]";
constexpr std::string_view kMistralArgsTag = "[ARGS]";

inline bool is_json_ws(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_num_delim(uint8_t c) noexcept {
    return is_json_ws(c) || c == ',' || c == '}' || c == ']';
}

inline int hex_digit_val(uint8_t c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

uint8_t parse_type_name(std::string_view s) {
    if (s == "null") return kTypeNull;
    if (s == "boolean") return kTypeBool;
    if (s == "integer") return kTypeInt;
    if (s == "number") return kTypeNumber;
    if (s == "string") return kTypeString;
    if (s == "array") return kTypeArray;
    if (s == "object") return kTypeObject;
    throw std::invalid_argument("Unsupported JSON Schema type: '" + std::string(s) + "'");
}

std::string unescape_json_pointer_token(std::string_view tok) {
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size(); ++i) {
        if (tok[i] == '~' && i + 1 < tok.size()) {
            if (tok[i + 1] == '1') {
                out.push_back('/');
                ++i;
                continue;
            }
            if (tok[i + 1] == '0') {
                out.push_back('~');
                ++i;
                continue;
            }
        }
        out.push_back(tok[i]);
    }
    return out;
}

const JsonValue* resolve_json_pointer(const JsonValue& root, std::string_view ref) {
    if (ref == "#") return &root;
    if (!ref.starts_with("#/")) return nullptr;
    const JsonValue* cur = &root;
    size_t pos = 2;
    while (pos <= ref.size()) {
        size_t slash = ref.find('/', pos);
        if (slash == std::string_view::npos) slash = ref.size();
        std::string key = unescape_json_pointer_token(ref.substr(pos, slash - pos));
        if (!cur->is_object()) return nullptr;
        cur = cur->find(key);
        if (!cur) return nullptr;
        if (slash == ref.size()) break;
        pos = slash + 1;
    }
    return cur;
}

std::string extract_tool_name(const JsonValue& tool) {
    if (!tool.is_object()) return {};
    if (const auto* fn = tool.find("function"); fn && fn->is_object()) {
        if (const auto* n = fn->find("name"); n && n->is_string()) {
            return n->as_string();
        }
    }
    if (const auto* n = tool.find("name"); n && n->is_string()) {
        return n->as_string();
    }
    return {};
}

// ============================================================================
// Compiled Schema Arena
// ============================================================================

struct PropertySpec {
    std::string name;
    uint32_t schema_id = kAnySchemaId;
    bool required = false;
};

struct SchemaNode {
    uint8_t allowed_types = kTypeAny;

    // Union branches (anyOf / oneOf). Non-empty => expand on value entry.
    std::vector<uint32_t> union_branches;

    // Enum / const constraints
    bool has_enum = false;
    bool enum_allows_null = false;
    bool enum_allows_true = false;
    bool enum_allows_false = false;
    std::vector<std::string> enum_strings;
    std::vector<int64_t> enum_ints;
    std::vector<std::string> enum_int_strings;
    std::vector<double> enum_numbers;

    // Object constraints
    std::vector<PropertySpec> properties;
    uint64_t required_bits_lo = 0; // bit i set iff properties[i].required for i < 64
    std::vector<uint32_t> required_indices_hi; // required property indices >= 64
    bool allow_additional_properties = true;
    uint32_t additional_properties_schema_id = kAnySchemaId;

    // Array constraints
    uint32_t items_schema_id = kAnySchemaId;
    std::optional<uint32_t> min_items;
    std::optional<uint32_t> max_items;

    // String constraints
    std::optional<uint32_t> min_length;
    std::optional<uint32_t> max_length;

    // Numeric constraints
    std::optional<double> minimum;
    bool exclusive_minimum = false;
    std::optional<double> maximum;
    bool exclusive_maximum = false;
};

} // namespace

struct JsonSchemaConstraint::CompiledSchema {
    std::vector<SchemaNode> nodes;
    uint32_t root_id = kAnySchemaId;

    CompiledSchema() {
        SchemaNode any_node;
        any_node.allowed_types = kTypeAny;
        any_node.allow_additional_properties = true;
        any_node.additional_properties_schema_id = kAnySchemaId;
        any_node.items_schema_id = kAnySchemaId;
        nodes.push_back(std::move(any_node));
    }

    static std::shared_ptr<const CompiledSchema> compile(const JsonValue& root_schema, bool strict) {
        auto cs = std::make_shared<CompiledSchema>();
        std::unordered_map<std::string, uint32_t> ref_cache;
        cs->root_id = cs->compile_node(root_schema, root_schema, strict, ref_cache, 0);
        return cs;
    }

    static std::shared_ptr<const CompiledSchema> compile_json_object() {
        auto cs = std::make_shared<CompiledSchema>();
        SchemaNode obj;
        obj.allowed_types = kTypeObject;
        obj.allow_additional_properties = true;
        obj.additional_properties_schema_id = kAnySchemaId;
        cs->nodes.push_back(std::move(obj));
        cs->root_id = 1;
        return cs;
    }

    static std::shared_ptr<const CompiledSchema> compile_any() {
        return std::make_shared<CompiledSchema>();
    }

private:
    uint32_t compile_node(
        const JsonValue& schema,
        const JsonValue& root_doc,
        bool strict,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth
    ) {
        if (depth > 64) {
            throw std::invalid_argument("JSON Schema nesting depth exceeded");
        }
        if (schema.is_bool()) {
            if (schema.as_bool()) return kAnySchemaId;
            uint32_t id = static_cast<uint32_t>(nodes.size());
            SchemaNode never;
            never.allowed_types = 0;
            nodes.push_back(std::move(never));
            return id;
        }
        if (!schema.is_object()) {
            throw std::invalid_argument("JSON Schema must be an object or boolean");
        }

        // $ref resolution with cycle-safe placeholder allocation
        if (const auto* refv = schema.find("$ref"); refv && refv->is_string()) {
            const std::string& ref_str = refv->as_string();
            auto it = ref_cache.find(ref_str);
            if (it != ref_cache.end()) {
                return it->second;
            }
            const JsonValue* target = resolve_json_pointer(root_doc, ref_str);
            if (!target) {
                throw std::invalid_argument("Unresolvable JSON Schema $ref: '" + ref_str + "'");
            }
            uint32_t id = static_cast<uint32_t>(nodes.size());
            nodes.emplace_back();
            ref_cache.emplace(ref_str, id);
            populate_node(id, *target, root_doc, strict, ref_cache, depth + 1);
            return id;
        }

        // Single-element allOf shortcut (common in Pydantic $ref wrappers)
        if (const auto* allof = schema.find("allOf"); allof && allof->is_array() && !allof->as_array().empty()) {
            if (allof->as_array().size() == 1 && schema.as_object().size() == 1) {
                return compile_node(allof->as_array()[0], root_doc, strict, ref_cache, depth + 1);
            }
        }

        uint32_t id = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        populate_node(id, schema, root_doc, strict, ref_cache, depth);
        return id;
    }

    void populate_node(
        uint32_t id,
        const JsonValue& schema,
        const JsonValue& root_doc,
        bool strict,
        std::unordered_map<std::string, uint32_t>& ref_cache,
        int depth
    ) {
        if (schema.is_bool()) {
            SchemaNode n;
            n.allowed_types = schema.as_bool() ? kTypeAny : 0;
            nodes[id] = std::move(n);
            return;
        }
        if (!schema.is_object()) {
            throw std::invalid_argument("JSON Schema node must be an object");
        }

        // Handle $ref inside referenced target
        if (const auto* refv = schema.find("$ref"); refv && refv->is_string()) {
            uint32_t target_id = compile_node(schema, root_doc, strict, ref_cache, depth + 1);
            if (target_id != id) {
                nodes[id] = nodes[target_id];
            }
            return;
        }

        // anyOf / oneOf union
        for (std::string_view ukey : {"anyOf", "oneOf"}) {
            if (const auto* uarr = schema.find(ukey); uarr && uarr->is_array() && !uarr->as_array().empty()) {
                std::vector<uint32_t> branches;
                branches.reserve(uarr->as_array().size());
                for (const auto& b : uarr->as_array()) {
                    branches.push_back(compile_node(b, root_doc, strict, ref_cache, depth + 1));
                }
                SchemaNode n;
                n.union_branches = std::move(branches);
                nodes[id] = std::move(n);
                return;
            }
        }

        SchemaNode n;
        bool explicit_type = false;

        if (const auto* ty = schema.find("type"); ty && !ty->is_null()) {
            explicit_type = true;
            n.allowed_types = 0;
            if (ty->is_string()) {
                n.allowed_types |= parse_type_name(ty->as_string());
            } else if (ty->is_array()) {
                for (const auto& item : ty->as_array()) {
                    if (!item.is_string()) {
                        throw std::invalid_argument("JSON Schema 'type' array items must be strings");
                    }
                    n.allowed_types |= parse_type_name(item.as_string());
                }
            } else {
                throw std::invalid_argument("JSON Schema 'type' must be a string or array of strings");
            }
        }

        if (const auto* nullable = schema.find("nullable"); nullable && nullable->is_bool() && nullable->as_bool()) {
            if (explicit_type) {
                n.allowed_types |= kTypeNull;
            }
        }

        // enum / const
        auto apply_enum_values = [&](const JsonValue::Array& vals) {
            n.has_enum = true;
            uint8_t enum_types = 0;
            for (const auto& v : vals) {
                if (v.is_null()) {
                    n.enum_allows_null = true;
                    enum_types |= kTypeNull;
                } else if (v.is_bool()) {
                    if (v.as_bool()) n.enum_allows_true = true;
                    else n.enum_allows_false = true;
                    enum_types |= kTypeBool;
                } else if (v.is_int()) {
                    n.enum_ints.push_back(v.as_int());
                    n.enum_int_strings.push_back(std::to_string(v.as_int()));
                    enum_types |= kTypeInt;
                } else if (v.is_double()) {
                    n.enum_numbers.push_back(v.as_double());
                    enum_types |= kTypeNumber;
                } else if (v.is_string()) {
                    n.enum_strings.push_back(v.as_string());
                    enum_types |= kTypeString;
                } else if (v.is_array()) {
                    enum_types |= kTypeArray;
                } else if (v.is_object()) {
                    enum_types |= kTypeObject;
                }
            }
            if (explicit_type) {
                // Allow int enum values when schema declares type: "number"
                if ((n.allowed_types & kTypeNumber) && (enum_types & kTypeInt)) {
                    enum_types |= kTypeNumber;
                }
                n.allowed_types &= enum_types;
            } else {
                n.allowed_types = enum_types;
                explicit_type = true;
            }
        };

        if (const auto* ev = schema.find("enum"); ev && ev->is_array()) {
            apply_enum_values(ev->as_array());
        } else if (const auto* cv = schema.find("const")) {
            JsonValue::Array single;
            single.push_back(*cv);
            apply_enum_values(single);
        }

        // Infer type if omitted and properties/items are present
        const auto* props = schema.find("properties");
        const auto* req_arr = schema.find("required");
        const auto* items = schema.find("items");
        const bool has_properties = (props && props->is_object());
        if (!explicit_type) {
            if (has_properties || (req_arr && req_arr->is_array())) {
                n.allowed_types = kTypeObject;
            } else if (items != nullptr) {
                n.allowed_types = kTypeArray;
            }
        }

        // Object properties
        if (has_properties) {
            for (const auto& [k, v] : props->as_object()) {
                uint32_t prop_schema_id = compile_node(v, root_doc, strict, ref_cache, depth + 1);
                n.properties.push_back(PropertySpec{k, prop_schema_id, false});
            }
        }

        if (req_arr && req_arr->is_array()) {
            for (const auto& r : req_arr->as_array()) {
                if (!r.is_string()) {
                    throw std::invalid_argument("JSON Schema 'required' entries must be strings");
                }
                const std::string& rname = r.as_string();
                bool found = false;
                for (auto& p : n.properties) {
                    if (p.name == rname) {
                        p.required = true;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    n.properties.push_back(PropertySpec{rname, kAnySchemaId, true});
                }
            }
        }

        for (size_t i = 0; i < n.properties.size(); ++i) {
            if (n.properties[i].required) {
                if (i < 64) {
                    n.required_bits_lo |= (uint64_t{1} << i);
                } else {
                    n.required_indices_hi.push_back(static_cast<uint32_t>(i));
                }
            }
        }

        // additionalProperties
        if (const auto* ap = schema.find("additionalProperties")) {
            if (ap->is_bool()) {
                n.allow_additional_properties = ap->as_bool();
                n.additional_properties_schema_id = kAnySchemaId;
            } else if (ap->is_object()) {
                n.allow_additional_properties = true;
                n.additional_properties_schema_id = compile_node(*ap, root_doc, strict, ref_cache, depth + 1);
            } else {
                throw std::invalid_argument("JSON Schema 'additionalProperties' must be a boolean or object");
            }
        } else {
            // In strict mode, objects with declared properties default to closed additionalProperties.
            n.allow_additional_properties = !(strict && has_properties);
            n.additional_properties_schema_id = kAnySchemaId;
        }

        // Array items & length bounds
        if (items) {
            if (items->is_bool()) {
                if (!items->as_bool()) {
                    n.max_items = 0;
                }
                n.items_schema_id = kAnySchemaId;
            } else if (items->is_object()) {
                n.items_schema_id = compile_node(*items, root_doc, strict, ref_cache, depth + 1);
            } else {
                throw std::invalid_argument("JSON Schema 'items' must be an object or boolean");
            }
        }
        if (const auto* mi = schema.find("minItems"); mi && mi->is_int() && mi->as_int() >= 0) {
            n.min_items = static_cast<uint32_t>(mi->as_int());
        }
        if (const auto* ma = schema.find("maxItems"); ma && ma->is_int() && ma->as_int() >= 0) {
            n.max_items = static_cast<uint32_t>(ma->as_int());
        }

        // String length bounds
        if (const auto* ml = schema.find("minLength"); ml && ml->is_int() && ml->as_int() >= 0) {
            n.min_length = static_cast<uint32_t>(ml->as_int());
        }
        if (const auto* xl = schema.find("maxLength"); xl && xl->is_int() && xl->as_int() >= 0) {
            n.max_length = static_cast<uint32_t>(xl->as_int());
        }

        // Numeric bounds (supports both Draft 4 bool and Draft 6+/2020-12 numeric exclusiveMinimum/Maximum)
        if (const auto* mn = schema.find("minimum"); mn && mn->is_number()) {
            n.minimum = mn->as_double();
        }
        if (const auto* emn = schema.find("exclusiveMinimum")) {
            if (emn->is_bool()) {
                n.exclusive_minimum = emn->as_bool();
            } else if (emn->is_number()) {
                n.minimum = emn->as_double();
                n.exclusive_minimum = true;
            }
        }
        if (const auto* mx = schema.find("maximum"); mx && mx->is_number()) {
            n.maximum = mx->as_double();
        }
        if (const auto* emx = schema.find("exclusiveMaximum")) {
            if (emx->is_bool()) {
                n.exclusive_maximum = emx->as_bool();
            } else if (emx->is_number()) {
                n.maximum = emx->as_double();
                n.exclusive_maximum = true;
            }
        }

        // allOf merging (when combined with sibling fields or >1 elements)
        if (const auto* allof = schema.find("allOf"); allof && allof->is_array()) {
            for (const auto& sub : allof->as_array()) {
                uint32_t sub_id = compile_node(sub, root_doc, strict, ref_cache, depth + 1);
                const SchemaNode& sn = nodes[sub_id];
                if (sn.union_branches.empty()) {
                    n.allowed_types &= sn.allowed_types;
                    for (const auto& p : sn.properties) {
                        bool exists = false;
                        for (auto& dst : n.properties) {
                            if (dst.name == p.name) {
                                dst.required = dst.required || p.required;
                                exists = true;
                                break;
                            }
                        }
                        if (!exists) n.properties.push_back(p);
                    }
                    if (!sn.allow_additional_properties) n.allow_additional_properties = false;
                    if (sn.min_items && (!n.min_items || *sn.min_items > *n.min_items)) n.min_items = sn.min_items;
                    if (sn.max_items && (!n.max_items || *sn.max_items < *n.max_items)) n.max_items = sn.max_items;
                    if (sn.min_length && (!n.min_length || *sn.min_length > *n.min_length)) n.min_length = sn.min_length;
                    if (sn.max_length && (!n.max_length || *sn.max_length < *n.max_length)) n.max_length = sn.max_length;
                    if (sn.minimum && (!n.minimum || *sn.minimum > *n.minimum)) {
                        n.minimum = sn.minimum;
                        n.exclusive_minimum = sn.exclusive_minimum;
                    }
                    if (sn.maximum && (!n.maximum || *sn.maximum < *n.maximum)) {
                        n.maximum = sn.maximum;
                        n.exclusive_maximum = sn.exclusive_maximum;
                    }
                }
            }
            // Recompute required masks after allOf merge
            n.required_bits_lo = 0;
            n.required_indices_hi.clear();
            for (size_t i = 0; i < n.properties.size(); ++i) {
                if (n.properties[i].required) {
                    if (i < 64) n.required_bits_lo |= (uint64_t{1} << i);
                    else n.required_indices_hi.push_back(static_cast<uint32_t>(i));
                }
            }
        }

        nodes[id] = std::move(n);
    }
};

// ============================================================================
// Incremental PDA State
// ============================================================================

namespace {

enum class FrameKind : uint8_t {
    Root = 0,
    Object = 1,
    Array = 2,
};

enum class FramePhase : uint8_t {
    RootExpectValue = 0,
    RootDone = 1,

    ObjStartOrEnd = 2,
    ObjExpectColon = 3,
    ObjExpectValue = 4,
    ObjAfterValue = 5,
    ObjExpectKey = 6,

    ArrStartOrEnd = 7,
    ArrAfterValue = 8,
    ArrExpectValue = 9,
};

struct Frame {
    FrameKind kind = FrameKind::Root;
    FramePhase phase = FramePhase::RootExpectValue;
    uint32_t schema_id = kAnySchemaId;

    // Object state
    uint64_t seen_prop_bits_lo = 0;
    std::vector<uint32_t> seen_prop_indices_hi;
    std::vector<std::string> seen_extra_keys;
    uint32_t current_value_schema_id = kAnySchemaId;

    // Array state
    uint32_t element_count = 0;

    bool is_prop_seen(size_t idx) const noexcept {
        if (idx < 64) {
            return (seen_prop_bits_lo & (uint64_t{1} << idx)) != 0;
        }
        const uint32_t target = static_cast<uint32_t>(idx);
        for (uint32_t x : seen_prop_indices_hi) {
            if (x == target) return true;
        }
        return false;
    }

    void mark_prop_seen(size_t idx) {
        if (idx < 64) {
            seen_prop_bits_lo |= (uint64_t{1} << idx);
        } else {
            seen_prop_indices_hi.push_back(static_cast<uint32_t>(idx));
        }
    }

    bool all_required_seen(const SchemaNode& node) const noexcept {
        if ((seen_prop_bits_lo & node.required_bits_lo) != node.required_bits_lo) {
            return false;
        }
        for (uint32_t idx : node.required_indices_hi) {
            if (!is_prop_seen(idx)) return false;
        }
        return true;
    }

    bool can_accept_another_key(const SchemaNode& node) const noexcept {
        if (node.allow_additional_properties) return true;
        for (size_t i = 0; i < node.properties.size(); ++i) {
            if (!is_prop_seen(i)) return true;
        }
        return false;
    }

    bool has_extra_key(std::string_view key) const noexcept {
        for (const auto& k : seen_extra_keys) {
            if (k == key) return true;
        }
        return false;
    }
};

enum class LeafMode : uint8_t {
    None = 0,
    ObjectKey = 1,
    StringValue = 2,
    Number = 3,
    Literal = 4,
};

enum class NumStage : uint8_t {
    Sign = 0,
    Zero = 1,
    IntDigits = 2,
    Dot = 3,
    FracDigits = 4,
    ExpSign = 5,
    ExpSignSeen = 6,
    ExpDigits = 7,
};

struct ParserState {
    std::vector<Frame> stack;

    LeafMode leaf_mode = LeafMode::None;
    uint32_t leaf_schema_id = kAnySchemaId;

    // String / ObjectKey state
    bool in_escape = false;
    uint8_t unicode_hex_rem = 0;
    uint16_t unicode_acc = 0;
    uint16_t pending_high_surrogate = 0;
    bool expect_low_surr_bs = false;
    bool expect_low_surr_u = false;
    uint8_t utf8_rem = 0;
    uint8_t utf8_lead = 0;
    bool utf8_check_second = false;
    uint32_t codepoint_count = 0;
    bool track_decoded = false;
    std::string decoded_str;

    // Number state
    NumStage num_stage = NumStage::Sign;
    bool num_allow_float = true;
    std::string num_buf;

    // Literal state (0 = "null", 1 = "true", 2 = "false")
    uint8_t lit_kind = 0;
    uint8_t lit_pos = 0;

    void clear_leaf() noexcept {
        leaf_mode = LeafMode::None;
        leaf_schema_id = kAnySchemaId;
        in_escape = false;
        unicode_hex_rem = 0;
        unicode_acc = 0;
        pending_high_surrogate = 0;
        expect_low_surr_bs = false;
        expect_low_surr_u = false;
        utf8_rem = 0;
        utf8_lead = 0;
        utf8_check_second = false;
        codepoint_count = 0;
        track_decoded = false;
        decoded_str.clear();
        num_buf.clear();
        lit_kind = 0;
        lit_pos = 0;
    }

    void on_value_complete() noexcept {
        Frame& top = stack.back();
        if (top.kind == FrameKind::Root) {
            top.phase = FramePhase::RootDone;
        } else if (top.kind == FrameKind::Object) {
            top.phase = FramePhase::ObjAfterValue;
        } else {
            ++top.element_count;
            top.phase = FramePhase::ArrAfterValue;
        }
    }

    bool number_stage_is_valid_end() const noexcept {
        return num_stage == NumStage::Zero ||
               num_stage == NumStage::IntDigits ||
               num_stage == NumStage::FracDigits ||
               num_stage == NumStage::ExpDigits;
    }

    bool validate_number_complete(const SchemaNode& node) const noexcept {
        if (!number_stage_is_valid_end() || num_buf.empty()) return false;

        const bool is_int_syntax =
            (num_stage == NumStage::Zero || num_stage == NumStage::IntDigits);
        int64_t iv = 0;
        bool has_i64 = false;
        if (is_int_syntax) {
            auto res = std::from_chars(num_buf.data(), num_buf.data() + num_buf.size(), iv);
            has_i64 = (res.ec == std::errc{} && res.ptr == num_buf.data() + num_buf.size());
        }

        char tmp[kMaxNumberLength + 2];
        if (num_buf.size() > kMaxNumberLength) return false;
        std::memcpy(tmp, num_buf.data(), num_buf.size());
        tmp[num_buf.size()] = '\0';
        char* end = nullptr;
        const double dv = std::strtod(tmp, &end);
        if (end != tmp + num_buf.size() || !std::isfinite(dv)) {
            return false;
        }

        if (node.has_enum) {
            bool matched = false;
            if (has_i64) {
                for (int64_t ev : node.enum_ints) {
                    if (ev == iv) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                for (double ev : node.enum_numbers) {
                    if (dv == ev) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched && !has_i64) {
                for (int64_t ev : node.enum_ints) {
                    if (dv == static_cast<double>(ev)) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) return false;
        }

        if (node.minimum.has_value()) {
            if (node.exclusive_minimum) {
                if (!(dv > *node.minimum)) return false;
            } else {
                if (!(dv >= *node.minimum)) return false;
            }
        }
        if (node.maximum.has_value()) {
            if (node.exclusive_maximum) {
                if (!(dv < *node.maximum)) return false;
            } else {
                if (!(dv <= *node.maximum)) return false;
            }
        }
        return true;
    }

    static bool compute_int_bounds(const SchemaNode& node, int64_t& lo, int64_t& hi) noexcept {
        lo = std::numeric_limits<int64_t>::min();
        hi = std::numeric_limits<int64_t>::max();
        constexpr double kSafeMin = -9.0e18;
        constexpr double kSafeMax = 9.0e18;
        if (node.minimum.has_value()) {
            const double m = *node.minimum;
            if (m > kSafeMax) return false;
            if (m >= kSafeMin) {
                lo = node.exclusive_minimum
                         ? (static_cast<int64_t>(std::floor(m)) + 1)
                         : static_cast<int64_t>(std::ceil(m));
            }
        }
        if (node.maximum.has_value()) {
            const double m = *node.maximum;
            if (m < kSafeMin) return false;
            if (m <= kSafeMax) {
                hi = node.exclusive_maximum
                         ? (static_cast<int64_t>(std::ceil(m)) - 1)
                         : static_cast<int64_t>(std::floor(m));
            }
        }
        return lo <= hi;
    }

    static bool int_prefix_can_reach(int64_t prefix, bool is_zero_stage, int64_t lo, int64_t hi) noexcept {
        if (lo > hi) return false;
        if (is_zero_stage) {
            return lo <= 0 && 0 <= hi;
        }
        if (prefix > 0) {
            __int128 p_lo = prefix;
            __int128 p_hi = prefix;
            const __int128 target_lo = lo;
            const __int128 target_hi = hi;
            while (p_lo <= target_hi) {
                if (p_hi >= target_lo) return true;
                if (p_lo > (std::numeric_limits<int64_t>::max() / 10)) break;
                p_lo = p_lo * 10;
                p_hi = p_hi * 10 + 9;
            }
            return false;
        }
        if (prefix < 0) {
            __int128 p_lo = prefix;
            __int128 p_hi = prefix;
            const __int128 target_lo = lo;
            const __int128 target_hi = hi;
            while (p_hi >= target_lo) {
                if (p_lo <= target_hi) return true;
                if (p_hi < (std::numeric_limits<int64_t>::min() / 10)) break;
                p_lo = p_lo * 10 - 9;
                p_hi = p_hi * 10;
            }
            return false;
        }
        return lo <= 0 && 0 <= hi;
    }

    bool check_early_number_prefix(const SchemaNode& node) const noexcept {
        // Exact integer enum prefix check when all enum numbers are integers
        if (node.has_enum && node.enum_numbers.empty() && !node.enum_int_strings.empty()) {
            bool any_prefix = false;
            for (const auto& s : node.enum_int_strings) {
                if (s.size() >= num_buf.size() &&
                    std::string_view(s).starts_with(num_buf)) {
                    any_prefix = true;
                    break;
                }
            }
            if (!any_prefix) return false;
        }

        // Exact dead-end-free integer interval reachability when fractional digits are disallowed
        if (!num_allow_float && (node.minimum.has_value() || node.maximum.has_value())) {
            int64_t lo = 0;
            int64_t hi = 0;
            if (!compute_int_bounds(node, lo, hi)) return false;
            if (num_stage == NumStage::Sign) {
                return lo < 0;
            }
            if (num_stage == NumStage::Zero || num_stage == NumStage::IntDigits) {
                int64_t iv = 0;
                auto res = std::from_chars(num_buf.data(), num_buf.data() + num_buf.size(), iv);
                if (res.ec == std::errc{} && res.ptr == num_buf.data() + num_buf.size()) {
                    if (!int_prefix_can_reach(iv, num_stage == NumStage::Zero, lo, hi)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool is_complete(const JsonSchemaConstraint::CompiledSchema& cs) const noexcept {
        if (stack.size() != 1 || stack[0].kind != FrameKind::Root) {
            return false;
        }
        if (leaf_mode == LeafMode::None) {
            return stack[0].phase == FramePhase::RootDone;
        }
        if (leaf_mode == LeafMode::Number && stack[0].phase == FramePhase::RootExpectValue) {
            return validate_number_complete(cs.nodes[leaf_schema_id]);
        }
        return false;
    }

    bool check_string_prefix_ok(const JsonSchemaConstraint::CompiledSchema& cs) const noexcept {
        if (leaf_mode == LeafMode::ObjectKey) {
            const Frame& obj = stack.back();
            const SchemaNode& node = cs.nodes[obj.schema_id];
            if (node.allow_additional_properties) return true;
            for (size_t i = 0; i < node.properties.size(); ++i) {
                if (obj.is_prop_seen(i)) continue;
                if (std::string_view(node.properties[i].name).starts_with(decoded_str)) {
                    return true;
                }
            }
            return false;
        }
        if (leaf_mode == LeafMode::StringValue) {
            const SchemaNode& node = cs.nodes[leaf_schema_id];
            if (!node.has_enum) return true;
            for (const auto& ev : node.enum_strings) {
                if (std::string_view(ev).starts_with(decoded_str)) {
                    return true;
                }
            }
            return false;
        }
        return true;
    }

    bool step_string_byte(const JsonSchemaConstraint::CompiledSchema& cs, uint8_t ch) {
        // 1. Mid multi-byte UTF-8 continuation
        if (utf8_rem > 0) {
            if (utf8_check_second) {
                bool ok = false;
                if (utf8_lead == 0xE0u) ok = (ch >= 0xA0u && ch <= 0xBFu);
                else if (utf8_lead == 0xEDu) ok = (ch >= 0x80u && ch <= 0x9Fu);
                else if (utf8_lead == 0xF0u) ok = (ch >= 0x90u && ch <= 0xBFu);
                else if (utf8_lead == 0xF4u) ok = (ch >= 0x80u && ch <= 0x8Fu);
                else ok = ((ch & 0xC0u) == 0x80u);
                if (!ok) return false;
                utf8_check_second = false;
            } else {
                if ((ch & 0xC0u) != 0x80u) return false;
            }
            --utf8_rem;
            if (utf8_rem == 0) {
                ++codepoint_count;
            }
            if (track_decoded) {
                decoded_str.push_back(static_cast<char>(ch));
                if (!check_string_prefix_ok(cs)) return false;
            }
            return true;
        }

        // 2. Waiting for paired low surrogate ("\uXXXX")
        if (expect_low_surr_bs) {
            if (ch != '\\') return false;
            expect_low_surr_bs = false;
            expect_low_surr_u = true;
            return true;
        }
        if (expect_low_surr_u) {
            if (ch != 'u') return false;
            expect_low_surr_u = false;
            unicode_hex_rem = 4;
            unicode_acc = 0;
            return true;
        }

        // 3. Inside \uXXXX hex digits
        if (unicode_hex_rem > 0) {
            const int hv = hex_digit_val(ch);
            if (hv < 0) return false;
            unicode_acc = static_cast<uint16_t>((unicode_acc << 4) | static_cast<uint16_t>(hv));
            --unicode_hex_rem;
            if (unicode_hex_rem == 0) {
                if (pending_high_surrogate != 0) {
                    if (unicode_acc < 0xDC00u || unicode_acc > 0xDFFFu) return false;
                    const uint32_t cp =
                        0x10000u +
                        ((static_cast<uint32_t>(pending_high_surrogate - 0xD800u) << 10) |
                         static_cast<uint32_t>(unicode_acc - 0xDC00u));
                    pending_high_surrogate = 0;
                    ++codepoint_count;
                    if (track_decoded) {
                        append_utf8_cp(decoded_str, cp);
                        if (!check_string_prefix_ok(cs)) return false;
                    }
                } else if (unicode_acc >= 0xD800u && unicode_acc <= 0xDBFFu) {
                    pending_high_surrogate = unicode_acc;
                    expect_low_surr_bs = true;
                } else if (unicode_acc >= 0xDC00u && unicode_acc <= 0xDFFFu) {
                    return false; // Unpaired low surrogate
                } else {
                    ++codepoint_count;
                    if (track_decoded) {
                        append_utf8_cp(decoded_str, unicode_acc);
                        if (!check_string_prefix_ok(cs)) return false;
                    }
                }
            }
            return true;
        }

        // 4. Right after backslash escape
        if (in_escape) {
            in_escape = false;
            char decoded = 0;
            switch (ch) {
                case '"':  decoded = '"'; break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/'; break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                case 'u':
                    unicode_hex_rem = 4;
                    unicode_acc = 0;
                    return true;
                default:
                    return false;
            }
            ++codepoint_count;
            if (track_decoded) {
                decoded_str.push_back(decoded);
                if (!check_string_prefix_ok(cs)) return false;
            }
            return true;
        }

        // 5. Closing quote
        if (ch == '"') {
            if (leaf_mode == LeafMode::ObjectKey) {
                Frame& obj = stack.back();
                const SchemaNode& node = cs.nodes[obj.schema_id];
                bool matched_prop = false;
                for (size_t i = 0; i < node.properties.size(); ++i) {
                    if (node.properties[i].name == decoded_str) {
                        if (obj.is_prop_seen(i)) return false; // Duplicate key
                        obj.mark_prop_seen(i);
                        obj.current_value_schema_id = node.properties[i].schema_id;
                        matched_prop = true;
                        break;
                    }
                }
                if (!matched_prop) {
                    if (!node.allow_additional_properties) return false;
                    if (obj.has_extra_key(decoded_str)) return false; // Duplicate key
                    obj.seen_extra_keys.push_back(decoded_str);
                    obj.current_value_schema_id = node.additional_properties_schema_id;
                }
                clear_leaf();
                obj.phase = FramePhase::ObjExpectColon;
                return true;
            }
            // StringValue
            const SchemaNode& node = cs.nodes[leaf_schema_id];
            if (node.min_length.has_value() && codepoint_count < *node.min_length) {
                return false;
            }
            if (node.has_enum) {
                bool found = false;
                for (const auto& ev : node.enum_strings) {
                    if (ev == decoded_str) {
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            clear_leaf();
            on_value_complete();
            return true;
        }

        // Check max_length before starting a new codepoint in StringValue
        if (leaf_mode == LeafMode::StringValue) {
            const SchemaNode& node = cs.nodes[leaf_schema_id];
            if (node.max_length.has_value() && codepoint_count >= *node.max_length) {
                return false;
            }
        }

        if (ch == '\\') {
            in_escape = true;
            return true;
        }

        // RFC 8259: unescaped control characters 0x00..0x1F are forbidden in strings
        if (ch < 0x20u) {
            return false;
        }

        if (ch < 0x80u) {
            ++codepoint_count;
            if (track_decoded) {
                decoded_str.push_back(static_cast<char>(ch));
                if (!check_string_prefix_ok(cs)) return false;
            }
            return true;
        }

        // Multi-byte UTF-8 lead bytes
        if (ch >= 0xC2u && ch <= 0xDFu) {
            utf8_rem = 1;
            utf8_lead = ch;
            utf8_check_second = false;
        } else if (ch >= 0xE0u && ch <= 0xEFu) {
            utf8_rem = 2;
            utf8_lead = ch;
            utf8_check_second = (ch == 0xE0u || ch == 0xEDu);
        } else if (ch >= 0xF0u && ch <= 0xF4u) {
            utf8_rem = 3;
            utf8_lead = ch;
            utf8_check_second = (ch == 0xF0u || ch == 0xF4u);
        } else {
            return false;
        }

        if (track_decoded) {
            decoded_str.push_back(static_cast<char>(ch));
            if (!check_string_prefix_ok(cs)) return false;
        }
        return true;
    }

    bool step_literal_byte(uint8_t ch) noexcept {
        static constexpr std::string_view kLits[3] = {"null", "true", "false"};
        const std::string_view target = kLits[lit_kind];
        if (lit_pos >= target.size() || static_cast<char>(ch) != target[lit_pos]) {
            return false;
        }
        ++lit_pos;
        if (lit_pos == target.size()) {
            clear_leaf();
            on_value_complete();
        }
        return true;
    }

    bool start_concrete_value(
        const JsonSchemaConstraint::CompiledSchema& cs,
        uint32_t schema_id,
        uint8_t ch
    ) {
        const SchemaNode& node = cs.nodes[schema_id];
        if (node.allowed_types == 0) return false;

        if (ch == '{') {
            if ((node.allowed_types & kTypeObject) == 0) return false;
            if (stack.size() >= kMaxNestingDepth) return false;
            Frame f;
            f.kind = FrameKind::Object;
            f.phase = FramePhase::ObjStartOrEnd;
            f.schema_id = schema_id;
            stack.push_back(std::move(f));
            return true;
        }
        if (ch == '[') {
            if ((node.allowed_types & kTypeArray) == 0) return false;
            if (stack.size() >= kMaxNestingDepth) return false;
            Frame f;
            f.kind = FrameKind::Array;
            f.phase = FramePhase::ArrStartOrEnd;
            f.schema_id = schema_id;
            stack.push_back(std::move(f));
            return true;
        }
        if (ch == '"') {
            if ((node.allowed_types & kTypeString) == 0) return false;
            if (node.has_enum && node.enum_strings.empty()) return false;
            clear_leaf();
            leaf_mode = LeafMode::StringValue;
            leaf_schema_id = schema_id;
            track_decoded = node.has_enum;
            return true;
        }
        if (ch == 'n') {
            if ((node.allowed_types & kTypeNull) == 0) return false;
            if (node.has_enum && !node.enum_allows_null) return false;
            clear_leaf();
            leaf_mode = LeafMode::Literal;
            leaf_schema_id = schema_id;
            lit_kind = 0;
            lit_pos = 1;
            return true;
        }
        if (ch == 't') {
            if ((node.allowed_types & kTypeBool) == 0) return false;
            if (node.has_enum && !node.enum_allows_true) return false;
            clear_leaf();
            leaf_mode = LeafMode::Literal;
            leaf_schema_id = schema_id;
            lit_kind = 1;
            lit_pos = 1;
            return true;
        }
        if (ch == 'f') {
            if ((node.allowed_types & kTypeBool) == 0) return false;
            if (node.has_enum && !node.enum_allows_false) return false;
            clear_leaf();
            leaf_mode = LeafMode::Literal;
            leaf_schema_id = schema_id;
            lit_kind = 2;
            lit_pos = 1;
            return true;
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            if ((node.allowed_types & (kTypeInt | kTypeNumber)) == 0) return false;
            if (ch == '-') {
                if (node.minimum.has_value() && *node.minimum >= 0.0) return false;
                if (node.has_enum) {
                    bool any_neg = false;
                    for (int64_t v : node.enum_ints) { if (v < 0) { any_neg = true; break; } }
                    if (!any_neg) {
                        for (double v : node.enum_numbers) { if (v < 0.0) { any_neg = true; break; } }
                    }
                    if (!any_neg) return false;
                }
            } else {
                if (node.maximum.has_value() &&
                    (*node.maximum < 0.0 || (node.exclusive_maximum && *node.maximum <= 0.0))) {
                    return false;
                }
            }
            clear_leaf();
            leaf_mode = LeafMode::Number;
            leaf_schema_id = schema_id;
            num_allow_float = ((node.allowed_types & kTypeNumber) != 0) &&
                              !(node.has_enum && node.enum_numbers.empty());
            num_buf.push_back(static_cast<char>(ch));
            if (ch == '-') num_stage = NumStage::Sign;
            else if (ch == '0') num_stage = NumStage::Zero;
            else num_stage = NumStage::IntDigits;
            return check_early_number_prefix(node);
        }
        return false;
    }

    void start_value_expanding(
        const JsonSchemaConstraint::CompiledSchema& cs,
        uint32_t schema_id,
        uint8_t ch,
        std::vector<ParserState>& out_states,
        int expand_depth = 0
    ) const {
        if (expand_depth > 16 || out_states.size() >= kMaxParallelStates) return;
        const SchemaNode& node = cs.nodes[schema_id];
        if (!node.union_branches.empty()) {
            for (uint32_t branch_id : node.union_branches) {
                start_value_expanding(cs, branch_id, ch, out_states, expand_depth + 1);
                if (out_states.size() >= kMaxParallelStates) break;
            }
            return;
        }
        ParserState next = *this;
        if (next.start_concrete_value(cs, schema_id, ch)) {
            out_states.push_back(std::move(next));
        }
    }

    void step_structural_byte(
        const JsonSchemaConstraint::CompiledSchema& cs,
        uint8_t ch,
        std::vector<ParserState>& out_states
    ) const {
        if (is_json_ws(ch)) {
            out_states.push_back(*this);
            return;
        }

        const Frame& top = stack.back();
        const SchemaNode& node = cs.nodes[top.schema_id];

        switch (top.phase) {
            case FramePhase::RootDone:
                return;

            case FramePhase::RootExpectValue:
                start_value_expanding(cs, top.schema_id, ch, out_states);
                return;

            case FramePhase::ObjStartOrEnd:
                if (ch == '}') {
                    if (!top.all_required_seen(node)) return;
                    ParserState next = *this;
                    next.stack.pop_back();
                    next.on_value_complete();
                    out_states.push_back(std::move(next));
                    return;
                }
                if (ch == '"') {
                    if (!top.can_accept_another_key(node)) return;
                    ParserState next = *this;
                    next.clear_leaf();
                    next.leaf_mode = LeafMode::ObjectKey;
                    next.leaf_schema_id = top.schema_id;
                    next.track_decoded = true;
                    out_states.push_back(std::move(next));
                    return;
                }
                return;

            case FramePhase::ObjExpectColon:
                if (ch == ':') {
                    ParserState next = *this;
                    next.stack.back().phase = FramePhase::ObjExpectValue;
                    out_states.push_back(std::move(next));
                }
                return;

            case FramePhase::ObjExpectValue:
                start_value_expanding(cs, top.current_value_schema_id, ch, out_states);
                return;

            case FramePhase::ObjAfterValue:
                if (ch == ',') {
                    if (!top.can_accept_another_key(node)) return;
                    ParserState next = *this;
                    next.stack.back().phase = FramePhase::ObjExpectKey;
                    out_states.push_back(std::move(next));
                    return;
                }
                if (ch == '}') {
                    if (!top.all_required_seen(node)) return;
                    ParserState next = *this;
                    next.stack.pop_back();
                    next.on_value_complete();
                    out_states.push_back(std::move(next));
                    return;
                }
                return;

            case FramePhase::ObjExpectKey:
                if (ch == '"') {
                    if (!top.can_accept_another_key(node)) return;
                    ParserState next = *this;
                    next.clear_leaf();
                    next.leaf_mode = LeafMode::ObjectKey;
                    next.leaf_schema_id = top.schema_id;
                    next.track_decoded = true;
                    out_states.push_back(std::move(next));
                }
                return;

            case FramePhase::ArrStartOrEnd:
                if (ch == ']') {
                    if (node.min_items.has_value() && 0u < *node.min_items) return;
                    ParserState next = *this;
                    next.stack.pop_back();
                    next.on_value_complete();
                    out_states.push_back(std::move(next));
                    return;
                }
                if (node.max_items.has_value() && 0u >= *node.max_items) return;
                start_value_expanding(cs, node.items_schema_id, ch, out_states);
                return;

            case FramePhase::ArrAfterValue:
                if (ch == ',') {
                    if (node.max_items.has_value() && top.element_count >= *node.max_items) return;
                    ParserState next = *this;
                    next.stack.back().phase = FramePhase::ArrExpectValue;
                    out_states.push_back(std::move(next));
                    return;
                }
                if (ch == ']') {
                    if (node.min_items.has_value() && top.element_count < *node.min_items) return;
                    ParserState next = *this;
                    next.stack.pop_back();
                    next.on_value_complete();
                    out_states.push_back(std::move(next));
                    return;
                }
                return;

            case FramePhase::ArrExpectValue:
                start_value_expanding(cs, node.items_schema_id, ch, out_states);
                return;
        }
    }

    void step_number_byte(
        const JsonSchemaConstraint::CompiledSchema& cs,
        uint8_t ch,
        std::vector<ParserState>& out_states
    ) const {
        const SchemaNode& node = cs.nodes[leaf_schema_id];

        auto push_num = [&](NumStage next_stage) {
            if (num_buf.size() >= kMaxNumberLength) return;
            ParserState next = *this;
            next.num_buf.push_back(static_cast<char>(ch));
            next.num_stage = next_stage;
            if (next.check_early_number_prefix(node)) {
                out_states.push_back(std::move(next));
            }
        };

        auto try_finish_and_reprocess = [&]() {
            if (!validate_number_complete(node)) return;
            ParserState finished = *this;
            finished.clear_leaf();
            finished.on_value_complete();
            finished.step_structural_byte(cs, ch, out_states);
        };

        switch (num_stage) {
            case NumStage::Sign:
                if (ch == '0') push_num(NumStage::Zero);
                else if (ch >= '1' && ch <= '9') push_num(NumStage::IntDigits);
                return;

            case NumStage::Zero:
                if (ch == '.' && num_allow_float) {
                    push_num(NumStage::Dot);
                } else if ((ch == 'e' || ch == 'E') && num_allow_float) {
                    push_num(NumStage::ExpSign);
                } else if (is_num_delim(ch)) {
                    try_finish_and_reprocess();
                }
                return;

            case NumStage::IntDigits:
                if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::IntDigits);
                } else if (ch == '.' && num_allow_float) {
                    push_num(NumStage::Dot);
                } else if ((ch == 'e' || ch == 'E') && num_allow_float) {
                    push_num(NumStage::ExpSign);
                } else if (is_num_delim(ch)) {
                    try_finish_and_reprocess();
                }
                return;

            case NumStage::Dot:
                if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::FracDigits);
                }
                return;

            case NumStage::FracDigits:
                if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::FracDigits);
                } else if (ch == 'e' || ch == 'E') {
                    push_num(NumStage::ExpSign);
                } else if (is_num_delim(ch)) {
                    try_finish_and_reprocess();
                }
                return;

            case NumStage::ExpSign:
                if (ch == '+' || ch == '-') {
                    push_num(NumStage::ExpSignSeen);
                } else if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::ExpDigits);
                }
                return;

            case NumStage::ExpSignSeen:
                if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::ExpDigits);
                }
                return;

            case NumStage::ExpDigits:
                if (ch >= '0' && ch <= '9') {
                    push_num(NumStage::ExpDigits);
                } else if (is_num_delim(ch)) {
                    try_finish_and_reprocess();
                }
                return;
        }
    }

    void step_byte(
        const JsonSchemaConstraint::CompiledSchema& cs,
        uint8_t ch,
        std::vector<ParserState>& out_states
    ) const {
        switch (leaf_mode) {
            case LeafMode::None:
                step_structural_byte(cs, ch, out_states);
                return;
            case LeafMode::ObjectKey:
            case LeafMode::StringValue: {
                ParserState next = *this;
                if (next.step_string_byte(cs, ch)) {
                    out_states.push_back(std::move(next));
                }
                return;
            }
            case LeafMode::Literal: {
                ParserState next = *this;
                if (next.step_literal_byte(ch)) {
                    out_states.push_back(std::move(next));
                }
                return;
            }
            case LeafMode::Number:
                step_number_byte(cs, ch, out_states);
                return;
        }
    }
};

} // namespace

struct JsonSchemaConstraint::StateSet {
    std::vector<ParserState> states;

    void init(uint32_t root_id) {
        states.clear();
        ParserState s;
        Frame root;
        root.kind = FrameKind::Root;
        root.phase = FramePhase::RootExpectValue;
        root.schema_id = root_id;
        s.stack.push_back(std::move(root));
        states.push_back(std::move(s));
    }

    bool advance_bytes(
        const CompiledSchema& cs,
        std::string_view piece,
        std::vector<ParserState>& scratch
    ) {
        if (states.empty()) return false;
        for (char raw : piece) {
            const uint8_t ch = static_cast<uint8_t>(raw);
            scratch.clear();
            for (const auto& st : states) {
                st.step_byte(cs, ch, scratch);
                if (scratch.size() >= kMaxParallelStates) break;
            }
            if (scratch.empty()) {
                return false;
            }
            states.swap(scratch);
        }
        return true;
    }

    bool is_complete(const CompiledSchema& cs) const noexcept {
        for (const auto& st : states) {
            if (st.is_complete(cs)) return true;
        }
        return false;
    }

    bool is_unconstrained_string_fastpath(const CompiledSchema& cs) const noexcept {
        if (states.size() != 1) return false;
        const ParserState& s = states[0];
        if (s.leaf_mode != LeafMode::StringValue) return false;
        if (s.in_escape || s.unicode_hex_rem != 0 || s.pending_high_surrogate != 0 ||
            s.expect_low_surr_bs || s.expect_low_surr_u || s.utf8_rem != 0) {
            return false;
        }
        const SchemaNode& node = cs.nodes[s.leaf_schema_id];
        return !node.has_enum && !node.min_length.has_value() && !node.max_length.has_value();
    }
};

namespace {

inline bool is_safe_ascii_string_piece(std::string_view piece) noexcept {
    for (char raw : piece) {
        const uint8_t b = static_cast<uint8_t>(raw);
        if (b < 0x20u || b >= 0x80u || b == '"' || b == '\\') {
            return false;
        }
    }
    return true;
}

bool contains_tool_call_boundary(
    std::string_view tail,
    std::string_view piece,
    ToolCallFormat fmt = ToolCallFormat::Qwen4
) noexcept {
    if (fmt == ToolCallFormat::Mistral5) {
        if (piece.find(kMistralToolCallsTag) != std::string_view::npos) {
            return true;
        }
        if (tail.empty()) return false;
        std::string combined;
        combined.reserve(tail.size() + std::min(piece.size(), kMistralToolCallsTag.size() - 1));
        combined.append(tail);
        combined.append(piece.substr(0, std::min(piece.size(), kMistralToolCallsTag.size() - 1)));
        return combined.find(kMistralToolCallsTag) != std::string::npos;
    }
    if (piece.find(kToolCallOpenTag) != std::string_view::npos ||
        piece.find(kToolCallCloseTag) != std::string_view::npos) {
        return true;
    }
    if (tail.empty()) return false;
    std::string combined;
    combined.reserve(tail.size() + std::min(piece.size(), kToolCallCloseTag.size() - 1));
    combined.append(tail);
    combined.append(piece.substr(0, std::min(piece.size(), kToolCallCloseTag.size() - 1)));
    return combined.find(kToolCallOpenTag) != std::string::npos ||
           combined.find(kToolCallCloseTag) != std::string::npos;
}

void update_tail(std::string& tail, std::string_view piece, size_t max_len) {
    if (piece.size() >= max_len) {
        tail.assign(piece.data() + (piece.size() - max_len), max_len);
    } else {
        tail.append(piece.data(), piece.size());
        if (tail.size() > max_len) {
            tail.erase(0, tail.size() - max_len);
        }
    }
}

} // namespace

// ============================================================================
// Response Format & Tool Choice Parsers
// ============================================================================

ResponseFormatSpec parse_response_format(const JsonValue& rf) {
    ResponseFormatSpec spec;
    if (rf.is_null()) {
        return spec;
    }
    if (!rf.is_object()) {
        throw std::invalid_argument("'response_format' must be a JSON object");
    }
    const auto* ty = rf.find("type");
    if (!ty || !ty->is_string()) {
        throw std::invalid_argument("'response_format.type' must be a string");
    }
    const std::string& kind = ty->as_string();
    if (kind == "text") {
        spec.type = ResponseFormatType::Text;
        return spec;
    }
    if (kind == "json_object") {
        spec.type = ResponseFormatType::JsonObject;
        return spec;
    }
    if (kind == "json_schema") {
        spec.type = ResponseFormatType::JsonSchema;
        const auto* js = rf.find("json_schema");
        if (!js || !js->is_object()) {
            throw std::invalid_argument("'response_format.json_schema' must be a JSON object");
        }
        if (const auto* name = js->find("name"); name && !name->is_null()) {
            if (!name->is_string() || name->as_string().empty()) {
                throw std::invalid_argument("'response_format.json_schema.name' must be a non-empty string");
            }
            spec.schema_name = name->as_string();
        }
        if (const auto* desc = js->find("description"); desc && !desc->is_null()) {
            if (!desc->is_string()) {
                throw std::invalid_argument("'response_format.json_schema.description' must be a string");
            }
            spec.schema_description = desc->as_string();
        }
        if (const auto* st = js->find("strict"); st && !st->is_null()) {
            if (!st->is_bool()) {
                throw std::invalid_argument("'response_format.json_schema.strict' must be a boolean");
            }
            spec.strict = st->as_bool();
        }
        const auto* schema = js->find("schema");
        if (!schema || (!schema->is_object() && !schema->is_bool())) {
            throw std::invalid_argument("'response_format.json_schema.schema' must be a JSON Schema object");
        }
        spec.schema = *schema;
        return spec;
    }
    throw std::invalid_argument("Unsupported 'response_format.type': '" + kind +
                                "', expected 'text', 'json_object', or 'json_schema'");
}

ToolChoiceSpec parse_tool_choice(
    const JsonValue& tc,
    const std::vector<JsonValue>* tools
) {
    ToolChoiceSpec spec;
    if (tc.is_null()) {
        return spec;
    }
    if (tc.is_string()) {
        const std::string& s = tc.as_string();
        if (s == "auto") {
            spec.mode = ToolChoiceMode::Auto;
        } else if (s == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (s == "required") {
            spec.mode = ToolChoiceMode::Required;
        } else {
            throw std::invalid_argument("Unsupported 'tool_choice' string: '" + s +
                                        "', expected 'auto', 'none', or 'required'");
        }
    } else if (tc.is_object()) {
        const auto* ty = tc.find("type");
        if (!ty || !ty->is_string()) {
            throw std::invalid_argument("'tool_choice.type' must be a string");
        }
        const std::string& kind = ty->as_string();
        if (kind == "auto") {
            spec.mode = ToolChoiceMode::Auto;
        } else if (kind == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (kind == "required" || kind == "any") {
            spec.mode = ToolChoiceMode::Required;
        } else if (kind == "function") {
            const auto* fn = tc.find("function");
            if (!fn || !fn->is_object()) {
                throw std::invalid_argument("'tool_choice.function' must be an object");
            }
            const auto* name = fn->find("name");
            if (!name || !name->is_string() || name->as_string().empty()) {
                throw std::invalid_argument("'tool_choice.function.name' must be a non-empty string");
            }
            spec.mode = ToolChoiceMode::ForcedFunction;
            spec.forced_function_name = name->as_string();
        } else if (kind == "tool") {
            const auto* name = tc.find("name");
            if (!name || !name->is_string() || name->as_string().empty()) {
                throw std::invalid_argument("'tool_choice.name' must be a non-empty string for type 'tool'");
            }
            spec.mode = ToolChoiceMode::ForcedFunction;
            spec.forced_function_name = name->as_string();
        } else {
            throw std::invalid_argument("Unsupported 'tool_choice.type': '" + kind + "'");
        }
    } else {
        throw std::invalid_argument("'tool_choice' must be a string or object");
    }

    if (tools != nullptr) {
        if (spec.mode == ToolChoiceMode::Required && tools->empty()) {
            throw std::invalid_argument("'tool_choice' cannot be 'required' when 'tools' is empty");
        }
        if (spec.mode == ToolChoiceMode::ForcedFunction) {
            bool found = false;
            for (const auto& t : *tools) {
                if (extract_tool_name(t) == spec.forced_function_name) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::invalid_argument(
                    "Forced tool_choice function '" + spec.forced_function_name + "' not found in 'tools'");
            }
        }
    }

    return spec;
}

// ============================================================================
// JsonSchemaConstraint Implementation
// ============================================================================

JsonSchemaConstraint::JsonSchemaConstraint()
    : schema_(CompiledSchema::compile_any()),
      state_(std::make_unique<StateSet>()) {
    reset();
}

JsonSchemaConstraint::JsonSchemaConstraint(const JsonValue& schema, bool strict)
    : schema_(CompiledSchema::compile(schema, strict)),
      state_(std::make_unique<StateSet>()) {
    reset();
}

JsonSchemaConstraint::JsonSchemaConstraint(std::shared_ptr<const CompiledSchema> schema)
    : schema_(std::move(schema)),
      state_(std::make_unique<StateSet>()) {
    reset();
}

JsonSchemaConstraint::JsonSchemaConstraint(const JsonSchemaConstraint& other)
    : schema_(other.schema_),
      state_(std::make_unique<StateSet>(*other.state_)) {}

JsonSchemaConstraint& JsonSchemaConstraint::operator=(const JsonSchemaConstraint& other) {
    if (this != &other) {
        schema_ = other.schema_;
        state_ = std::make_unique<StateSet>(*other.state_);
    }
    return *this;
}

JsonSchemaConstraint::JsonSchemaConstraint(JsonSchemaConstraint&&) noexcept = default;
JsonSchemaConstraint& JsonSchemaConstraint::operator=(JsonSchemaConstraint&&) noexcept = default;
JsonSchemaConstraint::~JsonSchemaConstraint() = default;

JsonSchemaConstraint JsonSchemaConstraint::json_object() {
    return JsonSchemaConstraint(CompiledSchema::compile_json_object());
}

JsonSchemaConstraint JsonSchemaConstraint::from_schema(const JsonValue& schema, bool strict) {
    return JsonSchemaConstraint(schema, strict);
}

JsonSchemaConstraint JsonSchemaConstraint::from_response_format(const ResponseFormatSpec& spec) {
    if (spec.type == ResponseFormatType::JsonObject) {
        return json_object();
    }
    if (spec.type == ResponseFormatType::JsonSchema) {
        return from_schema(spec.schema, spec.strict);
    }
    throw std::invalid_argument("Cannot construct JsonSchemaConstraint for response_format type 'text'");
}

void JsonSchemaConstraint::reset() {
    state_->init(schema_->root_id);
}

bool JsonSchemaConstraint::can_accept_bytes(std::string_view piece) const {
    if (state_->states.empty()) return false;
    if (piece.empty()) return true;
    if (state_->is_unconstrained_string_fastpath(*schema_) && is_safe_ascii_string_piece(piece)) {
        return true;
    }
    StateSet trial = *state_;
    std::vector<ParserState> scratch;
    return trial.advance_bytes(*schema_, piece, scratch);
}

bool JsonSchemaConstraint::accept_bytes(std::string_view piece) {
    if (state_->states.empty()) return false;
    if (piece.empty()) return true;
    StateSet next = *state_;
    std::vector<ParserState> scratch;
    if (!next.advance_bytes(*schema_, piece, scratch)) {
        return false;
    }
    *state_ = std::move(next);
    return true;
}

bool JsonSchemaConstraint::validate_complete(std::string_view full_json) const {
    StateSet fresh;
    fresh.init(schema_->root_id);
    std::vector<ParserState> scratch;
    if (!fresh.advance_bytes(*schema_, full_json, scratch)) {
        return false;
    }
    return fresh.is_complete(*schema_);
}

bool JsonSchemaConstraint::is_complete() const noexcept {
    return state_->is_complete(*schema_);
}

size_t JsonSchemaConstraint::build_allowed_token_mask(
    std::span<const std::string_view> vocab_pieces,
    std::vector<uint8_t>& out_mask,
    std::span<const int32_t> eos_token_ids
) const {
    const size_t n = vocab_pieces.size();
    out_mask.assign(n, 0);
    if (n == 0 || state_->states.empty()) return 0;

    // 1. Precompute 256-entry single-leading-byte filter (256 probes -> eliminates ~90%+ of vocab in O(1))
    std::array<uint8_t, 256> lead_ok{};
    std::vector<ParserState> scratch;
    scratch.reserve(kMaxParallelStates);
    for (uint32_t b = 0; b < 256; ++b) {
        scratch.clear();
        for (const auto& st : state_->states) {
            st.step_byte(*schema_, static_cast<uint8_t>(b), scratch);
            if (!scratch.empty()) {
                lead_ok[b] = 1;
                break;
            }
        }
    }

    const bool fast_str = state_->is_unconstrained_string_fastpath(*schema_);
    StateSet trial;
    trial.states.reserve(kMaxParallelStates);

    for (size_t i = 0; i < n; ++i) {
        const std::string_view piece = vocab_pieces[i];
        if (piece.empty()) continue;

        const uint8_t b0 = static_cast<uint8_t>(piece[0]);
        if (!lead_ok[b0]) continue;

        if (piece.size() == 1) {
            out_mask[i] = 1;
            continue;
        }

        if (fast_str && is_safe_ascii_string_piece(piece)) {
            out_mask[i] = 1;
            continue;
        }

        trial.states = state_->states;
        if (trial.advance_bytes(*schema_, piece, scratch)) {
            out_mask[i] = 1;
        }
    }

    // Apply explicit EOS permissions: forbidden until complete, allowed once complete.
    if (!eos_token_ids.empty()) {
        const uint8_t eos_allow = is_complete() ? 1 : 0;
        for (int32_t id : eos_token_ids) {
            if (id >= 0 && static_cast<size_t>(id) < n) {
                out_mask[static_cast<size_t>(id)] = eos_allow;
            }
        }
    }

    size_t allowed = 0;
    for (uint8_t v : out_mask) allowed += v;
    return allowed;
}

size_t JsonSchemaConstraint::build_allowed_token_mask(
    const std::vector<std::string>& vocab_pieces,
    std::vector<uint8_t>& out_mask,
    std::span<const int32_t> eos_token_ids
) const {
    std::vector<std::string_view> views;
    views.reserve(vocab_pieces.size());
    for (const auto& s : vocab_pieces) views.emplace_back(s);
    return build_allowed_token_mask(views, out_mask, eos_token_ids);
}

size_t JsonSchemaConstraint::mask_logits(
    float* logits,
    size_t vocab_size,
    std::span<const std::string_view> vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    if (!logits || vocab_size == 0) return 0;
    const size_t n = std::min(vocab_size, vocab_pieces.size());
    std::vector<uint8_t> mask;
    const size_t allowed = build_allowed_token_mask(vocab_pieces.subspan(0, n), mask, eos_token_ids);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) {
            logits[i] = neg_inf;
        }
    }
    return allowed;
}

size_t JsonSchemaConstraint::mask_logits(
    std::vector<float>& logits,
    const std::vector<std::string>& vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    std::vector<std::string_view> views;
    views.reserve(vocab_pieces.size());
    for (const auto& s : vocab_pieces) views.emplace_back(s);
    return mask_logits(logits.data(), logits.size(), views, eos_token_ids);
}

size_t JsonSchemaConstraint::mask_logits(
    std::vector<float>& logits,
    std::span<const std::string_view> vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    return mask_logits(logits.data(), logits.size(), vocab_pieces, eos_token_ids);
}

// ============================================================================
// StructuredConstraint Implementation
// ============================================================================

StructuredConstraint StructuredConstraint::from_request(
    const JsonValue& raw_body,
    const std::vector<JsonValue>* tools,
    ToolCallFormat tool_format,
    bool start_in_thinking
) {
    if (!raw_body.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }
    ResponseFormatSpec rf;
    if (const auto* rfv = raw_body.find("response_format")) {
        rf = parse_response_format(*rfv);
    }
    ToolChoiceSpec tc;
    if (const auto* tcv = raw_body.find("tool_choice")) {
        tc = parse_tool_choice(*tcv, tools);
    }
    return create(std::move(rf), std::move(tc), tool_format, start_in_thinking, tools);
}

StructuredConstraint StructuredConstraint::create(
    ResponseFormatSpec response_format,
    ToolChoiceSpec tool_choice,
    ToolCallFormat tool_format,
    bool start_in_thinking,
    const std::vector<JsonValue>* tools
) {
    if (response_format.active() &&
        (tool_choice.mode == ToolChoiceMode::Required ||
         tool_choice.mode == ToolChoiceMode::ForcedFunction)) {
        throw std::invalid_argument(
            "Conflicting structured output constraints: 'response_format' (json_object/json_schema) "
            "cannot be combined with 'tool_choice' ('required' or forced function)");
    }

    StructuredConstraint sc;
    sc.response_format_ = std::move(response_format);
    sc.tool_choice_ = std::move(tool_choice);
    sc.tool_format_ = tool_format;
    sc.start_in_thinking_ = start_in_thinking;
    if (tools != nullptr) {
        for (const auto& t : *tools) {
            std::string name = extract_tool_name(t);
            if (!name.empty()) {
                sc.allowed_tool_names_.push_back(std::move(name));
            }
        }
    }
    if (sc.response_format_.active()) {
        sc.json_constraint_ = JsonSchemaConstraint::from_response_format(sc.response_format_);
    }
    if (sc.tool_format_ == ToolCallFormat::Mistral5 &&
        (sc.tool_choice_.mode == ToolChoiceMode::Required ||
         sc.tool_choice_.mode == ToolChoiceMode::ForcedFunction)) {
        sc.mistral_args_json_ = JsonSchemaConstraint::json_object();
    }
    sc.forced_prefix_cached_ = sc.forced_prefix(sc.tool_format_);
    sc.reset();
    return sc;
}

std::string StructuredConstraint::forced_prefix(ToolCallFormat fmt) const {
    if (tool_choice_.mode == ToolChoiceMode::ForcedFunction) {
        if (fmt == ToolCallFormat::Mistral5) {
            return std::string(kMistralToolCallsTag) + tool_choice_.forced_function_name +
                   std::string(kMistralArgsTag);
        }
        if (fmt == ToolCallFormat::Bailing) {
            return "<tool_call>" + tool_choice_.forced_function_name + "\n";
        }
        return "<tool_call>\n<function=" + tool_choice_.forced_function_name + ">\n";
    }
    if (tool_choice_.mode == ToolChoiceMode::Required) {
        if (fmt == ToolCallFormat::Mistral5) {
            return std::string(kMistralToolCallsTag);
        }
        if (fmt == ToolCallFormat::Bailing) {
            return "<tool_call>";
        }
        return "<tool_call>\n<function=";
    }
    return {};
}

std::vector<int32_t> StructuredConstraint::forbid_tool_call_tokens(
    std::span<const std::string_view> vocab_pieces
) const {
    std::vector<int32_t> ids;
    if (tool_choice_.mode != ToolChoiceMode::None) {
        return ids;
    }
    for (size_t i = 0; i < vocab_pieces.size(); ++i) {
        const std::string_view p = vocab_pieces[i];
        if (p.empty()) continue;
        if (tool_format_ == ToolCallFormat::Mistral5) {
            if (p.find(kMistralToolCallsTag) != std::string_view::npos) {
                ids.push_back(static_cast<int32_t>(i));
            }
        } else if (p.find(kToolCallOpenTag) != std::string_view::npos ||
                   p.find(kToolCallCloseTag) != std::string_view::npos) {
            ids.push_back(static_cast<int32_t>(i));
        }
    }
    return ids;
}

std::vector<int32_t> StructuredConstraint::forbid_tool_call_tokens(
    const std::vector<std::string>& vocab_pieces
) const {
    std::vector<std::string_view> views;
    views.reserve(vocab_pieces.size());
    for (const auto& s : vocab_pieces) views.emplace_back(s);
    return forbid_tool_call_tokens(views);
}

void StructuredConstraint::reset() {
    if (tool_format_ == ToolCallFormat::Mistral5) {
        // Mistral 5 prompt ends at [/INST]; when start_in_thinking_ is true,
        // model may optionally open [THINK]...[/THINK] before post-thinking output.
        in_thinking_ = false;
        mistral_think_pending_ = start_in_thinking_;
    } else {
        in_thinking_ = start_in_thinking_;
        mistral_think_pending_ = false;
    }
    think_tail_.clear();
    prefix_pos_ = 0;
    saw_tool_call_close_ = false;
    tool_tail_.clear();
    mistral_saw_args_ = false;
    mistral_saw_name_char_ = false;
    mistral_tool_name_buf_.clear();
    if (json_constraint_.has_value()) {
        json_constraint_->reset();
    }
    if (mistral_args_json_.has_value()) {
        mistral_args_json_->reset();
    }
}

void StructuredConstraint::mark_prefix_injected() {
    in_thinking_ = false;
    mistral_think_pending_ = false;
    prefix_pos_ = forced_prefix_cached_.size();
    const size_t tail_cap = (tool_format_ == ToolCallFormat::Mistral5)
                                ? (kMistralToolCallsTag.size() - 1)
                                : (kToolCallCloseTag.size() - 1);
    update_tail(tool_tail_, forced_prefix_cached_, tail_cap);
    if (tool_format_ == ToolCallFormat::Mistral5 &&
        tool_choice_.mode == ToolChoiceMode::ForcedFunction) {
        mistral_saw_args_ = true;
        mistral_saw_name_char_ = true;
    }
}

bool StructuredConstraint::can_accept_post_thinking(std::string_view piece) const {
    if (piece.empty()) return true;

    // 1. Forced tool-call prefix enforcement
    std::string_view after_prefix = piece;
    if (prefix_pos_ < forced_prefix_cached_.size()) {
        const std::string_view rem = std::string_view(forced_prefix_cached_).substr(prefix_pos_);
        const size_t cmp_len = std::min(rem.size(), piece.size());
        if (piece.substr(0, cmp_len) != rem.substr(0, cmp_len)) {
            return false;
        }
        after_prefix = piece.substr(cmp_len);
    }

    // 2. tool_choice == "none": forbid tool-call boundary tags (even across token boundaries)
    if (tool_choice_.mode == ToolChoiceMode::None) {
        if (contains_tool_call_boundary(tool_tail_, piece, tool_format_)) {
            return false;
        }
    }

    // 2b. Mistral 5 Required / ForcedFunction: enforce [TOOL_CALLS]name[ARGS]{valid_json_obj}
    if (tool_format_ == ToolCallFormat::Mistral5 &&
        (tool_choice_.mode == ToolChoiceMode::Required ||
         tool_choice_.mode == ToolChoiceMode::ForcedFunction) &&
        mistral_args_json_.has_value()) {
        const bool prefix_done = (prefix_pos_ + (piece.size() - after_prefix.size()) >= forced_prefix_cached_.size());
        if (prefix_done && !after_prefix.empty()) {
            const bool eff_saw_args =
                mistral_saw_args_ ||
                (tool_choice_.mode == ToolChoiceMode::ForcedFunction &&
                 prefix_pos_ < forced_prefix_cached_.size());
            if (!eff_saw_args) {
                // Expecting exact declared tool name (or valid identifier) followed by [ARGS]
                if (after_prefix.find(kMistralToolCallsTag) != std::string_view::npos) {
                    return false;
                }
                const std::string cand = mistral_tool_name_buf_ + std::string(after_prefix);
                if (!allowed_tool_names_.empty()) {
                    bool matched_any = false;
                    for (const auto& tname : allowed_tool_names_) {
                        const std::string target = tname + std::string(kMistralArgsTag);
                        if (cand.size() <= target.size()) {
                            if (target.compare(0, cand.size(), cand) == 0) {
                                matched_any = true;
                                break;
                            }
                        } else if (cand.compare(0, target.size(), target) == 0) {
                            const std::string_view json_part =
                                std::string_view(cand).substr(target.size());
                            if (mistral_args_json_->can_accept_bytes(json_part)) {
                                matched_any = true;
                                break;
                            }
                        }
                    }
                    if (!matched_any) return false;
                } else {
                    const size_t args_pos = cand.find(kMistralArgsTag);
                    const std::string_view name_part =
                        (args_pos == std::string::npos)
                            ? std::string_view(cand)
                            : std::string_view(cand).substr(0, args_pos);
                    // Only allow identifier chars [A-Za-z0-9_.-] (and optional partial suffix of "[ARGS]")
                    auto is_ident = [](char c) noexcept {
                        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                               (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
                    };
                    if (args_pos == std::string::npos) {
                        size_t partial_args = 0;
                        for (size_t k = std::min(cand.size(), kMistralArgsTag.size() - 1); k > 0; --k) {
                            if (std::string_view(cand).substr(cand.size() - k) ==
                                kMistralArgsTag.substr(0, k)) {
                                partial_args = k;
                                break;
                            }
                        }
                        const size_t check_end = cand.size() - partial_args;
                        if (partial_args > 0 && check_end == 0) return false;
                        for (size_t i = 0; i < check_end; ++i) {
                            if (!is_ident(cand[i])) return false;
                        }
                    } else {
                        if (name_part.empty()) return false;
                        for (char c : name_part) {
                            if (!is_ident(c)) return false;
                        }
                        const std::string_view json_part =
                            std::string_view(cand).substr(args_pos + kMistralArgsTag.size());
                        if (!json_part.empty() && !mistral_args_json_->can_accept_bytes(json_part)) {
                            return false;
                        }
                    }
                }
            } else if (!saw_tool_call_close_) {
                // Inside JSON arguments of required/forced tool call
                if (!mistral_args_json_->can_accept_bytes(after_prefix)) {
                    return false;
                }
            }
        }
    }

    // 3. JSON / JSON-Schema constraint
    if (json_constraint_.has_value()) {
        if (!json_constraint_->can_accept_bytes(piece)) {
            return false;
        }
    }

    return true;
}

bool StructuredConstraint::accept_post_thinking(std::string_view piece) {
    if (!can_accept_post_thinking(piece)) return false;
    if (piece.empty()) return true;

    std::string_view after_prefix = piece;
    if (prefix_pos_ < forced_prefix_cached_.size()) {
        const size_t rem = forced_prefix_cached_.size() - prefix_pos_;
        const size_t adv = std::min(rem, piece.size());
        prefix_pos_ += adv;
        after_prefix = piece.substr(adv);
        if (tool_format_ == ToolCallFormat::Mistral5 &&
            tool_choice_.mode == ToolChoiceMode::ForcedFunction &&
            prefix_pos_ == forced_prefix_cached_.size()) {
            mistral_saw_args_ = true;
            mistral_saw_name_char_ = true;
        }
    }

    if (tool_format_ == ToolCallFormat::Mistral5) {
        if ((tool_choice_.mode == ToolChoiceMode::Required ||
             tool_choice_.mode == ToolChoiceMode::ForcedFunction) &&
            mistral_args_json_.has_value() &&
            prefix_pos_ == forced_prefix_cached_.size() &&
            !after_prefix.empty()) {
            if (!mistral_saw_args_) {
                mistral_tool_name_buf_.append(after_prefix.data(), after_prefix.size());
                const size_t args_pos = mistral_tool_name_buf_.find(kMistralArgsTag);
                if (args_pos != std::string::npos) {
                    mistral_saw_args_ = true;
                    mistral_saw_name_char_ = true;
                    const std::string json_part =
                        mistral_tool_name_buf_.substr(args_pos + kMistralArgsTag.size());
                    mistral_tool_name_buf_.clear();
                    if (!json_part.empty()) {
                        if (!mistral_args_json_->accept_bytes(json_part)) return false;
                        if (mistral_args_json_->is_complete()) saw_tool_call_close_ = true;
                    }
                } else {
                    mistral_saw_name_char_ = true;
                }
            } else if (!saw_tool_call_close_) {
                if (!mistral_args_json_->accept_bytes(after_prefix)) {
                    return false;
                }
                if (mistral_args_json_->is_complete()) {
                    saw_tool_call_close_ = true;
                }
            }
        }
        if (tool_choice_.mode != ToolChoiceMode::Auto) {
            update_tail(tool_tail_, piece, kMistralToolCallsTag.size() - 1);
        }
    } else {
        if (tool_choice_.mode == ToolChoiceMode::Required ||
            tool_choice_.mode == ToolChoiceMode::ForcedFunction) {
            if (!saw_tool_call_close_) {
                if (piece.find(kToolCallCloseTag) != std::string_view::npos) {
                    saw_tool_call_close_ = true;
                } else if (!tool_tail_.empty()) {
                    std::string combined = tool_tail_;
                    combined.append(piece.substr(0, std::min(piece.size(), kToolCallCloseTag.size() - 1)));
                    if (combined.find(kToolCallCloseTag) != std::string::npos) {
                        saw_tool_call_close_ = true;
                    }
                }
            }
        }
        if (tool_choice_.mode != ToolChoiceMode::Auto) {
            update_tail(tool_tail_, piece, kToolCallCloseTag.size() - 1);
        }
    }

    if (json_constraint_.has_value()) {
        return json_constraint_->accept_bytes(piece);
    }
    return true;
}

bool StructuredConstraint::can_accept_bytes(std::string_view piece) const {
    if (!is_active() || piece.empty()) return true;

    const std::string_view close_tag =
        (tool_format_ == ToolCallFormat::Mistral5) ? kMistralThinkCloseTag : kThinkCloseTag;

    if (mistral_think_pending_) {
        if (piece == kMistralThinkOpenTag) {
            return true;
        }
        if (piece.size() > kMistralThinkOpenTag.size() &&
            piece.substr(0, kMistralThinkOpenTag.size()) == kMistralThinkOpenTag) {
            const std::string_view rest = piece.substr(kMistralThinkOpenTag.size());
            const size_t close_pos = rest.find(kMistralThinkCloseTag);
            if (close_pos == std::string_view::npos) return true;
            const size_t after = close_pos + kMistralThinkCloseTag.size();
            if (after >= rest.size()) return true;
            return can_accept_post_thinking(rest.substr(after));
        }
        return can_accept_post_thinking(piece);
    }

    if (in_thinking_) {
        std::string combined = think_tail_;
        combined.append(piece.data(), piece.size());
        const size_t close_pos = combined.find(close_tag);
        if (close_pos == std::string::npos) {
            return true;
        }
        const size_t after = close_pos + close_tag.size();
        if (after >= combined.size()) return true;
        return can_accept_post_thinking(std::string_view(combined).substr(after));
    }

    return can_accept_post_thinking(piece);
}

bool StructuredConstraint::accept_bytes(std::string_view piece) {
    if (!is_active() || piece.empty()) return true;

    const std::string_view close_tag =
        (tool_format_ == ToolCallFormat::Mistral5) ? kMistralThinkCloseTag : kThinkCloseTag;

    if (mistral_think_pending_) {
        mistral_think_pending_ = false;
        if (piece == kMistralThinkOpenTag) {
            in_thinking_ = true;
            think_tail_.clear();
            return true;
        }
        if (piece.size() > kMistralThinkOpenTag.size() &&
            piece.substr(0, kMistralThinkOpenTag.size()) == kMistralThinkOpenTag) {
            in_thinking_ = true;
            think_tail_.clear();
            return accept_bytes(piece.substr(kMistralThinkOpenTag.size()));
        }
        return accept_post_thinking(piece);
    }

    if (in_thinking_) {
        std::string combined = think_tail_;
        combined.append(piece.data(), piece.size());
        const size_t close_pos = combined.find(close_tag);
        if (close_pos == std::string::npos) {
            update_tail(think_tail_, piece, close_tag.size() - 1);
            return true;
        }
        const size_t after = close_pos + close_tag.size();
        const std::string_view rem = (after < combined.size())
                                         ? std::string_view(combined).substr(after)
                                         : std::string_view{};
        if (!can_accept_post_thinking(rem)) {
            return false;
        }
        in_thinking_ = false;
        think_tail_.clear();
        return accept_post_thinking(rem);
    }

    return accept_post_thinking(piece);
}

bool StructuredConstraint::is_complete() const noexcept {
    if (!is_active()) return true;

    if (in_thinking_ || mistral_think_pending_) {
        if (has_json_constraint() ||
            tool_choice_.mode == ToolChoiceMode::Required ||
            tool_choice_.mode == ToolChoiceMode::ForcedFunction) {
            return false;
        }
        return true;
    }

    if (prefix_pos_ < forced_prefix_cached_.size()) {
        return false;
    }
    if ((tool_choice_.mode == ToolChoiceMode::Required ||
         tool_choice_.mode == ToolChoiceMode::ForcedFunction) &&
        !saw_tool_call_close_) {
        return false;
    }
    if (json_constraint_.has_value()) {
        return json_constraint_->is_complete();
    }
    return true;
}

size_t StructuredConstraint::build_allowed_token_mask(
    std::span<const std::string_view> vocab_pieces,
    std::vector<uint8_t>& out_mask,
    std::span<const int32_t> eos_token_ids
) const {
    const size_t n = vocab_pieces.size();
    if (n == 0) {
        out_mask.clear();
        return 0;
    }

    // Fast path: inactive constraint allows everything
    if (!is_active()) {
        out_mask.assign(n, 1);
        return n;
    }

    // Fast path: pure JSON constraint outside thinking (and not awaiting optional [THINK])
    if (!in_thinking_ && !mistral_think_pending_ &&
        has_json_constraint() && tool_choice_.mode == ToolChoiceMode::Auto) {
        return json_constraint_->build_allowed_token_mask(vocab_pieces, out_mask, eos_token_ids);
    }

    // Inside thinking: almost all tokens pass unless they complete "</think>" / "[/THINK]"
    if (in_thinking_) {
        const char close_lead = (tool_format_ == ToolCallFormat::Mistral5) ? '[' : '<';
        out_mask.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const std::string_view p = vocab_pieces[i];
            if (p.empty()) continue;
            // Quick check: can `p` possibly participate in close tag?
            if (think_tail_.empty() && p.find(close_lead) == std::string_view::npos) {
                out_mask[i] = 1;
            } else if (can_accept_bytes(p)) {
                out_mask[i] = 1;
            }
        }
        if (!eos_token_ids.empty()) {
            const uint8_t eos_allow = is_complete() ? 1 : 0;
            for (int32_t id : eos_token_ids) {
                if (id >= 0 && static_cast<size_t>(id) < n) {
                    out_mask[static_cast<size_t>(id)] = eos_allow;
                }
            }
        }
        size_t allowed = 0;
        for (uint8_t v : out_mask) allowed += v;
        return allowed;
    }

    // Post-thinking (or Mistral optional leading [THINK]) with JSON constraint
    if (has_json_constraint()) {
        json_constraint_->build_allowed_token_mask(vocab_pieces, out_mask, eos_token_ids);
        if (tool_choice_.mode == ToolChoiceMode::None) {
            for (size_t i = 0; i < n; ++i) {
                if (out_mask[i] && contains_tool_call_boundary(tool_tail_, vocab_pieces[i], tool_format_)) {
                    out_mask[i] = 0;
                }
            }
        }
        if (mistral_think_pending_) {
            for (size_t i = 0; i < n; ++i) {
                if (vocab_pieces[i] == kMistralThinkOpenTag) {
                    out_mask[i] = 1;
                }
            }
        }
        if (!eos_token_ids.empty()) {
            const uint8_t eos_allow = is_complete() ? 1 : 0;
            for (int32_t id : eos_token_ids) {
                if (id >= 0 && static_cast<size_t>(id) < n) {
                    out_mask[static_cast<size_t>(id)] = eos_allow;
                }
            }
        }
        size_t allowed = 0;
        for (uint8_t v : out_mask) allowed += v;
        return allowed;
    }

    // Pure tool_choice constraint (None / Required / ForcedFunction)
    // Fast path for Mistral5 inside [ARGS] JSON object: reuse JsonSchemaConstraint's 256-entry lead table!
    if (tool_format_ == ToolCallFormat::Mistral5 &&
        !mistral_think_pending_ &&
        (tool_choice_.mode == ToolChoiceMode::Required ||
         tool_choice_.mode == ToolChoiceMode::ForcedFunction) &&
        prefix_pos_ == forced_prefix_cached_.size() &&
        mistral_saw_args_ && !saw_tool_call_close_ &&
        mistral_args_json_.has_value()) {
        return mistral_args_json_->build_allowed_token_mask(vocab_pieces, out_mask, eos_token_ids);
    }

    out_mask.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string_view p = vocab_pieces[i];
        if (p.empty()) continue;
        if (can_accept_bytes(p)) {
            out_mask[i] = 1;
        }
    }
    if (!eos_token_ids.empty()) {
        const uint8_t eos_allow = is_complete() ? 1 : 0;
        for (int32_t id : eos_token_ids) {
            if (id >= 0 && static_cast<size_t>(id) < n) {
                out_mask[static_cast<size_t>(id)] = eos_allow;
            }
        }
    }
    size_t allowed = 0;
    for (uint8_t v : out_mask) allowed += v;
    return allowed;
}

size_t StructuredConstraint::build_allowed_token_mask(
    const std::vector<std::string>& vocab_pieces,
    std::vector<uint8_t>& out_mask,
    std::span<const int32_t> eos_token_ids
) const {
    std::vector<std::string_view> views;
    views.reserve(vocab_pieces.size());
    for (const auto& s : vocab_pieces) views.emplace_back(s);
    return build_allowed_token_mask(views, out_mask, eos_token_ids);
}

size_t StructuredConstraint::mask_logits(
    float* logits,
    size_t vocab_size,
    std::span<const std::string_view> vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    if (!logits || vocab_size == 0) return 0;
    const size_t n = std::min(vocab_size, vocab_pieces.size());
    if (!is_active()) return n;
    std::vector<uint8_t> mask;
    const size_t allowed = build_allowed_token_mask(vocab_pieces.subspan(0, n), mask, eos_token_ids);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!mask[i]) {
            logits[i] = neg_inf;
        }
    }
    return allowed;
}

size_t StructuredConstraint::mask_logits(
    std::vector<float>& logits,
    const std::vector<std::string>& vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    std::vector<std::string_view> views;
    views.reserve(vocab_pieces.size());
    for (const auto& s : vocab_pieces) views.emplace_back(s);
    return mask_logits(logits.data(), logits.size(), views, eos_token_ids);
}

size_t StructuredConstraint::mask_logits(
    std::vector<float>& logits,
    std::span<const std::string_view> vocab_pieces,
    std::span<const int32_t> eos_token_ids
) const {
    return mask_logits(logits.data(), logits.size(), vocab_pieces, eos_token_ids);
}

} // namespace hm
