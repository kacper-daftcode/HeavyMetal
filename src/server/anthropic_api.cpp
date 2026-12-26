#include "hm/anthropic_api.hpp"
#include "hm/structured_output.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace hm {
namespace {

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool is_local_file_uri(std::string_view uri) noexcept {
    if (uri.starts_with("/")) return true;
    if (uri.size() >= 7) {
        return ascii_lower(uri[0]) == 'f' &&
               ascii_lower(uri[1]) == 'i' &&
               ascii_lower(uri[2]) == 'l' &&
               ascii_lower(uri[3]) == 'e' &&
               uri[4] == ':' && uri[5] == '/' && uri[6] == '/';
    }
    return false;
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
    uint64_t z = base_entropy ^ now_ns ^ (seq * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void record_cache_control(const JsonValue& obj, bool& has_cc, uint32_t& count) {
    if (!obj.is_object()) return;
    if (const auto* cc = obj.find("cache_control"); cc && !cc->is_null()) {
        if (!cc->is_object()) {
            throw std::invalid_argument("'cache_control' must be a JSON object");
        }
        has_cc = true;
        ++count;
    }
}

JsonValue convert_anthropic_image_block(const JsonValue& block, bool allow_local_files) {
    const auto* src = block.find("source");
    if (!src || !src->is_object()) {
        throw std::invalid_argument("Anthropic image block missing object 'source'");
    }
    const auto* stype = src->find("type");
    if (!stype || !stype->is_string()) {
        throw std::invalid_argument("Anthropic image 'source' missing string 'type'");
    }
    const std::string& kind = stype->as_string();
    std::string uri;
    if (kind == "base64") {
        const auto* media = src->find("media_type");
        const auto* data = src->find("data");
        if (!media || !media->is_string() || media->as_string().empty()) {
            throw std::invalid_argument("Anthropic base64 image source missing 'media_type'");
        }
        if (!data || !data->is_string() || data->as_string().empty()) {
            throw std::invalid_argument("Anthropic base64 image source missing 'data'");
        }
        uri = "data:" + media->as_string() + ";base64," + data->as_string();
    } else if (kind == "url") {
        const auto* url = src->find("url");
        if (!url || !url->is_string() || url->as_string().empty()) {
            throw std::invalid_argument("Anthropic url image source missing 'url'");
        }
        uri = url->as_string();
        if (!allow_local_files && is_local_file_uri(uri)) {
            throw std::invalid_argument("Local file image URLs are disabled on this server");
        }
    } else {
        throw std::invalid_argument("Unsupported Anthropic image source type: '" + kind + "'");
    }

    JsonValue img_url = JsonValue::object();
    img_url.set("url", JsonValue(std::move(uri)));

    JsonValue part = JsonValue::object();
    part.set("type", JsonValue("image_url"));
    part.set("image_url", std::move(img_url));
    return part;
}

JsonValue collapse_or_pack_parts(std::vector<JsonValue>& parts, bool has_media) {
    if (!has_media) {
        std::string text;
        for (const auto& p : parts) {
            if (const auto* tv = p.find("text"); tv && tv->is_string()) {
                text += tv->as_string();
            }
        }
        return JsonValue(std::move(text));
    }
    JsonValue arr = JsonValue::array();
    for (auto& p : parts) {
        arr.push_back(std::move(p));
    }
    return arr;
}

JsonValue parse_tool_input_object(std::string_view arguments_json) {
    size_t b = 0;
    while (b < arguments_json.size() &&
           (arguments_json[b] == ' ' || arguments_json[b] == '\t' ||
            arguments_json[b] == '\r' || arguments_json[b] == '\n')) {
        ++b;
    }
    size_t e = arguments_json.size();
    while (e > b &&
           (arguments_json[e - 1] == ' ' || arguments_json[e - 1] == '\t' ||
            arguments_json[e - 1] == '\r' || arguments_json[e - 1] == '\n')) {
        --e;
    }
    std::string_view trimmed = arguments_json.substr(b, e - b);
    if (trimmed.empty()) {
        return JsonValue::object();
    }
    try {
        JsonValue parsed = JsonValue::parse(trimmed);
        if (parsed.is_object()) {
            return parsed;
        }
        JsonValue wrapped = JsonValue::object();
        wrapped.set("value", std::move(parsed));
        return wrapped;
    } catch (const std::exception&) {
        JsonValue wrapped = JsonValue::object();
        wrapped.set("_raw", JsonValue(std::string(trimmed)));
        return wrapped;
    }
}

std::string normalize_tool_input_json_string(std::string_view arguments_json) {
    return dump_json_compact(parse_tool_input_object(arguments_json));
}

JsonValue build_anthropic_usage(const UsageStats& usage) {
    JsonValue u = JsonValue::object();
    u.set("input_tokens", JsonValue(static_cast<int64_t>(usage.prompt_tokens)));
    u.set("output_tokens", JsonValue(static_cast<int64_t>(usage.completion_tokens)));
    u.set("cache_read_input_tokens", JsonValue(static_cast<int64_t>(usage.cached_tokens)));
    return u;
}

std::string normalize_message_id(const std::string& message_id) {
    if (message_id.empty()) {
        return generate_anthropic_message_id();
    }
    if (message_id.starts_with("msg_")) {
        return message_id;
    }
    return "msg_" + message_id;
}

} // namespace

// ============================================================================
// ID & Stop Reason Helpers
// ============================================================================

std::string generate_anthropic_message_id() {
    static std::atomic<uint64_t> counter{1};
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    char buf[40];
    std::snprintf(buf, sizeof(buf), "msg_%012llx%04llx",
                  static_cast<unsigned long long>(now_us & 0xFFFFFFFFFFFFull),
                  static_cast<unsigned long long>(seq & 0xFFFFull));
    return std::string(buf);
}

std::string map_finish_reason_to_anthropic(
    std::string_view finish_reason,
    bool has_tool_calls
) {
    if (finish_reason == "length" || finish_reason == "max_tokens") {
        return "max_tokens";
    }
    if (finish_reason == "stop_sequence") {
        return "stop_sequence";
    }
    if (finish_reason == "tool_calls" || finish_reason == "tool_use") {
        return "tool_use";
    }
    if (has_tool_calls && (finish_reason.empty() || finish_reason == "stop")) {
        return "tool_use";
    }
    if (finish_reason == "pause_turn" || finish_reason == "refusal") {
        return std::string(finish_reason);
    }
    return "end_turn";
}

// ============================================================================
// Request Parsing (POST /v1/messages)
// ============================================================================

AnthropicRequest parse_anthropic_messages_request(
    const JsonValue& body,
    const std::string& default_model_id
) {
    if (!body.is_object()) {
        throw std::invalid_argument("Anthropic request body must be a JSON object");
    }

    AnthropicRequest req;
    req.request_id = generate_anthropic_message_id();
    req.model = default_model_id;
    req.raw_body = body;

    // Top-level automatic cache_control support
    record_cache_control(body, req.has_cache_control, req.cache_control_count);

    // model
    if (const auto* m = body.find("model"); m && !m->is_null()) {
        if (!m->is_string()) {
            throw std::invalid_argument("'model' must be a string");
        }
        if (!m->as_string().empty()) {
            req.model = m->as_string();
        }
    }
    if (req.model.empty()) {
        throw std::invalid_argument("'model' is required");
    }

    // max_tokens
    if (const auto* mt = body.find("max_tokens"); mt && !mt->is_null()) {
        if (!mt->is_int()) {
            throw std::invalid_argument("'max_tokens' must be an integer");
        }
        const int64_t v = mt->as_int();
        if (v <= 0 || v > 1048576) {
            throw std::invalid_argument("'max_tokens' must be in [1, 1048576]");
        }
        req.max_tokens = static_cast<uint32_t>(v);
        req.has_max_tokens = true;
    }

    // system (string or array of text blocks)
    if (const auto* sys = body.find("system"); sys && !sys->is_null()) {
        if (sys->is_string()) {
            req.system_text = sys->as_string();
            JsonValue blk = JsonValue::object();
            blk.set("type", JsonValue("text"));
            blk.set("text", JsonValue(req.system_text));
            req.system_blocks.push_back(std::move(blk));
        } else if (sys->is_array()) {
            for (const auto& blk : sys->as_array()) {
                if (!blk.is_object()) {
                    throw std::invalid_argument("'system' array elements must be objects");
                }
                record_cache_control(blk, req.has_cache_control, req.cache_control_count);
                const auto* btype = blk.find("type");
                if (!btype || !btype->is_string() || btype->as_string() != "text") {
                    throw std::invalid_argument("'system' block must have type 'text'");
                }
                const auto* txt = blk.find("text");
                if (!txt || !txt->is_string()) {
                    throw std::invalid_argument("'system' text block missing string 'text'");
                }
                if (!txt->as_string().empty()) {
                    if (!req.system_text.empty()) {
                        req.system_text += "\n\n";
                    }
                    req.system_text += txt->as_string();
                }
                req.system_blocks.push_back(blk);
            }
        } else {
            throw std::invalid_argument("'system' must be a string or array of text blocks");
        }
    }

    // messages (required non-empty array)
    const auto* msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        throw std::invalid_argument("'messages' must be a non-empty array");
    }
    req.messages = msgs->as_array();
    for (const auto& msg : req.messages) {
        if (!msg.is_object()) {
            throw std::invalid_argument("each entry in 'messages' must be a JSON object");
        }
        const auto* role = msg.find("role");
        if (!role || !role->is_string()) {
            throw std::invalid_argument("message missing string 'role'");
        }
        const std::string& r = role->as_string();
        if (r != "user" && r != "assistant") {
            throw std::invalid_argument("unsupported Anthropic message role: '" + r +
                                        "', expected 'user' or 'assistant'");
        }
        const auto* content = msg.find("content");
        if (!content || content->is_null()) {
            continue;
        }
        if (content->is_string()) {
            continue;
        }
        if (!content->is_array()) {
            throw std::invalid_argument("message 'content' must be a string or array of content blocks");
        }
        for (const auto& blk : content->as_array()) {
            if (!blk.is_object()) {
                throw std::invalid_argument("message content block must be an object");
            }
            record_cache_control(blk, req.has_cache_control, req.cache_control_count);
            const auto* btype = blk.find("type");
            if (!btype || !btype->is_string()) {
                throw std::invalid_argument("message content block missing string 'type'");
            }
            const std::string& bt = btype->as_string();
            if (bt == "tool_result") {
                if (const auto* inner = blk.find("content"); inner && inner->is_array()) {
                    for (const auto& sub : inner->as_array()) {
                        if (sub.is_object()) {
                            record_cache_control(sub, req.has_cache_control, req.cache_control_count);
                        }
                    }
                }
            }
        }
    }

    // tools
    if (const auto* tools = body.find("tools"); tools && !tools->is_null()) {
        if (!tools->is_array()) {
            throw std::invalid_argument("'tools' must be an array");
        }
        for (const auto& t : tools->as_array()) {
            if (!t.is_object()) {
                throw std::invalid_argument("each tool in 'tools' must be an object");
            }
            record_cache_control(t, req.has_cache_control, req.cache_control_count);
            const auto* name = t.find("name");
            if (!name || !name->is_string() || name->as_string().empty()) {
                throw std::invalid_argument("Anthropic tool definition missing non-empty string 'name'");
            }
            if (const auto* desc = t.find("description"); desc && !desc->is_null() && !desc->is_string()) {
                throw std::invalid_argument("Anthropic tool 'description' must be a string");
            }
            if (const auto* schema = t.find("input_schema"); schema && !schema->is_null() && !schema->is_object()) {
                throw std::invalid_argument("Anthropic tool 'input_schema' must be a JSON object");
            }
            req.tools.push_back(t);
        }
    }

    // tool_choice
    if (const auto* tc = body.find("tool_choice"); tc && !tc->is_null()) {
        if (!tc->is_object()) {
            throw std::invalid_argument("'tool_choice' must be a JSON object");
        }
        const auto* ttype = tc->find("type");
        if (!ttype || !ttype->is_string()) {
            throw std::invalid_argument("'tool_choice.type' must be a string");
        }
        const std::string& kind = ttype->as_string();
        if (kind != "auto" && kind != "any" && kind != "none" && kind != "tool") {
            throw std::invalid_argument("unsupported 'tool_choice.type': '" + kind +
                                        "', expected 'auto', 'any', 'none', or 'tool'");
        }
        if (kind == "tool") {
            const auto* name = tc->find("name");
            if (!name || !name->is_string() || name->as_string().empty()) {
                throw std::invalid_argument("'tool_choice' with type 'tool' requires non-empty 'name'");
            }
        }
        if (const auto* dptu = tc->find("disable_parallel_tool_use"); dptu && !dptu->is_null()) {
            if (!dptu->is_bool()) {
                throw std::invalid_argument("'tool_choice.disable_parallel_tool_use' must be a boolean");
            }
            req.disable_parallel_tool_use = dptu->as_bool();
        }
        (void)parse_tool_choice(*tc, &req.tools);
        req.tool_choice = *tc;
    }

    // thinking
    if (const auto* th = body.find("thinking"); th && !th->is_null()) {
        if (!th->is_object()) {
            throw std::invalid_argument("'thinking' must be a JSON object");
        }
        const auto* ttype = th->find("type");
        if (!ttype || !ttype->is_string()) {
            throw std::invalid_argument("'thinking.type' must be a string");
        }
        const std::string& kind = ttype->as_string();
        if (kind == "enabled" || kind == "adaptive") {
            req.enable_thinking = true;
            if (const auto* bt = th->find("budget_tokens"); bt && !bt->is_null()) {
                if (!bt->is_int()) {
                    throw std::invalid_argument("'thinking.budget_tokens' must be an integer");
                }
                const int64_t n = bt->as_int();
                if (n < 0 || n > 1048576) {
                    throw std::invalid_argument("'thinking.budget_tokens' must be in [0, 1048576]");
                }
                req.max_thinking_tokens = static_cast<uint32_t>(n);
            }
        } else if (kind == "disabled") {
            req.enable_thinking = false;
        } else {
            throw std::invalid_argument("unsupported 'thinking.type': '" + kind +
                                        "', expected 'enabled', 'disabled', or 'adaptive'");
        }
    }

    // temperature
    if (const auto* t = body.find("temperature"); t && !t->is_null()) {
        if (!t->is_number()) throw std::invalid_argument("'temperature' must be a number");
        const double v = t->as_double();
        if (!std::isfinite(v) || v < 0.0 || !std::isfinite(static_cast<float>(v))) {
            throw std::invalid_argument("'temperature' must be a finite number >= 0");
        }
        req.temperature = static_cast<float>(v);
    }

    // top_p
    if (const auto* tp = body.find("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) throw std::invalid_argument("'top_p' must be a number");
        const double v = tp->as_double();
        if (!std::isfinite(v) || v <= 0.0 || v > 1.0) {
            throw std::invalid_argument("'top_p' must be a finite number in (0, 1]");
        }
        req.top_p = static_cast<float>(v);
    }

    // top_k
    if (const auto* tk = body.find("top_k"); tk && !tk->is_null()) {
        if (!tk->is_int()) throw std::invalid_argument("'top_k' must be an integer");
        const int64_t v = tk->as_int();
        if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("'top_k' must be in [0, 2147483647]");
        }
        req.top_k = static_cast<int32_t>(v);
    }

    // stop_sequences
    if (const auto* ss = body.find("stop_sequences"); ss && !ss->is_null()) {
        if (!ss->is_array()) {
            throw std::invalid_argument("'stop_sequences' must be an array of strings");
        }
        for (const auto& item : ss->as_array()) {
            if (!item.is_string()) {
                throw std::invalid_argument("'stop_sequences' elements must be strings");
            }
            if (!item.as_string().empty()) {
                req.stop_sequences.push_back(item.as_string());
            }
        }
    }

    // stream
    if (const auto* s = body.find("stream"); s && !s->is_null()) {
        if (!s->is_bool()) throw std::invalid_argument("'stream' must be a boolean");
        req.stream = s->as_bool();
    }

    // metadata
    if (const auto* meta = body.find("metadata"); meta && !meta->is_null()) {
        if (!meta->is_object()) {
            throw std::invalid_argument("'metadata' must be a JSON object");
        }
        req.metadata = *meta;
    }

    return req;
}

// ============================================================================
// AnthropicRequest -> ChatCompletionRequest Translation
// ============================================================================

ChatCompletionRequest anthropic_to_chat_completion_request(
    const AnthropicRequest& areq,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    ChatCompletionRequest creq;
    creq.request_id = areq.request_id.empty() ? generate_anthropic_message_id() : areq.request_id;
    creq.model = areq.model;
    creq.stream = areq.stream;
    creq.stream_include_usage = true;
    creq.max_tokens = areq.max_tokens;
    creq.stop = areq.stop_sequences;
    creq.enable_thinking = areq.enable_thinking;
    creq.max_thinking_tokens = areq.max_thinking_tokens;
    creq.allow_local_file_images = allow_local_files;
    creq.max_local_image_bytes = max_local_image_bytes;
    creq.raw_body = areq.raw_body;

    // Default Qwen4-aligned sampling parameters with Anthropic request overrides
    creq.sampling.temperature = areq.temperature.value_or(1.0f);
    creq.sampling.top_p = areq.top_p.value_or(0.95f);
    creq.sampling.top_k = areq.top_k.value_or(20);
    creq.has_top_k = areq.top_k.has_value();
    creq.sampling.presence_penalty = 0.0f;
    creq.sampling.repetition_penalty = 1.0f;
    creq.sampling.max_tokens = areq.max_tokens;
    creq.sampling.seed = next_random_seed();
    creq.has_seed = false;

    // Optional Dory 2.0 controls forwarded from raw Anthropic JSON body
    if (areq.raw_body.is_object()) {
        auto parse_num_loops = [&](const JsonValue& container, std::string_view label) {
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
            if (creq.num_loops.has_value() && *creq.num_loops != ilv) {
                throw std::invalid_argument("Conflicting 'num_loops' values in request");
            }
            creq.num_loops = ilv;
        };
        auto parse_ctk = [&](const JsonValue& ctk, std::string_view prefix) {
            if (const auto* re = ctk.find("reasoning_effort"); re && !re->is_null()) {
                if (!re->is_string()) {
                    throw std::invalid_argument("'" + std::string(prefix) + "reasoning_effort' must be a string");
                }
                creq.reasoning_effort = re->as_string();
            }
            if (const auto* me = ctk.find("medium_effort"); me && !me->is_null()) {
                if (!me->is_bool()) {
                    throw std::invalid_argument("'" + std::string(prefix) + "medium_effort' must be a boolean");
                }
                creq.medium_effort = me->as_bool();
            }
            if (const auto* tht = ctk.find("truncate_history_thinking"); tht && !tht->is_null()) {
                if (!tht->is_bool()) {
                    throw std::invalid_argument(
                        "'" + std::string(prefix) + "truncate_history_thinking' must be a boolean");
                }
                creq.truncate_history_thinking = tht->as_bool();
            }
            parse_num_loops(ctk, std::string(prefix) + "num_loops");
        };

        if (const auto* re = areq.raw_body.find("reasoning_effort"); re && !re->is_null()) {
            if (!re->is_string()) throw std::invalid_argument("'reasoning_effort' must be a string");
            creq.reasoning_effort = re->as_string();
        }
        if (const auto* me = areq.raw_body.find("medium_effort"); me && !me->is_null()) {
            if (!me->is_bool()) throw std::invalid_argument("'medium_effort' must be a boolean");
            creq.medium_effort = me->as_bool();
        }
        parse_num_loops(areq.raw_body, "num_loops");
        if (const auto* vx = areq.raw_body.find("vllm_xargs"); vx && !vx->is_null()) {
            if (!vx->is_object()) throw std::invalid_argument("'vllm_xargs' must be an object");
            parse_num_loops(*vx, "vllm_xargs.num_loops");
        }
        if (const auto* eb = areq.raw_body.find("extra_body"); eb && !eb->is_null()) {
            if (!eb->is_object()) throw std::invalid_argument("'extra_body' must be an object");
            parse_num_loops(*eb, "extra_body.num_loops");
            if (const auto* vx = eb->find("vllm_xargs"); vx && !vx->is_null()) {
                if (!vx->is_object()) throw std::invalid_argument("'extra_body.vllm_xargs' must be an object");
                parse_num_loops(*vx, "extra_body.vllm_xargs.num_loops");
            }
            if (const auto* ectk = eb->find("chat_template_kwargs"); ectk && !ectk->is_null()) {
                if (!ectk->is_object()) {
                    throw std::invalid_argument("'extra_body.chat_template_kwargs' must be an object");
                }
                parse_ctk(*ectk, "extra_body.chat_template_kwargs.");
            }
        }
        if (const auto* ctk = areq.raw_body.find("chat_template_kwargs"); ctk && !ctk->is_null()) {
            if (!ctk->is_object()) throw std::invalid_argument("'chat_template_kwargs' must be an object");
            parse_ctk(*ctk, "chat_template_kwargs.");
        }
        if (const auto* mp = areq.raw_body.find("min_p"); mp && !mp->is_null()) {
            if (!mp->is_number()) throw std::invalid_argument("'min_p' must be a number");
            const double v = mp->as_double();
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                throw std::invalid_argument("'min_p' must be a finite number in [0, 1]");
            }
            creq.sampling.min_p = static_cast<float>(v);
        }
        if (const auto* rf = areq.raw_body.find("response_format"); rf && !rf->is_null()) {
            creq.response_format = *rf;
        }
        if (const auto* oc = areq.raw_body.find("output_config"); oc && !oc->is_null()) {
            if (!oc->is_object()) throw std::invalid_argument("'output_config' must be an object");
            if (const auto* eff = oc->find("effort"); eff && !eff->is_null()) {
                if (!eff->is_string()) {
                    throw std::invalid_argument("'output_config.effort' must be a string");
                }
                const std::string& eff_str = eff->as_string();
                auto to_lower = [](std::string_view sv) {
                    std::string out;
                    out.reserve(sv.size());
                    for (char c : sv) out.push_back(ascii_lower(c));
                    return out;
                };
                if (creq.reasoning_effort.has_value()) {
                    if (to_lower(*creq.reasoning_effort) != to_lower(eff_str)) {
                        throw std::invalid_argument(
                            "Conflicting 'output_config.effort' and 'reasoning_effort' values");
                    }
                } else {
                    creq.reasoning_effort = eff_str;
                }
            }
            if (const auto* fmt = oc->find("format"); fmt && !fmt->is_null()) {
                if (!fmt->is_object()) {
                    throw std::invalid_argument("'output_config.format' must be an object");
                }
                const auto* ty = fmt->find("type");
                if (ty && ty->is_string() && ty->as_string() == "json_schema") {
                    const auto* sch = fmt->find("schema");
                    if (!sch || (!sch->is_object() && !sch->is_bool())) {
                        throw std::invalid_argument(
                            "'output_config.format.schema' must be a JSON Schema object");
                    }
                    JsonValue js = JsonValue::object();
                    js.set("name", JsonValue("output"));
                    js.set("schema", *sch);
                    js.set("strict", JsonValue(true));
                    JsonValue rf_obj = JsonValue::object();
                    rf_obj.set("type", JsonValue("json_schema"));
                    rf_obj.set("json_schema", std::move(js));
                    creq.response_format = std::move(rf_obj);
                } else {
                    creq.response_format = *fmt;
                }
            }
        }
    }

    // Leading system message
    if (!areq.system_text.empty()) {
        JsonValue sys_msg = JsonValue::object();
        sys_msg.set("role", JsonValue("system"));
        sys_msg.set("content", JsonValue(areq.system_text));
        creq.messages.push_back(std::move(sys_msg));
    }

    // Translate messages
    int32_t synthetic_tool_id = 0;
    for (const auto& msg : areq.messages) {
        if (!msg.is_object()) {
            throw std::invalid_argument("each message must be a JSON object");
        }
        const std::string& role = msg.at("role").as_string();
        const JsonValue* content = msg.find("content");

        if (!content || content->is_null()) {
            JsonValue out = JsonValue::object();
            out.set("role", JsonValue(role));
            out.set("content", JsonValue(""));
            creq.messages.push_back(std::move(out));
            continue;
        }

        if (content->is_string()) {
            JsonValue out = JsonValue::object();
            out.set("role", JsonValue(role));
            out.set("content", JsonValue(content->as_string()));
            creq.messages.push_back(std::move(out));
            continue;
        }

        if (!content->is_array()) {
            throw std::invalid_argument("message 'content' must be a string or array");
        }

        if (role == "user") {
            std::vector<JsonValue> tool_msgs;
            std::vector<JsonValue> user_parts;
            bool user_has_media = false;

            for (const auto& blk : content->as_array()) {
                if (!blk.is_object()) {
                    throw std::invalid_argument("user content block must be an object");
                }
                const std::string& btype = blk.at("type").as_string();
                if (btype == "text") {
                    const auto* tv = blk.find("text");
                    if (!tv || !tv->is_string()) {
                        throw std::invalid_argument("text content block missing string 'text'");
                    }
                    JsonValue tp = JsonValue::object();
                    tp.set("type", JsonValue("text"));
                    tp.set("text", JsonValue(tv->as_string()));
                    user_parts.push_back(std::move(tp));
                } else if (btype == "image") {
                    user_parts.push_back(convert_anthropic_image_block(blk, allow_local_files));
                    user_has_media = true;
                } else if (btype == "tool_result") {
                    const auto* tuid = blk.find("tool_use_id");
                    if (!tuid || !tuid->is_string() || tuid->as_string().empty()) {
                        throw std::invalid_argument("tool_result block missing non-empty 'tool_use_id'");
                    }
                    bool is_error = false;
                    if (const auto* ie = blk.find("is_error"); ie && ie->is_bool()) {
                        is_error = ie->as_bool();
                    }

                    JsonValue tr_content;
                    const auto* rc = blk.find("content");
                    if (!rc || rc->is_null()) {
                        tr_content = JsonValue(is_error ? "Tool execution error" : "");
                    } else if (rc->is_string()) {
                        const std::string& s = rc->as_string();
                        tr_content = JsonValue((s.empty() && is_error) ? std::string("Tool execution error") : s);
                    } else if (rc->is_array()) {
                        std::vector<JsonValue> tr_parts;
                        bool tr_has_media = false;
                        for (const auto& sub : rc->as_array()) {
                            if (!sub.is_object()) {
                                throw std::invalid_argument("tool_result content array item must be an object");
                            }
                            const auto* st = sub.find("type");
                            if (!st || !st->is_string()) {
                                throw std::invalid_argument("tool_result content item missing string 'type'");
                            }
                            const std::string& sbt = st->as_string();
                            if (sbt == "text") {
                                const auto* tv = sub.find("text");
                                if (!tv || !tv->is_string()) {
                                    throw std::invalid_argument("tool_result text item missing string 'text'");
                                }
                                JsonValue tp = JsonValue::object();
                                tp.set("type", JsonValue("text"));
                                tp.set("text", JsonValue(tv->as_string()));
                                tr_parts.push_back(std::move(tp));
                            } else if (sbt == "image") {
                                tr_parts.push_back(convert_anthropic_image_block(sub, allow_local_files));
                                tr_has_media = true;
                            } else {
                                throw std::invalid_argument("unsupported tool_result content block type: '" + sbt + "'");
                            }
                        }
                        if (!tr_has_media) {
                            std::string joined;
                            for (const auto& p : tr_parts) {
                                const std::string& s = p.at("text").as_string();
                                if (!joined.empty() && !s.empty()) joined += "\n";
                                joined += s;
                            }
                            if (joined.empty() && is_error) joined = "Tool execution error";
                            tr_content = JsonValue(std::move(joined));
                        } else {
                            JsonValue arr = JsonValue::array();
                            for (auto& p : tr_parts) arr.push_back(std::move(p));
                            tr_content = std::move(arr);
                        }
                    } else {
                        throw std::invalid_argument("tool_result 'content' must be a string or array");
                    }

                    JsonValue tmsg = JsonValue::object();
                    tmsg.set("role", JsonValue("tool"));
                    tmsg.set("tool_call_id", JsonValue(tuid->as_string()));
                    tmsg.set("content", std::move(tr_content));
                    tool_msgs.push_back(std::move(tmsg));
                } else {
                    throw std::invalid_argument("unsupported user content block type: '" + btype + "'");
                }
            }

            // Emit role:"tool" messages first, followed by any trailing user text/image content
            for (auto& tm : tool_msgs) {
                creq.messages.push_back(std::move(tm));
            }
            if (!user_parts.empty() || tool_msgs.empty()) {
                JsonValue umsg = JsonValue::object();
                umsg.set("role", JsonValue("user"));
                umsg.set("content", collapse_or_pack_parts(user_parts, user_has_media));
                creq.messages.push_back(std::move(umsg));
            }
        } else if (role == "assistant") {
            std::string thinking_text;
            std::vector<JsonValue> asst_parts;
            bool asst_has_media = false;
            JsonValue tool_calls = JsonValue::array();

            for (const auto& blk : content->as_array()) {
                if (!blk.is_object()) {
                    throw std::invalid_argument("assistant content block must be an object");
                }
                const std::string& btype = blk.at("type").as_string();
                if (btype == "text") {
                    const auto* tv = blk.find("text");
                    if (!tv || !tv->is_string()) {
                        throw std::invalid_argument("assistant text block missing string 'text'");
                    }
                    JsonValue tp = JsonValue::object();
                    tp.set("type", JsonValue("text"));
                    tp.set("text", JsonValue(tv->as_string()));
                    asst_parts.push_back(std::move(tp));
                } else if (btype == "thinking") {
                    const auto* th = blk.find("thinking");
                    if (!th || !th->is_string()) {
                        throw std::invalid_argument("assistant thinking block missing string 'thinking'");
                    }
                    if (!th->as_string().empty()) {
                        if (!thinking_text.empty()) thinking_text += "\n";
                        thinking_text += th->as_string();
                    }
                } else if (btype == "redacted_thinking") {
                    // Opaque encrypted thinking block: safely ignored during prompt rendering
                    continue;
                } else if (btype == "tool_use") {
                    const auto* name = blk.find("name");
                    if (!name || !name->is_string() || name->as_string().empty()) {
                        throw std::invalid_argument("tool_use block missing non-empty string 'name'");
                    }
                    std::string tc_id;
                    if (const auto* idv = blk.find("id"); idv && idv->is_string() && !idv->as_string().empty()) {
                        tc_id = idv->as_string();
                    } else {
                        tc_id = "toolu_" + std::to_string(synthetic_tool_id++);
                    }

                    std::string args_json = "{}";
                    if (const auto* inp = blk.find("input"); inp && !inp->is_null()) {
                        if (!inp->is_object()) {
                            throw std::invalid_argument("tool_use 'input' must be a JSON object");
                        }
                        args_json = dump_json_compact(*inp);
                    }

                    JsonValue fn = JsonValue::object();
                    fn.set("name", JsonValue(name->as_string()));
                    fn.set("arguments", JsonValue(std::move(args_json)));

                    JsonValue tc = JsonValue::object();
                    tc.set("id", JsonValue(std::move(tc_id)));
                    tc.set("type", JsonValue("function"));
                    tc.set("function", std::move(fn));
                    tool_calls.push_back(std::move(tc));
                } else if (btype == "image") {
                    asst_parts.push_back(convert_anthropic_image_block(blk, allow_local_files));
                    asst_has_media = true;
                } else {
                    throw std::invalid_argument("unsupported assistant content block type: '" + btype + "'");
                }
            }

            JsonValue amsg = JsonValue::object();
            amsg.set("role", JsonValue("assistant"));
            amsg.set("content", collapse_or_pack_parts(asst_parts, asst_has_media));
            if (!thinking_text.empty()) {
                amsg.set("reasoning_content", JsonValue(std::move(thinking_text)));
            }
            if (!tool_calls.as_array().empty()) {
                amsg.set("tool_calls", std::move(tool_calls));
            }
            creq.messages.push_back(std::move(amsg));
        } else {
            throw std::invalid_argument("unsupported Anthropic message role: '" + role + "'");
        }
    }

    // Translate Anthropic tools -> OpenAI function tools
    creq.tools.reserve(areq.tools.size());
    for (const auto& t : areq.tools) {
        JsonValue fn = JsonValue::object();
        fn.set("name", JsonValue(t.at("name").as_string()));
        if (const auto* desc = t.find("description"); desc && desc->is_string()) {
            fn.set("description", JsonValue(desc->as_string()));
        }
        if (const auto* schema = t.find("input_schema"); schema && schema->is_object()) {
            fn.set("parameters", *schema);
        } else {
            JsonValue empty_schema = JsonValue::object();
            empty_schema.set("type", JsonValue("object"));
            empty_schema.set("properties", JsonValue::object());
            fn.set("parameters", std::move(empty_schema));
        }

        JsonValue oai_tool = JsonValue::object();
        oai_tool.set("type", JsonValue("function"));
        oai_tool.set("function", std::move(fn));
        creq.tools.push_back(std::move(oai_tool));
    }

    // Translate Anthropic tool_choice -> OpenAI tool_choice
    if (areq.tool_choice.is_object()) {
        const std::string& kind = areq.tool_choice.at("type").as_string();
        if (kind == "auto") {
            creq.tool_choice = JsonValue("auto");
        } else if (kind == "any") {
            creq.tool_choice = JsonValue("required");
        } else if (kind == "none") {
            creq.tool_choice = JsonValue("none");
        } else if (kind == "tool") {
            JsonValue fn = JsonValue::object();
            fn.set("name", JsonValue(areq.tool_choice.at("name").as_string()));
            JsonValue tc = JsonValue::object();
            tc.set("type", JsonValue("function"));
            tc.set("function", std::move(fn));
            creq.tool_choice = std::move(tc);
        }
    }

    // Normalize reasoning_effort to lowercase and validate the valid superset across
    // Qwen4 / Dory2 / Mistral5 upfront; strict architecture-specific validation runs post-routing.
    if (creq.reasoning_effort.has_value()) {
        for (char& ch : *creq.reasoning_effort) ch = ascii_lower(ch);
    }
    {
        const bool mistral_superset_case =
            creq.reasoning_effort.has_value() &&
            (*creq.reasoning_effort == "minimal" ||
             (*creq.reasoning_effort == "low" &&
              creq.enable_thinking.has_value() && !*creq.enable_thinking));
        if (mistral_superset_case) {
            creq.effective_reasoning_effort = Mistral5ChatRenderer::normalize_reasoning_effort(
                creq.enable_thinking, creq.reasoning_effort);
        } else {
            const Dory2ThinkingControls ctrl = Dory2ChatRenderer::normalize_thinking_controls(
                creq.enable_thinking, creq.reasoning_effort, creq.medium_effort);
            creq.effective_reasoning_effort = ctrl.effective_reasoning_effort;
        }
    }
    ResponseFormatSpec rf_spec;
    if (!creq.response_format.is_null()) {
        rf_spec = parse_response_format(creq.response_format);
    }
    ToolChoiceSpec tc_spec;
    if (!creq.tool_choice.is_null()) {
        tc_spec = parse_tool_choice(creq.tool_choice, creq.tools.empty() ? nullptr : &creq.tools);
    }
    if (rf_spec.active() &&
        (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::ForcedFunction)) {
        throw std::invalid_argument(
            "Conflicting request parameters: 'response_format' / 'output_config.format' "
            "cannot be combined with 'tool_choice' ('any' or forced tool)");
    }
    (void)Qwen4ChatRenderer::normalize_messages(creq.messages, creq.preserve_thinking, false);

    return creq;
}

// ============================================================================
// Non-Streaming Response Builder
// ============================================================================

JsonValue build_anthropic_message_response(
    const std::string& message_id,
    const std::string& model,
    std::string_view reasoning_content,
    std::string_view content_text,
    const std::vector<ToolCall>& tool_calls,
    std::string_view finish_reason,
    const UsageStats& usage,
    const std::optional<std::string>& stop_sequence
) {
    JsonValue content = JsonValue::array();

    if (!reasoning_content.empty()) {
        JsonValue tb = JsonValue::object();
        tb.set("type", JsonValue("thinking"));
        tb.set("thinking", JsonValue(std::string(reasoning_content)));
        content.push_back(std::move(tb));
    }

    if (!content_text.empty()) {
        JsonValue tx = JsonValue::object();
        tx.set("type", JsonValue("text"));
        tx.set("text", JsonValue(std::string(content_text)));
        content.push_back(std::move(tx));
    }

    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const ToolCall& tc = tool_calls[i];
        JsonValue tu = JsonValue::object();
        tu.set("type", JsonValue("tool_use"));
        const std::string id = tc.id.empty()
                                   ? ("toolu_" + std::to_string(tc.index >= 0 ? tc.index : static_cast<int32_t>(i)))
                                   : tc.id;
        tu.set("id", JsonValue(id));
        tu.set("name", JsonValue(tc.name));
        tu.set("input", parse_tool_input_object(tc.arguments_json));
        content.push_back(std::move(tu));
    }

    const std::string stop_reason = map_finish_reason_to_anthropic(finish_reason, !tool_calls.empty());

    JsonValue resp = JsonValue::object();
    resp.set("id", JsonValue(normalize_message_id(message_id)));
    resp.set("type", JsonValue("message"));
    resp.set("role", JsonValue("assistant"));
    resp.set("content", std::move(content));
    resp.set("model", JsonValue(model));
    resp.set("stop_reason", JsonValue(stop_reason));
    if (stop_sequence.has_value()) {
        resp.set("stop_sequence", JsonValue(*stop_sequence));
    } else {
        resp.set("stop_sequence", JsonValue(nullptr));
    }
    resp.set("usage", build_anthropic_usage(usage));
    return resp;
}

JsonValue build_anthropic_message_response(
    const std::string& message_id,
    const std::string& model,
    const ParsedAssistantMessage& parsed,
    std::string_view finish_reason,
    const UsageStats& usage,
    const std::optional<std::string>& stop_sequence
) {
    return build_anthropic_message_response(
        message_id,
        model,
        parsed.reasoning_content,
        parsed.content,
        parsed.tool_calls,
        finish_reason,
        usage,
        stop_sequence
    );
}

JsonValue build_anthropic_error_response(
    std::string_view error_type,
    std::string_view message
) {
    JsonValue err = JsonValue::object();
    err.set("type", JsonValue(std::string(error_type)));
    err.set("message", JsonValue(std::string(message)));

    JsonValue root = JsonValue::object();
    root.set("type", JsonValue("error"));
    root.set("error", std::move(err));
    return root;
}

// ============================================================================
// AnthropicSseFormatter
// ============================================================================

AnthropicSseFormatter::AnthropicSseFormatter(
    std::string message_id,
    std::string model,
    uint32_t initial_input_tokens,
    uint32_t initial_cache_read_tokens
)
    : message_id_(normalize_message_id(message_id)),
      model_(std::move(model)),
      initial_input_tokens_(initial_input_tokens),
      initial_cache_read_tokens_(initial_cache_read_tokens) {}

void AnthropicSseFormatter::set_input_usage(
    uint32_t input_tokens,
    uint32_t cache_read_input_tokens
) noexcept {
    initial_input_tokens_ = input_tokens;
    initial_cache_read_tokens_ = cache_read_input_tokens;
}

void AnthropicSseFormatter::append_sse_event(
    std::string& out,
    std::string_view event_name,
    const JsonValue& payload
) {
    out += "event: ";
    out.append(event_name.data(), event_name.size());
    out += "\ndata: ";
    out += dump_json_compact(payload);
    out += "\n\n";
}

void AnthropicSseFormatter::ensure_started(std::string& out) {
    if (started_) return;
    started_ = true;

    UsageStats init_usage{};
    init_usage.prompt_tokens = initial_input_tokens_;
    init_usage.completion_tokens = 0;
    init_usage.cached_tokens = initial_cache_read_tokens_;

    JsonValue msg = JsonValue::object();
    msg.set("id", JsonValue(message_id_));
    msg.set("type", JsonValue("message"));
    msg.set("role", JsonValue("assistant"));
    msg.set("content", JsonValue::array());
    msg.set("model", JsonValue(model_));
    msg.set("stop_reason", JsonValue(nullptr));
    msg.set("stop_sequence", JsonValue(nullptr));
    msg.set("usage", build_anthropic_usage(init_usage));

    JsonValue ev = JsonValue::object();
    ev.set("type", JsonValue("message_start"));
    ev.set("message", std::move(msg));
    append_sse_event(out, "message_start", ev);
}

void AnthropicSseFormatter::close_active_block(std::string& out) {
    if (active_block_ == ActiveBlock::None) return;

    JsonValue ev = JsonValue::object();
    ev.set("type", JsonValue("content_block_stop"));
    ev.set("index", JsonValue(active_block_index_));
    append_sse_event(out, "content_block_stop", ev);

    active_block_ = ActiveBlock::None;
    active_block_index_ = -1;
}

void AnthropicSseFormatter::open_thinking_block(std::string& out) {
    if (active_block_ == ActiveBlock::Thinking) return;
    close_active_block(out);

    active_block_ = ActiveBlock::Thinking;
    active_block_index_ = next_block_index_++;

    JsonValue cb = JsonValue::object();
    cb.set("type", JsonValue("thinking"));
    cb.set("thinking", JsonValue(""));

    JsonValue ev = JsonValue::object();
    ev.set("type", JsonValue("content_block_start"));
    ev.set("index", JsonValue(active_block_index_));
    ev.set("content_block", std::move(cb));
    append_sse_event(out, "content_block_start", ev);
}

void AnthropicSseFormatter::open_text_block(std::string& out) {
    if (active_block_ == ActiveBlock::Text) return;
    close_active_block(out);

    active_block_ = ActiveBlock::Text;
    active_block_index_ = next_block_index_++;

    JsonValue cb = JsonValue::object();
    cb.set("type", JsonValue("text"));
    cb.set("text", JsonValue(""));

    JsonValue ev = JsonValue::object();
    ev.set("type", JsonValue("content_block_start"));
    ev.set("index", JsonValue(active_block_index_));
    ev.set("content_block", std::move(cb));
    append_sse_event(out, "content_block_start", ev);
}

std::string AnthropicSseFormatter::start() {
    if (started_ || finished_) return {};
    std::string out;
    out.reserve(256);
    ensure_started(out);
    return out;
}

std::string AnthropicSseFormatter::feed_delta(const StreamDelta& delta) {
    if (finished_ || delta.empty()) return {};

    std::string out;
    out.reserve(256);
    ensure_started(out);

    // 1. Thinking / reasoning delta
    if (!delta.reasoning_content.empty()) {
        open_thinking_block(out);

        JsonValue d = JsonValue::object();
        d.set("type", JsonValue("thinking_delta"));
        d.set("thinking", JsonValue(delta.reasoning_content));

        JsonValue ev = JsonValue::object();
        ev.set("type", JsonValue("content_block_delta"));
        ev.set("index", JsonValue(active_block_index_));
        ev.set("delta", std::move(d));
        append_sse_event(out, "content_block_delta", ev);
    }

    // 2. Text content delta
    if (!delta.content.empty()) {
        open_text_block(out);

        JsonValue d = JsonValue::object();
        d.set("type", JsonValue("text_delta"));
        d.set("text", JsonValue(delta.content));

        JsonValue ev = JsonValue::object();
        ev.set("type", JsonValue("content_block_delta"));
        ev.set("index", JsonValue(active_block_index_));
        ev.set("delta", std::move(d));
        append_sse_event(out, "content_block_delta", ev);
    }

    // 3. Tool calls -> tool_use content_block_start + input_json_delta + content_block_stop
    if (!delta.tool_calls.empty()) {
        close_active_block(out);
        has_tool_calls_ = true;

        for (const auto& tc : delta.tool_calls) {
            const int32_t idx = next_block_index_++;
            const std::string id = tc.id.empty()
                                       ? ("toolu_" + std::to_string(generated_tool_seq_++))
                                       : tc.id;

            JsonValue cb = JsonValue::object();
            cb.set("type", JsonValue("tool_use"));
            cb.set("id", JsonValue(id));
            cb.set("name", JsonValue(tc.name));
            cb.set("input", JsonValue::object());

            JsonValue start_ev = JsonValue::object();
            start_ev.set("type", JsonValue("content_block_start"));
            start_ev.set("index", JsonValue(idx));
            start_ev.set("content_block", std::move(cb));
            append_sse_event(out, "content_block_start", start_ev);

            const std::string partial_json = normalize_tool_input_json_string(tc.arguments_json);
            JsonValue d = JsonValue::object();
            d.set("type", JsonValue("input_json_delta"));
            d.set("partial_json", JsonValue(partial_json));

            JsonValue delta_ev = JsonValue::object();
            delta_ev.set("type", JsonValue("content_block_delta"));
            delta_ev.set("index", JsonValue(idx));
            delta_ev.set("delta", std::move(d));
            append_sse_event(out, "content_block_delta", delta_ev);

            JsonValue stop_ev = JsonValue::object();
            stop_ev.set("type", JsonValue("content_block_stop"));
            stop_ev.set("index", JsonValue(idx));
            append_sse_event(out, "content_block_stop", stop_ev);
        }
    }

    return out;
}

std::string AnthropicSseFormatter::finish(
    std::string_view finish_reason,
    const UsageStats& usage,
    const std::optional<std::string>& stop_sequence
) {
    if (finished_) return {};
    finished_ = true;

    std::string out;
    out.reserve(384);

    if (!started_) {
        if (initial_input_tokens_ == 0 && usage.prompt_tokens > 0) {
            initial_input_tokens_ = usage.prompt_tokens;
        }
        if (initial_cache_read_tokens_ == 0 && usage.cached_tokens > 0) {
            initial_cache_read_tokens_ = usage.cached_tokens;
        }
        ensure_started(out);
    }

    close_active_block(out);

    const std::string stop_reason = map_finish_reason_to_anthropic(finish_reason, has_tool_calls_);

    JsonValue delta_obj = JsonValue::object();
    delta_obj.set("stop_reason", JsonValue(stop_reason));
    if (stop_sequence.has_value()) {
        delta_obj.set("stop_sequence", JsonValue(*stop_sequence));
    } else {
        delta_obj.set("stop_sequence", JsonValue(nullptr));
    }

    JsonValue msg_delta = JsonValue::object();
    msg_delta.set("type", JsonValue("message_delta"));
    msg_delta.set("delta", std::move(delta_obj));
    msg_delta.set("usage", build_anthropic_usage(usage));
    append_sse_event(out, "message_delta", msg_delta);

    JsonValue msg_stop = JsonValue::object();
    msg_stop.set("type", JsonValue("message_stop"));
    append_sse_event(out, "message_stop", msg_stop);

    return out;
}

std::string AnthropicSseFormatter::format_error_event(
    std::string_view error_type,
    std::string_view message
) {
    std::string out;
    append_sse_event(out, "error", build_anthropic_error_response(error_type, message));
    return out;
}

std::string AnthropicSseFormatter::format_ping_event() {
    JsonValue ping = JsonValue::object();
    ping.set("type", JsonValue("ping"));
    std::string out;
    append_sse_event(out, "ping", ping);
    return out;
}

} // namespace hm
