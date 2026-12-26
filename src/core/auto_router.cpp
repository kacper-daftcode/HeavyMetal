#include "hm/auto_router.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#endif

namespace hm {
namespace {

constexpr size_t kLongContextThresholdTokens = 32768;
constexpr size_t kShortPromptThresholdTokens = 1500;
constexpr size_t kTokensPerImageEstimate = 256;
constexpr size_t kTokensPerMessageOverhead = 4;
constexpr uint64_t kLightweightMemoryCutoffBytes = 10ULL * 1024 * 1024 * 1024;

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool contains_ci(std::string_view haystack, std::string_view needle_lower) noexcept {
    if (needle_lower.empty() || haystack.size() < needle_lower.size()) return false;
    for (size_t i = 0; i + needle_lower.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle_lower.size(); ++j) {
            const char hc = static_cast<char>(std::tolower(static_cast<unsigned char>(haystack[i + j])));
            if (hc != needle_lower[j]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool ends_with_ci(std::string_view sv, std::string_view suffix_lower) noexcept {
    if (sv.size() < suffix_lower.size()) return false;
    const size_t off = sv.size() - suffix_lower.size();
    for (size_t i = 0; i < suffix_lower.size(); ++i) {
        const char hc = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[off + i])));
        if (hc != suffix_lower[i]) return false;
    }
    return true;
}

// Fast linear-time JSON character size estimator (avoids allocating full dump strings).
size_t estimate_json_chars(const JsonValue& v, int depth = 0) noexcept {
    if (depth > 32) return 0;
    if (v.is_null()) return 4;
    if (v.is_bool()) return v.as_bool() ? 4 : 5;
    if (v.is_int() || v.is_double()) return 8;
    if (v.is_string()) return v.as_string().size() + 2;
    if (v.is_array()) {
        size_t total = 2;
        for (const auto& item : v.as_array()) {
            total += estimate_json_chars(item, depth + 1) + 1;
        }
        return total;
    }
    if (v.is_object()) {
        size_t total = 2;
        for (const auto& [k, val] : v.as_object()) {
            total += k.size() + 4 + estimate_json_chars(val, depth + 1);
        }
        return total;
    }
    return 0;
}

bool has_python_def_signature(std::string_view text) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t found = text.find("def ", pos);
        if (found == std::string_view::npos) break;
        const bool boundary = (found == 0 || text[found - 1] == '\n' || text[found - 1] == '\r' ||
                               text[found - 1] == ' ' || text[found - 1] == '\t');
        if (boundary) {
            size_t line_end = text.find('\n', found);
            if (line_end == std::string_view::npos) line_end = text.size();
            std::string_view line = text.substr(found, line_end - found);
            size_t lp = line.find('(');
            size_t rp = line.find("):", lp == std::string_view::npos ? 0 : lp);
            size_t arrow = line.find("->", lp == std::string_view::npos ? 0 : lp);
            if (lp != std::string_view::npos &&
                (rp != std::string_view::npos ||
                 (arrow != std::string_view::npos && line.find(':', arrow) != std::string_view::npos))) {
                return true;
            }
        }
        pos = found + 4;
    }
    return false;
}

bool detect_code_in_text(std::string_view text) noexcept {
    if (text.empty()) return false;

    // 1. Markdown fenced code blocks (highest-confidence signal).
    if (text.find("```") != std::string_view::npos) return true;

    // 2. Unified diffs & stack traces.
    if (text.find("diff --git ") != std::string_view::npos) return true;
    if (text.find("Traceback (most recent call last):") != std::string_view::npos) return true;
    if (text.find("\n+++ b/") != std::string_view::npos || text.rfind("+++ b/", 0) == 0) return true;
    if (text.find("\n@@ -") != std::string_view::npos || text.rfind("@@ -", 0) == 0) return true;

    // 3. Unmistakable language constructs.
    if (text.find("#include <") != std::string_view::npos ||
        text.find("#include \"") != std::string_view::npos) {
        return true;
    }
    if (text.find("std::") != std::string_view::npos) return true;
    if (text.find("int main(") != std::string_view::npos) return true;
    if (has_python_def_signature(text)) return true;

    // 4. Structured syntax density: curly braces/semicolons combined with concrete code keywords.
    size_t lbrace = 0;
    size_t rbrace = 0;
    size_t semis = 0;
    for (char c : text) {
        if (c == '{') ++lbrace;
        else if (c == '}') ++rbrace;
        else if (c == ';') ++semis;
    }
    if ((lbrace >= 1 && rbrace >= 1) || semis >= 2) {
        static constexpr std::string_view kCodeKeywords[] = {
            "return ", "nullptr", "sizeof(", "template<", "namespace ",
            "struct ", "class ", "public:", "private:", "function ",
            "const ", "let ", "=> {", "async ", "await ", "console.log(",
            "printf(", "fprintf(", "func ", "package ", "impl ", "fn ",
            "SELECT ", "FROM ", "WHERE ", "CREATE TABLE"
        };
        for (std::string_view kw : kCodeKeywords) {
            if (text.find(kw) != std::string_view::npos) {
                return true;
            }
        }
    }

    return false;
}

ModelArchitecture effective_architecture(const AutoRouterModelInfo& m) noexcept {
    if (m.architecture != ModelArchitecture::Unknown) return m.architecture;
    if (m.arch == "qwen4_moe") return ModelArchitecture::Qwen4Moe;
    if (m.arch == "bailing_moe_v3") return ModelArchitecture::BailingMoeV3;
    if (m.arch == "dory2") return ModelArchitecture::Dory2;
    if (m.arch == "nemochonk") return ModelArchitecture::NemoChonk;
    return ModelArchitecture::Unknown;
}

bool is_dory2_model(const AutoRouterModelInfo& m) noexcept {
    const ModelArchitecture arch = effective_architecture(m);
    if (arch == ModelArchitecture::Dory2) return true;
    return arch == ModelArchitecture::Unknown && !m.is_lite && contains_ci(m.id, "dory");
}

bool is_vision_capable(const AutoRouterModelInfo& m) noexcept {
    const ModelArchitecture arch = effective_architecture(m);
    if (arch == ModelArchitecture::Dory2 || arch == ModelArchitecture::BailingMoeV3) {
        return false; // Positive architecture guard: text-only engines never accept vision
    }
    if (is_dory2_model(m)) return false;
    return m.supports_vision;
}

bool is_lightweight_model(const AutoRouterModelInfo& m) noexcept {
    const ModelArchitecture arch = effective_architecture(m);
    if (arch == ModelArchitecture::BailingMoeV3 || arch == ModelArchitecture::Dory2) return true;
    if (!m.is_lite && (contains_ci(m.id, "edge0") || contains_ci(m.id, "bailing") || contains_ci(m.id, "dory"))) {
        return true;
    }
    if (!m.is_lite && arch != ModelArchitecture::Qwen4Moe && arch != ModelArchitecture::NemoChonk &&
        m.estimated_memory_bytes > 0 && m.estimated_memory_bytes <= kLightweightMemoryCutoffBytes) {
        return true;
    }
    return false;
}

bool is_lite_profile(const AutoRouterModelInfo& m) noexcept {
    return m.is_lite || ends_with_ci(m.id, "-lite");
}

bool is_heavy_full_model(const AutoRouterModelInfo& m) noexcept {
    return !is_lightweight_model(m) && !is_lite_profile(m);
}

bool fits_context(const AutoRouterModelInfo& m, size_t prompt_tokens) noexcept {
    return m.max_seq_len == 0 || prompt_tokens <= static_cast<size_t>(m.max_seq_len);
}

// Tie-breaker between equally qualified candidates:
//   1. Prefer candidate that fits estimated prompt context
//   2. Prefer already-loaded model (avoids cold wake)
//   3. Prefer fewer active_slots (lightweight load balancing)
//   4. Preserve deterministic registration order
bool better_candidate_same_tier(
    const AutoRouterModelInfo& a,
    const AutoRouterModelInfo& b,
    size_t prompt_tokens
) noexcept {
    const bool a_fits = fits_context(a, prompt_tokens);
    const bool b_fits = fits_context(b, prompt_tokens);
    if (a_fits != b_fits) return a_fits;
    if (a.loaded != b.loaded) return a.loaded;
    if (a.active_slots != b.active_slots) return a.active_slots < b.active_slots;
    return false;
}

template <typename Pred>
const AutoRouterModelInfo* pick_best_matching(
    const std::vector<AutoRouterModelInfo>& models,
    size_t prompt_tokens,
    Pred&& pred
) {
    const AutoRouterModelInfo* best = nullptr;
    for (const auto& m : models) {
        if (!pred(m)) continue;
        if (!best || better_candidate_same_tier(m, *best, prompt_tokens)) {
            best = &m;
        }
    }
    return best;
}

const AutoRouterModelInfo* pick_full_preferred(
    const std::vector<AutoRouterModelInfo>& models,
    size_t prompt_tokens
) {
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_heavy_full_model(x);
        })) {
        return m;
    }
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_lite_profile(x);
        })) {
        return m;
    }
    // When no heavy/lite model is registered, prefer Dory2 (elastic multi-loop reasoning) over Edge0.
    if (const auto* m = pick_best_matching(models, prompt_tokens, [prompt_tokens](const AutoRouterModelInfo& x) {
            return is_dory2_model(x) && fits_context(x, prompt_tokens);
        })) {
        return m;
    }
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_dory2_model(x);
        })) {
        return m;
    }
    return &models.front();
}

const AutoRouterModelInfo* pick_lite_then_full(
    const std::vector<AutoRouterModelInfo>& models,
    size_t prompt_tokens
) {
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_lite_profile(x);
        })) {
        return m;
    }
    return pick_full_preferred(models, prompt_tokens);
}

const AutoRouterModelInfo* pick_fast_tier(
    const std::vector<AutoRouterModelInfo>& models,
    size_t prompt_tokens
) {
    // 1. Prefer lightweight fast model (bailing_moe_v3 / edge0-8b-a1b) that fits context.
    if (const auto* m = pick_best_matching(models, prompt_tokens, [prompt_tokens](const AutoRouterModelInfo& x) {
            return is_lightweight_model(x) && fits_context(x, prompt_tokens);
        })) {
        return m;
    }
    // 2. Fall back to -lite profile that fits context.
    if (const auto* m = pick_best_matching(models, prompt_tokens, [prompt_tokens](const AutoRouterModelInfo& x) {
            return is_lite_profile(x) && fits_context(x, prompt_tokens);
        })) {
        return m;
    }
    // 3. Fall back to any lightweight or lite model, then default.
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_lightweight_model(x);
        })) {
        return m;
    }
    if (const auto* m = pick_best_matching(models, prompt_tokens, [](const AutoRouterModelInfo& x) {
            return is_lite_profile(x);
        })) {
        return m;
    }
    return &models.front();
}

} // namespace

bool is_auto_model_name(std::string_view model) noexcept {
    if (model.empty()) return false;
    const std::string lower = to_lower_ascii(model);
    return lower == "auto" || lower == "heavymetal/auto";
}

bool detect_macos_on_battery() noexcept {
#ifdef __APPLE__
    using CopyPowerInfoFn = CFTypeRef (*)(void);
    using GetProvidingTypeFn = CFStringRef (*)(CFTypeRef);

    static std::once_flag s_init_once;
    static CopyPowerInfoFn s_copy_info = nullptr;
    static GetProvidingTypeFn s_get_type = nullptr;

    std::call_once(s_init_once, []() {
        void* handle = ::dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) return;
        s_copy_info = reinterpret_cast<CopyPowerInfoFn>(::dlsym(handle, "IOPSCopyPowerSourcesInfo"));
        s_get_type = reinterpret_cast<GetProvidingTypeFn>(::dlsym(handle, "IOPSGetProvidingPowerSourceType"));
    });

    if (!s_copy_info || !s_get_type) return false;

    static std::atomic<int64_t> s_last_check_ms{0};
    static std::atomic<bool> s_cached_on_battery{false};

    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
    const int64_t prev_ms = s_last_check_ms.load(std::memory_order_acquire);
    if (prev_ms != 0 && (now_ms - prev_ms) < 5000) {
        return s_cached_on_battery.load(std::memory_order_acquire);
    }

    bool on_batt = false;
    if (CFTypeRef info = s_copy_info()) {
        CFStringRef source_type = s_get_type(info);
        if (source_type && CFEqual(source_type, CFSTR("Battery Power"))) {
            on_batt = true;
        }
        CFRelease(info);
    }
    s_cached_on_battery.store(on_batt, std::memory_order_release);
    s_last_check_ms.store(now_ms, std::memory_order_release);
    return on_batt;
#else
    return false;
#endif
}

AutoRouterSignals extract_router_signals(
    const ChatCompletionRequest& req,
    bool on_battery,
    bool prefer_eco
) {
    AutoRouterSignals sig;
    sig.on_battery = on_battery;
    sig.prefer_eco = prefer_eco;
    if (!sig.prefer_eco && req.raw_body.is_object()) {
        if (const auto* pe = req.raw_body.find("prefer_eco"); pe && pe->is_bool()) {
            sig.prefer_eco = pe->as_bool();
        }
    }

    sig.force_empty_think = req.effective_force_empty_think();
    sig.tool_count = req.tools.size();
    sig.has_tools = !req.tools.empty();
    sig.num_loops = req.num_loops;

    // Resolve normalized reasoning effort from explicit request fields or effective default.
    if (req.reasoning_effort.has_value() && !req.reasoning_effort->empty()) {
        sig.reasoning_effort = to_lower_ascii(*req.reasoning_effort);
    } else if (req.enable_thinking.has_value() && !(*req.enable_thinking)) {
        sig.reasoning_effort = "off";
    } else if (!req.effective_reasoning_effort.empty()) {
        sig.reasoning_effort = to_lower_ascii(req.effective_reasoning_effort);
    } else {
        sig.reasoning_effort = "high";
    }
    sig.wants_medium_effort = (sig.reasoning_effort == "medium" ||
                               sig.reasoning_effort == "efficient" ||
                               req.medium_effort.has_value());

    size_t image_count = 0;
    size_t extra_structured_chars = 0;

    auto inspect_text = [&](const std::string& s) {
        sig.total_chars += s.size();
        if (!sig.has_code && detect_code_in_text(s)) {
            sig.has_code = true;
        }
    };

    for (const auto& msg : req.messages) {
        if (!msg.is_object()) continue;

        if (const auto* content = msg.find("content")) {
            if (content->is_string()) {
                inspect_text(content->as_string());
            } else if (content->is_array()) {
                for (const auto& part : content->as_array()) {
                    if (part.is_string()) {
                        inspect_text(part.as_string());
                        continue;
                    }
                    if (!part.is_object()) continue;

                    std::string ptype;
                    if (const auto* t = part.find("type"); t && t->is_string()) {
                        ptype = to_lower_ascii(t->as_string());
                    }

                    if (ptype == "image" || ptype == "image_url" || ptype == "input_image" ||
                        part.find("image_url") != nullptr || part.find("image") != nullptr) {
                        sig.has_images = true;
                        ++image_count;
                        // Intentionally skip base64 data URI bytes from total_chars;
                        // account for vision tokens via kTokensPerImageEstimate instead.
                    } else if (const auto* txt = part.find("text"); txt && txt->is_string()) {
                        inspect_text(txt->as_string());
                    } else if (const auto* inp = part.find("input_text"); inp && inp->is_string()) {
                        inspect_text(inp->as_string());
                    }
                }
            }
        }

        if (req.preserve_thinking) {
            if (const auto* rc = msg.find("reasoning_content"); rc && rc->is_string()) {
                inspect_text(rc->as_string());
            }
        }

        if (const auto* tc = msg.find("tool_calls"); tc && tc->is_array() && !tc->as_array().empty()) {
            extra_structured_chars += estimate_json_chars(*tc);
        }
    }

    size_t tool_schema_chars = 0;
    for (const auto& tool : req.tools) {
        tool_schema_chars += estimate_json_chars(tool);
    }

    const size_t all_text_chars = sig.total_chars + extra_structured_chars + tool_schema_chars;
    size_t est_tokens = (all_text_chars + 3) / 4;
    if (!req.messages.empty()) {
        est_tokens += req.messages.size() * kTokensPerMessageOverhead;
    }
    est_tokens += image_count * kTokensPerImageEstimate;
    sig.estimated_prompt_tokens = est_tokens;

    return sig;
}

RouteDecision select_auto_model(
    const AutoRouterSignals& sig,
    const std::vector<AutoRouterModelInfo>& models
) {
    // Rule 6 (empty / single model graceful fallback).
    if (models.empty()) {
        return RouteDecision{"", "no_models_registered"};
    }
    if (models.size() == 1) {
        std::string reason = "single_registered_model";
        if (sig.has_images && !is_vision_capable(models[0])) {
            reason += " (no vision-capable model registered)";
        }
        return RouteDecision{models[0].id, std::move(reason)};
    }

    const std::string effort = to_lower_ascii(sig.reasoning_effort);
    const bool eco_mode = sig.prefer_eco;
    const bool eco_on_battery = sig.prefer_eco && sig.on_battery;
    const bool non_thinking = (effort == "off") || sig.force_empty_think;

    // Rule 1: Vision (has_images) -> MUST pick vision-capable model (Qwen4 Full, or Lite if prefer_eco).
    // Positive architecture check guarantees Dory2 and Edge0 are NEVER selected for vision requests.
    if (sig.has_images) {
        const AutoRouterModelInfo* chosen = nullptr;
        if (eco_mode) {
            chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [](const AutoRouterModelInfo& m) {
                return is_vision_capable(m) && is_lite_profile(m);
            });
            if (!chosen) {
                chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [](const AutoRouterModelInfo& m) {
                    return is_vision_capable(m);
                });
            }
            if (chosen) {
                return RouteDecision{
                    chosen->id,
                    is_lite_profile(*chosen)
                        ? "vision: selected vision-capable lite model (prefer_eco)"
                        : "vision: selected vision-capable model"
                };
            }
        } else {
            chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [](const AutoRouterModelInfo& m) {
                return is_vision_capable(m) && !is_lite_profile(m);
            });
            if (!chosen) {
                chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [](const AutoRouterModelInfo& m) {
                    return is_vision_capable(m);
                });
            }
            if (chosen) {
                return RouteDecision{
                    chosen->id,
                    is_lite_profile(*chosen)
                        ? "vision: selected vision-capable lite model (no full vision model registered)"
                        : "vision: selected vision-capable full model"
                };
            }
        }
        const AutoRouterModelInfo* fallback = pick_best_matching(
            models, sig.estimated_prompt_tokens, [](const AutoRouterModelInfo& m) {
                return !is_dory2_model(m);
            });
        if (!fallback) fallback = pick_full_preferred(models, sig.estimated_prompt_tokens);
        return RouteDecision{
            fallback->id,
            "vision: no vision-capable model registered; falling back to default"
        };
    }

    // Rule 1b: Explicit Dory2 controls (num_loops or medium/efficient effort) on text requests ->
    // route directly to Dory2 when available and within its 256K context limit.
    const bool wants_dory2 = sig.num_loops.has_value() || sig.wants_medium_effort ||
                             effort == "medium" || effort == "efficient";
    if (wants_dory2) {
        if (const auto* dory = pick_best_matching(
                models, sig.estimated_prompt_tokens, [&](const AutoRouterModelInfo& m) {
                    return is_dory2_model(m) && fits_context(m, sig.estimated_prompt_tokens);
                })) {
            return RouteDecision{
                dory->id,
                sig.num_loops.has_value()
                    ? "dory2_controls: explicit num_loops requested"
                    : "dory2_controls: medium/efficient reasoning effort requested"
            };
        }
    }

    // Rule 2: Long context (estimated_prompt_tokens > 32768) -> pick model with largest max_seq_len.
    if (sig.estimated_prompt_tokens > kLongContextThresholdTokens) {
        uint32_t best_seq = 0;
        for (const auto& m : models) {
            best_seq = std::max(best_seq, m.max_seq_len);
        }
        const AutoRouterModelInfo* chosen = nullptr;
        if (eco_mode) {
            chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [best_seq](const AutoRouterModelInfo& m) {
                return m.max_seq_len == best_seq && is_lite_profile(m);
            });
        } else {
            chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [best_seq](const AutoRouterModelInfo& m) {
                return m.max_seq_len == best_seq && !is_lite_profile(m);
            });
        }
        if (!chosen) {
            chosen = pick_best_matching(models, sig.estimated_prompt_tokens, [best_seq](const AutoRouterModelInfo& m) {
                return m.max_seq_len == best_seq;
            });
        }
        if (!chosen) {
            chosen = pick_full_preferred(models, sig.estimated_prompt_tokens);
        }
        std::ostringstream oss;
        oss << "long_context: prompt (~" << sig.estimated_prompt_tokens
            << " tok > " << kLongContextThresholdTokens << ") routed to largest context window";
        if (chosen->max_seq_len > 0) {
            oss << " (max_seq_len=" << chosen->max_seq_len << ")";
        }
        if (eco_mode && is_lite_profile(*chosen)) {
            oss << " [prefer_eco]";
        }
        return RouteDecision{chosen->id, oss.str()};
    }

    // Rule 3: Deep reasoning (xhigh/max, or high with code/tools) -> Heavy flagship Full (NemoChonk / Qwen4 Full, or Lite when prefer_eco on battery).
    const bool is_xhigh = (effort == "xhigh" || effort == "max") && !sig.force_empty_think;
    const bool is_high_complex = (effort == "high") && !sig.force_empty_think &&
                                 (sig.has_code || sig.has_tools);
    if (is_xhigh || is_high_complex) {
        const AutoRouterModelInfo* chosen =
            eco_on_battery ? pick_lite_then_full(models, sig.estimated_prompt_tokens)
                           : pick_full_preferred(models, sig.estimated_prompt_tokens);
        std::string reason = is_xhigh
                                 ? (effort == "max" ? "deep_reasoning: max effort" : "deep_reasoning: xhigh effort")
                                 : (sig.has_code && sig.has_tools
                                        ? "deep_reasoning: high effort with code and tools"
                                        : (sig.has_code ? "deep_reasoning: high effort with code"
                                                        : "deep_reasoning: high effort with tools"));
        if (eco_on_battery && is_lite_profile(*chosen)) {
            reason += " (lite selected for prefer_eco on battery)";
        }
        return RouteDecision{chosen->id, std::move(reason)};
    }

    // Rule 4: Short / fast / eco / non-thinking / simple prompts ->
    // prefer lightweight fast model (bailing_moe_v3 / edge0-8b-a1b), falling back to -lite, then default.
    const bool is_small_non_code = !sig.has_code && !sig.has_tools;
    if (sig.estimated_prompt_tokens < kShortPromptThresholdTokens &&
        (sig.on_battery || sig.prefer_eco || non_thinking || is_small_non_code)) {
        const AutoRouterModelInfo* chosen = pick_fast_tier(models, sig.estimated_prompt_tokens);
        std::string reason = "fast_route: short prompt";
        if (non_thinking) reason += " (non-thinking)";
        else if (sig.prefer_eco) reason += " (prefer_eco)";
        else if (sig.on_battery) reason += " (on_battery)";
        else reason += " (simple non-code)";
        if (is_lightweight_model(*chosen)) {
            reason += " -> lightweight model";
        } else if (is_lite_profile(*chosen)) {
            reason += " -> lite fallback";
        } else {
            reason += " -> default fallback";
        }
        return RouteDecision{chosen->id, std::move(reason)};
    }

    // Rule 5: Warm-model affinity: if a suitable fast model is already loaded and the heavy model is cold,
    // prefer the warm fast model for medium non-vision, non-xhigh prompts to avoid multi-second cold wake.
    bool heavy_loaded = false;
    for (const auto& m : models) {
        if (is_heavy_full_model(m) && m.loaded) {
            heavy_loaded = true;
            break;
        }
    }
    if (!heavy_loaded) {
        // Prefer warm lightweight model first, then warm -lite model.
        const AutoRouterModelInfo* warm_fast = pick_best_matching(
            models, sig.estimated_prompt_tokens, [&](const AutoRouterModelInfo& m) {
                return m.loaded && is_lightweight_model(m) && fits_context(m, sig.estimated_prompt_tokens);
            });
        if (!warm_fast) {
            warm_fast = pick_best_matching(
                models, sig.estimated_prompt_tokens, [&](const AutoRouterModelInfo& m) {
                    return m.loaded && is_lite_profile(m) && fits_context(m, sig.estimated_prompt_tokens);
                });
        }
        if (warm_fast) {
            return RouteDecision{
                warm_fast->id,
                "warm_affinity: reusing loaded fast model while heavy model is cold"
            };
        }
    }

    // Remaining medium prompts (1500..32768 tokens):
    // Respect eco/battery/non-thinking preferences, otherwise use full model for higher quality.
    if (non_thinking) {
        const AutoRouterModelInfo* chosen = pick_fast_tier(models, sig.estimated_prompt_tokens);
        return RouteDecision{chosen->id, "fast_route: non-thinking medium prompt"};
    }
    if (sig.prefer_eco) {
        const AutoRouterModelInfo* chosen =
            (effort == "high") ? pick_lite_then_full(models, sig.estimated_prompt_tokens)
                               : pick_fast_tier(models, sig.estimated_prompt_tokens);
        return RouteDecision{chosen->id, "eco_route: medium prompt (prefer_eco)"};
    }
    if (sig.on_battery && effort != "high") {
        const AutoRouterModelInfo* chosen = pick_fast_tier(models, sig.estimated_prompt_tokens);
        return RouteDecision{chosen->id, "battery_route: medium prompt on battery"};
    }

    const AutoRouterModelInfo* chosen = pick_full_preferred(models, sig.estimated_prompt_tokens);
    return RouteDecision{chosen->id, "default_route: medium prompt -> full model"};
}

} // namespace hm
