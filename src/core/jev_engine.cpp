#include "hm/jev_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace hm {
namespace {

constexpr char kOptionLabelChars[kJevMaxOptions] = {
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
    'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P'
};

constexpr std::string_view kPriorHashDomain = "hm.jev.prior.v2";
constexpr std::string_view kPrefixInstruction =
    "You are a precise decision engine. Read the context carefully and follow the exact output format.\n\n";

inline char to_lower_ascii_ch(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(to_lower_ascii_ch(c));
    }
    return out;
}

std::string_view trim_ascii(std::string_view sv) noexcept {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) {
        --e;
    }
    return sv.substr(b, e - b);
}

bool is_blank(std::string_view sv) noexcept {
    return trim_ascii(sv).empty();
}

bool starts_with_ci(std::string_view sv, std::string_view prefix_lower) noexcept {
    if (sv.size() < prefix_lower.size()) return false;
    for (size_t i = 0; i < prefix_lower.size(); ++i) {
        if (to_lower_ascii_ch(sv[i]) != prefix_lower[i]) return false;
    }
    return true;
}

bool ends_with_ci(std::string_view sv, std::string_view suffix_lower) noexcept {
    if (sv.size() < suffix_lower.size()) return false;
    const size_t off = sv.size() - suffix_lower.size();
    for (size_t i = 0; i < suffix_lower.size(); ++i) {
        if (to_lower_ascii_ch(sv[off + i]) != suffix_lower[i]) return false;
    }
    return true;
}

bool contains_ci(std::string_view haystack, std::string_view needle_lower) noexcept {
    if (needle_lower.empty()) return true;
    if (haystack.size() < needle_lower.size()) return false;
    for (size_t i = 0; i + needle_lower.size() <= haystack.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < needle_lower.size(); ++j) {
            if (to_lower_ascii_ch(haystack[i + j]) != needle_lower[j]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

bool is_auto_model_alias(std::string_view model) noexcept {
    const std::string low = lower_ascii(trim_ascii(model));
    return low.empty() || low == "auto" || low == "heavymetal/auto";
}

bool is_fast_small_model(std::string_view model_id) noexcept {
    return contains_ci(model_id, "edge0") ||
           contains_ci(model_id, "bailing") ||
           contains_ci(model_id, "dory");
}

bool is_lite_model(std::string_view model_id) noexcept {
    return ends_with_ci(model_id, "-lite") ||
           ends_with_ci(model_id, "_lite") ||
           contains_ci(model_id, "-lite-") ||
           contains_ci(model_id, "_lite_");
}

bool is_full_tier_model(std::string_view model_id) noexcept {
    return !model_id.empty() && !is_fast_small_model(model_id) && !is_lite_model(model_id);
}

void validate_image_uri(std::string_view uri, bool allow_local_files) {
    if (is_blank(uri)) {
        throw std::invalid_argument("Each entry in 'images' must be a non-empty URI string");
    }
    for (char c : uri) {
        if (c == '\0' || c == '\r' || c == '\n') {
            throw std::invalid_argument("Image URI contains invalid control characters");
        }
    }
    if (allow_local_files) {
        return;
    }
    const std::string_view trimmed = trim_ascii(uri);
    const bool allowed_remote_or_data =
        starts_with_ci(trimmed, "data:") ||
        starts_with_ci(trimmed, "http://") ||
        starts_with_ci(trimmed, "https://");
    if (!allowed_remote_or_data) {
        throw std::invalid_argument(
            "Local file image URLs are disabled on this server (only data: and http(s):// URIs are allowed)");
    }
}

std::vector<std::string> effective_options(const JevDecisionSpec& dec) {
    switch (dec.type) {
        case JevDecisionType::Noul: {
            if (dec.options.empty()) {
                return {"true", "false"};
            }
            if (dec.options.size() != 2) {
                throw std::invalid_argument(
                    "Decision '" + dec.id + "' of type 'noul' must have exactly 2 options");
            }
            return dec.options;
        }
        case JevDecisionType::Rating: {
            if (dec.rating_min >= dec.rating_max) {
                throw std::invalid_argument(
                    "Decision '" + dec.id + "' rating_min must be strictly less than rating_max");
            }
            const int64_t span =
                static_cast<int64_t>(dec.rating_max) - static_cast<int64_t>(dec.rating_min) + 1;
            if (span < static_cast<int64_t>(kJevMinOptions) ||
                span > static_cast<int64_t>(kJevMaxOptions)) {
                throw std::invalid_argument(
                    "Decision '" + dec.id + "' rating range must contain between 2 and 16 values");
            }
            if (dec.options.empty()) {
                std::vector<std::string> out;
                out.reserve(static_cast<size_t>(span));
                for (int64_t v = dec.rating_min; v <= dec.rating_max; ++v) {
                    out.push_back(std::to_string(v));
                }
                return out;
            }
            if (dec.options.size() != static_cast<size_t>(span)) {
                throw std::invalid_argument(
                    "Decision '" + dec.id + "' rating options count does not match rating_min..rating_max");
            }
            return dec.options;
        }
        case JevDecisionType::Choice: {
            if (dec.options.size() < kJevMinOptions || dec.options.size() > kJevMaxOptions) {
                throw std::invalid_argument(
                    "Decision '" + dec.id + "' of type 'choice' must have between 2 and 16 options");
            }
            return dec.options;
        }
    }
    throw std::invalid_argument("Unsupported JevDecisionType");
}

void hash_length_prefixed(Blake3Hasher& hasher, std::string_view sv) noexcept {
    hasher.update_u64_le(static_cast<uint64_t>(sv.size()));
    if (!sv.empty()) {
        hasher.update(sv);
    }
}

JevPromptParts build_prompt_parts_with_prefix(
    std::string context_prefix,
    const JevDecisionSpec& dec,
    bool reversed_order
) {
    const std::vector<std::string> opts = effective_options(dec);
    const size_t k = opts.size();

    JevPromptParts parts;
    parts.context_prefix = std::move(context_prefix);
    parts.option_labels.reserve(k);
    parts.perm_to_orig.reserve(k);

    std::string suffix;
    suffix.reserve(96 + dec.question.size() + k * 24);
    suffix += "Question: ";
    suffix += dec.question;
    suffix += "\n";

    if (dec.type == JevDecisionType::Noul) {
        // Zero-indirection semantic Yes/No tokens (avoids [1]/[2] hop & numbered-list bias).
        if (!reversed_order) {
            suffix += "Reply with ONLY Yes or No.\n";
            parts.option_labels = {"Yes", "No"};
            parts.perm_to_orig = {0, 1};
        } else {
            suffix += "Reply with ONLY No or Yes.\n";
            parts.option_labels = {"No", "Yes"};
            parts.perm_to_orig = {1, 0};
        }
    } else if (dec.type == JevDecisionType::Rating &&
               dec.rating_min >= 0 && dec.rating_max <= 9) {
        // Direct single-digit scale (0..9): zero label indirection.
        const std::string smin = std::to_string(dec.rating_min);
        const std::string smax = std::to_string(dec.rating_max);
        if (!reversed_order) {
            suffix += "Scale: " + smin + " to " + smax + " (integer).\n";
            suffix += "Reply with ONLY a single digit from " + smin + " to " + smax + ".\n";
            for (size_t i = 0; i < k; ++i) {
                parts.option_labels.push_back(opts[i]);
                parts.perm_to_orig.push_back(i);
            }
        } else {
            suffix += "Scale: " + smax + " down to " + smin + " (integer).\n";
            suffix += "Reply with ONLY a single digit from " + smax + " down to " + smin + ".\n";
            for (size_t i = 0; i < k; ++i) {
                const size_t orig_idx = k - 1 - i;
                parts.option_labels.push_back(opts[orig_idx]);
                parts.perm_to_orig.push_back(orig_idx);
            }
        }
    } else {
        // Choice (2..16) or multi-digit/signed Rating: letter labels A)..P) avoid markdown "1." bias.
        for (size_t i = 0; i < k; ++i) {
            const size_t orig_idx = reversed_order ? (k - 1 - i) : i;
            std::string label = jev_option_label(i);
            suffix += label;
            suffix += ") ";
            suffix += opts[orig_idx];
            suffix += "\n";

            parts.option_labels.push_back(std::move(label));
            parts.perm_to_orig.push_back(orig_idx);
        }
        suffix += "Reply with ONLY one letter (A-";
        suffix += jev_option_label(k - 1);
        suffix += ").\n";
    }

    parts.question_suffix = std::move(suffix);
    return parts;
}

std::vector<double> softmax_from_adjusted(const std::vector<double>& adj) {
    const size_t k = adj.size();
    if (k == 0) {
        return {};
    }

    double max_z = -std::numeric_limits<double>::infinity();
    size_t pos_inf_count = 0;
    for (double z : adj) {
        if (std::isnan(z)) {
            throw std::invalid_argument("Adjusted logits contain NaN");
        }
        if (std::isinf(z) && z > 0.0) {
            ++pos_inf_count;
        }
        if (z > max_z) {
            max_z = z;
        }
    }

    std::vector<double> probs(k, 0.0);
    if (pos_inf_count > 0) {
        const double share = 1.0 / static_cast<double>(pos_inf_count);
        for (size_t i = 0; i < k; ++i) {
            if (std::isinf(adj[i]) && adj[i] > 0.0) {
                probs[i] = share;
            }
        }
        return probs;
    }

    if (!std::isfinite(max_z)) {
        // All logits are -inf: fall back to a well-defined uniform distribution.
        const double u = 1.0 / static_cast<double>(k);
        std::fill(probs.begin(), probs.end(), u);
        return probs;
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double e = std::exp(adj[i] - max_z);
        probs[i] = e;
        sum_exp += e;
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        const double u = 1.0 / static_cast<double>(k);
        std::fill(probs.begin(), probs.end(), u);
        return probs;
    }

    const double inv_sum = 1.0 / sum_exp;
    for (double& p : probs) {
        p *= inv_sum;
    }
    return probs;
}

int parse_optional_int_bound(
    const JsonValue& obj,
    std::string_view short_key,
    std::string_view long_key,
    int default_val,
    const std::string& dec_id
) {
    const JsonValue* s_val = obj.find(short_key);
    const JsonValue* l_val = obj.find(long_key);
    if (s_val && s_val->is_null()) s_val = nullptr;
    if (l_val && l_val->is_null()) l_val = nullptr;

    auto extract_int = [&](const JsonValue* v, std::string_view key_name) -> int {
        if (!v->is_int()) {
            throw std::invalid_argument(
                "Decision '" + dec_id + "': '" + std::string(key_name) + "' must be an integer");
        }
        const int64_t iv = v->as_int();
        if (iv < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
            iv > static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "Decision '" + dec_id + "': '" + std::string(key_name) + "' is out of 32-bit integer range");
        }
        return static_cast<int>(iv);
    };

    if (s_val && l_val) {
        const int sv = extract_int(s_val, short_key);
        const int lv = extract_int(l_val, long_key);
        if (sv != lv) {
            throw std::invalid_argument(
                "Decision '" + dec_id + "': conflicting '" + std::string(short_key) +
                "' and '" + std::string(long_key) + "' values");
        }
        return sv;
    }
    if (s_val) return extract_int(s_val, short_key);
    if (l_val) return extract_int(l_val, long_key);
    return default_val;
}

void reject_rating_bounds_if_present(const JsonValue& obj, const std::string& dec_id, std::string_view type_name) {
    for (std::string_view k : {"min", "max", "rating_min", "rating_max"}) {
        if (const JsonValue* v = obj.find(k); v && !v->is_null()) {
            throw std::invalid_argument(
                "Decision '" + dec_id + "': '" + std::string(k) +
                "' is only valid for 'rating' decisions (got '" + std::string(type_name) + "')");
        }
    }
}

} // namespace

// ============================================================================
// Enum & ID Helpers
// ============================================================================

std::string_view jev_decision_type_name(JevDecisionType type) noexcept {
    switch (type) {
        case JevDecisionType::Noul: return "noul";
        case JevDecisionType::Choice: return "choice";
        case JevDecisionType::Rating: return "rating";
    }
    return "choice";
}

std::string_view jev_calibration_mode_name(JevCalibrationMode mode) noexcept {
    switch (mode) {
        case JevCalibrationMode::None: return "none";
        case JevCalibrationMode::Prior: return "prior";
        case JevCalibrationMode::Permute: return "permute";
    }
    return "prior";
}

std::string generate_jev_request_id() {
    static std::atomic<uint64_t> counter{1};
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    char buf[40];
    std::snprintf(buf, sizeof(buf), "dec-%012llx%04llx",
                  static_cast<unsigned long long>(now_us & 0xFFFFFFFFFFFFull),
                  static_cast<unsigned long long>(seq & 0xFFFFull));
    return std::string(buf);
}

std::string jev_option_label(size_t index) {
    if (index >= kJevMaxOptions) {
        throw std::out_of_range("Jev option label index out of range [0, 15]");
    }
    return std::string(1, kOptionLabelChars[index]);
}

// ============================================================================
// Request Parser (POST /v1/decide)
// ============================================================================

JevDecisionRequest parse_jev_decision_request(
    const JsonValue& body,
    const std::string& default_model,
    bool allow_local_files
) {
    if (!body.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }

    JevDecisionRequest req;
    req.request_id = generate_jev_request_id();
    req.model = default_model.empty() ? std::string("auto") : default_model;
    req.allow_local_file_images = allow_local_files;

    if (const JsonValue* m = body.find("model"); m && !m->is_null()) {
        if (!m->is_string()) {
            throw std::invalid_argument("'model' must be a string");
        }
        if (is_blank(m->as_string())) {
            throw std::invalid_argument("'model' must not be empty");
        }
        req.model = m->as_string();
    }

    if (const JsonValue* ctx = body.find("context"); ctx && !ctx->is_null()) {
        if (!ctx->is_string()) {
            throw std::invalid_argument("'context' must be a string");
        }
        req.context = ctx->as_string();
    }

    for (const char* pkey : {"policy", "instructions", "system"}) {
        if (const JsonValue* pv = body.find(pkey); pv && !pv->is_null()) {
            if (!pv->is_string()) {
                throw std::invalid_argument(std::string("'") + pkey + "' must be a string");
            }
            if (!pv->as_string().empty()) {
                req.policy = pv->as_string();
                break;
            }
        }
    }

    if (const JsonValue* imgs = body.find("images"); imgs && !imgs->is_null()) {
        if (!imgs->is_array()) {
            throw std::invalid_argument("'images' must be an array of URI strings");
        }
        const auto& arr = imgs->as_array();
        if (arr.size() > kJevMaxImages) {
            throw std::invalid_argument(
                "'images' may contain at most " + std::to_string(kJevMaxImages) + " entries");
        }
        req.images.reserve(arr.size());
        for (const auto& item : arr) {
            if (!item.is_string()) {
                throw std::invalid_argument("Each entry in 'images' must be a string");
            }
            validate_image_uri(item.as_string(), allow_local_files);
            req.images.push_back(item.as_string());
        }
    }

    if (const JsonValue* cal = body.find("calibrate"); cal && !cal->is_null()) {
        if (!cal->is_string()) {
            throw std::invalid_argument("'calibrate' must be one of 'none', 'prior', 'permute'");
        }
        const std::string mode = lower_ascii(trim_ascii(cal->as_string()));
        if (mode == "none") {
            req.calibrate = JevCalibrationMode::None;
        } else if (mode == "prior") {
            req.calibrate = JevCalibrationMode::Prior;
        } else if (mode == "permute") {
            req.calibrate = JevCalibrationMode::Permute;
        } else {
            throw std::invalid_argument(
                "Invalid 'calibrate' mode '" + cal->as_string() +
                "': must be one of 'none', 'prior', 'permute'");
        }
    }

    if (const JsonValue* t = body.find("temperature"); t && !t->is_null()) {
        if (!t->is_number()) {
            throw std::invalid_argument("'temperature' must be a number");
        }
        const double tv = t->as_double();
        const float tf = static_cast<float>(tv);
        if (!std::isfinite(tv) || !std::isfinite(tf) || tf <= 0.0f) {
            throw std::invalid_argument("'temperature' must be a finite number > 0");
        }
        req.temperature = tf;
    }

    if (const JsonValue* pa = body.find("prior_alpha"); pa && !pa->is_null()) {
        if (!pa->is_number()) {
            throw std::invalid_argument("'prior_alpha' must be a number");
        }
        const double av = pa->as_double();
        const float af = static_cast<float>(av);
        if (!std::isfinite(av) || !std::isfinite(af) || af < 0.0f) {
            throw std::invalid_argument("'prior_alpha' must be a finite number >= 0");
        }
        req.prior_alpha = af;
    }

    if (const JsonValue* eb = body.find("escalate_below"); eb && !eb->is_null()) {
        if (!eb->is_number()) {
            throw std::invalid_argument("'escalate_below' must be a number");
        }
        const double ev = eb->as_double();
        if (!std::isfinite(ev) || ev < 0.0 || ev > 1.0) {
            throw std::invalid_argument("'escalate_below' must be a finite number in [0, 1]");
        }
        req.escalate_below = static_cast<float>(ev);
    }

    if (const JsonValue* em = body.find("escalate_model"); em && !em->is_null()) {
        if (!em->is_string()) {
            throw std::invalid_argument("'escalate_model' must be a string");
        }
        if (!em->as_string().empty() && is_blank(em->as_string())) {
            throw std::invalid_argument("'escalate_model' must not be whitespace-only");
        }
        req.escalate_model = em->as_string();
    }

    if (const JsonValue* pr = body.find("priority"); pr && !pr->is_null()) {
        if (!pr->is_string()) {
            throw std::invalid_argument("'priority' must be one of 'interactive', 'normal', 'background'");
        }
        const std::string pmode = lower_ascii(trim_ascii(pr->as_string()));
        if (pmode != "interactive" && pmode != "normal" && pmode != "background") {
            throw std::invalid_argument(
                "Invalid 'priority' '" + pr->as_string() +
                "': must be one of 'interactive', 'normal', 'background'");
        }
        req.priority = pmode;
    }

    if (const JsonValue* pc = body.find("persist_cache"); pc && !pc->is_null()) {
        if (!pc->is_bool()) {
            throw std::invalid_argument("'persist_cache' must be a boolean");
        }
        req.persist_cache = pc->as_bool();
    }

    if (const JsonValue* nw = body.find("no_wake"); nw && !nw->is_null()) {
        if (!nw->is_bool()) {
            throw std::invalid_argument("'no_wake' must be a boolean");
        }
        req.no_wake = nw->as_bool();
    }

    if (const JsonValue* nti = body.find("no_touch_idle"); nti && !nti->is_null()) {
        if (!nti->is_bool()) {
            throw std::invalid_argument("'no_touch_idle' must be a boolean");
        }
        req.no_touch_idle = nti->as_bool();
    }

    auto extract_jev_num_loops = [&](const JsonValue& container, std::string_view label) {
        const JsonValue* v = container.find("num_loops");
        if (!v || v->is_null()) return;
        if (!v->is_int()) {
            throw std::invalid_argument("'" + std::string(label) + "' must be an integer in [1, 4]");
        }
        const int64_t lv = v->as_int();
        if (lv < 1 || lv > 4) {
            throw std::invalid_argument("'" + std::string(label) + "' must be in [1, 4]");
        }
        const uint32_t ulv = static_cast<uint32_t>(lv);
        if (req.num_loops.has_value() && *req.num_loops != ulv) {
            throw std::invalid_argument("Conflicting 'num_loops' values in /v1/decide request");
        }
        req.num_loops = ulv;
    };
    extract_jev_num_loops(body, "num_loops");
    if (const JsonValue* vx = body.find("vllm_xargs"); vx && !vx->is_null()) {
        if (!vx->is_object()) throw std::invalid_argument("'vllm_xargs' must be a JSON object");
        extract_jev_num_loops(*vx, "vllm_xargs.num_loops");
    }
    if (const JsonValue* eb = body.find("extra_body"); eb && !eb->is_null()) {
        if (!eb->is_object()) throw std::invalid_argument("'extra_body' must be a JSON object");
        extract_jev_num_loops(*eb, "extra_body.num_loops");
        if (const JsonValue* vx = eb->find("vllm_xargs"); vx && !vx->is_null()) {
            if (!vx->is_object()) throw std::invalid_argument("'extra_body.vllm_xargs' must be a JSON object");
            extract_jev_num_loops(*vx, "extra_body.vllm_xargs.num_loops");
        }
    }

    const JsonValue* decs = body.find("decisions");
    if (!decs || !decs->is_array()) {
        throw std::invalid_argument("'decisions' must be a non-empty array");
    }
    const auto& dec_arr = decs->as_array();
    if (dec_arr.empty()) {
        throw std::invalid_argument("'decisions' must contain at least 1 decision");
    }
    if (dec_arr.size() > kJevMaxDecisions) {
        throw std::invalid_argument(
            "'decisions' may contain at most " + std::to_string(kJevMaxDecisions) + " decisions");
    }

    req.decisions.reserve(dec_arr.size());
    std::unordered_set<std::string> seen_ids;
    seen_ids.reserve(dec_arr.size());

    for (size_t i = 0; i < dec_arr.size(); ++i) {
        const JsonValue& item = dec_arr[i];
        if (!item.is_object()) {
            throw std::invalid_argument(
                "'decisions[" + std::to_string(i) + "]' must be an object");
        }

        const JsonValue* id_val = item.find("id");
        if (!id_val || !id_val->is_string() || is_blank(id_val->as_string())) {
            throw std::invalid_argument(
                "'decisions[" + std::to_string(i) + "].id' must be a non-empty string");
        }
        const std::string& id = id_val->as_string();
        if (!seen_ids.insert(id).second) {
            throw std::invalid_argument("Duplicate decision id: '" + id + "'");
        }

        const JsonValue* type_val = item.find("type");
        if (!type_val || !type_val->is_string()) {
            throw std::invalid_argument(
                "Decision '" + id + "': 'type' must be one of 'noul', 'choice', 'rating'");
        }
        const std::string type_low = lower_ascii(trim_ascii(type_val->as_string()));
        JevDecisionType dtype = JevDecisionType::Choice;
        if (type_low == "noul") {
            dtype = JevDecisionType::Noul;
        } else if (type_low == "choice") {
            dtype = JevDecisionType::Choice;
        } else if (type_low == "rating") {
            dtype = JevDecisionType::Rating;
        } else {
            throw std::invalid_argument(
                "Decision '" + id + "': invalid type '" + type_val->as_string() +
                "' (must be 'noul', 'choice', or 'rating')");
        }

        const JsonValue* q_val = item.find("question");
        if (!q_val || !q_val->is_string() || is_blank(q_val->as_string())) {
            throw std::invalid_argument(
                "Decision '" + id + "': 'question' must be a non-empty string");
        }

        JevDecisionSpec spec;
        spec.id = id;
        spec.type = dtype;
        spec.question = q_val->as_string();

        if (dtype == JevDecisionType::Noul) {
            if (const JsonValue* opts = item.find("options"); opts && !opts->is_null()) {
                throw std::invalid_argument(
                    "Decision '" + id + "': 'options' is not allowed for 'noul' decisions");
            }
            reject_rating_bounds_if_present(item, id, "noul");
            spec.options = {"true", "false"};
        } else if (dtype == JevDecisionType::Choice) {
            reject_rating_bounds_if_present(item, id, "choice");
            const JsonValue* opts = item.find("options");
            if (!opts || !opts->is_array()) {
                throw std::invalid_argument(
                    "Decision '" + id + "': 'options' must be an array of 2..16 strings for 'choice'");
            }
            const auto& opt_arr = opts->as_array();
            if (opt_arr.size() < kJevMinOptions || opt_arr.size() > kJevMaxOptions) {
                throw std::invalid_argument(
                    "Decision '" + id + "': 'options' must have between " +
                    std::to_string(kJevMinOptions) + " and " +
                    std::to_string(kJevMaxOptions) + " entries");
            }
            spec.options.reserve(opt_arr.size());
            std::unordered_set<std::string> seen_opts;
            seen_opts.reserve(opt_arr.size());
            for (const auto& ov : opt_arr) {
                if (!ov.is_string() || is_blank(ov.as_string())) {
                    throw std::invalid_argument(
                        "Decision '" + id + "': every entry in 'options' must be a non-empty string");
                }
                if (!seen_opts.insert(ov.as_string()).second) {
                    throw std::invalid_argument(
                        "Decision '" + id + "': duplicate option '" + ov.as_string() + "'");
                }
                spec.options.push_back(ov.as_string());
            }
        } else {
            // JevDecisionType::Rating
            if (const JsonValue* opts = item.find("options"); opts && !opts->is_null()) {
                throw std::invalid_argument(
                    "Decision '" + id + "': 'options' is not allowed for 'rating' decisions");
            }
            spec.rating_min = parse_optional_int_bound(item, "min", "rating_min", 1, id);
            spec.rating_max = parse_optional_int_bound(item, "max", "rating_max", 5, id);
            if (spec.rating_min >= spec.rating_max) {
                throw std::invalid_argument(
                    "Decision '" + id + "': rating min (" + std::to_string(spec.rating_min) +
                    ") must be less than rating max (" + std::to_string(spec.rating_max) + ")");
            }
            const int64_t span =
                static_cast<int64_t>(spec.rating_max) - static_cast<int64_t>(spec.rating_min) + 1;
            if (span < static_cast<int64_t>(kJevMinOptions) ||
                span > static_cast<int64_t>(kJevMaxOptions)) {
                throw std::invalid_argument(
                    "Decision '" + id + "': rating range must contain between " +
                    std::to_string(kJevMinOptions) + " and " +
                    std::to_string(kJevMaxOptions) + " integer values");
            }
            spec.options.reserve(static_cast<size_t>(span));
            for (int64_t v = spec.rating_min; v <= spec.rating_max; ++v) {
                spec.options.push_back(std::to_string(v));
            }
        }

        req.decisions.push_back(std::move(spec));
    }

    return req;
}

// ============================================================================
// Prompt & Option-Token Builder
// ============================================================================

std::string build_jev_context_prefix(std::string_view context, std::string_view policy) {
    std::string out;
    out.reserve(kPrefixInstruction.size() + policy.size() + context.size() + 32);
    out.append(kPrefixInstruction.data(), kPrefixInstruction.size());
    if (!policy.empty()) {
        out += "Policy:\n";
        out.append(policy.data(), policy.size());
        out += "\n\n";
    }
    out += "Context:\n";
    if (context.empty()) {
        out += "(none)";
    } else {
        out.append(context.data(), context.size());
    }
    out += "\n\n";
    return out;
}

JevPromptParts build_jev_prompt_parts(
    const JevDecisionRequest& req,
    const JevDecisionSpec& dec,
    bool reversed_order
) {
    return build_prompt_parts_with_prefix(
        build_jev_context_prefix(req.context, req.policy), dec, reversed_order);
}

JevPromptParts build_jev_prior_prompt_parts(
    const JevDecisionSpec& dec,
    bool reversed_order,
    std::string_view policy
) {
    return build_prompt_parts_with_prefix(build_jev_context_prefix("", policy), dec, reversed_order);
}

Hash256 compute_prior_cache_key(
    std::string_view model_id,
    const JevDecisionSpec& dec,
    bool reversed_order,
    std::string_view policy,
    std::optional<uint32_t> num_loops
) {
    const std::vector<std::string> opts = effective_options(dec);
    Blake3Hasher hasher = Blake3Hasher::derive_key(kPriorHashDomain);
    hash_length_prefixed(hasher, model_id);
    hash_length_prefixed(hasher, policy);
    hasher.update_u32_le(static_cast<uint32_t>(dec.type));
    hash_length_prefixed(hasher, dec.question);
    hasher.update_i32_le(static_cast<int32_t>(dec.rating_min));
    hasher.update_i32_le(static_cast<int32_t>(dec.rating_max));
    hasher.update_u64_le(static_cast<uint64_t>(opts.size()));
    for (const auto& opt : opts) {
        hash_length_prefixed(hasher, opt);
    }
    hasher.update_u32_le(reversed_order ? 1u : 0u);
    if (num_loops.has_value()) {
        static constexpr std::string_view kLoopsTag = "|num_loops=";
        hasher.update(kLoopsTag);
        hasher.update_u32_le(*num_loops);
    }
    return hasher.finalize();
}

// ============================================================================
// Pure Math Calibration & Decision Projection
// ============================================================================

std::vector<double> calibrated_softmax(
    const std::vector<float>& logits,
    const std::vector<float>* prior_logits,
    float alpha,
    float temperature
) {
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        throw std::invalid_argument("calibrated_softmax: temperature must be finite and > 0");
    }
    if (prior_logits != nullptr) {
        if (prior_logits->size() != logits.size()) {
            throw std::invalid_argument("calibrated_softmax: prior_logits size must match logits size");
        }
        if (!std::isfinite(alpha)) {
            throw std::invalid_argument("calibrated_softmax: alpha must be finite");
        }
    }
    if (logits.empty()) {
        return {};
    }

    const size_t k = logits.size();
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    const double alpha_d = static_cast<double>(alpha);
    const bool apply_prior = (prior_logits != nullptr && alpha_d != 0.0);

    std::vector<double> adj(k);
    for (size_t i = 0; i < k; ++i) {
        const double z = static_cast<double>(logits[i]);
        if (std::isnan(z)) {
            throw std::invalid_argument("calibrated_softmax: logits contain NaN");
        }
        if (apply_prior) {
            const double zp = static_cast<double>((*prior_logits)[i]);
            if (std::isnan(zp)) {
                throw std::invalid_argument("calibrated_softmax: prior_logits contain NaN");
            }
            const double diff = z - alpha_d * zp;
            if (std::isnan(diff)) {
                throw std::invalid_argument("calibrated_softmax: undefined infinity subtraction");
            }
            adj[i] = diff * inv_temp;
        } else {
            adj[i] = z * inv_temp;
        }
    }
    return softmax_from_adjusted(adj);
}

double normalized_entropy(const std::vector<double>& probs) noexcept {
    const size_t k = probs.size();
    if (k <= 1) {
        return 0.0;
    }
    double h = 0.0;
    for (double p : probs) {
        if (std::isfinite(p) && p > 0.0) {
            h -= p * std::log(p);
        }
    }
    const double denom = std::log(static_cast<double>(k));
    if (!(denom > 0.0)) {
        return 0.0;
    }
    return std::clamp(h / denom, 0.0, 1.0);
}

std::vector<double> JevLogitEvaluator::calibrated_softmax(
    const std::vector<float>& logits,
    const std::vector<float>* prior_logits,
    float alpha,
    float temperature
) {
    return hm::calibrated_softmax(logits, prior_logits, alpha, temperature);
}

double JevLogitEvaluator::normalized_entropy(const std::vector<double>& probs) noexcept {
    return hm::normalized_entropy(probs);
}

JevDecisionResult JevLogitEvaluator::build_decision_result(
    const JevDecisionSpec& spec,
    const std::vector<double>& probs,
    bool escalated
) {
    const std::vector<std::string> opts = effective_options(spec);
    if (probs.size() != opts.size()) {
        throw std::invalid_argument(
            "build_decision_result: probs size does not match decision options size");
    }

    size_t best_idx = 0;
    double best_prob = probs[0];
    for (size_t i = 1; i < probs.size(); ++i) {
        if (probs[i] > best_prob) {
            best_prob = probs[i];
            best_idx = i;
        }
    }

    JevDecisionResult res;
    res.id = spec.id;
    res.type = spec.type;
    res.confidence = best_prob;
    res.entropy = hm::normalized_entropy(probs);
    res.escalated = escalated;

    res.probs.reserve(opts.size());
    for (size_t i = 0; i < opts.size(); ++i) {
        res.probs.emplace_back(opts[i], probs[i]);
    }

    switch (spec.type) {
        case JevDecisionType::Noul:
            res.value = JsonValue(best_idx == 0);
            break;
        case JevDecisionType::Choice:
            res.value = JsonValue(opts[best_idx]);
            break;
        case JevDecisionType::Rating: {
            const int64_t winning =
                static_cast<int64_t>(spec.rating_min) + static_cast<int64_t>(best_idx);
            res.value = JsonValue(winning);
            double expected = 0.0;
            for (size_t i = 0; i < probs.size(); ++i) {
                const double rating_val =
                    static_cast<double>(static_cast<int64_t>(spec.rating_min) + static_cast<int64_t>(i));
                expected += rating_val * probs[i];
            }
            res.expected = expected;
            break;
        }
    }

    return res;
}

// ============================================================================
// Response Serialization
// ============================================================================

JsonValue serialize_jev_response(const JevDecisionResponse& resp) {
    JsonValue root = JsonValue::object();
    root.set("id", JsonValue(resp.request_id));
    root.set("object", JsonValue("decision.result"));
    root.set("model", JsonValue(resp.model_used));
    if (resp.escalated_model.empty()) {
        root.set("escalated_model", JsonValue(nullptr));
    } else {
        root.set("escalated_model", JsonValue(resp.escalated_model));
    }
    root.set("any_escalated", JsonValue(resp.any_escalated));
    root.set("cached_tokens", JsonValue(static_cast<int64_t>(resp.cached_tokens)));
    root.set("elapsed_ms", JsonValue(resp.elapsed_ms));

    JsonValue arr = JsonValue::array();
    for (const auto& r : resp.results) {
        JsonValue item = JsonValue::object();
        item.set("id", JsonValue(r.id));
        item.set("type", JsonValue(std::string(jev_decision_type_name(r.type))));
        item.set("value", r.value);
        item.set("confidence", JsonValue(r.confidence));
        item.set("entropy", JsonValue(r.entropy));
        if (r.expected.has_value()) {
            item.set("expected", JsonValue(*r.expected));
        }
        if (r.label_mass.has_value()) {
            item.set("label_mass", JsonValue(*r.label_mass));
        }

        JsonValue probs_obj = JsonValue::object();
        for (const auto& [opt_name, p] : r.probs) {
            probs_obj.set(opt_name, JsonValue(p));
        }
        item.set("probs", std::move(probs_obj));
        item.set("escalated", JsonValue(r.escalated));
        arr.push_back(std::move(item));
    }
    root.set("results", std::move(arr));
    return root;
}

// ============================================================================
// Thread-Safe Bounded LRU Prior Cache
// ============================================================================

JevPriorCache::JevPriorCache(size_t max_entries) : max_entries_(max_entries) {}

std::optional<std::vector<float>> JevPriorCache::get(const Hash256& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return std::nullopt;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_;
    return it->second->second;
}

void JevPriorCache::put(const Hash256& key, std::vector<float> prior_logits) {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_entries_ == 0) {
        return;
    }
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->second = std::move(prior_logits);
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    if (lru_.size() >= max_entries_) {
        const Hash256& evicted_key = lru_.back().first;
        index_.erase(evicted_key);
        lru_.pop_back();
    }
    lru_.emplace_front(key, std::move(prior_logits));
    index_[key] = lru_.begin();
}

void JevPriorCache::clear(bool reset_stats) {
    std::lock_guard<std::mutex> lk(mu_);
    index_.clear();
    lru_.clear();
    if (reset_stats) {
        hits_ = 0;
        misses_ = 0;
    }
}

size_t JevPriorCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_.size();
}

uint64_t JevPriorCache::hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
}

uint64_t JevPriorCache::misses() const {
    std::lock_guard<std::mutex> lk(mu_);
    return misses_;
}

JevPriorCache::Stats JevPriorCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return Stats{lru_.size(), max_entries_, hits_, misses_};
}

// ============================================================================
// Model Selection Helper & Cascade Runner
// ============================================================================

JevModelPair resolve_jev_models(
    const JevDecisionRequest& req,
    const std::vector<std::string>& available_models,
    const std::string& default_model
) {
    JevModelPair pair;
    const bool has_images = !req.images.empty();

    std::string first_fast;
    std::string first_lite;
    std::string first_full;
    for (const auto& m : available_models) {
        if (m.empty()) continue;
        if (first_fast.empty() && is_fast_small_model(m)) first_fast = m;
        if (first_lite.empty() && is_lite_model(m) && !is_fast_small_model(m)) first_lite = m;
        if (first_full.empty() && is_full_tier_model(m)) first_full = m;
    }

    if (!is_auto_model_alias(req.model)) {
        pair.primary = req.model;
    } else if (has_images) {
        // Vision Jev requires a vision-capable model (Qwen4 Lite -> Qwen4 Full -> fallback).
        if (!first_lite.empty()) {
            pair.primary = first_lite;
        } else if (!first_full.empty()) {
            pair.primary = first_full;
        } else if (!default_model.empty()) {
            pair.primary = default_model;
        } else if (!available_models.empty()) {
            pair.primary = available_models.front();
        }
    } else {
        // Text System-1 prefers fastest lightweight model (Edge0/Bailing -> Lite -> Full -> default).
        if (!first_fast.empty()) {
            pair.primary = first_fast;
        } else if (!first_lite.empty()) {
            pair.primary = first_lite;
        } else if (!first_full.empty()) {
            pair.primary = first_full;
        } else if (!default_model.empty()) {
            pair.primary = default_model;
        } else if (!available_models.empty()) {
            pair.primary = available_models.front();
        }
    }

    if (!req.escalate_model.empty()) {
        pair.escalate = req.escalate_model;
    } else if (req.escalate_below > 0.0f) {
        // Auto-escalate System 1 (Edge0 / Lite) -> System 2 (Full Qwen4).
        if (!first_full.empty() && first_full != pair.primary) {
            pair.escalate = first_full;
        } else if (is_fast_small_model(pair.primary) && !first_lite.empty() && first_lite != pair.primary) {
            pair.escalate = first_lite;
        } else if (!default_model.empty() && default_model != pair.primary &&
                   is_full_tier_model(default_model)) {
            pair.escalate = default_model;
        }
    }

    return pair;
}

JevDecisionResponse evaluate_jev_request(
    const JevDecisionRequest& req,
    const std::string& primary_model,
    const std::string& escalate_model,
    JevPriorCache& prior_cache,
    const JevScoreFn& score_fn,
    bool parallel_scoring,
    const std::function<bool()>& is_cancelled,
    JevProgressStats* progress
) {
    if (!score_fn) {
        throw std::invalid_argument("evaluate_jev_request: score_fn must not be null");
    }
    if (primary_model.empty()) {
        throw std::invalid_argument("evaluate_jev_request: primary_model must not be empty");
    }
    if (req.decisions.empty()) {
        throw std::invalid_argument("evaluate_jev_request: request has no decisions");
    }
    if (req.decisions.size() > kJevMaxDecisions) {
        throw std::invalid_argument("evaluate_jev_request: too many decisions");
    }
    if (!std::isfinite(req.temperature) || req.temperature <= 0.0f) {
        throw std::invalid_argument("evaluate_jev_request: temperature must be finite and > 0");
    }
    if (!std::isfinite(req.prior_alpha) || req.prior_alpha < 0.0f) {
        throw std::invalid_argument("evaluate_jev_request: prior_alpha must be finite and >= 0");
    }
    if (!std::isfinite(req.escalate_below) || req.escalate_below < 0.0f || req.escalate_below > 1.0f) {
        throw std::invalid_argument("evaluate_jev_request: escalate_below must be finite in [0, 1]");
    }

    // Set when a parallel pass fails so its peers stop. Kept separate from the caller's own
    // disconnect state, which must not change on an ordinary error.
    std::atomic<bool> abort_peers{false};
    auto check_cancelled = [&]() {
        if (abort_peers.load(std::memory_order_acquire)) {
            throw std::runtime_error("Jev scoring aborted: another pass failed");
        }
        if (is_cancelled && is_cancelled()) {
            throw std::runtime_error("Client disconnected during /v1/decide");
        }
    };
    check_cancelled();

    const auto t_start = std::chrono::steady_clock::now();

    JevDecisionResponse resp;
    resp.request_id = req.request_id.empty() ? generate_jev_request_id() : req.request_id;
    resp.model_used = primary_model;
    resp.results.resize(req.decisions.size());

    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_cached_tokens{0};
    const std::vector<std::string> empty_images;

    auto record_pass = [&](const JevScoreOutput& out) {
        total_prompt_tokens.fetch_add(out.prompt_tokens, std::memory_order_relaxed);
        total_cached_tokens.fetch_add(out.cached_tokens, std::memory_order_relaxed);
        if (progress != nullptr) {
            progress->prompt_tokens.fetch_add(out.prompt_tokens, std::memory_order_relaxed);
            progress->cached_tokens.fetch_add(out.cached_tokens, std::memory_order_relaxed);
            progress->completed_passes.fetch_add(1, std::memory_order_relaxed);
        }
    };

    auto evaluate_subset = [&](const std::string& model,
                               const std::vector<size_t>& indices,
                               bool mark_escalated) {
        // Phase 1: Resolve/populate content-free priors first so Phase 2 contextual passes
        // run back-to-back with uninterrupted L1 PrefixCache + GDN/KDA anchor locality.
        std::vector<std::vector<float>> priors;
        if (req.calibrate == JevCalibrationMode::Prior) {
            priors.resize(indices.size());
            const std::string prior_prefix = build_jev_context_prefix("", req.policy);
            for (size_t k = 0; k < indices.size(); ++k) {
                check_cancelled();
                const JevDecisionSpec& dec = req.decisions[indices[k]];
                const size_t expected_opts = effective_options(dec).size();
                const Hash256 prior_key = compute_prior_cache_key(
                    model, dec, /*reversed_order=*/false, req.policy, req.num_loops);

                auto cached = prior_cache.get(prior_key);
                if (cached.has_value() && cached->size() == expected_opts) {
                    priors[k] = std::move(*cached);
                } else {
                    const JevPromptParts prior_parts =
                        build_prompt_parts_with_prefix({}, dec, /*reversed_order=*/false);
                    JevScoreOutput prior_out = score_fn(
                        model,
                        prior_prefix,
                        prior_parts.question_suffix,
                        empty_images,
                        prior_parts.option_labels
                    );
                    record_pass(prior_out);
                    if (prior_out.candidate_logits.size() != prior_parts.option_labels.size()) {
                        throw std::runtime_error(
                            "Jev score_fn returned " + std::to_string(prior_out.candidate_logits.size()) +
                            " prior logits for decision '" + dec.id + "' on model '" + model +
                            "' (expected " + std::to_string(prior_parts.option_labels.size()) + ")");
                    }
                    prior_cache.put(prior_key, prior_out.candidate_logits);
                    priors[k] = std::move(prior_out.candidate_logits);
                }
            }
        }

        // Phase 2: Build all contextual passes (fwd, plus rev for Permute) sharing one `context_prefix`
        // string. `parts.context_prefix` stays empty so a long context is not copied per pass.
        const std::string context_prefix = build_jev_context_prefix(req.context, req.policy);
        struct PassTask {
            size_t subset_idx = 0;
            bool is_rev = false;
            JevPromptParts parts;
        };
        const bool is_perm = (req.calibrate == JevCalibrationMode::Permute);
        std::vector<PassTask> tasks;
        tasks.reserve(indices.size() * (is_perm ? 2u : 1u));
        for (size_t k = 0; k < indices.size(); ++k) {
            const JevDecisionSpec& dec = req.decisions[indices[k]];
            tasks.push_back(PassTask{k, false, build_prompt_parts_with_prefix({}, dec, /*reversed_order=*/false)});
            if (is_perm) {
                tasks.push_back(PassTask{k, true, build_prompt_parts_with_prefix({}, dec, /*reversed_order=*/true)});
            }
        }

        std::vector<JevScoreOutput> fwd_outs(indices.size());
        std::vector<JevScoreOutput> rev_outs(is_perm ? indices.size() : 0u);
        std::vector<JevPromptParts*> fwd_parts_ptr(indices.size(), nullptr);
        std::vector<JevPromptParts*> rev_parts_ptr(is_perm ? indices.size() : 0u, nullptr);
        for (auto& tk : tasks) {
            if (!tk.is_rev) fwd_parts_ptr[tk.subset_idx] = &tk.parts;
            else rev_parts_ptr[tk.subset_idx] = &tk.parts;
        }

        auto run_task = [&](size_t tidx) {
            check_cancelled();
            const PassTask& tk = tasks[tidx];
            const JevDecisionSpec& dec = req.decisions[indices[tk.subset_idx]];
            JevScoreOutput out = score_fn(
                model,
                context_prefix,
                tk.parts.question_suffix,
                req.images,
                tk.parts.option_labels
            );
            record_pass(out);
            if (out.candidate_logits.size() != tk.parts.option_labels.size()) {
                throw std::runtime_error(
                    "Jev score_fn returned " + std::to_string(out.candidate_logits.size()) +
                    (tk.is_rev ? " reversed" : "") + " logits for decision '" + dec.id +
                    "' on model '" + model + "' (expected " +
                    std::to_string(tk.parts.option_labels.size()) + ")");
            }
            if (!tk.is_rev) fwd_outs[tk.subset_idx] = std::move(out);
            else rev_outs[tk.subset_idx] = std::move(out);
        };

        if (!tasks.empty()) {
            // Always run task 0 first to populate L1 PrefixCache & Vision ImageCache cleanly.
            run_task(0);
            if (tasks.size() > 1) {
                if (parallel_scoring && tasks.size() >= 2) {
                    // Two workers leave scheduler slots free for other requests.
                    const size_t rem = tasks.size() - 1;
                    const size_t n_workers = std::min<size_t>(2u, rem);
                    std::atomic<size_t> next_idx{1};
                    std::mutex err_mu;
                    std::exception_ptr first_err = nullptr;

                    std::vector<std::thread> workers;
                    // Joins on every exit path. If starting a thread throws, the running workers
                    // are told to stop first; an unjoined std::thread would call std::terminate.
                    struct JoinGuard {
                        std::vector<std::thread>& threads;
                        std::atomic<bool>& abort;
                        bool all_started = false;
                        ~JoinGuard() {
                            if (!all_started) abort.store(true, std::memory_order_release);
                            join();
                        }
                        void join() {
                            for (auto& th : threads) {
                                if (th.joinable()) th.join();
                            }
                        }
                    } guard{workers, abort_peers};

                    workers.reserve(n_workers);
                    for (size_t w = 0; w < n_workers; ++w) {
                        workers.emplace_back([&]() {
                            while (true) {
                                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                                if (i >= tasks.size()) break;
                                try {
                                    run_task(i);
                                } catch (...) {
                                    // Record the error before aborting peers, so their abort
                                    // exceptions can never replace the original one.
                                    std::lock_guard<std::mutex> lk(err_mu);
                                    if (!first_err) first_err = std::current_exception();
                                    abort_peers.store(true, std::memory_order_release);
                                    break;
                                }
                            }
                        });
                    }
                    guard.all_started = true;
                    guard.join();
                    if (first_err) std::rethrow_exception(first_err);
                } else {
                    for (size_t i = 1; i < tasks.size(); ++i) {
                        run_task(i);
                    }
                }
            }
        }

        // Phase 3: Reduce logits -> calibrated probabilities & typed decision results deterministically.
        for (size_t k = 0; k < indices.size(); ++k) {
            const size_t dec_idx = indices[k];
            const JevDecisionSpec& dec = req.decisions[dec_idx];
            const JevPromptParts& fwd = *fwd_parts_ptr[k];
            const JevScoreOutput& fwd_out = fwd_outs[k];

            std::vector<double> probs;
            std::optional<double> avg_label_mass;
            if (fwd_out.label_mass >= 0.0f && std::isfinite(fwd_out.label_mass)) {
                avg_label_mass = static_cast<double>(fwd_out.label_mass);
            }
            switch (req.calibrate) {
                case JevCalibrationMode::None: {
                    probs = calibrated_softmax(fwd_out.candidate_logits, nullptr, 0.0f, req.temperature);
                    break;
                }
                case JevCalibrationMode::Prior: {
                    probs = calibrated_softmax(
                        fwd_out.candidate_logits, &priors[k], req.prior_alpha, req.temperature);
                    break;
                }
                case JevCalibrationMode::Permute: {
                    const JevPromptParts& rev = *rev_parts_ptr[k];
                    const JevScoreOutput& rev_out = rev_outs[k];
                    if (rev_out.label_mass >= 0.0f && std::isfinite(rev_out.label_mass)) {
                        if (avg_label_mass.has_value()) {
                            *avg_label_mass = 0.5 * (*avg_label_mass + static_cast<double>(rev_out.label_mass));
                        } else {
                            avg_label_mass = static_cast<double>(rev_out.label_mass);
                        }
                    }

                    const size_t num_opts = fwd.option_labels.size();
                    const double inv_temp = 1.0 / static_cast<double>(req.temperature);
                    std::vector<double> adj(num_opts, 0.0);
                    for (size_t i = 0; i < num_opts; ++i) {
                        const double zf = static_cast<double>(fwd_out.candidate_logits[i]);
                        const double zr = static_cast<double>(rev_out.candidate_logits[i]);
                        if (std::isnan(zf) || std::isnan(zr)) {
                            throw std::invalid_argument(
                                "Jev score_fn returned NaN logit for decision '" + dec.id + "'");
                        }
                        adj[fwd.perm_to_orig[i]] += 0.5 * zf;
                        adj[rev.perm_to_orig[i]] += 0.5 * zr;
                    }
                    for (double& v : adj) {
                        v *= inv_temp;
                    }
                    probs = softmax_from_adjusted(adj);
                    break;
                }
            }

            resp.results[dec_idx] =
                JevLogitEvaluator::build_decision_result(dec, probs, mark_escalated);
            resp.results[dec_idx].label_mass = avg_label_mass;
        }
    };

    std::vector<size_t> all_indices(req.decisions.size());
    for (size_t i = 0; i < req.decisions.size(); ++i) {
        all_indices[i] = i;
    }
    evaluate_subset(primary_model, all_indices, /*mark_escalated=*/false);

    // Optional System 1 -> System 2 confidence-gated escalation for uncertain decisions only.
    const bool can_escalate =
        (req.escalate_below > 0.0f && !escalate_model.empty() && escalate_model != primary_model);
    if (can_escalate) {
        check_cancelled();
        std::vector<size_t> uncertain;
        for (size_t i = 0; i < resp.results.size(); ++i) {
            if (resp.results[i].confidence < static_cast<double>(req.escalate_below)) {
                uncertain.push_back(i);
            }
        }
        if (!uncertain.empty()) {
            evaluate_subset(escalate_model, uncertain, /*mark_escalated=*/true);
            resp.any_escalated = true;
            resp.escalated_model = escalate_model;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    resp.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    resp.prompt_tokens = static_cast<uint32_t>(
        std::min<uint64_t>(total_prompt_tokens.load(std::memory_order_relaxed),
                           std::numeric_limits<uint32_t>::max()));
    resp.cached_tokens = static_cast<uint32_t>(
        std::min<uint64_t>(total_cached_tokens.load(std::memory_order_relaxed),
                           std::numeric_limits<uint32_t>::max()));
    return resp;
}

JevRunner::JevRunner(size_t prior_cache_entries) : prior_cache_(prior_cache_entries) {}

JevDecisionResponse JevRunner::run(
    const JevDecisionRequest& req,
    const std::string& primary_model,
    const std::string& escalate_model,
    const JevScoreFn& score_fn,
    bool parallel_scoring,
    const std::function<bool()>& is_cancelled,
    JevProgressStats* progress
) {
    return evaluate_jev_request(
        req, primary_model, escalate_model, prior_cache_, score_fn, parallel_scoring, is_cancelled,
        progress);
}

} // namespace hm
