#include "hm/config.hpp"
#include "hm/blake3.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace hm {
namespace {

std::filesystem::path user_home_dir() {
    if (const char* h = std::getenv("HOME"); h && h[0] != '\0') {
        return std::filesystem::path(h);
    }
    return std::filesystem::temp_directory_path();
}

std::string sanitize_id_for_path(std::string_view id) {
    std::string out;
    out.reserve(id.size());
    for (char c : id) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "default";
    return out;
}

std::string default_model_id_for(const DiscoveredModel& dm) {
    if (dm.model_type == "bailing_moe_v3") return "edge0-8b-a1b";
    if (dm.model_type == "dory2") return "dory2-4b";
    if (dm.model_type == "nemochonk") return "nemochonk-nano";
    if (dm.model_type == "qwen4_moe") {
        if (dm.quant_mode == "3b") return "qwen4-35b-a3b-3b";
        if (dm.quant_mode == "2b3b") return "qwen4-35b-a3b-2b3b";
        return "qwen4-35b-a3b";
    }
    std::string fn = dm.path.filename().string();
    std::string lo;
    lo.reserve(fn.size());
    for (char c : fn) lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return sanitize_id_for_path(lo);
}

std::string hash_file_blake3_or_missing(const std::filesystem::path& p) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
        return "missing";
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return "unreadable";
    Blake3Hasher hasher;
    char buf[65536];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize n = ifs.gcount();
        if (n > 0) {
            hasher.update(buf, static_cast<size_t>(n));
        }
    }
    return hasher.finalize().to_hex();
}

std::string normalize_dory2_kv_mode_str(std::string_view s, const std::string& key_label) {
    if (s == "per_loop" || s == "per-loop") return "per_loop";
    if (s == "last_loop" || s == "last-loop") return "last_loop";
    throw std::invalid_argument(
        key_label + " must be 'per_loop' or 'last_loop' (got '" + std::string(s) + "')");
}

std::string normalize_kv_quant_str(std::string_view s, const std::string& key_label) {
    if (s == "bf16" || s == "BF16") return "bf16";
    if (s == "q8_0" || s == "Q8_0" || s == "q8_0_g64" || s == "Q8_0_G64") return "q8_0";
    if (s == "trellis4b" || s == "TRELLIS4B" || s == "trellis_kv_4b" || s == "TRELLIS_KV_4B" ||
        s == "trellis" || s == "tkv4b") {
        return "trellis4b";
    }
    throw std::invalid_argument(
        key_label + " must be 'bf16', 'q8_0', or 'trellis4b' (got '" + std::string(s) + "')");
}

void check_allowed_keys(
    const JsonValue& obj,
    const std::set<std::string>& allowed,
    const std::string& section_name
) {
    for (const auto& [k, _] : obj.as_object()) {
        if (allowed.find(k) == allowed.end()) {
            throw std::invalid_argument(
                "Unknown config key '" + k + "' in section '" + section_name + "'"
            );
        }
    }
}

bool parse_bool_env(const char* val, bool fallback) {
    if (!val || val[0] == '\0') return fallback;
    std::string s(val);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    return fallback;
}

std::vector<std::string> split_csv(std::string_view sv) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < sv.size()) {
        size_t comma = sv.find(',', pos);
        if (comma == std::string_view::npos) comma = sv.size();
        std::string_view part = sv.substr(pos, comma - pos);
        while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
        while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
        if (!part.empty()) out.emplace_back(part);
        pos = comma + 1;
    }
    return out;
}

uint64_t parse_gb_number(const JsonValue& v, const std::string& key) {
    if (!v.is_number() || !std::isfinite(v.as_double()) ||
        v.as_double() < 0.0 || v.as_double() >= 0x1p34) {
        throw std::invalid_argument("Config key '" + key + "' must be a non-negative number below 2^34 GiB");
    }
    return static_cast<uint64_t>(v.as_double() * 1024.0 * 1024.0 * 1024.0);
}

ModelEntryConfig parse_model_entry(const std::string& id, const JsonValue& obj) {
    if (!obj.is_object()) {
        throw std::invalid_argument("Model entry '" + id + "' must be a JSON object");
    }
    static const std::set<std::string> kAllowed = {
        "id", "path", "default", "enable_lite", "lite_id", "lite_shortlist", "lite_topk",
        "max_slots", "max_seq", "prefill_chunk", "kv_pages", "gdn_anchors",
        "mtp3", "mtp_k", "mtp_shortlist", "fast_i8",
        "num_loops", "max_loops", "recurrent_kv_cache_mode", "kv_quant",
        "loop_draft", "draft_loops", "loop_draft_k", "effort_scales_loops",
        "sparse_mlp_down", "int8_prefill",
        "enable_prefix_cache",
        "cache_dir", "max_l2_gb", "idle_timeout_sec", "start_idle", "warmup", "decision_lora"
    };
    check_allowed_keys(obj, kAllowed, "models." + id);

    ModelEntryConfig m;
    m.id = id;
    if (const auto* v = obj.find("id"); v && v->is_string() && !v->as_string().empty()) {
        m.id = v->as_string();
    }
    if (const auto* v = obj.find("path"); v && v->is_string()) {
        m.path = expand_user_path(v->as_string());
    } else {
        throw std::invalid_argument("Model entry '" + m.id + "' is missing required string 'path'");
    }
    if (const auto* v = obj.find("default"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".default must be boolean");
        m.is_default = v->as_bool();
    }
    if (const auto* v = obj.find("enable_lite"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".enable_lite must be boolean");
        m.enable_lite = v->as_bool();
    }
    if (const auto* v = obj.find("lite_id"); v && v->is_string()) {
        m.lite_id = v->as_string();
    }
    if (const auto* v = obj.find("lite_shortlist"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".lite_shortlist must be in [0, UINT32_MAX]");
        }
        m.lite_shortlist = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("lite_topk"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 1 || v->as_int() > 8) {
            throw std::invalid_argument("models." + m.id + ".lite_topk must be in [1, 8]");
        }
        m.lite_topk = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("max_slots"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > 32) {
            throw std::invalid_argument("models." + m.id + ".max_slots must be in [0, 32]");
        }
        m.max_slots = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("max_seq"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > 1048576) {
            throw std::invalid_argument("models." + m.id + ".max_seq must be in [0, 1048576]");
        }
        m.max_seq_len = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("prefill_chunk"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 64 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".prefill_chunk must be in [64, UINT32_MAX]");
        }
        m.prefill_chunk = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("kv_pages"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".kv_pages must be in [0, UINT32_MAX]");
        }
        m.kv_pool_pages = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("gdn_anchors"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".gdn_anchors must be in [0, UINT32_MAX]");
        }
        m.gdn_anchors = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("mtp3"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".mtp3 must be boolean");
        m.mtp3_enabled = v->as_bool();
    }
    if (const auto* v = obj.find("mtp_k"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > 3) {
            throw std::invalid_argument("models." + m.id + ".mtp_k must be an integer in [0, 3]");
        }
        m.mtp_k = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("mtp_shortlist"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".mtp_shortlist must be in [0, UINT32_MAX]");
        }
        m.mtp3_draft_vocab_shortlist = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("fast_i8"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".fast_i8 must be boolean");
        m.fast_i8_prefill = v->as_bool();
    }
    if (const auto* v = obj.find("max_loops"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 1 || v->as_int() > 4) {
            throw std::invalid_argument("models." + m.id + ".max_loops must be an integer in [1, 4]");
        }
        m.max_loops = static_cast<uint32_t>(v->as_int());
    }
    bool has_explicit_num_loops = false;
    if (const auto* v = obj.find("num_loops"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 1 || v->as_int() > 4) {
            throw std::invalid_argument("models." + m.id + ".num_loops must be an integer in [1, 4]");
        }
        m.num_loops = static_cast<uint32_t>(v->as_int());
        has_explicit_num_loops = true;
    }
    if (!has_explicit_num_loops && m.num_loops > m.max_loops) {
        m.num_loops = m.max_loops;
    }
    if (m.num_loops > m.max_loops) {
        throw std::invalid_argument(
            "models." + m.id + ".num_loops (" + std::to_string(m.num_loops) +
            ") must be <= max_loops (" + std::to_string(m.max_loops) + ")");
    }
    if (const auto* v = obj.find("recurrent_kv_cache_mode"); v && !v->is_null()) {
        if (!v->is_string()) {
            throw std::invalid_argument("models." + m.id + ".recurrent_kv_cache_mode must be a string");
        }
        m.recurrent_kv_cache_mode = normalize_dory2_kv_mode_str(
            v->as_string(), "models." + m.id + ".recurrent_kv_cache_mode");
    }
    if (const auto* v = obj.find("kv_quant"); v && !v->is_null()) {
        if (!v->is_string()) {
            throw std::invalid_argument("models." + m.id + ".kv_quant must be a string");
        }
        m.kv_quant = normalize_kv_quant_str(v->as_string(), "models." + m.id + ".kv_quant");
        m.has_kv_quant = true;
    }
    if (const auto* v = obj.find("loop_draft"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".loop_draft must be boolean");
        m.loop_draft = v->as_bool();
    }
    if (const auto* v = obj.find("draft_loops"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 1 || v->as_int() > 3) {
            throw std::invalid_argument("models." + m.id + ".draft_loops must be an integer in [1, 3]");
        }
        m.draft_loops = static_cast<uint32_t>(v->as_int());
    }
    if (m.loop_draft && m.draft_loops != 1u) {
        throw std::invalid_argument(
            "models." + m.id + ".draft_loops (" + std::to_string(m.draft_loops) +
            ") must be 1 when loop_draft is enabled");
    }
    if (m.loop_draft && m.draft_loops >= m.max_loops) {
        throw std::invalid_argument(
            "models." + m.id + ".draft_loops (" + std::to_string(m.draft_loops) +
            ") must be < max_loops (" + std::to_string(m.max_loops) + ") when loop_draft is enabled");
    }
    if (m.loop_draft && m.recurrent_kv_cache_mode != "per_loop") {
        throw std::invalid_argument(
            "models." + m.id + ".loop_draft requires recurrent_kv_cache_mode='per_loop'");
    }
    if (const auto* v = obj.find("loop_draft_k"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 1 || v->as_int() > 3) {
            throw std::invalid_argument("models." + m.id + ".loop_draft_k must be an integer in [1, 3]");
        }
        m.loop_draft_k = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("effort_scales_loops"); v && !v->is_null()) {
        if (!v->is_bool()) {
            throw std::invalid_argument("models." + m.id + ".effort_scales_loops must be boolean");
        }
        m.effort_scales_loops = v->as_bool();
    }
    if (const auto* v = obj.find("sparse_mlp_down"); v && !v->is_null()) {
        if (!v->is_bool()) {
            throw std::invalid_argument("models." + m.id + ".sparse_mlp_down must be boolean");
        }
        m.sparse_mlp_down = v->as_bool();
    }
    if (const auto* v = obj.find("int8_prefill"); v && !v->is_null()) {
        if (!v->is_bool()) {
            throw std::invalid_argument("models." + m.id + ".int8_prefill must be boolean");
        }
        m.int8_prefill = v->as_bool();
    }
    if (const auto* v = obj.find("enable_prefix_cache"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".enable_prefix_cache must be boolean");
        m.enable_prefix_cache = v->as_bool();
    }
    if (const auto* v = obj.find("cache_dir"); v && v->is_string() && !v->as_string().empty()) {
        m.cache_dir = expand_user_path(v->as_string());
    }
    if (const auto* v = obj.find("max_l2_gb"); v && !v->is_null()) {
        m.max_l2_bytes = parse_gb_number(*v, "models." + m.id + ".max_l2_gb");
    }
    if (const auto* v = obj.find("idle_timeout_sec"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("models." + m.id + ".idle_timeout_sec must be in [0, INT32_MAX]");
        }
        m.idle_timeout_sec = static_cast<int32_t>(v->as_int());
    }
    if (const auto* v = obj.find("start_idle"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".start_idle must be boolean");
        m.start_idle = v->as_bool();
    }
    if (const auto* v = obj.find("warmup"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".warmup must be boolean");
        m.warmup = v->as_bool();
    }
    if (const auto* v = obj.find("decision_lora"); v && v->is_string() && !v->as_string().empty()) {
        m.decision_lora_path = expand_user_path(v->as_string());
    }
    return m;
}

} // namespace

std::filesystem::path expand_user_path(const std::filesystem::path& p) {
    const std::string s = p.string();
    if (s == "~") return user_home_dir();
    if (s.size() >= 2 && s[0] == '~' && s[1] == '/') {
        return user_home_dir() / s.substr(2);
    }
    return p;
}

std::filesystem::path default_config_path() {
    if (const char* env = std::getenv("HM_CONFIG"); env && env[0] != '\0') {
        return expand_user_path(env);
    }
    return user_home_dir() / ".config" / "heavymetal" / "config.json";
}

std::filesystem::path default_models_dir() {
    if (const char* env = std::getenv("HM_MODELS_DIR"); env && env[0] != '\0') {
        return expand_user_path(env);
    }
    return user_home_dir() / "Library" / "Application Support" / "HeavyMetal" / "models";
}

std::filesystem::path default_cache_dir() {
    if (const char* env = std::getenv("HM_CACHE_DIR"); env && env[0] != '\0') {
        return expand_user_path(env);
    }
    return user_home_dir() / ".cache" / "heavymetal" / "kv_l2";
}

std::filesystem::path default_log_file() {
    if (const char* env = std::getenv("HM_LOG_FILE"); env && env[0] != '\0') {
        return expand_user_path(env);
    }
    return user_home_dir() / "Library" / "Logs" / "HeavyMetal" / "server.log";
}

std::filesystem::path default_plist_path() {
    return user_home_dir() / "Library" / "LaunchAgents" / "com.heavymetal.server.plist";
}

AppConfig load_app_config(const std::filesystem::path& path) {
    const auto resolved = expand_user_path(path);
    std::ifstream ifs(resolved);
    if (!ifs) {
        throw std::runtime_error("Cannot open config file: " + resolved.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    JsonValue root = JsonValue::parse(oss.str());
    if (!root.is_object()) {
        throw std::invalid_argument("Config root must be a JSON object: " + resolved.string());
    }

    static const std::set<std::string> kRootKeys = {
        "version", "server", "cache", "logging", "power", "models_dir", "extra_model_dirs", "models"
    };
    check_allowed_keys(root, kRootKeys, "root");

    AppConfig cfg;
    cfg.models_dir = default_models_dir();
    cfg.cache_dir = default_cache_dir();

    if (const auto* md = root.find("models_dir"); md && md->is_string() && !md->as_string().empty()) {
        cfg.models_dir = expand_user_path(md->as_string());
    }
    if (const auto* emd = root.find("extra_model_dirs"); emd && !emd->is_null()) {
        if (!emd->is_array()) throw std::invalid_argument("'extra_model_dirs' must be an array of paths");
        for (const auto& item : emd->as_array()) {
            if (!item.is_string()) throw std::invalid_argument("'extra_model_dirs' elements must be strings");
            if (!item.as_string().empty()) {
                cfg.extra_model_dirs.push_back(expand_user_path(item.as_string()));
            }
        }
    }

    if (const auto* srv = root.find("server"); srv && !srv->is_null()) {
        if (!srv->is_object()) throw std::invalid_argument("'server' must be a JSON object");
        static const std::set<std::string> kSrvKeys = {
            "host", "port", "num_threads", "api_key", "api_key_env", "cors_origins",
            "strict_model_validation", "allow_local_file_images", "idle_timeout_sec",
            "start_idle", "max_loaded_memory_gb", "metallib"
        };
        check_allowed_keys(*srv, kSrvKeys, "server");

        if (const auto* v = srv->find("host"); v && v->is_string() && !v->as_string().empty()) {
            cfg.host = v->as_string();
        }
        if (const auto* v = srv->find("port"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > 65535) {
                throw std::invalid_argument("server.port must be in [0, 65535]");
            }
            cfg.port = static_cast<uint16_t>(v->as_int());
        }
        if (const auto* v = srv->find("num_threads"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 1 || v->as_int() > 256) {
                throw std::invalid_argument("server.num_threads must be in [1, 256]");
            }
            cfg.num_threads = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = srv->find("api_key"); v && !v->is_null()) {
            if (!v->is_string()) throw std::invalid_argument("server.api_key must be a string");
            cfg.api_key = v->as_string();
        }
        if (const auto* v = srv->find("api_key_env"); v && !v->is_null()) {
            if (!v->is_string()) throw std::invalid_argument("server.api_key_env must be a string");
            cfg.api_key_env = v->as_string();
            if (!cfg.api_key_env.empty() && cfg.api_key.empty()) {
                if (const char* env_key = std::getenv(cfg.api_key_env.c_str()); env_key && env_key[0] != '\0') {
                    cfg.api_key = env_key;
                }
            }
        }
        if (const auto* v = srv->find("cors_origins"); v && !v->is_null()) {
            if (!v->is_array()) throw std::invalid_argument("server.cors_origins must be an array of strings");
            cfg.cors_origins.clear();
            for (const auto& item : v->as_array()) {
                if (!item.is_string()) throw std::invalid_argument("server.cors_origins elements must be strings");
                if (!item.as_string().empty()) cfg.cors_origins.push_back(item.as_string());
            }
        }
        if (const auto* v = srv->find("strict_model_validation"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("server.strict_model_validation must be boolean");
            cfg.strict_model_validation = v->as_bool();
        }
        if (const auto* v = srv->find("allow_local_file_images"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("server.allow_local_file_images must be boolean");
            cfg.allow_local_file_images = v->as_bool();
        }
        if (const auto* v = srv->find("idle_timeout_sec"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("server.idle_timeout_sec must be in [0, UINT32_MAX]");
            }
            cfg.idle_timeout_sec = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = srv->find("start_idle"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("server.start_idle must be boolean");
            cfg.start_idle = v->as_bool();
        }
        if (const auto* v = srv->find("max_loaded_memory_gb"); v && !v->is_null()) {
            cfg.max_loaded_memory_bytes = parse_gb_number(*v, "server.max_loaded_memory_gb");
        }
        if (const auto* v = srv->find("metallib"); v && v->is_string() && !v->as_string().empty()) {
            cfg.metallib_path = expand_user_path(v->as_string());
        }
    }

    if (const auto* cache = root.find("cache"); cache && !cache->is_null()) {
        if (!cache->is_object()) throw std::invalid_argument("'cache' must be a JSON object");
        static const std::set<std::string> kCacheKeys = {"enabled", "dir", "max_l2_gb"};
        check_allowed_keys(*cache, kCacheKeys, "cache");
        if (const auto* v = cache->find("enabled"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("cache.enabled must be boolean");
            cfg.enable_prefix_cache = v->as_bool();
        }
        if (const auto* v = cache->find("dir"); v && v->is_string() && !v->as_string().empty()) {
            cfg.cache_dir = expand_user_path(v->as_string());
        }
        if (const auto* v = cache->find("max_l2_gb"); v && !v->is_null()) {
            cfg.max_l2_bytes = parse_gb_number(*v, "cache.max_l2_gb");
        }
    }

    if (const auto* lg = root.find("logging"); lg && !lg->is_null()) {
        if (!lg->is_object()) throw std::invalid_argument("'logging' must be a JSON object");
        static const std::set<std::string> kLogKeys = {
            "level", "json", "file", "also_stderr", "max_file_mb", "max_backups"
        };
        check_allowed_keys(*lg, kLogKeys, "logging");
        if (const auto* v = lg->find("level"); v && v->is_string()) {
            LogLevel parsed{};
            if (!parse_log_level(v->as_string(), parsed)) {
                throw std::invalid_argument("Invalid logging.level: " + v->as_string());
            }
            cfg.logging.min_level = parsed;
        }
        if (const auto* v = lg->find("json"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("logging.json must be boolean");
            cfg.logging.json_format = v->as_bool();
        }
        if (const auto* v = lg->find("file"); v && v->is_string() && !v->as_string().empty()) {
            cfg.logging.log_file = expand_user_path(v->as_string());
        }
        if (const auto* v = lg->find("also_stderr"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("logging.also_stderr must be boolean");
            cfg.logging.also_stderr = v->as_bool();
        }
        if (const auto* v = lg->find("max_file_mb"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0) throw std::invalid_argument("logging.max_file_mb must be >= 0");
            cfg.logging.max_file_bytes = static_cast<uint64_t>(v->as_int()) * 1024ULL * 1024ULL;
        }
        if (const auto* v = lg->find("max_backups"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > 100) {
                throw std::invalid_argument("logging.max_backups must be in [0, 100]");
            }
            cfg.logging.max_backups = static_cast<uint32_t>(v->as_int());
        }
    }

    if (const auto* pw = root.find("power"); pw && !pw->is_null()) {
        if (!pw->is_object()) throw std::invalid_argument("'power' must be a JSON object");
        static const std::set<std::string> kPowerKeys = {
            "enabled", "prevent_sleep_while_active", "unload_on_sleep",
            "ac_idle_timeout_sec", "battery_idle_timeout_sec",
            "battery_max_slots", "thermal_serious_max_slots",
            "thermal_critical_max_slots", "prefer_eco_model_on_battery"
        };
        check_allowed_keys(*pw, kPowerKeys, "power");
        if (const auto* v = pw->find("enabled"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("power.enabled must be boolean");
            cfg.power.enabled = v->as_bool();
        }
        if (const auto* v = pw->find("prevent_sleep_while_active"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("power.prevent_sleep_while_active must be boolean");
            cfg.power.prevent_sleep_while_active = v->as_bool();
        }
        if (const auto* v = pw->find("unload_on_sleep"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("power.unload_on_sleep must be boolean");
            cfg.power.unload_on_sleep = v->as_bool();
        }
        if (const auto* v = pw->find("ac_idle_timeout_sec"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("power.ac_idle_timeout_sec must be in [0, UINT32_MAX]");
            }
            cfg.power.ac_idle_timeout_sec = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("battery_idle_timeout_sec"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("power.battery_idle_timeout_sec must be in [0, UINT32_MAX]");
            }
            cfg.power.battery_idle_timeout_sec = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("battery_max_slots"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > 32) throw std::invalid_argument("power.battery_max_slots must be in [0, 32]");
            cfg.power.battery_max_slots = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("thermal_serious_max_slots"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > 32) throw std::invalid_argument("power.thermal_serious_max_slots must be in [0, 32]");
            cfg.power.thermal_serious_max_slots = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("thermal_critical_max_slots"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0 || v->as_int() > 32) throw std::invalid_argument("power.thermal_critical_max_slots must be in [0, 32]");
            cfg.power.thermal_critical_max_slots = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("prefer_eco_model_on_battery"); v && !v->is_null()) {
            if (!v->is_bool()) throw std::invalid_argument("power.prefer_eco_model_on_battery must be boolean");
            cfg.power.prefer_eco_model_on_battery = v->as_bool();
        }
    }

    if (const auto* models = root.find("models"); models && !models->is_null()) {
        if (models->is_object()) {
            for (const auto& [mid, mval] : models->as_object()) {
                cfg.models.push_back(parse_model_entry(mid, mval));
            }
        } else if (models->is_array()) {
            for (size_t i = 0; i < models->as_array().size(); ++i) {
                const auto& item = models->as_array()[i];
                if (!item.is_object()) throw std::invalid_argument("models[] elements must be objects");
                const auto* idv = item.find("id");
                if (!idv || !idv->is_string() || idv->as_string().empty()) {
                    throw std::invalid_argument("models[" + std::to_string(i) + "] missing required 'id'");
                }
                cfg.models.push_back(parse_model_entry(idv->as_string(), item));
            }
        } else {
            throw std::invalid_argument("'models' must be a JSON object or array");
        }
    }

    // Resolve relative model paths against models_dir
    for (auto& m : cfg.models) {
        if (m.path.is_relative()) {
            m.path = cfg.models_dir / m.path;
        }
    }

    return cfg;
}

void validate_server_auth(const AppConfig& cfg) {
    if (!cfg.api_key_env.empty() && cfg.api_key.empty()) {
        throw std::invalid_argument("Refusing to start without authentication: server.api_key_env '" +
                                    cfg.api_key_env + "' is unset or empty");
    }
}

void apply_env_overrides(AppConfig& cfg) {
    auto parse_unsigned = [](std::string_view key, std::string_view value, auto& dest) {
        const auto end = value.data() + value.size();
        auto result = std::from_chars(value.data(), end, dest);
        if (result.ec != std::errc{} || result.ptr != end) {
            throw std::invalid_argument("Invalid " + std::string(key) + ": " + std::string(value));
        }
    };
    if (const char* v = std::getenv("HM_HOST"); v && v[0] != '\0') cfg.host = v;
    if (const char* v = std::getenv("HM_PORT"); v && v[0] != '\0') {
        parse_unsigned("HM_PORT", v, cfg.port);
    }
    if (const char* v = std::getenv("HM_API_KEY"); v && v[0] != '\0') cfg.api_key = v;
    if (const char* v = std::getenv("HM_CORS_ORIGINS"); v) {
        cfg.cors_origins = split_csv(v);
    }
    if (const char* v = std::getenv("HM_IDLE_TIMEOUT"); v && v[0] != '\0') {
        parse_unsigned("HM_IDLE_TIMEOUT", v, cfg.idle_timeout_sec);
    }
    if (const char* v = std::getenv("HM_START_IDLE"); v && v[0] != '\0') {
        cfg.start_idle = parse_bool_env(v, cfg.start_idle);
    }
    if (const char* v = std::getenv("HM_CACHE_DIR"); v && v[0] != '\0') {
        cfg.cache_dir = expand_user_path(v);
    }
    if (const char* v = std::getenv("HM_MODELS_DIR"); v && v[0] != '\0') {
        cfg.models_dir = expand_user_path(v);
    }
    if (const char* v = std::getenv("HM_METALLIB"); v && v[0] != '\0') {
        cfg.metallib_path = expand_user_path(v);
    }
    if (const char* v = std::getenv("HM_MAX_LOADED_MEM_GB"); v && v[0] != '\0') {
        char* end = nullptr;
        errno = 0;
        const double gb = std::strtod(v, &end);
        if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(gb) ||
            std::signbit(gb) || std::string_view(v).find_first_not_of("0123456789.eE+-") != std::string_view::npos) {
            throw std::invalid_argument("Invalid HM_MAX_LOADED_MEM_GB");
        }
        cfg.max_loaded_memory_bytes = parse_gb_number(JsonValue(gb), "HM_MAX_LOADED_MEM_GB");
    }
    if (const char* v = std::getenv("HM_LOG_FILE"); v && v[0] != '\0') {
        cfg.logging.log_file = expand_user_path(v);
    }
    if (const char* v = std::getenv("HM_LOG_LEVEL"); v && v[0] != '\0') {
        LogLevel lvl{};
        if (parse_log_level(v, lvl)) cfg.logging.min_level = lvl;
    }
    if (const char* v = std::getenv("HM_LOG_JSON"); v && v[0] != '\0') {
        cfg.logging.json_format = parse_bool_env(v, cfg.logging.json_format);
    }
}

void save_app_config(const AppConfig& cfg, const std::filesystem::path& path) {
    const auto resolved = expand_user_path(path);
    if (resolved.has_parent_path()) {
        std::filesystem::create_directories(resolved.parent_path());
    }

    JsonValue root = JsonValue::object();
    root.set("version", JsonValue(1));
    root.set("models_dir", JsonValue(cfg.models_dir.empty() ? default_models_dir().string() : cfg.models_dir.string()));
    if (!cfg.extra_model_dirs.empty()) {
        JsonValue arr = JsonValue::array();
        for (const auto& d : cfg.extra_model_dirs) arr.push_back(JsonValue(d.string()));
        root.set("extra_model_dirs", std::move(arr));
    }

    JsonValue srv = JsonValue::object();
    srv.set("host", JsonValue(cfg.host));
    srv.set("port", JsonValue(static_cast<int64_t>(cfg.port)));
    srv.set("num_threads", JsonValue(static_cast<int64_t>(cfg.num_threads)));
    if (!cfg.api_key_env.empty()) {
        srv.set("api_key_env", JsonValue(cfg.api_key_env));
        const char* env_val = std::getenv(cfg.api_key_env.c_str());
        if (!cfg.api_key.empty() && (!env_val || cfg.api_key != env_val)) {
            srv.set("api_key", JsonValue(cfg.api_key));
        }
    } else if (!cfg.api_key.empty()) {
        srv.set("api_key", JsonValue(cfg.api_key));
    }
    JsonValue cors = JsonValue::array();
    for (const auto& o : cfg.cors_origins) cors.push_back(JsonValue(o));
    srv.set("cors_origins", std::move(cors));
    srv.set("strict_model_validation", JsonValue(cfg.strict_model_validation));
    srv.set("allow_local_file_images", JsonValue(cfg.allow_local_file_images));
    srv.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(cfg.idle_timeout_sec)));
    srv.set("start_idle", JsonValue(cfg.start_idle));
    if (cfg.max_loaded_memory_bytes > 0) {
        srv.set("max_loaded_memory_gb",
                JsonValue(static_cast<double>(cfg.max_loaded_memory_bytes) / (1024.0 * 1024.0 * 1024.0)));
    }
    if (!cfg.metallib_path.empty()) srv.set("metallib", JsonValue(cfg.metallib_path.string()));
    root.set("server", std::move(srv));

    JsonValue cache = JsonValue::object();
    cache.set("enabled", JsonValue(cfg.enable_prefix_cache));
    cache.set("dir", JsonValue(cfg.cache_dir.empty() ? default_cache_dir().string() : cfg.cache_dir.string()));
    cache.set("max_l2_gb", JsonValue(static_cast<double>(cfg.max_l2_bytes) / (1024.0 * 1024 * 1024)));
    root.set("cache", std::move(cache));

    JsonValue lg = JsonValue::object();
    lg.set("level", JsonValue(std::string(log_level_name(cfg.logging.min_level))));
    lg.set("json", JsonValue(cfg.logging.json_format));
    if (!cfg.logging.log_file.empty()) lg.set("file", JsonValue(cfg.logging.log_file.string()));
    lg.set("also_stderr", JsonValue(cfg.logging.also_stderr));
    lg.set("max_file_mb", JsonValue(static_cast<int64_t>(cfg.logging.max_file_bytes / (1024ULL * 1024))));
    lg.set("max_backups", JsonValue(static_cast<int64_t>(cfg.logging.max_backups)));
    root.set("logging", std::move(lg));

    JsonValue pw = JsonValue::object();
    pw.set("enabled", JsonValue(cfg.power.enabled));
    pw.set("prevent_sleep_while_active", JsonValue(cfg.power.prevent_sleep_while_active));
    pw.set("unload_on_sleep", JsonValue(cfg.power.unload_on_sleep));
    pw.set("ac_idle_timeout_sec", JsonValue(static_cast<int64_t>(cfg.power.ac_idle_timeout_sec)));
    pw.set("battery_idle_timeout_sec", JsonValue(static_cast<int64_t>(cfg.power.battery_idle_timeout_sec)));
    pw.set("battery_max_slots", JsonValue(static_cast<int64_t>(cfg.power.battery_max_slots)));
    pw.set("thermal_serious_max_slots", JsonValue(static_cast<int64_t>(cfg.power.thermal_serious_max_slots)));
    pw.set("thermal_critical_max_slots", JsonValue(static_cast<int64_t>(cfg.power.thermal_critical_max_slots)));
    pw.set("prefer_eco_model_on_battery", JsonValue(cfg.power.prefer_eco_model_on_battery));
    root.set("power", std::move(pw));

    JsonValue models_obj = JsonValue::object();
    for (const auto& m : cfg.models) {
        JsonValue mo = JsonValue::object();
        mo.set("path", JsonValue(m.path.string()));
        if (m.is_default) mo.set("default", JsonValue(true));
        if (!m.enable_lite) mo.set("enable_lite", JsonValue(false));
        if (!m.lite_id.empty()) mo.set("lite_id", JsonValue(m.lite_id));
        if (m.max_slots > 0) mo.set("max_slots", JsonValue(static_cast<int64_t>(m.max_slots)));
        if (m.max_seq_len > 0) mo.set("max_seq", JsonValue(static_cast<int64_t>(m.max_seq_len)));
        if (m.prefill_chunk != 2048) mo.set("prefill_chunk", JsonValue(static_cast<int64_t>(m.prefill_chunk)));
        if (m.kv_pool_pages > 0) mo.set("kv_pages", JsonValue(static_cast<int64_t>(m.kv_pool_pages)));
        if (m.gdn_anchors > 0) mo.set("gdn_anchors", JsonValue(static_cast<int64_t>(m.gdn_anchors)));
        if (!m.mtp3_enabled) mo.set("mtp3", JsonValue(false));
        if (m.mtp_k.has_value()) mo.set("mtp_k", JsonValue(static_cast<int64_t>(*m.mtp_k)));
        mo.set("lite_shortlist", JsonValue(static_cast<int64_t>(m.lite_shortlist)));
        mo.set("lite_topk", JsonValue(static_cast<int64_t>(m.lite_topk)));
        mo.set("mtp_shortlist", JsonValue(static_cast<int64_t>(m.mtp3_draft_vocab_shortlist)));
        if (m.fast_i8_prefill) mo.set("fast_i8", JsonValue(true));
        if (m.num_loops != 2) mo.set("num_loops", JsonValue(static_cast<int64_t>(m.num_loops)));
        if (m.max_loops != 4) mo.set("max_loops", JsonValue(static_cast<int64_t>(m.max_loops)));
        if (!m.recurrent_kv_cache_mode.empty() && m.recurrent_kv_cache_mode != "per_loop") {
            mo.set("recurrent_kv_cache_mode", JsonValue(m.recurrent_kv_cache_mode));
        }
        if (!m.kv_quant.empty() && (m.has_kv_quant || m.kv_quant != "bf16")) {
            mo.set("kv_quant", JsonValue(m.kv_quant));
        }
        if (m.loop_draft) mo.set("loop_draft", JsonValue(true));
        if (m.draft_loops != 1) mo.set("draft_loops", JsonValue(static_cast<int64_t>(m.draft_loops)));
        if (m.loop_draft_k != 3) mo.set("loop_draft_k", JsonValue(static_cast<int64_t>(m.loop_draft_k)));
        if (m.effort_scales_loops) mo.set("effort_scales_loops", JsonValue(true));
        if (!m.sparse_mlp_down) mo.set("sparse_mlp_down", JsonValue(false));
        if (m.int8_prefill) mo.set("int8_prefill", JsonValue(true));
        if (m.enable_prefix_cache.has_value()) mo.set("enable_prefix_cache", JsonValue(*m.enable_prefix_cache));
        if (!m.cache_dir.empty()) mo.set("cache_dir", JsonValue(m.cache_dir.string()));
        if (m.max_l2_bytes > 0) {
            mo.set("max_l2_gb", JsonValue(static_cast<double>(m.max_l2_bytes) / (1024.0 * 1024 * 1024)));
        }
        if (m.idle_timeout_sec >= 0) {
            mo.set("idle_timeout_sec", JsonValue(static_cast<int64_t>(m.idle_timeout_sec)));
        }
        if (m.start_idle.has_value()) mo.set("start_idle", JsonValue(*m.start_idle));
        if (!m.warmup) mo.set("warmup", JsonValue(false));
        if (!m.decision_lora_path.empty()) mo.set("decision_lora", JsonValue(m.decision_lora_path.string()));
        models_obj.set(m.id, std::move(mo));
    }
    root.set("models", std::move(models_obj));

    const std::string data = root.dump(2) + "\n";
    std::string tmp = resolved.string() + ".tmp.XXXXXX";
    // mkstemp creates a private (0600) sibling so rename is atomic, even with concurrent writers.
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) throw std::runtime_error("Cannot create temporary config file: " + tmp);
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0 || written != data.size() || ::rename(tmp.c_str(), resolved.c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("Failed to save config file: " + resolved.string());
    }
}

DiscoveredModel inspect_hmq_dir(const std::filesystem::path& dir) {
    DiscoveredModel dm;
    dm.path = expand_user_path(dir);
    const auto manifest_path = dm.path / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::exists(manifest_path, ec)) {
        dm.error = "manifest.json not found";
        return dm;
    }
    try {
        HmqManifest m = HmqManifest::load_from_file(manifest_path);
        dm.model_type = m.model_type;
        dm.format_version = m.format_version;
        dm.quant_mode = std::string(quant_mode_name(m.quant_mode));
        dm.weights_bytes = m.weights_file_bytes;
        dm.delta_bytes = m.delta_file_bytes;
        dm.ple_bytes = m.ple_file_bytes;
        dm.total_bytes = dm.weights_bytes + dm.delta_bytes + dm.ple_bytes +
                         m.embed_file_bytes + m.vision_file_bytes;
        dm.id = default_model_id_for(dm);

        auto verify_file = [&](const std::string& fname, uint64_t expected) -> bool {
            if (expected == 0) return true;
            const auto fp = dm.path / fname;
            if (!std::filesystem::exists(fp, ec)) {
                dm.error = "missing " + fname;
                return false;
            }
            const auto actual = std::filesystem::file_size(fp, ec);
            if (ec || actual != expected) {
                dm.error = fname + " size mismatch (got " + std::to_string(actual) +
                           ", expected " + std::to_string(expected) + ")";
                return false;
            }
            return true;
        };

        if (m.format_version == kHmqFormatVersionV2) {
            if (!verify_file("weights_base.hmq", m.weights_file_bytes)) return dm;
            if (!verify_file("weights_delta.hmq", m.delta_file_bytes)) return dm;
        } else {
            if (!verify_file("weights.hmq", m.weights_file_bytes)) return dm;
        }
        if (!verify_file("ple.bin", m.ple_file_bytes)) return dm;
        if (!verify_file("embed.bin", m.embed_file_bytes)) return dm;
        if (!verify_file("vision.hmq", m.vision_file_bytes)) return dm;

        dm.valid = true;
    } catch (const std::exception& e) {
        dm.error = e.what();
    }
    return dm;
}

std::vector<DiscoveredModel> discover_hmq_models(const std::vector<std::filesystem::path>& dirs) {
    std::vector<DiscoveredModel> found;
    std::set<std::filesystem::path> visited;
    std::error_code ec;

    auto maybe_inspect = [&](const std::filesystem::path& p) {
        auto canon = std::filesystem::weakly_canonical(p, ec);
        if (ec) canon = p;
        if (!visited.insert(canon).second) return;
        if (!std::filesystem::exists(canon / "manifest.json", ec)) return;
        auto dm = inspect_hmq_dir(canon);
        if (dm.valid) found.push_back(std::move(dm));
    };

    for (const auto& raw_dir : dirs) {
        const auto dir = expand_user_path(raw_dir);
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) continue;
        maybe_inspect(dir);
        for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
            if (ent.is_directory(ec)) {
                maybe_inspect(ent.path());
            }
        }
    }

    // Sort deterministically: Qwen4 first, then Edge0, then name; prefer v2 over v1
    std::sort(found.begin(), found.end(), [](const DiscoveredModel& a, const DiscoveredModel& b) {
        if (a.id != b.id) return a.id < b.id;
        if (a.format_version != b.format_version) return a.format_version > b.format_version;
        return a.path < b.path;
    });
    return found;
}

AppConfig generate_recommended_config(
    const std::vector<std::filesystem::path>& scan_dirs,
    uint64_t recommended_working_set_bytes
) {
    AppConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 8080;
    cfg.num_threads = 32;
    cfg.cors_origins.clear(); // Secure by default on localhost
    cfg.strict_model_validation = true;
    cfg.idle_timeout_sec = 300;
    cfg.start_idle = true;
    cfg.models_dir = default_models_dir();
    cfg.cache_dir = default_cache_dir();
    cfg.max_l2_bytes = 64ULL * 1024 * 1024 * 1024;
    cfg.logging.min_level = LogLevel::Info;
    cfg.logging.log_file = default_log_file();
    cfg.logging.also_stderr = true;

    const double ws_gb = static_cast<double>(recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (ws_gb >= 16.0) {
        // Reserve ~20% headroom for macOS & desktop apps
        const uint64_t budget_gb = std::max<uint64_t>(8, static_cast<uint64_t>(ws_gb * 0.82));
        cfg.max_loaded_memory_bytes = budget_gb * 1024ULL * 1024 * 1024;
    }

    for (const auto& d : scan_dirs) {
        auto exp = expand_user_path(d);
        if (exp != cfg.models_dir &&
            std::find(cfg.extra_model_dirs.begin(), cfg.extra_model_dirs.end(), exp) == cfg.extra_model_dirs.end()) {
            cfg.extra_model_dirs.push_back(exp);
        }
    }

    auto discovered = discover_hmq_models(scan_dirs);
    // Keep highest-version valid checkpoint per canonical model ID (e.g. prefer Qwen4 v2 over v1)
    std::unordered_map<std::string, DiscoveredModel> best_by_id;
    for (const auto& dm : discovered) {
        auto it = best_by_id.find(dm.id);
        if (it == best_by_id.end() || dm.format_version > it->second.format_version) {
            best_by_id[dm.id] = dm;
        }
    }

    const bool high_mem = (ws_gb >= 96.0);
    bool have_default = false;

    // Emit in preferred order: qwen4 (full -> 3b -> 2b3b) first, then nemochonk, then edge0, then dory2
    std::vector<DiscoveredModel> ordered;
    for (const char* pref : {"qwen4-35b-a3b", "qwen4-35b-a3b-3b", "qwen4-35b-a3b-2b3b", "nemochonk-nano", "edge0-8b-a1b", "dory2-4b"}) {
        if (auto it = best_by_id.find(pref); it != best_by_id.end()) {
            ordered.push_back(it->second);
            best_by_id.erase(it);
        }
    }
    for (const auto& [_, dm] : best_by_id) ordered.push_back(dm);

    const bool tight_mem = (ws_gb > 0.0 && ws_gb <= 24.0);
    for (const auto& dm : ordered) {
        ModelEntryConfig m;
        m.id = dm.id;
        m.path = dm.path;
        if (!have_default) {
            m.is_default = true;
            have_default = true;
        }
        if (dm.model_type == "bailing_moe_v3") {
            m.enable_lite = false;
            m.mtp3_enabled = false;
            m.max_slots = high_mem ? 16 : 8;
            m.max_seq_len = 131072;
            m.kv_pool_pages = high_mem ? 8192 : 4096;
            m.gdn_anchors = high_mem ? 32 : 16;
            m.max_l2_bytes = 16ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir.parent_path() / "kv_l2_edge0_8b_q8";
        } else if (dm.model_type == "dory2") {
            m.enable_lite = false;
            m.mtp3_enabled = false;
            m.num_loops = 2;
            m.max_loops = 4;
            m.recurrent_kv_cache_mode = tight_mem ? "last_loop" : "per_loop";
            m.kv_quant = "q8_0";
            m.has_kv_quant = true;
            m.loop_draft = !tight_mem;
            m.draft_loops = 1;
            m.loop_draft_k = 3;
            m.effort_scales_loops = true;
            m.max_slots = tight_mem ? 2 : 4;
            m.max_seq_len = high_mem ? 262144 : (tight_mem ? 32768 : 65536);
            m.kv_pool_pages = high_mem ? 4096 : (tight_mem ? 256 : 1024);
            m.gdn_anchors = high_mem ? 16 : (tight_mem ? 4 : 12);
            m.max_l2_bytes = 16ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir.parent_path() / "kv_l2_dory2_4b_q8";
        } else if (dm.model_type == "nemochonk") {
            m.enable_lite = false;
            m.mtp3_enabled = true;
            m.mtp_k = 2;
            m.kv_quant = "q8_0";
            m.has_kv_quant = true;
            m.max_slots = 4;
            m.max_seq_len = 262144;
            m.kv_pool_pages = 4096;
            m.gdn_anchors = 8;
            m.max_l2_bytes = 32ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir.parent_path() / "kv_l2_nemochonk_nano_q8";
        } else if (dm.model_type == "qwen4_moe" && (dm.quant_mode == "3b" || dm.quant_mode == "2b3b")) {
            const bool ultra_low = (ws_gb > 0.0 && ws_gb <= 18.0) || dm.quant_mode == "2b3b";
            m.enable_lite = false;
            m.mtp3_enabled = false;
            m.max_slots = ultra_low ? 1 : (high_mem ? 4 : 2);
            m.max_seq_len = ultra_low ? 32768 : (high_mem ? 262144 : 65536);
            m.kv_pool_pages = ultra_low ? 512 : (high_mem ? 4096 : 1024);
            m.gdn_anchors = ultra_low ? 2 : (high_mem ? 8 : 4);
            m.max_l2_bytes = 16ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir.parent_path() / ("kv_l2_" + sanitize_id_for_path(dm.id));
        } else if (dm.model_type == "qwen4_moe") {
            m.enable_lite = true;
            m.mtp3_enabled = true;
            m.max_slots = high_mem ? 4 : 2;
            m.max_seq_len = high_mem ? 1048576 : 65536;
            m.kv_pool_pages = high_mem ? 16384 : 4096;
            m.gdn_anchors = high_mem ? 16 : 8;
            m.max_l2_bytes = 64ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir;
        } else {
            continue;
        }
        cfg.models.push_back(std::move(m));
    }

    return cfg;
}

ServerEngineConfig resolve_model_engine_config(
    const AppConfig& app,
    const ModelEntryConfig& entry,
    uint64_t recommended_working_set_bytes
) {
    ServerEngineConfig sc;
    sc.model_dir = expand_user_path(entry.path);
    sc.metallib_path = app.metallib_path;
    sc.model_id = entry.id;
    sc.enable_lite_endpoint = entry.enable_lite;
    sc.lite_model_id = entry.lite_id;
    sc.lite_vocab_shortlist = entry.lite_shortlist;
    sc.lite_moe_topk = entry.lite_topk;

    ModelArchitecture arch = ModelArchitecture::Qwen4Moe;
    bool is_low_ram_qwen = false;
    bool has_mtp = true;
    bool is_v2 = false;
    std::error_code ec;
    const auto mpath = sc.model_dir / "manifest.json";
    if (std::filesystem::exists(mpath, ec)) {
        const HmqManifest mf = HmqManifest::load_from_file(mpath);
        arch = mf.architecture();
        is_low_ram_qwen = (arch == ModelArchitecture::Qwen4Moe) &&
                          (mf.quant_mode == QuantMode::Rht3b || mf.quant_mode == QuantMode::Rht2b3b);
        has_mtp = (arch == ModelArchitecture::Qwen4Moe) && (mf.config.mtp_num_hidden_layers > 0);
        is_v2 = (arch == ModelArchitecture::Qwen4Moe) && mf.is_progressive_v2();
    }

    const double ws_gb = static_cast<double>(recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0);
    const bool high_mem = (ws_gb == 0.0 || ws_gb >= 96.0);
    const bool tight_mem = (ws_gb > 0.0 && ws_gb <= 24.0);

    switch (arch) {
        case ModelArchitecture::BailingMoeV3:
            sc.enable_lite_endpoint = false;
            sc.mtp3_enabled = false;
            sc.max_slots = entry.max_slots > 0 ? entry.max_slots : (high_mem ? 16u : 8u);
            sc.max_seq_len = entry.max_seq_len > 0 ? entry.max_seq_len : 131072u;
            sc.kv_pool_pages = entry.kv_pool_pages > 0 ? entry.kv_pool_pages : (high_mem ? 8192u : 4096u);
            sc.gdn_snapshot_budget = entry.gdn_anchors > 0 ? entry.gdn_anchors : (high_mem ? 32u : 16u);
            break;
        case ModelArchitecture::Dory2:
            sc.enable_lite_endpoint = false;
            sc.mtp3_enabled = false;
            sc.max_slots = entry.max_slots > 0 ? std::min<uint32_t>(entry.max_slots, 16u) : (tight_mem ? 2u : 4u);
            sc.max_seq_len = entry.max_seq_len > 0
                                 ? std::min<uint32_t>(entry.max_seq_len, 262144u)
                                 : (high_mem ? 262144u : (tight_mem ? 32768u : 65536u));
            sc.kv_pool_pages = entry.kv_pool_pages > 0
                                   ? entry.kv_pool_pages
                                   : (high_mem ? 2048u : (tight_mem ? 256u : 512u));
            sc.gdn_snapshot_budget = entry.gdn_anchors > 0
                                         ? entry.gdn_anchors
                                         : (high_mem ? 32u : (tight_mem ? 4u : 12u));
            break;
        case ModelArchitecture::Qwen4Moe:
            if (is_low_ram_qwen || tight_mem) {
                sc.enable_lite_endpoint = is_v2 ? entry.enable_lite : false;
                sc.mtp3_enabled = has_mtp && !is_low_ram_qwen && entry.mtp3_enabled;
                sc.mtp3_draft_vocab_shortlist = entry.mtp3_draft_vocab_shortlist;
                const bool ultra_tight = (ws_gb > 0.0 && ws_gb <= 18.0);
                sc.max_slots = entry.max_slots > 0 ? entry.max_slots : (ultra_tight ? 1u : (high_mem ? 4u : 2u));
                sc.max_seq_len = entry.max_seq_len > 0 ? entry.max_seq_len : (ultra_tight ? 32768u : 65536u);
                sc.kv_pool_pages = entry.kv_pool_pages > 0 ? entry.kv_pool_pages : (ultra_tight ? 512u : 1024u);
                sc.gdn_snapshot_budget = entry.gdn_anchors > 0 ? entry.gdn_anchors : (ultra_tight ? 2u : 4u);
            } else {
                sc.mtp3_enabled = has_mtp && entry.mtp3_enabled;
                sc.mtp3_draft_vocab_shortlist = entry.mtp3_draft_vocab_shortlist;
                sc.max_slots = entry.max_slots > 0 ? entry.max_slots : (high_mem ? 4u : 2u);
                sc.max_seq_len = entry.max_seq_len > 0 ? entry.max_seq_len : (high_mem ? 1048576u : 65536u);
                sc.kv_pool_pages = entry.kv_pool_pages > 0 ? entry.kv_pool_pages : (high_mem ? 16384u : 4096u);
                sc.gdn_snapshot_budget = entry.gdn_anchors > 0 ? entry.gdn_anchors : (high_mem ? 16u : 8u);
            }
            break;
        case ModelArchitecture::NemoChonk:
            sc.enable_lite_endpoint = false;
            sc.mtp3_enabled = entry.mtp_k.has_value() ? (*entry.mtp_k > 0u) : entry.mtp3_enabled;
            sc.max_slots = entry.max_slots > 0 ? std::min<uint32_t>(entry.max_slots, 16u) : (high_mem ? 4u : 1u);
            sc.max_seq_len = entry.max_seq_len > 0
                                 ? std::min<uint32_t>(entry.max_seq_len, 1048576u)
                                 : (high_mem ? 262144u : 65536u);
            sc.kv_pool_pages = entry.kv_pool_pages > 0 ? entry.kv_pool_pages : (high_mem ? 4096u : 1024u);
            sc.gdn_snapshot_budget = entry.gdn_anchors > 0 ? entry.gdn_anchors : (high_mem ? 8u : 4u);
            break;
        case ModelArchitecture::Unknown:
            throw std::runtime_error("Unsupported model architecture in manifest: " + mpath.string());
    }

    sc.prefill_chunk = std::max<uint32_t>(64u, entry.prefill_chunk);
    sc.fast_i8_prefill = (arch == ModelArchitecture::Dory2)
                             ? (entry.fast_i8_prefill || entry.int8_prefill)
                             : entry.fast_i8_prefill;
    sc.enable_prefix_cache = entry.enable_prefix_cache.value_or(app.enable_prefix_cache);
    if (!entry.cache_dir.empty()) {
        sc.cache_dir = expand_user_path(entry.cache_dir);
    } else {
        const auto base = app.cache_dir.empty() ? default_cache_dir() : expand_user_path(app.cache_dir);
        sc.cache_dir = base / sanitize_id_for_path(entry.id);
    }
    sc.max_l2_bytes = (entry.max_l2_bytes > 0) ? entry.max_l2_bytes : app.max_l2_bytes;
    sc.idle_timeout_sec = (entry.idle_timeout_sec >= 0)
                              ? static_cast<uint32_t>(entry.idle_timeout_sec)
                              : app.idle_timeout_sec;
    sc.start_idle = entry.start_idle.value_or(app.start_idle);
    sc.warmup = entry.warmup;
    return sc;
}

namespace {

uint64_t estimate_model_memory_bytes_impl(
    const ServerEngineConfig& cfg,
    const ModelEntryConfig* entry
) {
    std::error_code ec;
    const auto mpath = cfg.model_dir / "manifest.json";
    if (!std::filesystem::exists(mpath, ec)) return 0;
    try {
        HmqManifest m = HmqManifest::load_from_file(mpath);
        const uint64_t gpu_weights = m.weights_file_bytes + m.delta_file_bytes;
        const uint32_t budget = cfg.gdn_snapshot_budget;
        const uint32_t ephemeral = std::min(std::clamp(budget / 4, 2u, 8u), budget);

        switch (m.architecture()) {
            case ModelArchitecture::BailingMoeV3: {
                constexpr uint64_t page_bytes = 251904ULL;
                const uint64_t kv_bytes = static_cast<uint64_t>(cfg.kv_pool_pages) * page_bytes;
                const uint64_t anchor_bytes =
                    (static_cast<uint64_t>(budget) + ephemeral) * (19ULL * 1024 * 1024);
                constexpr uint64_t runtime_overhead = 1024ULL * 1024 * 1024;
                return gpu_weights + kv_bytes + anchor_bytes + runtime_overhead;
            }
            case ModelArchitecture::Dory2: {
                const uint32_t max_loops = entry ? std::clamp(entry->max_loops, 1u, 4u) : 4u;
                const bool is_last_loop = entry &&
                    (entry->recurrent_kv_cache_mode == "last_loop" ||
                     entry->recurrent_kv_cache_mode == "last-loop");
                const bool is_q8 = entry &&
                    (entry->kv_quant == "q8_0" || entry->kv_quant == "q8_0_g64" ||
                     entry->kv_quant == "Q8_0" || entry->kv_quant == "Q8_0_G64");
                // Match Dory2BatchEngine::init exact resolved max_slots / max_pages / kv_pool_pages
                const uint32_t resolved_max_slots = std::clamp<uint32_t>(cfg.max_slots, 1u, 16u);
                const uint32_t resolved_max_seq = std::clamp<uint32_t>(cfg.max_seq_len, 256u, 262144u);
                const uint32_t resolved_max_pages = (resolved_max_seq + 63u) / 64u;
                const uint32_t resolved_kv_pages = std::max<uint32_t>(
                    std::max<uint32_t>(cfg.kv_pool_pages, resolved_max_pages),
                    resolved_max_slots);

                const uint64_t num_planes = is_last_loop ? 6ULL : (3ULL + 3ULL * uint64_t(max_loops));
                const uint64_t plane_bytes = is_q8 ? 135168ULL : 262144ULL;
                const uint64_t page_bytes = num_planes * plane_bytes;
                const uint64_t kv_bytes = static_cast<uint64_t>(resolved_kv_pages) * page_bytes;

                // Per-instance GDP state: conv_state (67,584 B) + FP32 S (786,432 B) = 854,016 B
                constexpr uint64_t kConvBytes = 67584ULL;
                constexpr uint64_t kStateBytes = 786432ULL;
                constexpr uint64_t kOneGdpBytes = kConvBytes + kStateBytes; // 854,016 B
                const uint64_t gdp_slots = 12ULL + 11ULL * uint64_t(max_loops);
                const uint64_t gdp_anchor_bytes = gdp_slots * kOneGdpBytes;
                const uint64_t active_gdp_bytes =
                    static_cast<uint64_t>(resolved_max_slots) *
                    gdp_slots * (2ULL * kConvBytes + kStateBytes);
                const uint64_t anchor_bytes =
                    (static_cast<uint64_t>(budget) + ephemeral) * gdp_anchor_bytes;

                uint64_t draft_bytes = 0ULL;
                if (entry && entry->loop_draft) {
                    const uint32_t draft_kv_pages =
                        std::min<uint32_t>(resolved_kv_pages, resolved_max_slots * 256u);
                    const uint64_t draft_kv_bytes =
                        static_cast<uint64_t>(draft_kv_pages) * 6ULL * plane_bytes;
                    constexpr uint64_t kDraftGdpSlots = 23ULL;
                    const uint64_t draft_gdp_bytes =
                        static_cast<uint64_t>(resolved_max_slots) *
                        kDraftGdpSlots * (2ULL * kConvBytes + kStateBytes);
                    const uint64_t draft_ring_bytes =
                        static_cast<uint64_t>(resolved_max_slots) *
                        4ULL * kDraftGdpSlots * kOneGdpBytes;
                    const uint64_t target_verify_ring_bytes =
                        static_cast<uint64_t>(resolved_max_slots) *
                        6ULL * gdp_slots * kOneGdpBytes;
                    draft_bytes = draft_kv_bytes + draft_gdp_bytes +
                                  draft_ring_bytes + target_verify_ring_bytes;
                }

                constexpr uint64_t runtime_overhead = 1024ULL * 1024 * 1024;
                // Note: Dory2 5b6b stores mlp.down_proj natively as AFFINE6_G64_T_INLINE inside weights.hmq,
                // so it incurs zero BF16 sidecar overhead beyond gpu_weights.
                return gpu_weights + kv_bytes + active_gdp_bytes + anchor_bytes + draft_bytes + runtime_overhead;
            }
            case ModelArchitecture::Qwen4Moe: {
                // Note: ple.bin is CPU mmap'd on demand (not GPU-wired), so count weights + delta + KV + runtime scratch.
                constexpr uint64_t page_bytes = 394240ULL;
                const uint64_t kv_bytes = static_cast<uint64_t>(cfg.kv_pool_pages) * page_bytes;
                const uint64_t anchor_bytes =
                    (static_cast<uint64_t>(budget) + ephemeral) * (61ULL * 1024 * 1024);
                const uint64_t runtime_overhead =
                    (!cfg.mtp3_enabled && cfg.max_slots <= 1u)
                        ? (768ULL * 1024 * 1024)
                        : (!cfg.mtp3_enabled && cfg.max_slots <= 2u)
                              ? (1280ULL * 1024 * 1024)
                              : (2ULL * 1024 * 1024 * 1024);
                return gpu_weights + kv_bytes + anchor_bytes + runtime_overhead;
            }
            case ModelArchitecture::NemoChonk: {
                // weights.hmq (GPU-resident) + DSA KV/Indexer + private MTP KV + 32x GDP verify ring +
                // L1 anchors + scratch. embed.bin is CPU mmap'd; vision.hmq is lazy-loaded on first image.
                const std::string q_str = (entry && entry->has_kv_quant) ? entry->kv_quant : "q8_0";
                uint64_t kv_plane_b = 33792ULL; // Q8_0_G64 (64 * 256 * 2 * 1 + scales)
                if (q_str == "bf16" || q_str == "BF16") kv_plane_b = 65536ULL;
                else if (q_str == "trellis4b" || q_str == "trellis_kv_4b" || q_str == "trellis" || q_str == "tkv4b") {
                    kv_plane_b = 16384ULL;
                }
                const uint64_t page_bytes = 8ULL * (kv_plane_b + 8448ULL);
                const uint64_t mtp_page_bytes = cfg.mtp3_enabled ? (kv_plane_b + 8448ULL) : 0ULL;
                const uint32_t pages = std::max<uint32_t>(cfg.kv_pool_pages, 64u);
                const uint64_t kv_bytes = static_cast<uint64_t>(pages) * (page_bytes + mtp_page_bytes);
                // 32 GDP layers x (24*64*128*4 + 16896*3*2) = 25,493,504 B (~24.3 MiB) per ring slot
                constexpr uint64_t kNcOneGdpBytes = 25493504ULL;
                const uint32_t slots = std::clamp<uint32_t>(cfg.max_slots, 1u, 16u);
                const uint64_t gdp_ring_bytes = static_cast<uint64_t>(slots) * 5ULL * kNcOneGdpBytes;
                const uint64_t anchor_bytes =
                    (static_cast<uint64_t>(budget) + ephemeral) * kNcOneGdpBytes;
                constexpr uint64_t runtime_overhead = 1536ULL * 1024 * 1024;
                return gpu_weights + kv_bytes + gdp_ring_bytes + anchor_bytes + runtime_overhead;
            }
            case ModelArchitecture::Unknown:
                return 0;
        }
    } catch (...) {
        return 0;
    }
    return 0;
}

} // namespace

uint64_t estimate_model_memory_bytes(const ServerEngineConfig& cfg) {
    return estimate_model_memory_bytes_impl(cfg, nullptr);
}

uint64_t estimate_model_memory_bytes(const ServerEngineConfig& cfg, const ModelEntryConfig& entry) {
    return estimate_model_memory_bytes_impl(cfg, &entry);
}

std::string compute_model_cache_fingerprint(
    const HmqManifest& m,
    bool fast_i8_prefill,
    std::string_view dory2_kv_mode,
    std::string_view dory2_kv_quant,
    uint32_t dory2_max_loops,
    const std::filesystem::path& model_dir,
    bool dory2_sparse_mlp_down
) {
    std::ostringstream oss;
    oss << m.model_type
        << "|v" << m.format_version
        << "|q=" << quant_mode_name(m.quant_mode)
        << "|g=" << m.group_size
        << "|hb16=" << (m.head_bf16 ? 1 : 0)
        << "|i8=" << (fast_i8_prefill ? 1 : 0)
        << "|wb=" << m.weights_file_bytes
        << "|db=" << m.delta_file_bytes
        << "|pb=" << m.ple_file_bytes
        << "|eb=" << m.embed_file_bytes;

    switch (m.architecture()) {
        case ModelArchitecture::Qwen4Moe:
            // Old Qwen anchors could mix KV pages from different prefill batches.
            oss << "|kv=2";
            break;
        case ModelArchitecture::BailingMoeV3:
            break;
        case ModelArchitecture::Dory2: {
            const std::string norm_mode =
                (dory2_kv_mode == "last_loop" || dory2_kv_mode == "last-loop")
                    ? "last_loop"
                    : "per_loop";
            const std::string norm_quant =
                (dory2_kv_quant == "q8_0" || dory2_kv_quant == "Q8_0" ||
                 dory2_kv_quant == "q8_0_g64" || dory2_kv_quant == "Q8_0_G64")
                    ? "q8_0_g64"
                    : "bf16";
            const std::string& content_b3 = !m.content_blake3.empty()
                                                ? m.content_blake3
                                                : m.dory2_config.content_blake3;
            const uint32_t abi_ver = (m.converter_abi_version > 0)
                                         ? m.converter_abi_version
                                         : static_cast<uint32_t>(std::max(1, m.dory2_config.converter_abi_version));
            const std::string& calib_dig = !m.calibration_digest.empty()
                                               ? m.calibration_digest
                                               : m.dory2_config.calibration_digest;
            const std::string& sign_algo = !m.rht_sign_algo.empty()
                                               ? m.rht_sign_algo
                                               : m.dory2_config.rht_sign_algo;
            const std::string& lm5_id = !m.lm5_codebook_id.empty()
                                            ? m.lm5_codebook_id
                                            : m.dory2_config.lm5_codebook_id;
            oss << "|abi=" << abi_ver
                << "|cb3=" << content_b3;
            if (!calib_dig.empty()) oss << "|calib=" << calib_dig;
            if (!sign_algo.empty()) oss << "|rht=" << sign_algo;
            if (!lm5_id.empty()) oss << "|lm5=" << lm5_id;
            {
                std::vector<std::pair<std::string_view, uint32_t>> seeded;
                for (const auto& t : m.tensors) {
                    if (t.rht_seed != 0u) {
                        seeded.emplace_back(t.name, t.rht_seed);
                    }
                }
                if (!seeded.empty()) {
                    std::sort(seeded.begin(), seeded.end(), [](const auto& a, const auto& b) {
                        return a.first < b.first;
                    });
                    Blake3Hasher sh;
                    sh.update("HM_DORY2_RHT_SEEDS_V1");
                    sh.update_u64_le(seeded.size());
                    for (const auto& [name, seed] : seeded) {
                        sh.update_u32_le(static_cast<uint32_t>(name.size()));
                        sh.update(name);
                        sh.update_u32_le(seed);
                    }
                    oss << "|rhtseeds=" << sh.finalize().to_hex().substr(0, 16);
                }
            }
            oss << "|kvmode=" << norm_mode
                << "|kvdt=" << norm_quant
                << "|maxloops=" << dory2_max_loops
                << "|smlp=" << (dory2_sparse_mlp_down ? 1 : 0);
            if (!model_dir.empty()) {
                oss << "|tok=" << hash_file_blake3_or_missing(model_dir / "tokenizer.json")
                    << "|tmpl=" << hash_file_blake3_or_missing(model_dir / "chat_template.jinja");
            }
            break;
        }
        case ModelArchitecture::NemoChonk: {
            std::string norm_quant = "q8_0_g64";
            if (dory2_kv_quant == "bf16" || dory2_kv_quant == "BF16") {
                norm_quant = "bf16";
            } else if (dory2_kv_quant == "trellis4b" || dory2_kv_quant == "trellis_kv_4b" ||
                       dory2_kv_quant == "trellis" || dory2_kv_quant == "tkv4b" ||
                       dory2_kv_quant == "TRELLIS4B") {
                norm_quant = "trellis4b";
            }
            oss << "|abi=" << m.converter_abi_version
                << "|vb=" << m.vision_file_bytes
                << "|cb3=" << m.content_blake3
                << "|kvdt=" << norm_quant;
            if (!m.vision_blake3.empty()) oss << "|vb3=" << m.vision_blake3;
            if (!m.calibration_digest.empty()) oss << "|calib=" << m.calibration_digest;
            if (!model_dir.empty()) {
                oss << "|tekken=" << hash_file_blake3_or_missing(model_dir / "tekken.json")
                    << "|params=" << hash_file_blake3_or_missing(model_dir / "params.json");
            }
            break;
        }
        case ModelArchitecture::Unknown:
            break;
    }
    return oss.str();
}

} // namespace hm
