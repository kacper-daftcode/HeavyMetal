#include "hm/config.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <cctype>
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
    if (!v.is_number() || v.as_double() < 0.0) {
        throw std::invalid_argument("Config key '" + key + "' must be a non-negative number");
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
        "mtp3", "mtp_shortlist", "fast_i8", "enable_prefix_cache",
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
        if (!v->is_int() || v->as_int() < 0) throw std::invalid_argument("models." + m.id + ".lite_shortlist must be >= 0");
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
        if (!v->is_int() || v->as_int() < 64) {
            throw std::invalid_argument("models." + m.id + ".prefill_chunk must be >= 64");
        }
        m.prefill_chunk = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("kv_pages"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0) {
            throw std::invalid_argument("models." + m.id + ".kv_pages must be >= 0");
        }
        m.kv_pool_pages = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("gdn_anchors"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0) {
            throw std::invalid_argument("models." + m.id + ".gdn_anchors must be >= 0");
        }
        m.gdn_anchors = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("mtp3"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".mtp3 must be boolean");
        m.mtp3_enabled = v->as_bool();
    }
    if (const auto* v = obj.find("mtp_shortlist"); v && !v->is_null()) {
        if (!v->is_int() || v->as_int() < 0) {
            throw std::invalid_argument("models." + m.id + ".mtp_shortlist must be >= 0");
        }
        m.mtp3_draft_vocab_shortlist = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("fast_i8"); v && !v->is_null()) {
        if (!v->is_bool()) throw std::invalid_argument("models." + m.id + ".fast_i8 must be boolean");
        m.fast_i8_prefill = v->as_bool();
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
        if (!v->is_int() || v->as_int() < 0) {
            throw std::invalid_argument("models." + m.id + ".idle_timeout_sec must be >= 0");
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
        if (const auto* v = srv->find("api_key"); v && v->is_string()) {
            cfg.api_key = v->as_string();
        }
        if (const auto* v = srv->find("api_key_env"); v && v->is_string()) {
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
            if (!v->is_int() || v->as_int() < 0) {
                throw std::invalid_argument("server.idle_timeout_sec must be >= 0");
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
            if (!v->is_int() || v->as_int() < 0) throw std::invalid_argument("power.ac_idle_timeout_sec must be >= 0");
            cfg.power.ac_idle_timeout_sec = static_cast<uint32_t>(v->as_int());
        }
        if (const auto* v = pw->find("battery_idle_timeout_sec"); v && !v->is_null()) {
            if (!v->is_int() || v->as_int() < 0) throw std::invalid_argument("power.battery_idle_timeout_sec must be >= 0");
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

void apply_env_overrides(AppConfig& cfg) {
    if (const char* v = std::getenv("HM_HOST"); v && v[0] != '\0') cfg.host = v;
    if (const char* v = std::getenv("HM_PORT"); v && v[0] != '\0') {
        long p = std::strtol(v, nullptr, 10);
        if (p < 0 || p > 65535) throw std::invalid_argument("Invalid HM_PORT: " + std::string(v));
        cfg.port = static_cast<uint16_t>(p);
    }
    if (const char* v = std::getenv("HM_API_KEY"); v && v[0] != '\0') cfg.api_key = v;
    if (const char* v = std::getenv("HM_CORS_ORIGINS"); v) {
        cfg.cors_origins = split_csv(v);
    }
    if (const char* v = std::getenv("HM_IDLE_TIMEOUT"); v && v[0] != '\0') {
        long t = std::strtol(v, nullptr, 10);
        if (t < 0) throw std::invalid_argument("Invalid HM_IDLE_TIMEOUT: " + std::string(v));
        cfg.idle_timeout_sec = static_cast<uint32_t>(t);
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
        double gb = std::strtod(v, nullptr);
        if (gb < 0.0) throw std::invalid_argument("Invalid HM_MAX_LOADED_MEM_GB");
        cfg.max_loaded_memory_bytes = static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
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
    if (!cfg.api_key_env.empty()) srv.set("api_key_env", JsonValue(cfg.api_key_env));
    else if (!cfg.api_key.empty()) srv.set("api_key", JsonValue(cfg.api_key));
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
    cache.set("max_l2_gb", JsonValue(static_cast<int64_t>(cfg.max_l2_bytes / (1024ULL * 1024 * 1024))));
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
        if (m.fast_i8_prefill) mo.set("fast_i8", JsonValue(true));
        if (m.enable_prefix_cache.has_value()) mo.set("enable_prefix_cache", JsonValue(*m.enable_prefix_cache));
        if (!m.cache_dir.empty()) mo.set("cache_dir", JsonValue(m.cache_dir.string()));
        if (m.max_l2_bytes > 0) {
            mo.set("max_l2_gb", JsonValue(static_cast<int64_t>(m.max_l2_bytes / (1024ULL * 1024 * 1024))));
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

    const auto tmp_path = resolved.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Cannot write config file: " + tmp_path);
        ofs << root.dump(2) << "\n";
        ofs.flush();
        if (!ofs) throw std::runtime_error("Failed writing config file: " + tmp_path);
    }
    std::filesystem::rename(tmp_path, resolved);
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
        dm.total_bytes = dm.weights_bytes + dm.delta_bytes + dm.ple_bytes + m.embed_file_bytes;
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

    // Emit in preferred order: qwen4 (full -> 3b -> 2b3b) first, then edge0, then any others
    std::vector<DiscoveredModel> ordered;
    for (const char* pref : {"qwen4-35b-a3b", "qwen4-35b-a3b-3b", "qwen4-35b-a3b-2b3b", "edge0-8b-a1b"}) {
        if (auto it = best_by_id.find(pref); it != best_by_id.end()) {
            ordered.push_back(it->second);
            best_by_id.erase(it);
        }
    }
    for (const auto& [_, dm] : best_by_id) ordered.push_back(dm);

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
        } else if (dm.quant_mode == "3b" || dm.quant_mode == "2b3b") {
            const bool ultra_low = (ws_gb > 0.0 && ws_gb <= 18.0) || dm.quant_mode == "2b3b";
            m.enable_lite = false;
            m.mtp3_enabled = false;
            m.max_slots = ultra_low ? 1 : (high_mem ? 4 : 2);
            m.max_seq_len = ultra_low ? 32768 : (high_mem ? 262144 : 65536);
            m.kv_pool_pages = ultra_low ? 512 : (high_mem ? 4096 : 1024);
            m.gdn_anchors = ultra_low ? 2 : (high_mem ? 8 : 4);
            m.max_l2_bytes = 16ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir.parent_path() / ("kv_l2_" + sanitize_id_for_path(dm.id));
        } else {
            m.enable_lite = true;
            m.mtp3_enabled = true;
            m.max_slots = high_mem ? 4 : 2;
            m.max_seq_len = high_mem ? 1048576 : 65536;
            m.kv_pool_pages = high_mem ? 16384 : 4096;
            m.gdn_anchors = high_mem ? 16 : 8;
            m.max_l2_bytes = 64ULL * 1024 * 1024 * 1024;
            m.cache_dir = cfg.cache_dir;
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

    bool is_bailing = false;
    bool is_low_ram_qwen = false;
    bool has_mtp = true;
    bool is_v2 = false;
    std::error_code ec;
    const auto mpath = sc.model_dir / "manifest.json";
    if (std::filesystem::exists(mpath, ec)) {
        const HmqManifest mf = HmqManifest::load_from_file(mpath);
        is_bailing = mf.is_bailing();
        is_low_ram_qwen = !is_bailing && (mf.quant_mode == QuantMode::Rht3b || mf.quant_mode == QuantMode::Rht2b3b);
        has_mtp = mf.config.mtp_num_hidden_layers > 0;
        is_v2 = mf.is_progressive_v2();
    }

    const double ws_gb = static_cast<double>(recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0);
    const bool high_mem = (ws_gb == 0.0 || ws_gb >= 96.0);
    const bool tight_mem = (ws_gb > 0.0 && ws_gb <= 24.0);

    if (is_bailing) {
        sc.enable_lite_endpoint = false;
        sc.mtp3_enabled = false;
        sc.max_slots = entry.max_slots > 0 ? entry.max_slots : (high_mem ? 16u : 8u);
        sc.max_seq_len = entry.max_seq_len > 0 ? entry.max_seq_len : 131072u;
        sc.kv_pool_pages = entry.kv_pool_pages > 0 ? entry.kv_pool_pages : (high_mem ? 8192u : 4096u);
        sc.gdn_snapshot_budget = entry.gdn_anchors > 0 ? entry.gdn_anchors : (high_mem ? 32u : 16u);
    } else if (is_low_ram_qwen || tight_mem) {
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

    sc.prefill_chunk = std::max<uint32_t>(64u, entry.prefill_chunk);
    sc.fast_i8_prefill = entry.fast_i8_prefill;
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

uint64_t estimate_model_memory_bytes(const ServerEngineConfig& cfg) {
    std::error_code ec;
    const auto mpath = cfg.model_dir / "manifest.json";
    if (!std::filesystem::exists(mpath, ec)) return 0;
    try {
        HmqManifest m = HmqManifest::load_from_file(mpath);
        // Note: ple.bin is CPU mmap'd on demand (not GPU-wired), so count weights + delta + KV + ~2 GiB runtime scratch.
        uint64_t gpu_weights = m.weights_file_bytes + m.delta_file_bytes;
        uint64_t page_bytes = m.is_bailing() ? 251904ULL : 394240ULL;
        uint64_t kv_bytes = static_cast<uint64_t>(cfg.kv_pool_pages) * page_bytes;
        uint64_t anchor_bytes = static_cast<uint64_t>(cfg.gdn_snapshot_budget) *
                                (m.is_bailing() ? (19ULL * 1024 * 1024) : (61ULL * 1024 * 1024));
        uint64_t runtime_overhead = m.is_bailing()
                                        ? (1024ULL * 1024 * 1024)
                                        : ((!cfg.mtp3_enabled && cfg.max_slots <= 1u)
                                               ? (768ULL * 1024 * 1024)
                                               : (!cfg.mtp3_enabled && cfg.max_slots <= 2u)
                                                     ? (1280ULL * 1024 * 1024)
                                                     : (2ULL * 1024 * 1024 * 1024));
        return gpu_weights + kv_bytes + anchor_bytes + runtime_overhead;
    } catch (...) {
        return 0;
    }
}

std::string compute_model_cache_fingerprint(
    const HmqManifest& m,
    bool fast_i8_prefill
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
    // Old Qwen anchors could mix KV pages from different prefill batches.
    if (!m.is_bailing()) oss << "|kv=2";
    return oss.str();
}

} // namespace hm
