#include "hm/logging.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <sstream>

namespace hm {

bool parse_log_level(std::string_view s, LogLevel& out) noexcept {
    std::string lo;
    lo.reserve(s.size());
    for (char c : s) {
        lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lo == "debug") { out = LogLevel::Debug; return true; }
    if (lo == "info")  { out = LogLevel::Info;  return true; }
    if (lo == "warn" || lo == "warning") { out = LogLevel::Warn; return true; }
    if (lo == "error" || lo == "err") { out = LogLevel::Error; return true; }
    return false;
}

const char* log_level_name(LogLevel lvl) noexcept {
    switch (lvl) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO";
}

const char* format_iso_timestamp(char (&buf)[32]) noexcept {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms_since_epoch = duration_cast<milliseconds>(now.time_since_epoch()).count();
    int ms = static_cast<int>(ms_since_epoch % 1000);
    if (ms < 0) ms += 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_local{};
    ::localtime_r(&tt, &tm_local);
    char tz[8] = "+0000";
    std::strftime(tz, sizeof(tz), "%z", &tm_local);
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03d%s",
                  tm_local.tm_year + 1900, tm_local.tm_mon + 1, tm_local.tm_mday,
                  tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec, ms, tz);
    return buf;
}

static std::string escape_log_field(std::string_view field) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(field.size());
    for (unsigned char c : field) {
        switch (c) {
            case '\r': out += "\\r"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    out += "\\x";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

struct Logger::Impl {
    mutable std::mutex mu;
    LogConfig cfg;
    FILE* file_fp = nullptr;
    uint64_t current_file_bytes = 0;
    std::chrono::steady_clock::time_point last_open_attempt{};
    bool has_failed_open = false;

    ~Impl() {
        if (file_fp) {
            std::fflush(file_fp);
            std::fclose(file_fp);
            file_fp = nullptr;
        }
    }

    void close_file_locked() {
        if (file_fp) {
            std::fflush(file_fp);
            std::fclose(file_fp);
            file_fp = nullptr;
        }
        current_file_bytes = 0;
    }

    void open_file_locked() {
        close_file_locked();
        if (cfg.log_file.empty()) return;
        std::error_code ec;
        if (cfg.log_file.has_parent_path()) {
            std::filesystem::create_directories(cfg.log_file.parent_path(), ec);
        }
        file_fp = std::fopen(cfg.log_file.c_str(), "ab");
        if (file_fp) {
            auto sz = std::filesystem::file_size(cfg.log_file, ec);
            current_file_bytes = ec ? 0 : static_cast<uint64_t>(sz);
            has_failed_open = false;
        } else {
            has_failed_open = true;
            last_open_attempt = std::chrono::steady_clock::now();
        }
    }

    void maybe_reopen_file_locked() {
        if (file_fp || cfg.log_file.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (has_failed_open && (now - last_open_attempt) < std::chrono::seconds(5)) {
            return;
        }
        open_file_locked();
    }

    void rotate_if_needed_locked(size_t incoming_bytes) {
        if (!file_fp || cfg.log_file.empty() || cfg.max_file_bytes == 0) return;
        if (current_file_bytes + incoming_bytes <= cfg.max_file_bytes) return;

        close_file_locked();
        std::error_code ec;
        if (cfg.max_backups > 0) {
            auto oldest = cfg.log_file;
            oldest += "." + std::to_string(cfg.max_backups);
            std::filesystem::remove(oldest, ec);
            for (uint32_t i = cfg.max_backups; i > 1; --i) {
                auto src = cfg.log_file;
                src += "." + std::to_string(i - 1);
                auto dst = cfg.log_file;
                dst += "." + std::to_string(i);
                if (std::filesystem::exists(src, ec)) {
                    std::filesystem::rename(src, dst, ec);
                }
            }
            auto first_backup = cfg.log_file;
            first_backup += ".1";
            if (std::filesystem::exists(cfg.log_file, ec)) {
                std::filesystem::rename(cfg.log_file, first_backup, ec);
            }
        } else {
            std::filesystem::remove(cfg.log_file, ec);
        }
        open_file_locked();
    }

    void write_line_locked(std::string_view line) {
        maybe_reopen_file_locked();
        rotate_if_needed_locked(line.size());
        bool wrote_stderr = false;
        if (cfg.also_stderr || !file_fp) {
            std::fwrite(line.data(), 1, line.size(), stderr);
            std::fflush(stderr);
            wrote_stderr = true;
        }
        if (file_fp) {
            const size_t n = std::fwrite(line.data(), 1, line.size(), file_fp);
            const bool flush_ok = (n == line.size()) && (std::fflush(file_fp) == 0);
            if (flush_ok) {
                current_file_bytes += line.size();
            } else {
                close_file_locked();
                has_failed_open = true;
                last_open_attempt = std::chrono::steady_clock::now();
                if (!wrote_stderr) {
                    std::fwrite(line.data(), 1, line.size(), stderr);
                    std::fflush(stderr);
                }
            }
        }
    }
};

Logger::Logger() : impl_(new Impl()) {}
Logger::~Logger() { delete impl_; }

Logger& Logger::instance() noexcept {
    static Logger inst;
    return inst;
}

void Logger::configure(const LogConfig& cfg) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const bool path_changed = (impl_->cfg.log_file != cfg.log_file);
    impl_->cfg = cfg;
    if (path_changed || (!cfg.log_file.empty() && !impl_->file_fp)) {
        impl_->open_file_locked();
    }
}

LogConfig Logger::config() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->cfg;
}

void Logger::log(LogLevel lvl, std::string_view component, std::string_view message) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (static_cast<uint8_t>(lvl) < static_cast<uint8_t>(impl_->cfg.min_level)) {
        return;
    }

    char ts[32];
    format_iso_timestamp(ts);

    std::string line;
    if (impl_->cfg.json_format) {
        JsonValue obj = JsonValue::object();
        obj.set("ts", JsonValue(ts));
        obj.set("level", JsonValue(log_level_name(lvl)));
        obj.set("component", JsonValue(std::string(component)));
        obj.set("msg", JsonValue(std::string(message)));
        line = obj.dump(-1);
        line.push_back('\n');
    } else {
        line.reserve(64 + component.size() + message.size());
        line.append(ts);
        line.append(" [");
        line.append(log_level_name(lvl));
        line.append("] [");
        line.append(escape_log_field(component));
        line.append("] ");
        line.append(escape_log_field(message));
        line.push_back('\n');
    }
    impl_->write_line_locked(line);
}

void Logger::log_access(const AccessLogEntry& e) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const LogLevel lvl = (e.status >= 500) ? LogLevel::Error
                       : (e.status >= 400) ? LogLevel::Warn
                                           : LogLevel::Info;
    if (static_cast<uint8_t>(lvl) < static_cast<uint8_t>(impl_->cfg.min_level)) {
        return;
    }

    char ts[32];
    format_iso_timestamp(ts);

    std::string line;
    if (impl_->cfg.json_format) {
        JsonValue obj = JsonValue::object();
        obj.set("ts", JsonValue(ts));
        obj.set("level", JsonValue(log_level_name(lvl)));
        obj.set("component", JsonValue("http"));
        if (!e.request_id.empty()) obj.set("request_id", JsonValue(e.request_id));
        obj.set("method", JsonValue(e.method));
        obj.set("path", JsonValue(e.path));
        if (!e.model.empty()) obj.set("model", JsonValue(e.model));
        obj.set("status", JsonValue(e.status));
        obj.set("stream", JsonValue(e.stream));
        obj.set("elapsed_ms", JsonValue(e.elapsed_ms));
        if (e.prompt_tokens > 0 || e.completion_tokens > 0 || e.cached_tokens > 0) {
            obj.set("prompt_tokens", JsonValue(static_cast<int64_t>(e.prompt_tokens)));
            obj.set("completion_tokens", JsonValue(static_cast<int64_t>(e.completion_tokens)));
            obj.set("cached_tokens", JsonValue(static_cast<int64_t>(e.cached_tokens)));
        }
        if (!e.detail.empty()) obj.set("detail", JsonValue(e.detail));
        if (!e.error.empty()) obj.set("error", JsonValue(e.error));
        line = obj.dump(-1);
        line.push_back('\n');
    } else {
        std::ostringstream out;
        out << ts << " [" << log_level_name(lvl) << "] [http] " << escape_log_field(e.method)
            << ' ' << escape_log_field(e.path) << " -> " << e.status << " | ";
        const bool verbose = !e.request_id.empty() || !e.model.empty() ||
                             e.prompt_tokens || e.completion_tokens || e.cached_tokens;
        if (verbose) {
            out << "req=" << (e.request_id.empty() ? "-" : escape_log_field(e.request_id))
                << " model=" << (e.model.empty() ? "-" : escape_log_field(e.model))
                << " stream=" << e.stream << ' ';
        }
        out << std::fixed << std::setprecision(1) << e.elapsed_ms << "ms";
        if (verbose) {
            out << " prompt=" << e.prompt_tokens << " cached=" << e.cached_tokens
                << " gen=" << e.completion_tokens;
        }
        if (!e.detail.empty()) out << ' ' << escape_log_field(e.detail);
        if (!e.error.empty()) out << " err=" << escape_log_field(e.error);
        out << '\n';
        line = out.str();
    }
    impl_->write_line_locked(line);
}

void Logger::flush() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::fflush(stderr);
    if (impl_->file_fp) std::fflush(impl_->file_fp);
}

} // namespace hm
