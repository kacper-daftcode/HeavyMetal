#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace hm {

enum class LogLevel : uint8_t {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

bool parse_log_level(std::string_view s, LogLevel& out) noexcept;
const char* log_level_name(LogLevel lvl) noexcept;

// Thread-safe ISO-8601 local timestamp: "YYYY-MM-DDTHH:MM:SS.mmm+ZZZZ"
const char* format_iso_timestamp(char (&buf)[32]) noexcept;

struct LogConfig {
    LogLevel min_level = LogLevel::Info;
    bool json_format = false;
    std::filesystem::path log_file; // empty -> stderr only
    bool also_stderr = true;
    uint64_t max_file_bytes = 50ULL * 1024 * 1024; // 50 MiB rotation threshold
    uint32_t max_backups = 5;
};

struct AccessLogEntry {
    std::string request_id;
    std::string method;
    std::string path;
    std::string model;
    int status = 200;
    bool stream = false;
    double elapsed_ms = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    uint32_t cached_tokens = 0;
    std::string error;
    std::string detail;
};

class Logger {
public:
    static Logger& instance() noexcept;

    void configure(const LogConfig& cfg);
    LogConfig config() const;

    void log(LogLevel lvl, std::string_view component, std::string_view message);
    void log_access(const AccessLogEntry& entry);
    void flush();

private:
    Logger();
    ~Logger();

    struct Impl;
    Impl* impl_ = nullptr;
};

inline void log_debug(std::string_view comp, std::string_view msg) {
    Logger::instance().log(LogLevel::Debug, comp, msg);
}
inline void log_info(std::string_view comp, std::string_view msg) {
    Logger::instance().log(LogLevel::Info, comp, msg);
}
inline void log_warn(std::string_view comp, std::string_view msg) {
    Logger::instance().log(LogLevel::Warn, comp, msg);
}
inline void log_error(std::string_view comp, std::string_view msg) {
    Logger::instance().log(LogLevel::Error, comp, msg);
}

} // namespace hm
