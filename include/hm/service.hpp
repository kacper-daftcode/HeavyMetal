#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace hm {

struct LaunchAgentSpec {
    std::string label = "com.heavymetal.server";
    std::filesystem::path binary_path;
    std::filesystem::path config_path;
    std::filesystem::path log_dir;
    std::filesystem::path working_dir;
    std::string home_dir;
    uint32_t soft_nofile = 8192;
    uint32_t exit_timeout_sec = 30;
    bool run_at_load = true;
};

struct ServiceStatus {
    bool plist_exists = false;
    bool launchd_loaded = false;
    int pid = -1;
    std::string state = "not_installed";
    std::filesystem::path plist_path;
    std::filesystem::path log_path;
};

struct LocalHttpResult {
    bool connected = false;
    int status_code = 0;
    std::string body;
    std::string error;
};

// Render macOS launchd LaunchAgent XML plist for `hm serve`.
std::string render_launch_agent_plist(const LaunchAgentSpec& spec);

// Manage user LaunchAgent (gui/<uid>/<label>) via /bin/launchctl.
bool service_install(const LaunchAgentSpec& spec, const std::filesystem::path& plist_path, std::string& out_msg);
bool service_uninstall(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg);
bool service_start(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg);
bool service_stop(const std::string& label, std::string& out_msg);
bool service_restart(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg);
std::string service_launchd_getenv(const std::string& var_name);
ServiceStatus service_query_status(
    const std::string& label,
    const std::filesystem::path& plist_path,
    const std::filesystem::path& log_path
);

// Zero-dependency POSIX loopback HTTP/1.1 client for `hm status/wake/unload`.
LocalHttpResult http_local_request(
    const std::string& host,
    uint16_t port,
    std::string_view method,
    std::string_view path,
    std::string_view body = {},
    std::string_view bearer_token = {},
    int timeout_ms = 5000
);

} // namespace hm
