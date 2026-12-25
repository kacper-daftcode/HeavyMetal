#include "hm/service.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

extern char** environ;

namespace hm {
namespace {

std::string xml_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string launchd_domain() {
    return "gui/" + std::to_string(static_cast<unsigned long>(::getuid()));
}

int run_program(std::string exe, const std::vector<std::string>& args, std::string& output) {
    output.clear();
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) {
        output = std::string("pipe() failed: ") + std::strerror(errno);
        return -1;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipefd[1]);

    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(exe.data());
    std::vector<std::string> copy = args;
    for (auto& a : copy) argv.push_back(a.data());
    argv.push_back(nullptr);

    pid_t pid = -1;
    int rc = ::posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    ::close(pipefd[1]);

    if (rc != 0) {
        ::close(pipefd[0]);
        output = "posix_spawn(" + exe + ") failed: " + std::strerror(rc);
        return -1;
    }

    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n > 0) output.append(buf, static_cast<size_t>(n));
        else if (n == 0) break;
        else if (errno != EINTR) break;
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

int run_launchctl(const std::vector<std::string>& args, std::string& output) {
    return run_program("/bin/launchctl", args, output);
}

} // namespace

std::string render_launch_agent_plist(const LaunchAgentSpec& spec) {
    const auto binary = std::filesystem::absolute(spec.binary_path);
    const auto config = std::filesystem::absolute(spec.config_path);
    const std::string home = !spec.home_dir.empty()
                                 ? spec.home_dir
                                 : (std::getenv("HOME") ? std::string(std::getenv("HOME")) : std::string("/tmp"));
    const std::string workdir = spec.working_dir.empty()
                                    ? home
                                    : std::filesystem::absolute(spec.working_dir).string();
    const std::filesystem::path resolved_log_dir =
        spec.log_dir.empty()
            ? (std::filesystem::path(home) / "Library" / "Logs" / "HeavyMetal")
            : std::filesystem::absolute(spec.log_dir);
    const std::filesystem::path launchd_log = resolved_log_dir / "launchd.log";

    std::ostringstream oss;
    oss << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
           "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
        << "<plist version=\"1.0\">\n"
        << "<dict>\n"
        << "  <key>Label</key>\n"
        << "  <string>" << xml_escape(spec.label) << "</string>\n"
        << "  <key>ProgramArguments</key>\n"
        << "  <array>\n"
        << "    <string>" << xml_escape(binary.string()) << "</string>\n"
        << "    <string>serve</string>\n"
        << "    <string>--config</string>\n"
        << "    <string>" << xml_escape(config.string()) << "</string>\n"
        << "  </array>\n"
        << "  <key>WorkingDirectory</key>\n"
        << "  <string>" << xml_escape(workdir) << "</string>\n"
        << "  <key>EnvironmentVariables</key>\n"
        << "  <dict>\n"
        << "    <key>HOME</key>\n"
        << "    <string>" << xml_escape(home) << "</string>\n"
        << "    <key>HM_CONFIG</key>\n"
        << "    <string>" << xml_escape(config.string()) << "</string>\n"
        << "    <key>PATH</key>\n"
        << "    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>\n"
        << "  </dict>\n"
        << "  <key>ProcessType</key>\n"
        << "  <string>Interactive</string>\n"
        << "  <key>RunAtLoad</key>\n"
        << (spec.run_at_load ? "  <true/>\n" : "  <false/>\n")
        << "  <key>KeepAlive</key>\n"
        << "  <dict>\n"
        << "    <key>SuccessfulExit</key>\n"
        << "    <false/>\n"
        << "  </dict>\n"
        << "  <key>ExitTimeOut</key>\n"
        << "  <integer>" << spec.exit_timeout_sec << "</integer>\n"
        << "  <key>SoftResourceLimits</key>\n"
        << "  <dict>\n"
        << "    <key>NumberOfFiles</key>\n"
        << "    <integer>" << spec.soft_nofile << "</integer>\n"
        << "  </dict>\n"
        << "  <key>StandardOutPath</key>\n"
        << "  <string>" << xml_escape(launchd_log.string()) << "</string>\n"
        << "  <key>StandardErrorPath</key>\n"
        << "  <string>" << xml_escape(launchd_log.string()) << "</string>\n"
        << "</dict>\n"
        << "</plist>\n";
    return oss.str();
}

bool service_install(const LaunchAgentSpec& spec, const std::filesystem::path& plist_path, std::string& out_msg) {
    if (spec.binary_path.empty() || !std::filesystem::exists(spec.binary_path)) {
        out_msg = "Binary does not exist: " + spec.binary_path.string();
        return false;
    }
    if (spec.config_path.empty() || !std::filesystem::exists(spec.config_path)) {
        out_msg = "Config file does not exist: " + spec.config_path.string() + " (run 'hm init' first)";
        return false;
    }

    std::error_code ec;
    if (plist_path.has_parent_path()) {
        std::filesystem::create_directories(plist_path.parent_path(), ec);
    }
    if (!spec.log_dir.empty()) {
        std::filesystem::create_directories(spec.log_dir, ec);
    }

    const std::string plist_xml = render_launch_agent_plist(spec);
    std::string tmp = plist_path.string() + ".tmp.XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) {
        out_msg = "Failed to create temporary plist: " + tmp;
        return false;
    }
    size_t written = 0;
    while (written < plist_xml.size()) {
        const auto n = ::write(fd, plist_xml.data() + written, plist_xml.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    const bool mode_ok = ::fchmod(fd, 0644) == 0;
    if (::close(fd) != 0 || !mode_ok || written != plist_xml.size()) {
        ::unlink(tmp.c_str());
        out_msg = "Failed to write plist: " + tmp;
        return false;
    }

    std::string lc_out;
    if (run_program("/usr/bin/plutil", {"-lint", "--", tmp}, lc_out) != 0) {
        ::unlink(tmp.c_str());
        out_msg = "Invalid LaunchAgent plist: " + lc_out;
        return false;
    }

    // Keep the original inode available for atomic rollback. Finish all fallible
    // file preparation before disturbing the running service.
    const std::string backup = tmp + ".bak";
    const bool had_plist = std::filesystem::exists(plist_path, ec);
    if (ec || (had_plist && ::link(plist_path.c_str(), backup.c_str()) != 0)) {
        ::unlink(tmp.c_str());
        out_msg = "Cannot back up plist: " + plist_path.string();
        return false;
    }
    if (::rename(tmp.c_str(), plist_path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        if (had_plist) ::unlink(backup.c_str());
        out_msg = "Cannot replace plist: " + plist_path.string();
        return false;
    }

    const std::string target = launchd_domain() + "/" + spec.label;
    auto wait_for_unregistered = [&](uint32_t timeout_sec) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
        std::string probe;
        while (run_launchctl({"print", target}, probe) == 0) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            ::usleep(50000);
        }
    };
    const uint32_t bootout_wait_sec = std::min<uint32_t>(spec.exit_timeout_sec + 5u, 60u);
    std::string dummy;
    (void)run_launchctl({"bootout", target}, dummy);
    wait_for_unregistered(bootout_wait_sec);
    const int rc = run_launchctl({"bootstrap", launchd_domain(), plist_path.string()}, lc_out);
    if (rc != 0) {
        out_msg = "launchctl bootstrap failed (rc=" + std::to_string(rc) + "): " + lc_out;
        if (!had_plist) {
            ::unlink(plist_path.c_str());
        } else if (::rename(backup.c_str(), plist_path.c_str()) != 0) {
            out_msg += " Cannot restore original plist from " + backup;
        } else {
            (void)run_launchctl({"bootout", target}, dummy);
            wait_for_unregistered(bootout_wait_sec);
            if (run_launchctl({"bootstrap", launchd_domain(), plist_path.string()}, lc_out) != 0) {
                out_msg += " Restored original plist but bootstrap failed: " + lc_out;
            } else {
                out_msg += " Restored and restarted previous LaunchAgent.";
            }
        }
        return false;
    }
    if (had_plist) ::unlink(backup.c_str());
    (void)run_launchctl({"enable", target}, dummy);
    out_msg = "Installed and started LaunchAgent " + spec.label + " (" + plist_path.string() + ")";
    return true;
}

std::string service_launchd_getenv(const std::string& var_name) {
    if (var_name.empty()) return {};
    std::string out;
    if (run_launchctl({"getenv", var_name}, out) != 0) return {};
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return out;
}

bool service_uninstall(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg) {
    const std::string target = launchd_domain() + "/" + label;
    std::string lc_out;
    (void)run_launchctl({"bootout", target}, lc_out);
    std::error_code ec;
    const bool removed = std::filesystem::remove(plist_path, ec);
    out_msg = removed ? ("Uninstalled LaunchAgent " + label + " and removed " + plist_path.string())
                      : ("Unloaded LaunchAgent " + label + " (plist was already absent)");
    return true;
}

bool service_start(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg) {
    const std::string target = launchd_domain() + "/" + label;
    std::string lc_out;
    int rc = run_launchctl({"kickstart", "-p", target}, lc_out);
    if (rc != 0) {
        if (!std::filesystem::exists(plist_path)) {
            out_msg = "LaunchAgent plist not found at " + plist_path.string() + " (run 'hm service install')";
            return false;
        }
        rc = run_launchctl({"bootstrap", launchd_domain(), plist_path.string()}, lc_out);
        if (rc != 0) {
            out_msg = "launchctl bootstrap failed (rc=" + std::to_string(rc) + "): " + lc_out;
            return false;
        }
    }
    out_msg = "Started " + label;
    return true;
}

bool service_stop(const std::string& label, std::string& out_msg) {
    const std::string target = launchd_domain() + "/" + label;
    std::string lc_out;
    int rc = run_launchctl({"bootout", target}, lc_out);
    if (rc != 0) {
        // Fallback: SIGTERM if bootout returned non-zero (e.g. already stopped)
        int rc2 = run_launchctl({"kill", "SIGTERM", target}, lc_out);
        if (rc2 != 0) {
            out_msg = "Service " + label + " is not running (" + lc_out + ")";
            return false;
        }
    }
    out_msg = "Stopped " + label;
    return true;
}

bool service_restart(const std::string& label, const std::filesystem::path& plist_path, std::string& out_msg) {
    const std::string target = launchd_domain() + "/" + label;
    std::string lc_out;
    int rc = run_launchctl({"kickstart", "-k", "-p", target}, lc_out);
    if (rc != 0) {
        return service_start(label, plist_path, out_msg);
    }
    out_msg = "Restarted " + label;
    return true;
}

ServiceStatus service_query_status(
    const std::string& label,
    const std::filesystem::path& plist_path,
    const std::filesystem::path& log_path
) {
    ServiceStatus st;
    st.plist_path = plist_path;
    st.log_path = log_path;
    std::error_code ec;
    st.plist_exists = std::filesystem::exists(plist_path, ec);

    std::string out;
    const std::string target = launchd_domain() + "/" + label;
    int rc = run_launchctl({"print", target}, out);
    if (rc != 0) {
        st.launchd_loaded = false;
        st.state = st.plist_exists ? "stopped" : "not_installed";
        return st;
    }

    st.launchd_loaded = true;
    st.state = "loaded";
    std::istringstream iss(out);
    std::string line;
    while (std::getline(iss, line)) {
        auto pos_pid = line.find("pid = ");
        if (pos_pid != std::string::npos) {
            st.pid = std::atoi(line.c_str() + pos_pid + 6);
        }
        auto pos_state = line.find("state = ");
        if (pos_state != std::string::npos) {
            std::string s = line.substr(pos_state + 8);
            while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
            if (!s.empty()) st.state = s;
        }
    }
    return st;
}

LocalHttpResult http_local_request(
    const std::string& host,
    uint16_t port,
    std::string_view method,
    std::string_view path,
    std::string_view body,
    std::string_view bearer_token,
    int timeout_ms
) {
    LocalHttpResult res;
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    auto wait_ready = [&](int fd, short events) {
        for (;;) {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
            if (left.count() <= 0) {
                res.error = "HTTP request timed out";
                return false;
            }
            pollfd pfd{fd, events, 0};
            const int rc = ::poll(&pfd, 1, static_cast<int>(left.count()));
            if (rc > 0 && Clock::now() < deadline) return true; // Let recv or SO_ERROR handle HUP/ERR.
            if (rc < 0 && errno != EINTR) {
                res.error = std::string("poll() failed: ") + std::strerror(errno);
                return false;
            }
        }
    };
    std::string connect_host = host;
    if (connect_host.empty() || connect_host == "0.0.0.0" || connect_host == "*") {
        connect_host = "127.0.0.1";
    } else if (connect_host == "::") {
        connect_host = "::1";
    }

    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    const std::string port_str = std::to_string(port);
    using Addresses = std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)>;
    auto resolve = [connect_host, port_str, hints]() {
        addrinfo* raw = nullptr;
        const int rc = ::getaddrinfo(connect_host.c_str(), port_str.c_str(), &hints, &raw);
        return std::make_pair(rc, Addresses(raw, &::freeaddrinfo));
    };
    std::pair<int, Addresses> result{0, Addresses(nullptr, &::freeaddrinfo)};
    in_addr ipv4{};
    in6_addr ipv6{};
    if (::inet_pton(AF_INET, connect_host.c_str(), &ipv4) == 1 ||
        ::inet_pton(AF_INET6, connect_host.c_str(), &ipv6) == 1) {
        result = resolve();
    } else {
        // getaddrinfo has no portable timeout. Own all inputs and the eventual
        // result in the task so a late resolver can safely finish after return.
        std::packaged_task<decltype(resolve())()> task(resolve);
        auto future = task.get_future();
        std::thread resolver(std::move(task));
        if (future.wait_until(deadline) == std::future_status::timeout) {
            resolver.detach();
            res.error = "HTTP request timed out resolving " + connect_host;
            return res;
        }
        resolver.join();
        result = future.get();
    }
    auto& [gai, addrs] = result;
    if (gai != 0 || !addrs) {
        res.error = std::string("getaddrinfo failed: ") + gai_strerror(gai);
        return res;
    }

    int fd = -1;
    for (addrinfo* ai = addrs.get(); ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
#ifdef SO_NOSIGPIPE
            const int on = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
            if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
            if (errno == EINPROGRESS && wait_ready(fd, POLLOUT)) {
                int err = 0;
                socklen_t len = sizeof(err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0) break;
            }
        }
        ::close(fd);
        fd = -1;
        if (!res.error.empty()) break;
    }
    if (!res.error.empty()) return res;

    if (fd < 0) {
        res.error = "Connection refused on " + connect_host + ":" + port_str;
        return res;
    }
    res.connected = true;

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << connect_host << ":" << port << "\r\n"
        << "Connection: close\r\n";
    if (!bearer_token.empty()) {
        req << "Authorization: Bearer " << bearer_token << "\r\n";
    }
    if (!body.empty()) {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "\r\n";
    if (!body.empty()) req << body;

    std::string wire = req.str();
    size_t sent = 0;
    while (sent < wire.size()) {
        if (!wait_ready(fd, POLLOUT)) {
            ::close(fd);
            return res;
        }
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
        ssize_t n = ::send(fd, wire.data() + sent, wire.size() - sent, flags);
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            res.error = "send() failed";
            ::close(fd);
            return res;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        if (!wait_ready(fd, POLLIN)) {
            ::close(fd);
            return res;
        }
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            res.error = std::string("recv() failed: ") + std::strerror(errno);
            ::close(fd);
            return res;
        }
    }
    ::close(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        res.error = "Incomplete HTTP response";
        return res;
    }
    const std::string_view hdr_block(raw.data(), hdr_end);
    const size_t line_end = hdr_block.find("\r\n");
    const std::string_view status_line =
        (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);
    size_t sp1 = status_line.find(' ');
    if (status_line.substr(0, 7) != "HTTP/1." || sp1 == std::string_view::npos || sp1 + 4 > status_line.size()) {
        res.error = "Malformed HTTP status line";
        return res;
    }
    const std::string_view code_sv = status_line.substr(sp1 + 1, 3);
    if (!std::isdigit(static_cast<unsigned char>(code_sv[0])) ||
        !std::isdigit(static_cast<unsigned char>(code_sv[1])) ||
        !std::isdigit(static_cast<unsigned char>(code_sv[2]))) {
        res.error = "Malformed HTTP status code";
        return res;
    }
    res.status_code = (code_sv[0] - '0') * 100 + (code_sv[1] - '0') * 10 + (code_sv[2] - '0');
    res.body = raw.substr(hdr_end + 4);

    // Verify Content-Length framing if declared so a truncated response is not reported as clean 200.
    if (line_end != std::string_view::npos) {
        size_t pos = line_end + 2;
        while (pos < hdr_block.size()) {
            size_t next = hdr_block.find("\r\n", pos);
            const std::string_view line =
                (next == std::string_view::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
            const size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                std::string k(line.substr(0, colon));
                for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (k == "content-length") {
                    size_t vpos = colon + 1;
                    while (vpos < line.size() && (line[vpos] == ' ' || line[vpos] == '\t')) ++vpos;
                    std::string v(line.substr(vpos));
                    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
                    char* endp = nullptr;
                    errno = 0;
                    const unsigned long long expected = std::strtoull(v.c_str(), &endp, 10);
                    if (errno == 0 && endp && *endp == '\0' && !v.empty()) {
                        if (res.body.size() < expected) {
                            res.error = "Truncated HTTP response body (" + std::to_string(res.body.size()) +
                                        " < " + std::to_string(expected) + " bytes)";
                            return res;
                        }
                    }
                }
            }
            if (next == std::string_view::npos) break;
            pos = next + 2;
        }
    }
    return res;
}

} // namespace hm
