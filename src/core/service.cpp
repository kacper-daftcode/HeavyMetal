#include "hm/service.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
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

int run_launchctl(const std::vector<std::string>& args, std::string& output) {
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
    std::string exe = "/bin/launchctl";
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
        output = std::string("posix_spawn(/bin/launchctl) failed: ") + std::strerror(rc);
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
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

} // namespace

std::string render_launch_agent_plist(const LaunchAgentSpec& spec) {
    const std::string home = !spec.home_dir.empty()
                                 ? spec.home_dir
                                 : (std::getenv("HOME") ? std::string(std::getenv("HOME")) : std::string("/tmp"));
    const std::string workdir = spec.working_dir.empty() ? home : spec.working_dir.string();
    const std::filesystem::path launchd_log =
        (spec.log_dir.empty() ? (std::filesystem::path(home) / "Library" / "Logs" / "HeavyMetal") : spec.log_dir) /
        "launchd.log";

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
        << "    <string>" << xml_escape(spec.binary_path.string()) << "</string>\n"
        << "    <string>serve</string>\n"
        << "    <string>--config</string>\n"
        << "    <string>" << xml_escape(spec.config_path.string()) << "</string>\n"
        << "  </array>\n"
        << "  <key>WorkingDirectory</key>\n"
        << "  <string>" << xml_escape(workdir) << "</string>\n"
        << "  <key>EnvironmentVariables</key>\n"
        << "  <dict>\n"
        << "    <key>HOME</key>\n"
        << "    <string>" << xml_escape(home) << "</string>\n"
        << "    <key>HM_CONFIG</key>\n"
        << "    <string>" << xml_escape(spec.config_path.string()) << "</string>\n"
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

    // Boot out any existing instance first so re-install is idempotent.
    const std::string target = launchd_domain() + "/" + spec.label;
    std::string dummy;
    (void)run_launchctl({"bootout", target}, dummy);

    const std::string plist_xml = render_launch_agent_plist(spec);
    const std::string tmp = plist_path.string() + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            out_msg = "Failed to write plist: " + tmp;
            return false;
        }
        ofs << plist_xml;
        ofs.flush();
        if (!ofs) {
            out_msg = "Failed flushing plist: " + tmp;
            return false;
        }
    }
    ::chmod(tmp.c_str(), 0644);
    std::filesystem::rename(tmp, plist_path);

    std::string lc_out;
    int rc = run_launchctl({"bootstrap", launchd_domain(), plist_path.string()}, lc_out);
    if (rc != 0) {
        out_msg = "launchctl bootstrap failed (rc=" + std::to_string(rc) + "): " + lc_out;
        return false;
    }
    (void)run_launchctl({"enable", target}, dummy);
    out_msg = "Installed and started LaunchAgent " + spec.label + " (" + plist_path.string() + ")";
    return true;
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
    std::string connect_host = host;
    if (connect_host.empty() || connect_host == "0.0.0.0" || connect_host == "*") {
        connect_host = "127.0.0.1";
    } else if (connect_host == "::") {
        connect_host = "::1";
    }

    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    addrinfo* addrs = nullptr;
    const std::string port_str = std::to_string(port);
    int gai = ::getaddrinfo(connect_host.c_str(), port_str.c_str(), &hints, &addrs);
    if (gai != 0 || !addrs) {
        res.error = std::string("getaddrinfo failed: ") + gai_strerror(gai);
        return res;
    }

    int fd = -1;
    for (addrinfo* ai = addrs; ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        timeval tv{};
        tv.tv_sec = std::max(1, timeout_ms / 1000);
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(addrs);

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
        ssize_t n = ::send(fd, wire.data() + sent, wire.size() - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            res.error = "send() failed";
            ::close(fd);
            return res;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR) continue;
            break;
        }
    }
    ::close(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        res.error = "Incomplete HTTP response";
        return res;
    }
    size_t sp1 = raw.find(' ');
    if (sp1 != std::string::npos && sp1 < hdr_end) {
        res.status_code = std::atoi(raw.c_str() + sp1 + 1);
    }
    res.body = raw.substr(hdr_end + 4);
    return res;
}

} // namespace hm
