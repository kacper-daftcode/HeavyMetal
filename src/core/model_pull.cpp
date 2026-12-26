#include "hm/model_pull.hpp"

#include "hm/blake3.hpp"
#include "hm/config.hpp"
#include "hm/converter.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/logging.hpp"

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

extern char** environ;

namespace hm {
namespace {

constexpr size_t kBlake3ChunkBytes = 4u * 1024u * 1024u; // 4 MiB streaming chunks

constexpr const char* kChecksumCandidateFiles[] = {
    "weights.hmq",
    "weights_base.hmq",
    "weights_delta.hmq",
    "vision.hmq",
    "ple.bin",
    "embed.bin",
};

constexpr const char* kAuxCheckpointFiles[] = {
    "config.json",
    "params.json",
    "tekken.json",
    "generation_config.json",
    "tiktoken.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "merges.txt",
    "vocab.json",
};

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool ends_with(std::string_view sv, std::string_view suffix) noexcept {
    return sv.size() >= suffix.size() && sv.substr(sv.size() - suffix.size()) == suffix;
}

std::string sanitize_dir_or_id(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.front() == '.') out.erase(out.begin());
    if (out.empty() || out == "." || out == "..") out = "model";
    return out;
}

bool is_safe_filename(std::string_view name) noexcept {
    if (name.empty() || name == "." || name == "..") return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || static_cast<unsigned char>(c) < 0x20) return false;
    }
    return name.find("..") == std::string_view::npos;
}

bool is_safe_relative_repo_path(std::string_view rel) noexcept {
    if (rel.empty() || rel.front() == '/' || rel.back() == '/') return false;
    size_t pos = 0;
    while (pos < rel.size()) {
        size_t slash = rel.find('/', pos);
        if (slash == std::string_view::npos) slash = rel.size();
        std::string_view seg = rel.substr(pos, slash - pos);
        if (seg.empty() || seg == "." || seg == "..") return false;
        for (char c : seg) {
            if (c == '\\' || static_cast<unsigned char>(c) < 0x20) return false;
        }
        pos = slash + 1;
    }
    return true;
}

bool is_valid_hf_repo_id(std::string_view repo) noexcept {
    const size_t slash = repo.find('/');
    if (slash == std::string_view::npos || slash == 0 || slash + 1 >= repo.size()) return false;
    if (repo.find('/', slash + 1) != std::string_view::npos) return false;
    auto valid_part = [](std::string_view p) {
        if (p.empty() || p == "." || p == "..") return false;
        for (char c : p) {
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')) {
                return false;
            }
        }
        return true;
    };
    return valid_part(repo.substr(0, slash)) && valid_part(repo.substr(slash + 1));
}

bool looks_like_local_path(std::string_view src) noexcept {
    if (src.empty()) return false;
    if (src[0] == '/' || src[0] == '~') return true;
    if (src.rfind("./", 0) == 0 || src.rfind("../", 0) == 0 || src == "." || src == "..") return true;
    std::error_code ec;
    return std::filesystem::exists(expand_user_path(std::filesystem::path(src)), ec);
}

std::string url_encode_path(std::string_view path) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(path.size() + 16);
    for (unsigned char c : path) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open file for reading: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void write_json_atomic(const std::filesystem::path& path, const JsonValue& val) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path tmp = path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("Cannot open temp file for writing: " + tmp.string());
        }
        ofs << val.dump(2) << "\n";
        ofs.flush();
        if (!ofs) {
            throw std::runtime_error("Failed writing JSON file: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

std::string unique_temp_suffix() {
    const auto now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    return std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(now_us);
}

struct DirCleanupGuard {
    std::filesystem::path dir;
    bool active = true;
    void disarm() noexcept { active = false; }
    ~DirCleanupGuard() {
        if (active && !dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

std::string resolve_hf_endpoint() {
    std::string ep;
    if (const char* v = std::getenv("HM_HF_ENDPOINT"); v && v[0] != '\0') {
        ep = v;
    } else if (const char* v2 = std::getenv("HF_ENDPOINT"); v2 && v2[0] != '\0') {
        ep = v2;
    } else {
        ep = "https://huggingface.co";
    }
    while (!ep.empty() && ep.back() == '/') ep.pop_back();
    if (ep.rfind("https://", 0) != 0 && ep.rfind("http://", 0) != 0) {
        throw std::invalid_argument("HF_ENDPOINT must start with http:// or https://");
    }
    return ep;
}

std::string resolve_hf_token(const std::string& explicit_token) {
    if (!explicit_token.empty()) return explicit_token;
    if (const char* t = std::getenv("HF_TOKEN"); t && t[0] != '\0') return t;
    if (const char* t2 = std::getenv("HUGGING_FACE_HUB_TOKEN"); t2 && t2[0] != '\0') return t2;
    return {};
}

// Write a 0600 temporary curl config file containing the Authorization header so
// the bearer token is never exposed in argv / `ps aux`.
std::filesystem::path write_curl_auth_config(const std::string& token) {
    for (char c : token) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::invalid_argument("HF token contains invalid control characters");
        }
    }
    std::string escaped;
    escaped.reserve(token.size());
    for (char c : token) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }

    std::filesystem::path tmpl_path = std::filesystem::temp_directory_path() / "hm_curl_auth_XXXXXX";
    std::string tmpl = tmpl_path.string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    if (fd < 0) {
        throw std::runtime_error(std::string("mkstemp failed for curl auth config: ") + std::strerror(errno));
    }
    ::fchmod(fd, 0600);
    const std::string line = "header = \"Authorization: Bearer " + escaped + "\"\n";
    size_t written = 0;
    while (written < line.size()) {
        ssize_t n = ::write(fd, line.data() + written, line.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(buf.data());
            throw std::runtime_error(std::string("write failed for curl auth config: ") + std::strerror(errno));
        }
        written += static_cast<size_t>(n);
    }
    ::close(fd);
    return std::filesystem::path(buf.data());
}

struct CurlExecResult {
    int exit_code = -1;
    std::string stdout_data;
    std::string stderr_data;
};

CurlExecResult run_curl_spawn(
    const std::vector<std::string>& args,
    const std::string& hf_token
) {
    CurlExecResult res;

    TempFileGuard auth_cfg;
    std::vector<std::string> full_args;
    full_args.reserve(args.size() + 3);
    if (!hf_token.empty()) {
        auth_cfg.path = write_curl_auth_config(hf_token);
        full_args.push_back("-K");
        full_args.push_back(auth_cfg.path.string());
    }
    for (const auto& a : args) {
        full_args.push_back(a);
    }

    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0) {
        res.stderr_data = std::string("pipe(stdout) failed: ") + std::strerror(errno);
        return res;
    }
    if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        res.stderr_data = std::string("pipe(stderr) failed: ") + std::strerror(errno);
        return res;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, err_pipe[0]);
    posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, out_pipe[1]);
    posix_spawn_file_actions_addclose(&actions, err_pipe[1]);

    std::string exe = "/usr/bin/curl";
    std::vector<char*> argv;
    argv.reserve(full_args.size() + 2);
    argv.push_back(exe.data());
    for (auto& a : full_args) argv.push_back(a.data());
    argv.push_back(nullptr);

    pid_t pid = -1;
    const int rc = ::posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    if (rc != 0) {
        ::close(out_pipe[0]);
        ::close(err_pipe[0]);
        res.stderr_data = std::string("posix_spawn(/usr/bin/curl) failed: ") + std::strerror(rc);
        return res;
    }

    // Drain stdout and stderr concurrently via poll() to avoid pipe buffer deadlocks.
    bool out_open = true;
    bool err_open = true;
    char buf[8192];
    while (out_open || err_open) {
        pollfd pfds[2]{};
        nfds_t nfds = 0;
        int out_idx = -1;
        int err_idx = -1;
        if (out_open) {
            out_idx = static_cast<int>(nfds);
            pfds[nfds].fd = out_pipe[0];
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        if (err_open) {
            err_idx = static_cast<int>(nfds);
            pfds[nfds].fd = err_pipe[0];
            pfds[nfds].events = POLLIN;
            ++nfds;
        }
        const int prc = ::poll(pfds, nfds, -1);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n > 0) {
                res.stdout_data.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || (n < 0 && errno != EINTR)) {
                out_open = false;
            }
        }
        if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
            if (n > 0) {
                res.stderr_data.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || (n < 0 && errno != EINTR)) {
                err_open = false;
            }
        }
    }
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else {
        res.exit_code = -1;
    }
    return res;
}

bool curl_download_file(
    const std::string& url,
    const std::filesystem::path& dst_path,
    const std::string& hf_token,
    std::string& out_error
) {
    if (dst_path.has_parent_path()) {
        std::filesystem::create_directories(dst_path.parent_path());
    }

    auto attempt = [&](bool resumable) -> CurlExecResult {
        std::vector<std::string> args = {
            "-fSL",
            "--retry", "3",
            "--retry-delay", "1",
            "--connect-timeout", "30",
            "-sS",
        };
        if (resumable) {
            args.push_back("-C");
            args.push_back("-");
        }
        args.push_back("-o");
        args.push_back(dst_path.string());
        args.push_back(url);
        return run_curl_spawn(args, hf_token);
    };

    CurlExecResult r = attempt(true);
    if (r.exit_code == 33) {
        // Exit 33 = HTTP range error (server doesn't support Range or partial file is stale).
        std::error_code ec;
        std::filesystem::remove(dst_path, ec);
        r = attempt(false);
    }
    if (r.exit_code != 0) {
        out_error = "curl failed (exit " + std::to_string(r.exit_code) + ") for " + url;
        if (!r.stderr_data.empty()) {
            std::string trimmed = r.stderr_data;
            while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r')) trimmed.pop_back();
            out_error += ": " + trimmed;
        }
        return false;
    }
    return true;
}

struct HfTreeFile {
    std::string path;
    uint64_t size = 0;
};

bool fetch_hf_tree(
    const std::string& endpoint,
    const std::string& repo_id,
    const std::string& hf_token,
    std::vector<HfTreeFile>& out_files,
    std::string& out_error
) {
    out_files.clear();
    const std::string url = endpoint + "/api/models/" + repo_id + "/tree/main";
    CurlExecResult r = run_curl_spawn(
        {"-fSL", "--retry", "3", "--retry-delay", "1", "--connect-timeout", "30", "-sS", url},
        hf_token
    );
    if (r.exit_code != 0) {
        out_error = "Failed to query HF tree API " + url + " (exit " + std::to_string(r.exit_code) + ")";
        if (!r.stderr_data.empty()) {
            std::string trimmed = r.stderr_data;
            while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r')) trimmed.pop_back();
            out_error += ": " + trimmed;
        }
        return false;
    }

    try {
        JsonValue arr = JsonValue::parse(r.stdout_data);
        if (!arr.is_array()) {
            out_error = "HF tree API returned non-array JSON for " + repo_id;
            return false;
        }
        for (const auto& item : arr.as_array()) {
            if (!item.is_object()) continue;
            const auto* type = item.find("type");
            const auto* path = item.find("path");
            if (!type || !type->is_string() || type->as_string() != "file") continue;
            if (!path || !path->is_string() || !is_safe_relative_repo_path(path->as_string())) continue;
            HfTreeFile tf;
            tf.path = path->as_string();
            if (const auto* sz = item.find("size"); sz && sz->is_int() && sz->as_int() >= 0) {
                tf.size = static_cast<uint64_t>(sz->as_int());
            }
            out_files.push_back(std::move(tf));
        }
    } catch (const std::exception& e) {
        out_error = std::string("Failed to parse HF tree API JSON: ") + e.what();
        return false;
    }
    return true;
}

bool is_aux_file_name(std::string_view fname) noexcept {
    for (const char* k : kAuxCheckpointFiles) {
        if (fname == k) return true;
    }
    return false;
}

bool manifest_has_checksums(const std::filesystem::path& hmq_dir) {
    std::error_code ec;
    const auto mpath = hmq_dir / "manifest.json";
    if (!std::filesystem::exists(mpath, ec)) return false;
    try {
        JsonValue root = JsonValue::parse(read_text_file(mpath));
        if (!root.is_object()) return false;
        const auto* cs = root.find("checksums");
        return cs && cs->is_object() && !cs->as_object().empty();
    } catch (...) {
        return false;
    }
}

// Adjust a staged HMQ v2 manifest when `--lite-only` intentionally skips `weights_delta.hmq`
// so `inspect_hmq_dir()`, `verify_hmq_checksums()`, and `HmqModelLoader::load()` work cleanly.
void mark_manifest_lite_only(const std::filesystem::path& hmq_dir) {
    const auto mpath = hmq_dir / "manifest.json";
    JsonValue root = JsonValue::parse(read_text_file(mpath));
    if (!root.is_object()) {
        throw std::runtime_error("manifest.json is not a JSON object: " + mpath.string());
    }
    const auto* fv = root.find("format_version");
    const bool is_v2 = (fv && fv->is_int() && fv->as_int() == static_cast<int64_t>(kHmqFormatVersionV2));
    if (!is_v2) return;

    if (const auto* dfb = root.find("delta_file_bytes"); dfb && dfb->is_int() && dfb->as_int() > 0) {
        root.set("original_delta_file_bytes", JsonValue(dfb->as_int()));
    }
    root.set("delta_file_bytes", JsonValue(static_cast<int64_t>(0)));
    root.set("lite_only", JsonValue(true));

    if (const auto* cs = root.find("checksums"); cs && cs->is_object()) {
        JsonValue filtered = JsonValue::object();
        for (const auto& [k, v] : cs->as_object()) {
            if (k == "weights_delta.hmq") continue;
            filtered.set(k, v);
        }
        root.set("checksums", std::move(filtered));
    }

    write_json_atomic(mpath, root);
}

void install_staged_dir_atomically(
    const std::filesystem::path& staging_dir,
    const std::filesystem::path& final_dir
) {
    if (final_dir.has_parent_path()) {
        std::filesystem::create_directories(final_dir.parent_path());
    }
    std::error_code ec;
    if (!std::filesystem::exists(final_dir, ec)) {
        std::filesystem::rename(staging_dir, final_dir);
        return;
    }

    const std::filesystem::path backup =
        final_dir.parent_path() / (".hm_backup_" + final_dir.filename().string() + "_" + unique_temp_suffix());
    std::filesystem::rename(final_dir, backup);
    try {
        std::filesystem::rename(staging_dir, final_dir);
    } catch (...) {
        std::error_code restore_ec;
        std::filesystem::rename(backup, final_dir, restore_ec);
        throw;
    }
    std::filesystem::remove_all(backup, ec);
}

void upsert_model_in_config(
    const std::filesystem::path& config_path,
    const std::filesystem::path& models_dir,
    const std::string& model_id,
    const std::filesystem::path& installed_dir,
    bool lite_only
) {
    const auto resolved_cfg = config_path.empty() ? default_config_path() : expand_user_path(config_path);
    AppConfig cfg;
    std::error_code ec;
    if (std::filesystem::exists(resolved_cfg, ec)) {
        cfg = load_app_config(resolved_cfg);
    } else {
        cfg.models_dir = models_dir.empty() ? default_models_dir() : expand_user_path(models_dir);
        cfg.cache_dir = default_cache_dir();
    }

    const DiscoveredModel dm = inspect_hmq_dir(installed_dir);
    const bool is_bailing = (dm.model_type == "bailing_moe_v3");
    const bool is_dory2 = (dm.model_type == "dory2");
    const bool is_nemochonk = (dm.model_type == "nemochonk");

    ModelEntryConfig* existing = nullptr;
    for (auto& m : cfg.models) {
        if (m.id == model_id) {
            existing = &m;
            break;
        }
    }

    if (existing) {
        existing->path = installed_dir;
        if (is_bailing || is_dory2) {
            existing->enable_lite = false;
            existing->mtp3_enabled = false;
        } else if (is_nemochonk) {
            existing->enable_lite = false;
            existing->mtp3_enabled = true;
            if (!existing->mtp_k.has_value()) existing->mtp_k = 2;
            if (!existing->has_kv_quant) {
                existing->kv_quant = "q8_0";
                existing->has_kv_quant = true;
            }
        } else if (lite_only && ends_with(model_id, "-lite")) {
            existing->enable_lite = false;
        }
    } else {
        ModelEntryConfig entry;
        entry.id = model_id;
        entry.path = installed_dir;
        entry.is_default = cfg.models.empty();
        if (is_bailing) {
            entry.enable_lite = false;
            entry.mtp3_enabled = false;
            entry.max_seq_len = 131072;
        } else if (is_dory2) {
            entry.enable_lite = false;
            entry.mtp3_enabled = false;
            entry.num_loops = 2;
            entry.max_loops = 4;
            entry.recurrent_kv_cache_mode = "per_loop";
            entry.kv_quant = "q8_0";
            entry.has_kv_quant = true;
            entry.effort_scales_loops = true;
            entry.loop_draft = true;
            entry.draft_loops = 1;
            entry.loop_draft_k = 3;
            entry.max_seq_len = 262144;
            entry.cache_dir = cfg.cache_dir.parent_path() / "kv_l2_dory2_4b_q8";
        } else if (is_nemochonk) {
            entry.enable_lite = false;
            entry.mtp3_enabled = true;
            entry.mtp_k = 2;
            entry.kv_quant = "q8_0";
            entry.has_kv_quant = true;
            entry.max_slots = 4;
            entry.max_seq_len = 262144;
            entry.kv_pool_pages = 4096;
            entry.gdn_anchors = 8;
            entry.max_l2_bytes = 32ULL * 1024 * 1024 * 1024;
            entry.cache_dir = cfg.cache_dir.parent_path() / "kv_l2_nemochonk_nano_q8";
        } else {
            entry.enable_lite = !(lite_only && ends_with(model_id, "-lite"));
            entry.mtp3_enabled = true;
        }
        cfg.models.push_back(std::move(entry));
    }

    save_app_config(cfg, resolved_cfg);
}

std::string derive_model_id(
    const PullOptions& opts,
    const std::optional<BuiltinModelAlias>& alias,
    const std::filesystem::path& staged_hmq_dir,
    bool effective_lite_only
) {
    if (!opts.alias_id.empty()) {
        return opts.alias_id;
    }
    if (alias.has_value() && !alias->default_model_id.empty()) {
        std::string id = alias->default_model_id;
        if (effective_lite_only && !ends_with(id, "-lite")) {
            id += "-lite";
        }
        return id;
    }

    const DiscoveredModel dm = inspect_hmq_dir(staged_hmq_dir);
    if (dm.valid && !dm.id.empty()) {
        std::string id = dm.id;
        if (effective_lite_only && !ends_with(id, "-lite")) {
            id += "-lite";
        }
        return id;
    }

    // Fallback: derive from repo basename or directory name.
    std::string base = opts.source;
    while (!base.empty() && base.back() == '/') base.pop_back();
    const size_t slash = base.rfind('/');
    if (slash != std::string::npos) {
        base = base.substr(slash + 1);
    }
    std::string id = sanitize_dir_or_id(to_lower_ascii(base));
    if (effective_lite_only && !ends_with(id, "-lite")) {
        id += "-lite";
    }
    return id;
}

bool dir_has_safetensors(const std::filesystem::path& dir) {
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        if (ends_with(ent.path().filename().string(), ".safetensors")) {
            return true;
        }
    }
    return false;
}

PullResult pull_from_local_dir(
    const PullOptions& opts,
    const std::filesystem::path& src_dir,
    const std::filesystem::path& models_dir,
    bool effective_lite_only
) {
    PullResult res;
    std::error_code ec;
    if (!std::filesystem::exists(src_dir, ec) || !std::filesystem::is_directory(src_dir, ec)) {
        res.message = "Local source directory does not exist: " + src_dir.string();
        return res;
    }

    std::filesystem::create_directories(models_dir, ec);
    if (ec) {
        res.message = "Failed to create models_dir " + models_dir.string() + ": " + ec.message();
        return res;
    }

    const std::filesystem::path staging_dir =
        models_dir / (".hm_pull_stage_" + unique_temp_suffix());
    DirCleanupGuard stage_guard{staging_dir};
    std::filesystem::create_directories(staging_dir);

    const bool is_hmq = std::filesystem::exists(src_dir / "manifest.json", ec);
    const bool has_model_cfg = std::filesystem::exists(src_dir / "config.json", ec) ||
                               std::filesystem::exists(src_dir / "params.json", ec);
    const bool is_safetensors = !is_hmq && has_model_cfg && dir_has_safetensors(src_dir);

    if (!is_hmq && !is_safetensors) {
        res.message = "Local directory is neither an HMQ checkpoint (missing manifest.json) "
                      "nor a safetensors checkpoint (missing config.json/params.json or *.safetensors): " +
                      src_dir.string();
        return res;
    }

    try {
        if (is_hmq) {
            std::filesystem::copy_file(src_dir / "manifest.json", staging_dir / "manifest.json",
                                       std::filesystem::copy_options::overwrite_existing);
            for (const char* wf : kChecksumCandidateFiles) {
                if (effective_lite_only && std::string_view(wf) == "weights_delta.hmq") {
                    continue;
                }
                const auto src_f = src_dir / wf;
                if (std::filesystem::exists(src_f, ec)) {
                    std::filesystem::copy_file(src_f, staging_dir / wf,
                                               std::filesystem::copy_options::overwrite_existing);
                }
            }
            for (const char* aux : kAuxCheckpointFiles) {
                const auto src_f = src_dir / aux;
                if (std::filesystem::exists(src_f, ec)) {
                    std::filesystem::copy_file(src_f, staging_dir / aux,
                                               std::filesystem::copy_options::overwrite_existing);
                }
            }

            if (opts.verify_checksums) {
                ChecksumReport cr = verify_hmq_checksums(staging_dir, effective_lite_only);
                if (!cr.ok) {
                    std::ostringstream oss;
                    oss << "Checksum verification failed for " << src_dir.string() << ":";
                    for (const auto& e : cr.errors) oss << " " << e << ";";
                    res.message = oss.str();
                    return res;
                }
            }

            if (effective_lite_only) {
                mark_manifest_lite_only(staging_dir);
            }
            if (!manifest_has_checksums(staging_dir)) {
                add_checksums_to_manifest(staging_dir);
            }
        } else {
            ConvertOptions copts;
            copts.src_dir = src_dir;
            copts.dst_dir = staging_dir;
            copts.verbose = false;
            if (detect_source_model_type_from_dir(copts.src_dir) == "nemochonk") {
                copts.mode = QuantMode::Dory5b6b;
                copts.cpu_embed = true;
            }
            convert_checkpoint(copts);
            add_checksums_to_manifest(staging_dir);
            if (opts.verify_checksums) {
                ChecksumReport cr = verify_hmq_checksums(staging_dir, false);
                if (!cr.ok) {
                    std::ostringstream oss;
                    oss << "Post-conversion checksum verification failed:";
                    for (const auto& e : cr.errors) oss << " " << e << ";";
                    res.message = oss.str();
                    return res;
                }
            }
        }

        const std::string model_id = derive_model_id(opts, std::nullopt, staging_dir, effective_lite_only);
        const std::filesystem::path final_dir = models_dir / sanitize_dir_or_id(model_id);
        install_staged_dir_atomically(staging_dir, final_dir);
        stage_guard.disarm();

        if (opts.register_in_config) {
            upsert_model_in_config(opts.config_path, models_dir, model_id, final_dir, effective_lite_only);
        }

        res.ok = true;
        res.model_id = model_id;
        res.installed_dir = final_dir;
        res.message = "Installed model '" + model_id + "' to " + final_dir.string() +
                      (effective_lite_only ? " (lite-only)" : "");
        return res;
    } catch (const std::exception& e) {
        res.message = std::string("Local model import failed: ") + e.what();
        return res;
    }
}

PullResult pull_from_hf_repo(
    const PullOptions& opts,
    const std::string& repo_id,
    const std::optional<BuiltinModelAlias>& alias,
    const std::filesystem::path& models_dir,
    bool effective_lite_only
) {
    PullResult res;
    if (!is_valid_hf_repo_id(repo_id)) {
        res.message = "Invalid Hugging Face repository ID (expected 'org/repo'): " + repo_id;
        return res;
    }

    std::string endpoint;
    try {
        endpoint = resolve_hf_endpoint();
    } catch (const std::exception& e) {
        res.message = e.what();
        return res;
    }
    const std::string token = resolve_hf_token(opts.hf_token);

    std::vector<HfTreeFile> tree_files;
    std::string err;
    if (!fetch_hf_tree(endpoint, repo_id, token, tree_files, err)) {
        res.message = err;
        return res;
    }
    if (tree_files.empty()) {
        res.message = "Hugging Face repository has no downloadable files: " + repo_id;
        return res;
    }

    std::set<std::string> tree_set;
    bool has_manifest = false;
    bool has_config = false;
    bool has_safetensors = false;
    for (const auto& tf : tree_files) {
        tree_set.insert(tf.path);
        if (tf.path == "manifest.json") has_manifest = true;
        if (tf.path == "config.json" || tf.path == "params.json") has_config = true;
        if (tf.path.find('/') == std::string::npos && ends_with(tf.path, ".safetensors")) {
            has_safetensors = true;
        }
    }

    if (!has_manifest && !(has_config && has_safetensors)) {
        res.message = "Repository '" + repo_id +
                      "' is neither an HMQ repository (missing manifest.json) "
                      "nor a safetensors checkpoint (missing config.json/params.json or *.safetensors)";
        return res;
    }

    std::error_code ec;
    std::filesystem::create_directories(models_dir, ec);
    if (ec) {
        res.message = "Failed to create models_dir " + models_dir.string() + ": " + ec.message();
        return res;
    }

    const std::filesystem::path staging_dir =
        models_dir / (".hm_pull_stage_" + unique_temp_suffix());
    DirCleanupGuard stage_guard{staging_dir};
    std::filesystem::create_directories(staging_dir);

    auto file_url = [&](const std::string& rel_path) {
        return endpoint + "/" + repo_id + "/resolve/main/" + url_encode_path(rel_path);
    };

    try {
        if (has_manifest) {
            // HMQ repository path: download manifest.json first, then required weights + aux files.
            if (!curl_download_file(file_url("manifest.json"), staging_dir / "manifest.json", token, err)) {
                res.message = err;
                return res;
            }

            std::vector<std::string> to_download;
            std::set<std::string> queued;
            auto enqueue_if_present = [&](const std::string& fname) {
                if (!is_safe_filename(fname)) return;
                if (effective_lite_only && fname == "weights_delta.hmq") return;
                if (tree_set.count(fname) && queued.insert(fname).second) {
                    to_download.push_back(fname);
                }
            };

            for (const char* wf : kChecksumCandidateFiles) {
                enqueue_if_present(wf);
            }
            for (const char* aux : kAuxCheckpointFiles) {
                enqueue_if_present(aux);
            }

            // Also include any file listed in manifest.json["checksums"] (except skipped delta).
            try {
                JsonValue mjson = JsonValue::parse(read_text_file(staging_dir / "manifest.json"));
                if (const auto* cs = mjson.find("checksums"); cs && cs->is_object()) {
                    for (const auto& [k, _] : cs->as_object()) {
                        enqueue_if_present(k);
                    }
                }
            } catch (const std::exception& e) {
                res.message = std::string("Invalid remote manifest.json: ") + e.what();
                return res;
            }

            for (const auto& fname : to_download) {
                log_info("model_pull", "Downloading " + repo_id + "/" + fname);
                if (!curl_download_file(file_url(fname), staging_dir / fname, token, err)) {
                    res.message = err;
                    return res;
                }
            }

            if (opts.verify_checksums) {
                ChecksumReport cr = verify_hmq_checksums(staging_dir, effective_lite_only);
                if (!cr.ok) {
                    std::ostringstream oss;
                    oss << "BLAKE3 checksum verification failed for " << repo_id << ":";
                    for (const auto& e : cr.errors) oss << " " << e << ";";
                    res.message = oss.str();
                    return res;
                }
            }

            if (effective_lite_only) {
                mark_manifest_lite_only(staging_dir);
            }
            if (!manifest_has_checksums(staging_dir)) {
                add_checksums_to_manifest(staging_dir);
            }
        } else {
            // Safetensors / MLX-4b repository path: download to temp dir -> convert -> checksum -> cleanup raw.
            const std::filesystem::path raw_dir =
                models_dir / (".hm_pull_raw_" + unique_temp_suffix());
            DirCleanupGuard raw_guard{raw_dir};
            std::filesystem::create_directories(raw_dir);

            std::vector<std::string> to_download;
            std::set<std::string> queued;
            auto enqueue = [&](const std::string& fname) {
                if (queued.insert(fname).second) to_download.push_back(fname);
            };

            for (const auto& tf : tree_files) {
                if (tf.path.find('/') != std::string::npos) continue;
                if (!is_safe_filename(tf.path)) continue;
                if (ends_with(tf.path, ".safetensors") ||
                    tf.path == "model.safetensors.index.json" ||
                    tf.path == "consolidated.safetensors.index.json" ||
                    is_aux_file_name(tf.path)) {
                    enqueue(tf.path);
                }
            }

            for (const auto& fname : to_download) {
                log_info("model_pull", "Downloading " + repo_id + "/" + fname);
                if (!curl_download_file(file_url(fname), raw_dir / fname, token, err)) {
                    res.message = err;
                    return res;
                }
            }

            ConvertOptions copts;
            copts.src_dir = raw_dir;
            copts.dst_dir = staging_dir;
            copts.verbose = false;
            if (detect_source_model_type_from_dir(copts.src_dir) == "nemochonk") {
                copts.mode = QuantMode::Dory5b6b;
                copts.cpu_embed = true;
            }
            convert_checkpoint(copts);
            add_checksums_to_manifest(staging_dir);

            if (opts.verify_checksums) {
                ChecksumReport cr = verify_hmq_checksums(staging_dir, false);
                if (!cr.ok) {
                    std::ostringstream oss;
                    oss << "Post-conversion checksum verification failed for " << repo_id << ":";
                    for (const auto& e : cr.errors) oss << " " << e << ";";
                    res.message = oss.str();
                    return res;
                }
            }
            // raw_guard cleans up temp safetensors automatically on scope exit.
        }

        const std::string model_id = derive_model_id(opts, alias, staging_dir, effective_lite_only);
        const std::filesystem::path final_dir = models_dir / sanitize_dir_or_id(model_id);
        install_staged_dir_atomically(staging_dir, final_dir);
        stage_guard.disarm();

        if (opts.register_in_config) {
            upsert_model_in_config(opts.config_path, models_dir, model_id, final_dir, effective_lite_only);
        }

        res.ok = true;
        res.model_id = model_id;
        res.installed_dir = final_dir;
        res.message = "Pulled '" + repo_id + "' as '" + model_id + "' -> " + final_dir.string() +
                      (effective_lite_only ? " (lite-only)" : "");
        return res;
    } catch (const std::exception& e) {
        res.message = std::string("Pull failed for '") + repo_id + "': " + e.what();
        return res;
    }
}

} // namespace

std::string compute_file_blake3_hex(const std::filesystem::path& path) {
    const auto resolved = expand_user_path(path);
    int fd = ::open(resolved.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error(
            "Cannot open file for BLAKE3 hashing: " + resolved.string() +
            " (" + std::strerror(errno) + ")"
        );
    }
#ifdef __APPLE__
    // Avoid polluting macOS Unified Buffer Cache while hashing multi-GB model files.
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif

    Blake3Hasher hasher;
    std::vector<uint8_t> buf(kBlake3ChunkBytes);
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n > 0) {
            hasher.update(buf.data(), static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR) continue;
            const int saved_errno = errno;
            ::close(fd);
            throw std::runtime_error(
                "Error reading file for BLAKE3 hashing: " + resolved.string() +
                " (" + std::strerror(saved_errno) + ")"
            );
        }
    }
    ::close(fd);
    return hasher.finalize().to_hex();
}

void add_checksums_to_manifest(const std::filesystem::path& hmq_dir) {
    const auto dir = expand_user_path(hmq_dir);
    const auto manifest_path = dir / "manifest.json";
    JsonValue root = JsonValue::parse(read_text_file(manifest_path));
    if (!root.is_object()) {
        throw std::runtime_error("manifest.json root must be a JSON object: " + manifest_path.string());
    }

    JsonValue checksums = JsonValue::object();
    std::error_code ec;
    for (const char* fname : kChecksumCandidateFiles) {
        const auto fp = dir / fname;
        if (!std::filesystem::exists(fp, ec) || !std::filesystem::is_regular_file(fp, ec)) {
            continue;
        }
        const uint64_t bytes = std::filesystem::file_size(fp, ec);
        if (ec) {
            throw std::runtime_error("Failed to stat file for checksum: " + fp.string());
        }
        const std::string hex = compute_file_blake3_hex(fp);
        JsonValue entry = JsonValue::object();
        entry.set("blake3", JsonValue(hex));
        entry.set("bytes", JsonValue(static_cast<int64_t>(bytes)));
        checksums.set(fname, std::move(entry));
    }
    for (const char* aux_cs : {"tekken.json", "params.json"}) {
        const auto fp = dir / aux_cs;
        if (!std::filesystem::exists(fp, ec) || !std::filesystem::is_regular_file(fp, ec)) {
            continue;
        }
        const uint64_t bytes = std::filesystem::file_size(fp, ec);
        if (ec) {
            throw std::runtime_error("Failed to stat file for checksum: " + fp.string());
        }
        const std::string hex = compute_file_blake3_hex(fp);
        JsonValue entry = JsonValue::object();
        entry.set("blake3", JsonValue(hex));
        entry.set("bytes", JsonValue(static_cast<int64_t>(bytes)));
        checksums.set(aux_cs, std::move(entry));
    }

    root.set("checksums", std::move(checksums));
    write_json_atomic(manifest_path, root);
}

ChecksumReport verify_hmq_checksums(const std::filesystem::path& hmq_dir) {
    return verify_hmq_checksums(hmq_dir, false);
}

ChecksumReport verify_hmq_checksums(
    const std::filesystem::path& hmq_dir,
    bool allow_missing_delta
) {
    ChecksumReport report;
    const auto dir = expand_user_path(hmq_dir);
    const auto manifest_path = dir / "manifest.json";

    std::error_code ec;
    if (!std::filesystem::exists(manifest_path, ec)) {
        report.errors.push_back("manifest.json not found in " + dir.string());
        return report;
    }

    JsonValue root;
    try {
        root = JsonValue::parse(read_text_file(manifest_path));
    } catch (const std::exception& e) {
        report.errors.push_back(std::string("Failed to parse manifest.json: ") + e.what());
        return report;
    }
    if (!root.is_object()) {
        report.errors.push_back("manifest.json root is not a JSON object");
        return report;
    }

    const bool manifest_lite_only = [&]() {
        const auto* lo = root.find("lite_only");
        return lo && lo->is_bool() && lo->as_bool();
    }();
    const bool skip_missing_delta = allow_missing_delta || manifest_lite_only;

    if (const auto* cs = root.find("checksums"); cs && !cs->is_null()) {
        if (!cs->is_object()) {
            report.errors.push_back("manifest.json 'checksums' field must be a JSON object");
            return report;
        }
        if (!cs->as_object().empty()) {
            for (const auto& [fname, entry] : cs->as_object()) {
                if (!is_safe_filename(fname)) {
                    report.errors.push_back("Unsafe filename in checksums: " + fname);
                    continue;
                }
                const auto fp = dir / fname;
                if (skip_missing_delta && fname == "weights_delta.hmq" && !std::filesystem::exists(fp, ec)) {
                    continue;
                }
                if (!entry.is_object()) {
                    report.errors.push_back("Checksum entry for '" + fname + "' must be an object");
                    continue;
                }
                const auto* b3 = entry.find("blake3");
                if (!b3 || !b3->is_string()) {
                    report.errors.push_back("Checksum entry for '" + fname + "' missing string 'blake3'");
                    continue;
                }
                Hash256 expected_hash;
                if (!Hash256::from_hex(b3->as_string(), expected_hash)) {
                    report.errors.push_back("Invalid BLAKE3 hex digest for '" + fname + "'");
                    continue;
                }
                if (!std::filesystem::exists(fp, ec)) {
                    report.errors.push_back("Missing file: " + fname);
                    continue;
                }
                const uint64_t actual_bytes = std::filesystem::file_size(fp, ec);
                if (ec) {
                    report.errors.push_back("Cannot stat file '" + fname + "': " + ec.message());
                    continue;
                }
                if (const auto* eb = entry.find("bytes"); eb && !eb->is_null()) {
                    if (!eb->is_int() || eb->as_int() < 0) {
                        report.errors.push_back("Invalid byte size in checksum entry for '" + fname + "'");
                        continue;
                    }
                    const uint64_t expected_bytes = static_cast<uint64_t>(eb->as_int());
                    if (actual_bytes != expected_bytes) {
                        report.errors.push_back(
                            "Size mismatch for " + fname + ": got " + std::to_string(actual_bytes) +
                            ", expected " + std::to_string(expected_bytes)
                        );
                        continue;
                    }
                }
                try {
                    const std::string actual_hex = compute_file_blake3_hex(fp);
                    if (actual_hex != expected_hash.to_hex()) {
                        report.errors.push_back(
                            "BLAKE3 mismatch for " + fname + ": got " + actual_hex +
                            ", expected " + expected_hash.to_hex()
                        );
                        continue;
                    }
                } catch (const std::exception& e) {
                    report.errors.push_back(std::string("Failed hashing ") + fname + ": " + e.what());
                    continue;
                }
                ++report.verified_files;
            }
            report.ok = report.errors.empty() && (report.verified_files > 0);
            if (report.errors.empty() && report.verified_files == 0) {
                report.errors.push_back("No files verified from checksums table");
            }
            return report;
        }
    }

    // Fallback when manifest.json has no recorded checksums: verify existence & exact byte sizes.
    try {
        const HmqManifest m = HmqManifest::load_from_file(manifest_path);
        auto check_size = [&](const std::string& fname, uint64_t expected) {
            if (expected == 0) return;
            const auto fp = dir / fname;
            if (!std::filesystem::exists(fp, ec)) {
                report.errors.push_back("Missing file: " + fname);
                return;
            }
            const uint64_t actual = std::filesystem::file_size(fp, ec);
            if (ec || actual != expected) {
                report.errors.push_back(
                    "Size mismatch for " + fname + ": got " + std::to_string(actual) +
                    ", expected " + std::to_string(expected)
                );
                return;
            }
            ++report.verified_files;
        };

        if (m.format_version == kHmqFormatVersionV2) {
            check_size("weights_base.hmq", m.weights_file_bytes);
            if (!(skip_missing_delta && !std::filesystem::exists(dir / "weights_delta.hmq", ec))) {
                check_size("weights_delta.hmq", m.delta_file_bytes);
            }
        } else {
            check_size("weights.hmq", m.weights_file_bytes);
        }
        check_size("ple.bin", m.ple_file_bytes);
        check_size("vision.hmq", m.vision_file_bytes);
        check_size("embed.bin", m.embed_file_bytes);
    } catch (const std::exception& e) {
        report.errors.push_back(std::string("Invalid HMQ manifest: ") + e.what());
        return report;
    }

    report.ok = report.errors.empty() && (report.verified_files > 0);
    return report;
}

const std::vector<BuiltinModelAlias>& builtin_model_aliases() {
    static const std::vector<BuiltinModelAlias> kAliases = {
        {
            "edge0",
            "thepiratelab/Edge0-8B-A1B-HMQ",
            "edge0-8b-a1b",
            false,
            "Edge0-8B-A1B (Pre-packed HMQ v1 4-bit + BLAKE3, 4.17 GiB)"
        },
        {
            "edge0-8b",
            "thepiratelab/Edge0-8B-A1B-HMQ",
            "edge0-8b-a1b",
            false,
            "Edge0-8B-A1B (Pre-packed HMQ v1 4-bit + BLAKE3, 4.17 GiB)"
        },
        {
            "edge0-8b-a1b",
            "thepiratelab/Edge0-8B-A1B-HMQ",
            "edge0-8b-a1b",
            false,
            "Edge0-8B-A1B (Pre-packed HMQ v1 4-bit + BLAKE3, 4.17 GiB)"
        },
        {
            "qwen4",
            "thepiratelab/Qwen4-35B-A3B-HMQ-v2",
            "qwen4-35b-a3b",
            false,
            "Qwen4-35B-A3B (Pre-packed Progressive HMQ v2 6b/8b + BLAKE3, 67.6 GiB)"
        },
        {
            "qwen4-35b",
            "thepiratelab/Qwen4-35B-A3B-HMQ-v2",
            "qwen4-35b-a3b",
            false,
            "Qwen4-35B-A3B (Pre-packed Progressive HMQ v2 6b/8b + BLAKE3, 67.6 GiB)"
        },
        {
            "qwen4-35b-a3b",
            "thepiratelab/Qwen4-35B-A3B-HMQ-v2",
            "qwen4-35b-a3b",
            false,
            "Qwen4-35B-A3B (Pre-packed Progressive HMQ v2 6b/8b + BLAKE3, 67.6 GiB)"
        },
        {
            "qwen4-lite",
            "thepiratelab/Qwen4-35B-A3B-HMQ-v2",
            "qwen4-35b-a3b-lite",
            true,
            "Qwen4-35B-A3B Lite (Pre-packed HMQ v2 --lite-only, skips 8.6 GiB delta)"
        },
        {
            "qwen4-35b-a3b-lite",
            "thepiratelab/Qwen4-35B-A3B-HMQ-v2",
            "qwen4-35b-a3b-lite",
            true,
            "Qwen4-35B-A3B Lite (Pre-packed HMQ v2 --lite-only, skips 8.6 GiB delta)"
        },
        {
            "qwen4-3b",
            "thepiratelab/Qwen4-35B-A3B-HMQ-3b",
            "qwen4-35b-a3b-3b",
            false,
            "Qwen4-35B-A3B 3b Low-RAM (RHT-64 Lloyd-Max 3-bit + 4b PLE + CPU embed, 15.6 GiB GPU / 26.7 GiB disk)"
        },
        {
            "qwen4-35b-a3b-3b",
            "thepiratelab/Qwen4-35B-A3B-HMQ-3b",
            "qwen4-35b-a3b-3b",
            false,
            "Qwen4-35B-A3B 3b Low-RAM (RHT-64 Lloyd-Max 3-bit + 4b PLE + CPU embed, 15.6 GiB GPU / 26.7 GiB disk)"
        },
        {
            "dory2",
            "thepiratelab/Dory2.0-4B-HMQ",
            "dory2-4b",
            false,
            "Dory2.0-4B (Calibrated HMQ ABI v2 5b6b + RHT-128 LM5 + BLAKE3, 3.36 GiB)"
        },
        {
            "dory2-4b",
            "thepiratelab/Dory2.0-4B-HMQ",
            "dory2-4b",
            false,
            "Dory2.0-4B (Calibrated HMQ ABI v2 5b6b + RHT-128 LM5 + BLAKE3, 3.36 GiB)"
        },
        {
            "dory2-5b6b",
            "thepiratelab/Dory2.0-4B-HMQ",
            "dory2-4b",
            false,
            "Dory2.0-4B (Calibrated HMQ ABI v2 5b6b + RHT-128 LM5 + BLAKE3, 3.36 GiB)"
        },
        {
            "nemochonk",
            "thepiratelab/NemoChonk-Nano-95B-A7B-HMQ",
            "nemochonk-nano",
            false,
            "Mistral 5 Nano NemoChonk-95B-A7B (Calibrated 5b6b MXFP4 + 32L GDP + 8L DSA + MTP + Pixtral Vision, 49.1 GiB GPU)"
        },
        {
            "nemochonk-nano",
            "thepiratelab/NemoChonk-Nano-95B-A7B-HMQ",
            "nemochonk-nano",
            false,
            "Mistral 5 Nano NemoChonk-95B-A7B (Calibrated 5b6b MXFP4 + 32L GDP + 8L DSA + MTP + Pixtral Vision, 49.1 GiB GPU)"
        },
        {
            "nemochonk-5b6b",
            "thepiratelab/NemoChonk-Nano-95B-A7B-HMQ",
            "nemochonk-nano",
            false,
            "Mistral 5 Nano NemoChonk-95B-A7B (Calibrated 5b6b MXFP4 + 32L GDP + 8L DSA + MTP + Pixtral Vision, 49.1 GiB GPU)"
        },
    };
    return kAliases;
}

std::optional<BuiltinModelAlias> resolve_builtin_alias(std::string_view name) {
    const std::string lower = to_lower_ascii(name);
    for (const auto& entry : builtin_model_aliases()) {
        if (entry.alias == lower) {
            return entry;
        }
    }
    return std::nullopt;
}

bool is_path_strictly_inside(
    const std::filesystem::path& child,
    const std::filesystem::path& parent
) {
    std::error_code ec;
    auto c = std::filesystem::weakly_canonical(expand_user_path(child), ec);
    if (ec || c.empty()) return false;
    auto p = std::filesystem::weakly_canonical(expand_user_path(parent), ec);
    if (ec || p.empty()) return false;

    auto strip_trailing_slash = [](std::filesystem::path x) {
        x = x.lexically_normal();
        while (x.has_relative_path() && x.filename().empty()) {
            x = x.parent_path();
        }
        return x;
    };
    c = strip_trailing_slash(std::move(c));
    p = strip_trailing_slash(std::move(p));
    if (c == p) return false;

    auto pit = p.begin();
    auto cit = c.begin();
    for (; pit != p.end(); ++pit, ++cit) {
        if (cit == c.end() || *pit != *cit) return false;
    }
    return cit != c.end();
}

PullResult pull_model(const PullOptions& opts) {
    PullResult res;
    if (opts.source.empty()) {
        res.message = "Pull source cannot be empty (pass a built-in alias, 'org/repo', or local directory)";
        return res;
    }

    const std::filesystem::path models_dir =
        opts.models_dir.empty() ? default_models_dir() : expand_user_path(opts.models_dir);

    // 1. Check built-in alias first (unless source explicitly looks like an existing local path).
    if (!looks_like_local_path(opts.source)) {
        if (auto alias = resolve_builtin_alias(opts.source)) {
            const bool effective_lite = opts.lite_only || alias->default_lite_only;
            return pull_from_hf_repo(opts, alias->hf_repo, alias, models_dir, effective_lite);
        }
    }

    // 2. Local directory import.
    if (looks_like_local_path(opts.source)) {
        const auto local_dir = expand_user_path(opts.source);
        return pull_from_local_dir(opts, local_dir, models_dir, opts.lite_only);
    }

    // 3. Explicit Hugging Face "org/repo".
    if (opts.source.find('/') != std::string::npos) {
        return pull_from_hf_repo(opts, opts.source, std::nullopt, models_dir, opts.lite_only);
    }

    res.message = "Unknown model alias or path: '" + opts.source +
                  "' (use a built-in alias like 'edge0' or 'qwen4', a Hugging Face 'org/repo', or a local directory path)";
    return res;
}

bool remove_model(
    const std::string& id_or_name,
    const std::filesystem::path& config_path,
    bool delete_files,
    std::string& out_msg
) {
    return remove_model(id_or_name, config_path, delete_files, false, out_msg);
}

bool remove_model(
    const std::string& id_or_name,
    const std::filesystem::path& config_path,
    bool delete_files,
    bool allow_outside_models_dir,
    std::string& out_msg
) {
    out_msg.clear();
    if (id_or_name.empty()) {
        out_msg = "Model ID or name cannot be empty";
        return false;
    }

    const auto resolved_cfg = config_path.empty() ? default_config_path() : expand_user_path(config_path);
    std::error_code ec;
    if (!std::filesystem::exists(resolved_cfg, ec)) {
        out_msg = "Config file not found: " + resolved_cfg.string();
        return false;
    }

    AppConfig cfg;
    try {
        cfg = load_app_config(resolved_cfg);
    } catch (const std::exception& e) {
        out_msg = std::string("Failed to load config: ") + e.what();
        return false;
    }

    auto it = std::find_if(cfg.models.begin(), cfg.models.end(), [&](const ModelEntryConfig& m) {
        if (m.id == id_or_name) return true;
        if (!m.lite_id.empty() && m.lite_id == id_or_name) return true;
        if (!m.path.empty() && m.path.filename().string() == id_or_name) return true;
        return false;
    });
    if (it == cfg.models.end()) {
        out_msg = "Model not found in config: " + id_or_name;
        return false;
    }

    const std::string matched_id = it->id;
    const std::filesystem::path target_path = expand_user_path(it->path);
    const bool was_default = it->is_default;
    const std::filesystem::path models_root =
        cfg.models_dir.empty() ? default_models_dir() : expand_user_path(cfg.models_dir);

    if (delete_files) {
        const bool inside_models = is_path_strictly_inside(target_path, models_root);
        if (!inside_models && !allow_outside_models_dir) {
            out_msg = "Refusing to delete directory outside models_dir (" + models_root.string() + "): " +
                      target_path.string() +
                      " (pass --force / explicit confirmation, or omit --delete-files to only unregister)";
            return false;
        }
        // Extra guard against catastrophic deletion even if explicitly confirmed.
        auto canon_target = std::filesystem::weakly_canonical(target_path, ec);
        if (canon_target.empty() || canon_target == "/" || canon_target == expand_user_path("~")) {
            out_msg = "Refusing to delete unsafe path: " + target_path.string();
            return false;
        }
        if (std::filesystem::exists(target_path, ec) || std::filesystem::is_symlink(target_path, ec)) {
            std::filesystem::remove_all(target_path, ec);
            if (ec) {
                out_msg = "Failed to delete model directory " + target_path.string() + ": " + ec.message();
                return false;
            }
        }
    }

    cfg.models.erase(it);
    if (was_default && !cfg.models.empty()) {
        bool any_default = false;
        for (const auto& m : cfg.models) {
            if (m.is_default) {
                any_default = true;
                break;
            }
        }
        if (!any_default) {
            cfg.models.front().is_default = true;
        }
    }

    try {
        save_app_config(cfg, resolved_cfg);
    } catch (const std::exception& e) {
        out_msg = std::string("Failed to save updated config: ") + e.what();
        return false;
    }

    if (delete_files) {
        out_msg = "Removed model '" + matched_id + "' from config and deleted " + target_path.string();
    } else {
        out_msg = "Unregistered model '" + matched_id + "' from config (files kept at " + target_path.string() + ")";
    }
    return true;
}

} // namespace hm
