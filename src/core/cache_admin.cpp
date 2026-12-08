#include "hm/cache_admin.hpp"
#include "hm/json.hpp"
#include "hm/version.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>

namespace hm {
namespace {

// Must stay bit-exact with L2IndexHeader in src/core/prefix_cache.cpp (lines 38-40, 84-96).
inline constexpr char kL2IndexMagic[8] = {'H', 'M', 'L', '2', 'I', 'D', 'X', '1'};
inline constexpr uint32_t kL2FormatVersion = 1;

struct L2IndexHeaderDisk {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t kv_page_bytes;
    uint64_t next_tick;
    uint32_t next_segment_id;
    uint32_t num_segments;
    uint64_t num_kv_entries;
    uint64_t num_anchor_entries;
    uint64_t num_image_entries;
};
static_assert(sizeof(L2IndexHeaderDisk) == 64);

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

bool is_tmp_filename(std::string_view name) {
    return name.starts_with(".tmp_") || name.ends_with(".tmp");
}

void scan_directory_tree(
    const std::filesystem::path& dir,
    uint64_t& out_bytes,
    uint64_t& out_files
) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return;
    }
    auto it = std::filesystem::recursive_directory_iterator(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    if (ec) return;
    for (auto end = std::filesystem::recursive_directory_iterator(); it != end; it.increment(ec)) {
        if (ec) {
            ec.clear();
            continue;
        }
        std::error_code fec;
        if (it->is_regular_file(fec) && !fec) {
            const uint64_t sz = it->file_size(fec);
            if (!fec) {
                out_bytes += sz;
                ++out_files;
            }
        }
    }
}

bool read_exact_fd(int fd, void* dst, size_t len) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::pread(fd, p + got, len - got, static_cast<off_t>(got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool remove_file_counting(
    const std::filesystem::path& p,
    uint64_t& bytes_freed,
    uint64_t& files_removed,
    uint64_t& errors
) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || ec) return false;
    uint64_t sz = 0;
    if (std::filesystem::is_regular_file(p, ec) && !ec) {
        sz = std::filesystem::file_size(p, ec);
        if (ec) sz = 0;
    }
    ec.clear();
    if (std::filesystem::remove(p, ec) && !ec) {
        bytes_freed += sz;
        ++files_removed;
        return true;
    }
    if (ec) ++errors;
    return false;
}

void remove_tree_counting(
    const std::filesystem::path& root,
    uint64_t& bytes_freed,
    uint64_t& files_removed,
    uint64_t& errors
) {
    std::error_code ec;
    if (!std::filesystem::exists(root, ec) || ec) return;
    if (!std::filesystem::is_directory(root, ec) || ec) {
        remove_file_counting(root, bytes_freed, files_removed, errors);
        return;
    }

    std::vector<std::filesystem::path> files;
    std::vector<std::filesystem::path> dirs;
    auto it = std::filesystem::recursive_directory_iterator(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    if (!ec) {
        for (auto end = std::filesystem::recursive_directory_iterator(); it != end; it.increment(ec)) {
            if (ec) {
                ec.clear();
                continue;
            }
            std::error_code fec;
            if (it->is_directory(fec) && !fec) {
                dirs.push_back(it->path());
            } else {
                files.push_back(it->path());
            }
        }
    }

    for (const auto& f : files) {
        remove_file_counting(f, bytes_freed, files_removed, errors);
    }
    // Remove deepest subdirectories first, then root.
    std::sort(dirs.begin(), dirs.end(), [](const auto& a, const auto& b) {
        return a.native().size() > b.native().size();
    });
    for (const auto& d : dirs) {
        ec.clear();
        std::filesystem::remove(d, ec);
        if (ec) ++errors;
    }
    ec.clear();
    std::filesystem::remove(root, ec);
    if (ec) ++errors;
}

void remove_tmp_files_in_dir(
    const std::filesystem::path& dir,
    uint64_t& bytes_freed,
    uint64_t& files_removed,
    uint64_t& errors
) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) return;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!ent.is_regular_file(fec) || fec) continue;
        const std::string name = ent.path().filename().string();
        if (is_tmp_filename(name)) {
            remove_file_counting(ent.path(), bytes_freed, files_removed, errors);
        }
    }
}

std::string format_duration_hms(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) seconds = 0.0;
    const uint64_t total = static_cast<uint64_t>(seconds);
    const uint64_t days = total / 86400;
    const uint64_t hours = (total % 86400) / 3600;
    const uint64_t mins = (total % 3600) / 60;
    const uint64_t secs = total % 60;

    char buf[64];
    if (days > 0) {
        std::snprintf(buf, sizeof(buf), "%llud %02lluh %02llum %02llus",
                      static_cast<unsigned long long>(days),
                      static_cast<unsigned long long>(hours),
                      static_cast<unsigned long long>(mins),
                      static_cast<unsigned long long>(secs));
    } else if (hours > 0) {
        std::snprintf(buf, sizeof(buf), "%lluh %02llum %02llus",
                      static_cast<unsigned long long>(hours),
                      static_cast<unsigned long long>(mins),
                      static_cast<unsigned long long>(secs));
    } else if (mins > 0) {
        std::snprintf(buf, sizeof(buf), "%llum %02llus",
                      static_cast<unsigned long long>(mins),
                      static_cast<unsigned long long>(secs));
    } else {
        std::snprintf(buf, sizeof(buf), "%llus", static_cast<unsigned long long>(secs));
    }
    return buf;
}

std::string format_count_compact(uint64_t n) {
    char buf[32];
    if (n >= 1000000000ULL) {
        std::snprintf(buf, sizeof(buf), "%.2fB", static_cast<double>(n) / 1e9);
    } else if (n >= 1000000ULL) {
        std::snprintf(buf, sizeof(buf), "%.2fM", static_cast<double>(n) / 1e6);
    } else if (n >= 1000ULL) {
        std::snprintf(buf, sizeof(buf), "%.1fk", static_cast<double>(n) / 1e3);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(n));
    }
    return buf;
}

std::string format_bar(double ratio, int width) {
    if (!std::isfinite(ratio)) ratio = 0.0;
    ratio = std::clamp(ratio, 0.0, 1.0);
    const int filled = static_cast<int>(std::lround(ratio * static_cast<double>(width)));
    std::string out;
    out.reserve(static_cast<size_t>(width) + 2);
    out.push_back('[');
    for (int i = 0; i < width; ++i) {
        out.push_back(i < filled ? '#' : '-');
    }
    out.push_back(']');
    return out;
}

double json_double(const JsonValue& obj, std::string_view key, double fallback = 0.0) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return fallback;
    return v->as_double();
}

int64_t json_int(const JsonValue& obj, std::string_view key, int64_t fallback = 0) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return fallback;
    return v->as_int();
}

bool json_bool(const JsonValue& obj, std::string_view key, bool fallback = false) {
    const auto* v = obj.find(key);
    if (!v || !v->is_bool()) return fallback;
    return v->as_bool();
}

std::string json_str(const JsonValue& obj, std::string_view key, std::string fallback = {}) {
    const auto* v = obj.find(key);
    if (!v || !v->is_string()) return fallback;
    return v->as_string();
}

std::string format_pad_right(const std::string& s, size_t width) {
    if (s.size() >= width) return s;
    return s + std::string(width - s.size(), ' ');
}

std::string format_pad_left(const std::string& s, size_t width) {
    if (s.size() >= width) return s;
    return std::string(width - s.size(), ' ') + s;
}

// ANSI color helpers
inline constexpr const char* kReset  = "\x1b[0m";
inline constexpr const char* kBold   = "\x1b[1m";
inline constexpr const char* kDim    = "\x1b[2m";
inline constexpr const char* kRed    = "\x1b[31m";
inline constexpr const char* kGreen  = "\x1b[32m";
inline constexpr const char* kYellow = "\x1b[33m";
inline constexpr const char* kCyan   = "\x1b[36m";
inline constexpr const char* kWhite  = "\x1b[97m";

} // namespace

std::string format_bytes_human(uint64_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double val = static_cast<double>(bytes);
    size_t u = 0;
    while (val >= 1024.0 && u + 1 < std::size(kUnits)) {
        val /= 1024.0;
        ++u;
    }
    char buf[32];
    if (u == 0) {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    } else if (val >= 100.0) {
        std::snprintf(buf, sizeof(buf), "%.1f %s", val, kUnits[u]);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f %s", val, kUnits[u]);
    }
    return buf;
}

std::vector<ModelCacheTarget> resolve_cache_targets(const AppConfig& app) {
    std::vector<ModelCacheTarget> targets;
    const auto base = app.cache_dir.empty() ? default_cache_dir() : expand_user_path(app.cache_dir);

    if (app.models.empty()) {
        ModelCacheTarget t;
        t.model_id = "default";
        t.cache_dir = base;
        t.max_l2_bytes = app.max_l2_bytes;
        t.enabled = app.enable_prefix_cache;
        targets.push_back(std::move(t));
        return targets;
    }

    targets.reserve(app.models.size());
    for (const auto& entry : app.models) {
        ModelCacheTarget t;
        t.model_id = entry.id;
        if (!entry.cache_dir.empty()) {
            t.cache_dir = expand_user_path(entry.cache_dir);
        } else {
            t.cache_dir = base / sanitize_id_for_path(entry.id);
        }
        t.max_l2_bytes = (entry.max_l2_bytes > 0) ? entry.max_l2_bytes : app.max_l2_bytes;
        t.enabled = entry.enable_prefix_cache.value_or(app.enable_prefix_cache);
        targets.push_back(std::move(t));
    }
    return targets;
}

CacheDirStats inspect_l2_cache_dir(const std::filesystem::path& dir) {
    CacheDirStats st;
    st.path = expand_user_path(dir);

    std::error_code ec;
    if (!std::filesystem::exists(st.path, ec) || ec || !std::filesystem::is_directory(st.path, ec) || ec) {
        st.exists = false;
        return st;
    }
    st.exists = true;

    // 1. Probe advisory lock (.heavymetal.lock) via non-blocking flock(LOCK_EX | LOCK_NB).
    //    Never create the lock file during inspection; immediately unlock if acquired.
    const auto lock_path = st.path / ".heavymetal.lock";
    if (std::filesystem::exists(lock_path, ec) && !ec) {
        int fd = ::open(lock_path.c_str(), O_RDWR);
        if (fd < 0) {
            fd = ::open(lock_path.c_str(), O_RDONLY);
        }
        if (fd >= 0) {
            if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
                (void)::flock(fd, LOCK_UN);
                st.locked_by_active_process = false;
                st.lock_holder_pid = -1;
            } else if (errno == EWOULDBLOCK || errno == EAGAIN) {
                st.locked_by_active_process = true;
                char pid_buf[64]{};
                ssize_t nr = ::pread(fd, pid_buf, sizeof(pid_buf) - 1, 0);
                if (nr > 0) {
                    pid_buf[nr] = '\0';
                    char* endp = nullptr;
                    long parsed = std::strtol(pid_buf, &endp, 10);
                    if (endp != pid_buf && parsed > 0 && parsed <= std::numeric_limits<int>::max()) {
                        st.lock_holder_pid = static_cast<int>(parsed);
                    }
                }
            }
            ::close(fd);
        }
    }

    // 2. Tally on-disk bytes & file counts across segments/, anchors/, images/, and root metadata.
    ec.clear();
    for (const auto& ent : std::filesystem::directory_iterator(st.path, ec)) {
        if (ec) break;
        std::error_code fec;
        if (ent.is_regular_file(fec) && !fec) {
            const uint64_t sz = ent.file_size(fec);
            if (!fec) st.total_bytes += sz;
        } else if (ent.is_directory(fec) && !fec) {
            const std::string name = ent.path().filename().string();
            if (name == "segments") {
                scan_directory_tree(ent.path(), st.segment_bytes, st.segment_files);
                st.total_bytes += st.segment_bytes;
            } else if (name == "anchors") {
                scan_directory_tree(ent.path(), st.anchor_bytes, st.anchor_files);
                st.total_bytes += st.anchor_bytes;
            } else if (name == "images") {
                scan_directory_tree(ent.path(), st.image_bytes, st.image_files);
                st.total_bytes += st.image_bytes;
            } else {
                uint64_t other_bytes = 0;
                uint64_t other_files = 0;
                scan_directory_tree(ent.path(), other_bytes, other_files);
                st.total_bytes += other_bytes;
            }
        }
    }

    // 3. Parse 64-byte L2IndexHeader from index.bin if present and valid.
    const auto idx_path = st.path / "index.bin";
    ec.clear();
    if (std::filesystem::exists(idx_path, ec) && !ec && std::filesystem::is_regular_file(idx_path, ec) && !ec) {
        const uint64_t idx_sz = std::filesystem::file_size(idx_path, ec);
        if (!ec && idx_sz >= sizeof(L2IndexHeaderDisk)) {
            int fd = ::open(idx_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                L2IndexHeaderDisk hdr{};
                if (read_exact_fd(fd, &hdr, sizeof(hdr))) {
                    if (std::memcmp(hdr.magic, kL2IndexMagic, sizeof(kL2IndexMagic)) == 0 &&
                        hdr.version == kL2FormatVersion) {
                        st.has_valid_index = true;
                        st.kv_page_bytes = hdr.kv_page_bytes;
                        st.indexed_segments = hdr.num_segments;
                        st.indexed_pages = hdr.num_kv_entries;
                        st.indexed_anchors = hdr.num_anchor_entries;
                        st.indexed_images = hdr.num_image_entries;
                    }
                }
                ::close(fd);
            }
        }
    }

    return st;
}

ClearCacheResult clear_l2_cache_dir(const std::filesystem::path& dir, bool force) {
    ClearCacheResult res;
    const auto resolved = expand_user_path(dir);
    const CacheDirStats st = inspect_l2_cache_dir(resolved);

    if (!st.exists) {
        res.ok = true;
        res.refused_locked = false;
        res.bytes_freed = 0;
        res.message = "Cache directory does not exist: " + resolved.string();
        return res;
    }

    if (st.locked_by_active_process && !force) {
        res.ok = false;
        res.refused_locked = true;
        res.bytes_freed = 0;
        res.message = "Refusing to clear " + resolved.string() +
                      ": locked by active HeavyMetal process" +
                      (st.lock_holder_pid > 0 ? (" (pid " + std::to_string(st.lock_holder_pid) + ")") : "") +
                      ". Stop the server first or pass --force.";
        return res;
    }

    uint64_t bytes_freed = 0;
    uint64_t files_removed = 0;
    uint64_t errors = 0;

    remove_tree_counting(resolved / "segments", bytes_freed, files_removed, errors);
    remove_tree_counting(resolved / "anchors", bytes_freed, files_removed, errors);
    remove_tree_counting(resolved / "images", bytes_freed, files_removed, errors);
    remove_file_counting(resolved / "index.bin", bytes_freed, files_removed, errors);
    remove_file_counting(resolved / "meta.json", bytes_freed, files_removed, errors);
    remove_tmp_files_in_dir(resolved, bytes_freed, files_removed, errors);

    res.bytes_freed = bytes_freed;
    res.refused_locked = false;
    res.ok = (errors == 0);
    if (res.ok) {
        res.message = "Cleared L2 cache " + resolved.string() + " (freed " +
                      format_bytes_human(bytes_freed) + ", " + std::to_string(files_removed) + " file(s))";
    } else {
        res.message = "Partially cleared L2 cache " + resolved.string() + " (freed " +
                      format_bytes_human(bytes_freed) + ", " + std::to_string(errors) + " error(s))";
    }
    return res;
}

PruneCacheResult prune_l2_cache_dir(
    const std::filesystem::path& dir,
    uint64_t target_max_bytes,
    bool force
) {
    PruneCacheResult res;
    const auto resolved = expand_user_path(dir);
    const CacheDirStats st = inspect_l2_cache_dir(resolved);

    if (!st.exists) {
        res.ok = true;
        res.message = "Cache directory does not exist: " + resolved.string();
        return res;
    }

    if (st.locked_by_active_process && !force) {
        res.ok = false;
        res.refused_locked = true;
        res.message = "Refusing to prune " + resolved.string() +
                      ": locked by active HeavyMetal process" +
                      (st.lock_holder_pid > 0 ? (" (pid " + std::to_string(st.lock_holder_pid) + ")") : "") +
                      ". Stop the server first or pass --force.";
        return res;
    }

    uint64_t bytes_freed = 0;
    uint64_t files_removed = 0;
    uint64_t errors = 0;

    // 1. Always clean up stale temporary files left over from interrupted writes.
    remove_tmp_files_in_dir(resolved, bytes_freed, files_removed, errors);
    remove_tmp_files_in_dir(resolved / "segments", bytes_freed, files_removed, errors);
    remove_tmp_files_in_dir(resolved / "anchors", bytes_freed, files_removed, errors);
    remove_tmp_files_in_dir(resolved / "images", bytes_freed, files_removed, errors);

    // 2. If target_max_bytes > 0, evict oldest data files until remaining size <= target_max_bytes.
    bool evicted_data = false;
    if (target_max_bytes > 0) {
        struct EntryInfo {
            std::filesystem::file_time_type mtime;
            uint64_t size = 0;
            std::filesystem::path path;
        };
        std::vector<EntryInfo> entries;
        uint64_t total_data = 0;

        for (const char* sub : {"segments", "anchors", "images"}) {
            const auto subdir = resolved / sub;
            std::error_code ec;
            if (!std::filesystem::exists(subdir, ec) || !std::filesystem::is_directory(subdir, ec)) continue;
            for (const auto& ent : std::filesystem::directory_iterator(subdir, ec)) {
                if (ec) break;
                std::error_code fec;
                if (!ent.is_regular_file(fec) || fec) continue;
                const uint64_t sz = ent.file_size(fec);
                if (fec) continue;
                const auto mt = ent.last_write_time(fec);
                if (fec) continue;
                entries.push_back(EntryInfo{mt, sz, ent.path()});
                total_data += sz;
            }
        }

        if (total_data > target_max_bytes) {
            std::sort(entries.begin(), entries.end(), [](const EntryInfo& a, const EntryInfo& b) {
                if (a.mtime != b.mtime) return a.mtime < b.mtime;
                return a.path < b.path;
            });
            for (const auto& e : entries) {
                if (total_data <= target_max_bytes) break;
                if (remove_file_counting(e.path, bytes_freed, files_removed, errors)) {
                    total_data = (total_data >= e.size) ? (total_data - e.size) : 0;
                    evicted_data = true;
                }
            }
        }
    }

    // Invalidate index.bin & meta.json when data files were pruned so PrefixCache
    // cleanly rebuilds the index from the surviving segments/anchors/images on next load.
    if (evicted_data) {
        remove_file_counting(resolved / "index.bin", bytes_freed, files_removed, errors);
        remove_file_counting(resolved / "meta.json", bytes_freed, files_removed, errors);
    }

    res.bytes_freed = bytes_freed;
    res.files_removed = files_removed;
    res.ok = (errors == 0);
    if (res.ok) {
        res.message = "Pruned L2 cache " + resolved.string() + " (freed " +
                      format_bytes_human(bytes_freed) + ", removed " +
                      std::to_string(files_removed) + " file(s))";
    } else {
        res.message = "Partially pruned L2 cache " + resolved.string() + " (freed " +
                      format_bytes_human(bytes_freed) + ", " + std::to_string(errors) + " error(s))";
    }
    return res;
}

std::string format_cache_stats_table(const AppConfig& app) {
    const auto targets = resolve_cache_targets(app);

    struct Row {
        std::string model;
        std::string size;
        std::string budget;
        std::string pages;
        std::string anchors;
        std::string images;
        std::string segs;
        std::string status;
        std::string path;
    };

    std::vector<Row> rows;
    rows.reserve(targets.size());

    std::set<std::filesystem::path> seen_paths;
    uint64_t total_bytes = 0;
    uint64_t total_pages = 0;
    uint64_t total_anchors = 0;
    uint64_t total_images = 0;
    uint64_t total_segs = 0;
    size_t locked_count = 0;

    for (const auto& t : targets) {
        const CacheDirStats st = inspect_l2_cache_dir(t.cache_dir);
        std::error_code ec;
        auto norm = std::filesystem::weakly_canonical(st.path, ec);
        if (ec) norm = st.path.lexically_normal();

        if (seen_paths.insert(norm).second) {
            total_bytes += st.total_bytes;
            total_pages += st.indexed_pages;
            total_anchors += st.indexed_anchors;
            total_images += st.indexed_images;
            total_segs += st.segment_files;
            if (st.locked_by_active_process) ++locked_count;
        }

        std::string status;
        if (st.locked_by_active_process) {
            status = "LOCKED";
            if (st.lock_holder_pid > 0) {
                status += " (pid " + std::to_string(st.lock_holder_pid) + ")";
            }
        } else if (!st.exists) {
            status = t.enabled ? "ABSENT" : "DISABLED";
        } else if (st.total_bytes == 0) {
            status = t.enabled ? "EMPTY" : "DISABLED";
        } else {
            status = t.enabled ? "READY" : "READY (off)";
        }

        Row r;
        r.model = t.model_id;
        r.size = format_bytes_human(st.total_bytes);
        r.budget = t.max_l2_bytes > 0 ? format_bytes_human(t.max_l2_bytes) : "-";
        r.pages = st.has_valid_index ? std::to_string(st.indexed_pages) : "-";
        r.anchors = st.has_valid_index ? std::to_string(st.indexed_anchors) : std::to_string(st.anchor_files);
        r.images = st.has_valid_index ? std::to_string(st.indexed_images) : std::to_string(st.image_files);
        r.segs = std::to_string(st.segment_files);
        r.status = std::move(status);
        r.path = st.path.string();
        rows.push_back(std::move(r));
    }

    size_t w_model = 5;
    size_t w_size = 4;
    size_t w_budget = 6;
    size_t w_pages = 5;
    size_t w_anchors = 7;
    size_t w_images = 6;
    size_t w_segs = 4;
    size_t w_status = 6;

    for (const auto& r : rows) {
        w_model = std::max(w_model, r.model.size());
        w_size = std::max(w_size, r.size.size());
        w_budget = std::max(w_budget, r.budget.size());
        w_pages = std::max(w_pages, r.pages.size());
        w_anchors = std::max(w_anchors, r.anchors.size());
        w_images = std::max(w_images, r.images.size());
        w_segs = std::max(w_segs, r.segs.size());
        w_status = std::max(w_status, r.status.size());
    }

    const std::string total_size_s = format_bytes_human(total_bytes);
    const std::string total_pages_s = std::to_string(total_pages);
    const std::string total_anchors_s = std::to_string(total_anchors);
    const std::string total_images_s = std::to_string(total_images);
    const std::string total_segs_s = std::to_string(total_segs);
    w_size = std::max(w_size, total_size_s.size());
    w_pages = std::max(w_pages, total_pages_s.size());
    w_anchors = std::max(w_anchors, total_anchors_s.size());
    w_images = std::max(w_images, total_images_s.size());
    w_segs = std::max(w_segs, total_segs_s.size());

    std::ostringstream oss;
    oss << "HeavyMetal L2 Prefix Cache Summary\n";
    oss << "  " << format_pad_right("MODEL", w_model)
        << "  " << format_pad_left("SIZE", w_size)
        << "  " << format_pad_left("BUDGET", w_budget)
        << "  " << format_pad_left("PAGES", w_pages)
        << "  " << format_pad_left("ANCHORS", w_anchors)
        << "  " << format_pad_left("IMAGES", w_images)
        << "  " << format_pad_left("SEGS", w_segs)
        << "  " << format_pad_right("STATUS", w_status)
        << "  PATH\n";

    oss << "  " << std::string(w_model, '-')
        << "  " << std::string(w_size, '-')
        << "  " << std::string(w_budget, '-')
        << "  " << std::string(w_pages, '-')
        << "  " << std::string(w_anchors, '-')
        << "  " << std::string(w_images, '-')
        << "  " << std::string(w_segs, '-')
        << "  " << std::string(w_status, '-')
        << "  ----\n";

    for (const auto& r : rows) {
        oss << "  " << format_pad_right(r.model, w_model)
            << "  " << format_pad_left(r.size, w_size)
            << "  " << format_pad_left(r.budget, w_budget)
            << "  " << format_pad_left(r.pages, w_pages)
            << "  " << format_pad_left(r.anchors, w_anchors)
            << "  " << format_pad_left(r.images, w_images)
            << "  " << format_pad_left(r.segs, w_segs)
            << "  " << format_pad_right(r.status, w_status)
            << "  " << r.path << "\n";
    }

    oss << "  " << std::string(w_model, '-')
        << "  " << std::string(w_size, '-')
        << "  " << std::string(w_budget, '-')
        << "  " << std::string(w_pages, '-')
        << "  " << std::string(w_anchors, '-')
        << "  " << std::string(w_images, '-')
        << "  " << std::string(w_segs, '-')
        << "  " << std::string(w_status, '-')
        << "  ----\n";

    oss << "  " << format_pad_right("TOTAL", w_model)
        << "  " << format_pad_left(total_size_s, w_size)
        << "  " << format_pad_left("-", w_budget)
        << "  " << format_pad_left(total_pages_s, w_pages)
        << "  " << format_pad_left(total_anchors_s, w_anchors)
        << "  " << format_pad_left(total_images_s, w_images)
        << "  " << format_pad_left(total_segs_s, w_segs)
        << "  " << format_pad_right(
               locked_count > 0 ? (std::to_string(locked_count) + " locked") : "unlocked", w_status)
        << "  " << seen_paths.size() << " dir(s)\n";

    return oss.str();
}

std::string render_top_frame(
    const AppConfig& app,
    const LocalHttpResult& health,
    const LocalHttpResult& metrics
) {
    const std::string endpoint = "http://" + app.host + ":" + std::to_string(app.port);
    const std::string rule(78, '-');

    const bool health_ok = health.connected && health.status_code == 200;
    const bool metrics_ok = metrics.connected && metrics.status_code == 200;

    JsonValue hj;
    bool hj_valid = false;
    if (health_ok && !health.body.empty()) {
        try {
            hj = JsonValue::parse(health.body);
            hj_valid = hj.is_object();
        } catch (...) {
            hj_valid = false;
        }
    }

    JsonValue mj;
    bool mj_valid = false;
    if (metrics_ok && !metrics.body.empty()) {
        try {
            mj = JsonValue::parse(metrics.body);
            mj_valid = mj.is_object();
        } catch (...) {
            mj_valid = false;
        }
    }

    const std::string version = hj_valid ? json_str(hj, "version", std::string(kVersion)) : std::string(kVersion);
    const bool engine_loaded = mj_valid ? json_bool(mj, "engine_loaded", false)
                                        : (hj_valid && json_bool(hj, "engine_loaded", false));

    int64_t health_active_slots = 0;
    int64_t health_queued = 0;
    if (hj_valid) {
        if (const auto* models = hj.find("models"); models && models->is_array()) {
            for (const auto& mo : models->as_array()) {
                if (!mo.is_object()) continue;
                health_active_slots += std::max<int64_t>(0, json_int(mo, "active_slots", 0));
                health_queued += std::max<int64_t>(0, json_int(mo, "queued", 0));
            }
        }
    }

    const int64_t active_slots = mj_valid ? json_int(mj, "active_slots", 0) : health_active_slots;
    const int64_t queued = mj_valid ? json_int(mj, "queued", 0) : health_queued;
    const uint64_t gpu_bytes = static_cast<uint64_t>(std::max<int64_t>(
        0, mj_valid ? json_int(mj, "gpu_allocated_bytes", 0)
                    : (hj_valid ? json_int(hj, "gpu_allocated_bytes", 0) : 0)));
    const uint64_t rss_bytes = static_cast<uint64_t>(std::max<int64_t>(
        0, mj_valid ? json_int(mj, "rss_bytes", 0)
                    : (hj_valid ? json_int(hj, "rss_bytes", 0) : 0)));
    const double tok_s = mj_valid ? std::max(0.0, json_double(mj, "tok_s", 0.0)) : 0.0;
    const double prefill_tok_s = mj_valid ? std::max(0.0, json_double(mj, "prefill_tok_s", 0.0)) : 0.0;
    const double cache_hit = mj_valid ? std::clamp(json_double(mj, "prefix_cache_hit_rate", 0.0), 0.0, 1.0) : 0.0;
    const double mtp_accept = mj_valid ? std::clamp(json_double(mj, "mtp_accept_rate", 0.0), 0.0, 1.0) : 0.0;
    const double uptime_sec = mj_valid ? std::max(0.0, json_double(mj, "uptime_sec", 0.0)) : 0.0;
    const uint64_t l1_pages = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "l1_pages_used", 0) : 0));
    const uint64_t l2_bytes = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "l2_bytes", 0) : 0));
    const uint64_t total_reqs = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "total_requests", 0) : 0));
    const uint64_t prompt_toks = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "total_prompt_tokens", 0) : 0));
    const uint64_t comp_toks = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "total_completion_tokens", 0) : 0));
    const uint64_t err_4xx = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "http_errors_4xx", 0) : 0));
    const uint64_t err_5xx = static_cast<uint64_t>(std::max<int64_t>(0, mj_valid ? json_int(mj, "http_errors_5xx", 0) : 0));

    // Determine high-level status badge
    const char* state_color = kRed;
    const char* state_label = "OFFLINE";
    if (health_ok) {
        if (active_slots > 0) {
            state_color = kYellow;
            state_label = "GENERATING";
        } else if (engine_loaded) {
            state_color = kGreen;
            state_label = "LOADED";
        } else {
            state_color = kCyan;
            state_label = "IDLE";
        }
    }

    std::ostringstream oss;
    oss << std::fixed;

    // Header
    oss << kBold << kWhite << "HeavyMetal v" << version << kReset
        << "  " << state_color << kBold << "[" << state_label << "]" << kReset
        << "  " << kDim << endpoint << kReset;
    if (health_ok && mj_valid) {
        oss << "  " << kDim << "up " << format_duration_hms(uptime_sec) << kReset;
    }
    oss << "\n" << kDim << rule << kReset << "\n";

    if (!health_ok) {
        oss << "\n  " << kRed << kBold << "Server Unreachable" << kReset << "  ";
        if (!health.connected) {
            oss << (health.error.empty() ? "Connection refused" : health.error);
        } else {
            oss << "HTTP " << health.status_code;
        }
        oss << "\n  " << kDim << "Start daemon: hm service start   or   hm serve" << kReset << "\n\n";
    } else {
        // Memory & Slots block
        char line_buf[256];
        const std::string gpu_str = format_bytes_human(gpu_bytes);
        const std::string rss_str = format_bytes_human(rss_bytes);

        oss << kBold << "MEMORY & RUNTIME" << kReset << "\n";
        if (app.max_loaded_memory_bytes > 0) {
            const double ratio = static_cast<double>(gpu_bytes) /
                                 static_cast<double>(app.max_loaded_memory_bytes);
            const char* bar_color = ratio > 0.90 ? kRed : (ratio > 0.70 ? kYellow : kGreen);
            oss << "  GPU RAM   : " << bar_color << format_bar(ratio, 16) << kReset
                << " " << kBold << std::setw(10) << std::left << gpu_str << kReset
                << " / " << format_bytes_human(app.max_loaded_memory_bytes)
                << "    RSS: " << kBold << rss_str << kReset << "\n";
        } else {
            oss << "  GPU RAM   : " << kBold << std::setw(12) << std::left << gpu_str << kReset
                << "    Process RSS : " << kBold << rss_str << kReset << "\n";
        }

        if (mj_valid) {
            oss << "  Slots     : "
                << (active_slots > 0 ? kYellow : kWhite) << kBold << active_slots << " active" << kReset
                << "  |  " << queued << " queued"
                << "    Requests: " << kBold << format_count_compact(total_reqs) << kReset
                << " (" << format_count_compact(prompt_toks) << " in / "
                << format_count_compact(comp_toks) << " out)";
            if (err_4xx > 0 || err_5xx > 0) {
                oss << "  " << kRed << "err:" << err_4xx << "/" << err_5xx << kReset;
            }
            oss << "\n";
            if (hj_valid) {
                if (const auto* pw = hj.find("power"); pw && pw->is_object()) {
                    const bool on_bat = json_bool(*pw, "on_battery", false);
                    const bool has_bat = json_bool(*pw, "has_battery", false);
                    const int64_t bat_pct = json_int(*pw, "battery_percent", -1);
                    const bool lpm = json_bool(*pw, "low_power_mode", false);
                    const std::string th = json_str(*pw, "thermal_state", "nominal");
                    const bool sleep_lock = json_bool(*pw, "sleep_assertion_active", false);
                    const char* th_col = (th == "critical" || th == "serious") ? kRed
                                         : (th == "fair" ? kYellow : kGreen);
                    oss << "  Power     : " << (on_bat ? kYellow : kGreen) << kBold
                        << (on_bat ? "Battery" : "AC") << kReset;
                    if (has_bat && bat_pct >= 0) {
                        oss << " (" << bat_pct << "%)";
                    }
                    oss << "  |  Thermal: " << th_col << kBold << th << kReset;
                    if (lpm) oss << "  |  " << kYellow << "LowPower" << kReset;
                    if (sleep_lock) oss << "  |  " << kCyan << "SleepGuard" << kReset;
                    if (const auto* pol = hj.find("effective_policy"); pol && pol->is_object()) {
                        if (json_bool(*pol, "prefer_eco_model", false)) {
                            oss << "  |  " << kYellow << "EcoRoute" << kReset;
                        }
                    }
                    oss << "\n";
                }
            }
            oss << "\n";

            // Throughput & Cache block
            oss << kBold << "THROUGHPUT & CACHE" << kReset << "\n";
            std::snprintf(line_buf, sizeof(line_buf),
                          "  Decode    : %s%8.1f tok/s%s        Prefill     : %s%8.1f tok/s%s\n",
                          tok_s > 0.0 ? kGreen : kDim, tok_s, kReset,
                          prefill_tok_s > 0.0 ? kCyan : kDim, prefill_tok_s, kReset);
            oss << line_buf;

            std::snprintf(line_buf, sizeof(line_buf),
                          "  PrefixHit : %s %5.1f%%    L1: %llu pages   L2: %s\n",
                          format_bar(cache_hit, 12).c_str(),
                          cache_hit * 100.0,
                          static_cast<unsigned long long>(l1_pages),
                          format_bytes_human(l2_bytes).c_str());
            oss << line_buf;

            std::snprintf(line_buf, sizeof(line_buf),
                          "  MTP3 Acc  : %s %5.1f%%\n\n",
                          format_bar(mtp_accept, 12).c_str(),
                          mtp_accept * 100.0);
            oss << line_buf;
        } else {
            oss << "  " << kYellow << "Metrics unavailable" << kReset << " (";
            if (!metrics.connected) {
                oss << (metrics.error.empty() ? "not connected" : metrics.error);
            } else {
                oss << "HTTP " << metrics.status_code;
            }
            oss << ")\n\n";
        }
    }

    // Per-model status table
    oss << kBold << "MODELS" << kReset << "\n";
    oss << kDim
        << "  " << format_pad_right("MODEL", 24)
        << " " << format_pad_right("ARCH", 15)
        << " " << format_pad_right("STATE", 10)
        << " " << format_pad_left("SLOTS", 5)
        << " " << format_pad_left("QUEUE", 5)
        << "  IDLE / TIMEOUT" << kReset << "\n";

    bool printed_any_model = false;
    if (hj_valid) {
        if (const auto* models = hj.find("models"); models && models->is_array() && !models->as_array().empty()) {
            printed_any_model = true;
            for (const auto& mo : models->as_array()) {
                if (!mo.is_object()) continue;
                const std::string id = json_str(mo, "id", "unknown");
                const std::string arch = json_str(mo, "arch", "-");
                const bool loaded = json_bool(mo, "loaded", false);
                const int64_t m_slots = json_int(mo, "active_slots", 0);
                const int64_t m_queued = json_int(mo, "queued", 0);
                const double m_idle = std::max(0.0, json_double(mo, "idle_seconds", 0.0));
                const int64_t m_timeout = json_int(mo, "idle_timeout_sec", 0);

                const char* m_color = kDim;
                std::string m_state = "IDLE";
                if (m_slots > 0) {
                    m_color = kYellow;
                    m_state = "ACTIVE";
                } else if (loaded) {
                    m_color = kGreen;
                    m_state = "LOADED";
                }

                std::string idle_col = "-";
                if (loaded) {
                    if (m_timeout > 0) {
                        idle_col = format_duration_hms(m_idle) + " / " +
                                   format_duration_hms(static_cast<double>(m_timeout));
                    } else {
                        idle_col = format_duration_hms(m_idle) + " / pinned";
                    }
                }

                oss << "  " << format_pad_right(id, 24)
                    << " " << kDim << format_pad_right(arch, 15) << kReset
                    << " " << m_color << kBold << format_pad_right(m_state, 10) << kReset
                    << " " << format_pad_left(std::to_string(m_slots), 5)
                    << " " << format_pad_left(std::to_string(m_queued), 5)
                    << "  " << idle_col << "\n";
            }
        }
    }

    if (!printed_any_model) {
        if (!app.models.empty()) {
            for (const auto& m : app.models) {
                oss << "  " << format_pad_right(m.id, 24)
                    << " " << kDim << format_pad_right("-", 15) << kReset
                    << " " << kRed << format_pad_right("OFFLINE", 10) << kReset
                    << " " << format_pad_left("0", 5)
                    << " " << format_pad_left("0", 5)
                    << "  -\n";
            }
        } else {
            oss << "  " << kDim << "(no models reported)" << kReset << "\n";
        }
    }

    oss << kDim << rule << "\n"
        << "Ctrl-C to exit  |  hm wake <model>  |  hm unload  |  hm cache stats" << kReset << "\n";

    return oss.str();
}

} // namespace hm
