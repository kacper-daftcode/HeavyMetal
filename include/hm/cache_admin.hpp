#pragma once

#include "hm/config.hpp"
#include "hm/service.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace hm {

// Summary of one L2 prefix cache directory on disk.
struct CacheDirStats {
    std::filesystem::path path;
    bool exists = false;
    bool locked_by_active_process = false;
    int lock_holder_pid = -1;

    uint64_t total_bytes = 0;
    uint64_t segment_bytes = 0;
    uint64_t anchor_bytes = 0;
    uint64_t image_bytes = 0;

    uint64_t segment_files = 0;
    uint64_t anchor_files = 0;
    uint64_t image_files = 0;

    uint64_t indexed_pages = 0;
    uint64_t indexed_anchors = 0;
    uint64_t indexed_images = 0;

    // Additional metadata populated when index.bin has a valid L2IndexHeader.
    bool has_valid_index = false;
    uint32_t indexed_segments = 0;
    uint64_t kv_page_bytes = 0;
};

struct ClearCacheResult {
    bool ok = false;
    bool refused_locked = false;
    uint64_t bytes_freed = 0;
    std::string message;
};

struct PruneCacheResult {
    bool ok = false;
    bool refused_locked = false;
    uint64_t bytes_freed = 0;
    uint64_t files_removed = 0;
    std::string message;
};

struct ModelCacheTarget {
    std::string model_id;
    std::filesystem::path cache_dir;
    uint64_t max_l2_bytes = 0;
    bool enabled = true;
};

// Resolve per-model L2 cache directories using the same rules as resolve_model_engine_config().
// When app.models is empty, returns a single "default" target pointing at app.cache_dir.
std::vector<ModelCacheTarget> resolve_cache_targets(const AppConfig& app);

// Human-readable binary byte formatter (B, KiB, MiB, GiB, TiB).
std::string format_bytes_human(uint64_t bytes);

// Inspect an L2 prefix cache directory:
// - Sums on-disk bytes and file counts across segments/, anchors/, images/, and metadata.
// - Probes .heavymetal.lock with non-blocking flock(LOCK_EX | LOCK_NB) (immediately unlocking)
//   to detect whether an active HeavyMetal server currently owns the directory.
// - Parses the 64-byte L2IndexHeader from index.bin when present and valid.
CacheDirStats inspect_l2_cache_dir(const std::filesystem::path& dir);

// Safely clear an L2 prefix cache directory (segments/, anchors/, images/, index.bin, meta.json).
// Refuses when locked by an active process unless force=true, and reports exact bytes freed.
ClearCacheResult clear_l2_cache_dir(const std::filesystem::path& dir, bool force = false);

// Prune stale temporary files (.tmp / .tmp_*) and, if target_max_bytes > 0, evict the oldest
// cached files (by mtime) until on-disk cache size fits within target_max_bytes.
// Refuses when locked by an active process unless force=true.
PruneCacheResult prune_l2_cache_dir(
    const std::filesystem::path& dir,
    uint64_t target_max_bytes = 0,
    bool force = false
);

// Render a human-readable per-model L2 cache summary table (sizes, pages, anchors, lock status).
std::string format_cache_stats_table(const AppConfig& app);

// Render a crisp ANSI terminal dashboard frame (GPU RAM, RSS, uptime, active slots,
// decode/prefill tok/s, prefix cache hit %, MTP3 accept %, per-model status table) for `hm top`.
std::string render_top_frame(
    const AppConfig& app,
    const LocalHttpResult& health,
    const LocalHttpResult& metrics
);

} // namespace hm
