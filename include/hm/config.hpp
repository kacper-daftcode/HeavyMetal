#pragma once

#include "hm/logging.hpp"
#include "hm/power_monitor.hpp"
#include "hm/server_backend.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace hm {

// Standard macOS / XDG paths (overridable via HM_* environment variables).
std::filesystem::path expand_user_path(const std::filesystem::path& p);
std::filesystem::path default_config_path();
std::filesystem::path default_models_dir();
std::filesystem::path default_cache_dir();
std::filesystem::path default_log_file();
std::filesystem::path default_plist_path();

struct ModelEntryConfig {
    std::string id;
    std::filesystem::path path;
    bool is_default = false;

    // Qwen4 Lite profile
    bool enable_lite = true;
    std::string lite_id;
    uint32_t lite_shortlist = 98304;
    uint32_t lite_topk = 8;

    // Runtime sizing (0 = auto-tuned for architecture & GPU working set)
    uint32_t max_slots = 0;
    uint32_t max_seq_len = 0;
    uint32_t prefill_chunk = 2048;
    uint32_t kv_pool_pages = 0;
    uint32_t gdn_anchors = 0;

    // Qwen4 execution knobs
    bool mtp3_enabled = true;
    uint32_t mtp3_draft_vocab_shortlist = 98304;
    bool fast_i8_prefill = false;

    // Per-model cache & lifecycle overrides
    std::optional<bool> enable_prefix_cache;
    std::filesystem::path cache_dir; // empty -> <app.cache_dir>/<sanitized_id>
    uint64_t max_l2_bytes = 0;       // 0 -> inherit app.max_l2_bytes
    int32_t idle_timeout_sec = -1;   // -1 -> inherit app.idle_timeout_sec
    std::optional<bool> start_idle;  // nullopt -> inherit app.start_idle
    bool warmup = true;
    std::filesystem::path decision_lora_path; // optional hot-swap Jev decision LoRA adapter
};

struct AppConfig {
    // HTTP server
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    uint32_t num_threads = 32;
    std::string api_key;
    std::string api_key_env;
    std::vector<std::string> cors_origins; // empty = CORS disabled (safe default for localhost daemon)
    bool strict_model_validation = true;
    bool allow_local_file_images = false;

    // Lifecycle & memory
    uint32_t idle_timeout_sec = 300;
    bool start_idle = true;
    uint64_t max_loaded_memory_bytes = 0; // 0 = auto (~80% of recommendedMaxWorkingSetSize)
    std::filesystem::path metallib_path;

    // Model search & L2 cache defaults
    std::filesystem::path models_dir;
    std::vector<std::filesystem::path> extra_model_dirs;
    bool enable_prefix_cache = true;
    std::filesystem::path cache_dir;
    uint64_t max_l2_bytes = 64ULL * 1024 * 1024 * 1024;

    // Logging
    LogConfig logging;

    // macOS Battery, Thermal & Sleep/Wake lifecycle policy
    PowerPolicyConfig power;

    // Registered models
    std::vector<ModelEntryConfig> models;
};

struct DiscoveredModel {
    std::string id;
    std::filesystem::path path;
    std::string model_type;
    uint32_t format_version = 1;
    std::string quant_mode;
    uint64_t weights_bytes = 0;
    uint64_t delta_bytes = 0;
    uint64_t ple_bytes = 0;
    uint64_t total_bytes = 0;
    bool valid = false;
    std::string error;
};

// Parse JSON config file with strict key & type validation.
AppConfig load_app_config(const std::filesystem::path& path);

// Apply HM_* environment variable overrides on top of loaded config.
void apply_env_overrides(AppConfig& cfg);

// Serialize AppConfig to pretty JSON and atomically write it to disk.
void save_app_config(const AppConfig& cfg, const std::filesystem::path& path);

// Inspect a single directory for a valid HMQ v1/v2 checkpoint.
DiscoveredModel inspect_hmq_dir(const std::filesystem::path& dir);

// Scan directories for HMQ v1/v2 model checkpoints (prefers v2 over v1 for same architecture/base).
std::vector<DiscoveredModel> discover_hmq_models(const std::vector<std::filesystem::path>& dirs);

// Build a hardware-tuned AppConfig from discovered HMQ models.
AppConfig generate_recommended_config(
    const std::vector<std::filesystem::path>& scan_dirs,
    uint64_t recommended_working_set_bytes
);

// Convert one ModelEntryConfig + AppConfig into a concrete ServerEngineConfig.
ServerEngineConfig resolve_model_engine_config(
    const AppConfig& app,
    const ModelEntryConfig& entry,
    uint64_t recommended_working_set_bytes
);

// Estimate peak unified memory footprint (weights + PLE + KV pool + recurrent buffers) for a model.
uint64_t estimate_model_memory_bytes(const ServerEngineConfig& cfg);

// Build a stable cache namespace fingerprint (architecture + quant + format + file sizes + fast_i8).
std::string compute_model_cache_fingerprint(
    const HmqManifest& manifest,
    bool fast_i8_prefill
);

} // namespace hm
