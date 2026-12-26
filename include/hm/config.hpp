#pragma once

#include "hm/logging.hpp"
#include "hm/power_monitor.hpp"
#include "hm/server_backend.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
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

    // Qwen4 / NemoChonk execution knobs
    bool mtp3_enabled = true;
    std::optional<uint32_t> mtp_k;                    // Optional MTP speculative draft depth [0..3] (NemoChonk default 2)
    uint32_t mtp3_draft_vocab_shortlist = 98304;
    bool fast_i8_prefill = false;

    // Dory 2.0 (Engine 7) & NemoChonk (Engine 8) execution knobs
    uint32_t num_loops = 2;                           // Default recurrent loops in [1, max_loops]
    uint32_t max_loops = 4;                           // Max allocated recurrent loops in [1, 4]
    std::string recurrent_kv_cache_mode = "per_loop"; // "per_loop" | "last_loop"
    std::string kv_quant = "bf16";                    // "bf16" | "q8_0" | "trellis4b" (NemoChonk)
    bool has_kv_quant = false;                        // True when kv_quant was explicitly set in config
    bool loop_draft = false;                          // Experimental self-speculative loop drafting
    uint32_t draft_loops = 1;                         // Draft loop count in [1, 3]
    uint32_t loop_draft_k = 3;                        // Speculative draft tokens per step in [1, 3]
    bool effort_scales_loops = false;                 // Optional policy: map reasoning_effort -> num_loops
    bool sparse_mlp_down = true;                      // Lossless transposed BF16 sparse MLP down_proj (M <= 4)
    bool int8_prefill = false;                        // Per-group-64 INT8 NAX prefill (false = lossless BF16 NAX)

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

// Check the effective credential after all environment and CLI overrides.
void validate_server_auth(const AppConfig& cfg);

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
uint64_t estimate_model_memory_bytes(const ServerEngineConfig& cfg, const ModelEntryConfig& entry);

// Build a stable cache namespace fingerprint (architecture + quant + format + file sizes + fast_i8).
// For Dory2, mixes content_blake3, converter_abi_version, quant_mode, kv_mode, kv_quant, max_loops,
// effective int8_prefill, sparse_mlp_down, and BLAKE3 hashes of tokenizer.json + chat_template.jinja
// (when model_dir is provided).
std::string compute_model_cache_fingerprint(
    const HmqManifest& manifest,
    bool fast_i8_prefill,
    std::string_view dory2_kv_mode = "per_loop",
    std::string_view dory2_kv_quant = "bf16",
    uint32_t dory2_max_loops = 4,
    const std::filesystem::path& model_dir = {},
    bool dory2_sparse_mlp_down = true
);

} // namespace hm
