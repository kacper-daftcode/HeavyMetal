#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hm {

// Streaming BLAKE3-256 hex digest of a file (reads in 4 MiB chunks with F_NOCACHE on macOS).
// Throws std::runtime_error if the file cannot be opened or read.
std::string compute_file_blake3_hex(const std::filesystem::path& path);

// Verification outcome returned by verify_hmq_checksums().
struct ChecksumReport {
    bool ok = false;
    size_t verified_files = 0;
    std::vector<std::string> errors;
};

// Compute BLAKE3 checksums and byte sizes for weights.hmq / weights_base.hmq /
// weights_delta.hmq / ple.bin inside `hmq_dir` and store them under
// `manifest.json["checksums"]` (preserving all existing manifest keys atomically).
void add_checksums_to_manifest(const std::filesystem::path& hmq_dir);

// Verify every file recorded in `manifest.json["checksums"]` (or fall back to
// verifying file existence and expected byte sizes if checksums are not yet recorded).
ChecksumReport verify_hmq_checksums(const std::filesystem::path& hmq_dir);

// Overload allowing `weights_delta.hmq` to be absent when verifying an HMQ v2
// `--lite-only` checkpoint.
ChecksumReport verify_hmq_checksums(
    const std::filesystem::path& hmq_dir,
    bool allow_missing_delta
);

// Built-in shorthand model alias mapping (e.g. "edge0" -> HF repo).
struct BuiltinModelAlias {
    std::string alias;
    std::string hf_repo;
    std::string default_model_id;
    bool default_lite_only = false;
    std::string description;
};

// List of built-in shorthand aliases recognized by `hm pull`.
const std::vector<BuiltinModelAlias>& builtin_model_aliases();

// Resolve a built-in alias name (case-insensitive), or std::nullopt if not an alias.
std::optional<BuiltinModelAlias> resolve_builtin_alias(std::string_view name);

// Returns true iff `child` resolves strictly inside `parent` (component-wise, symlink-safe).
bool is_path_strictly_inside(
    const std::filesystem::path& child,
    const std::filesystem::path& parent
);

struct PullOptions {
    std::string source;                     // Built-in alias, HF "org/repo", or local directory path
    std::string alias_id;                   // Optional explicit model ID in config.json
    std::filesystem::path models_dir;       // Destination models directory (empty -> default_models_dir())
    std::filesystem::path config_path;      // Config file path (empty -> default_config_path())
    bool lite_only = false;                 // HMQ v2: skip weights_delta.hmq to save bandwidth & disk
    bool verify_checksums = true;           // Verify BLAKE3 checksums (or sizes) before installing
    bool register_in_config = true;         // Upsert model entry into config.json after install
    std::string hf_token;                   // Optional Hugging Face token (falls back to $HF_TOKEN)
};

struct PullResult {
    bool ok = false;
    std::string model_id;
    std::filesystem::path installed_dir;
    std::string message;
};

// Pull a model from Hugging Face (HMQ v1/v2 or MLX-4b/BF16 safetensors) or import from
// a local directory, verifying BLAKE3 checksums and registering it in config.json.
PullResult pull_model(const PullOptions& opts);

// Unregister a model from `config_path` and optionally delete its model directory.
// For safety, refuses to delete directories outside `models_dir` unless explicitly confirmed.
bool remove_model(
    const std::string& id_or_name,
    const std::filesystem::path& config_path,
    bool delete_files,
    std::string& out_msg
);

// Overload accepting explicit confirmation to delete a model directory outside `models_dir`.
bool remove_model(
    const std::string& id_or_name,
    const std::filesystem::path& config_path,
    bool delete_files,
    bool allow_outside_models_dir,
    std::string& out_msg
);

} // namespace hm
