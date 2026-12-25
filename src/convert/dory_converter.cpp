#include "hm/blake3.hpp"
#include "hm/converter.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/model_pull.hpp"
#include "hm/model_spec.hpp"
#include "hm/quant_spec.hpp"
#include "hm/safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace hm {
namespace {

constexpr uint32_t kDory2ConverterAbiV1 = 1u;
constexpr uint32_t kDory2ConverterAbiV2 = 2u;
constexpr uint64_t kCalibBinAlign = 64u;

bool is_valid_lower_hex64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

uint64_t require_calib_u64(const JsonValue& v, const char* field) {
    if (!v.is_int() || v.as_int() < 0) {
        throw std::runtime_error(std::string("calib_manifest.json field '") + field + "' must be a non-negative integer");
    }
    return static_cast<uint64_t>(v.as_int());
}

uint32_t require_calib_u32(const JsonValue& v, const char* field) {
    const uint64_t u = require_calib_u64(v, field);
    if (u > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("calib_manifest.json field '") + field + "' overflows uint32");
    }
    return static_cast<uint32_t>(u);
}

std::string require_calib_str(const JsonValue& obj, const char* field) {
    const JsonValue& v = obj.at(field);
    if (!v.is_string()) {
        throw std::runtime_error(std::string("calib_manifest.json field '") + field + "' must be a string");
    }
    return v.as_string();
}

std::string compute_source_weights_blake3(const std::filesystem::path& src_dir) {
    std::error_code ec;
    std::vector<std::pair<std::string, std::filesystem::path>> shards;
    for (const auto& ent : std::filesystem::directory_iterator(src_dir, ec)) {
        if (ec) {
            throw std::runtime_error("Failed to iterate source directory: " + src_dir.string());
        }
        if (!ent.is_regular_file(ec)) continue;
        const std::string fname = ent.path().filename().string();
        if (fname.size() > 12u && fname.ends_with(".safetensors")) {
            shards.emplace_back(fname, ent.path());
        }
    }
    if (shards.empty()) {
        throw std::runtime_error(
            "Cannot compute source_weights_blake3: no .safetensors shards found in " + src_dir.string());
    }
    std::sort(shards.begin(), shards.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::string> shard_hashes(shards.size());
    std::vector<uint64_t> shard_sizes(shards.size(), 0u);
    std::exception_ptr first_exc;
    std::mutex exc_mu;
    if (shards.size() == 1u) {
        shard_sizes[0] = std::filesystem::file_size(shards[0].second);
        shard_hashes[0] = compute_file_blake3_hex(shards[0].second);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) {
            workers.emplace_back([&, i]() {
                try {
                    shard_sizes[i] = std::filesystem::file_size(shards[i].second);
                    shard_hashes[i] = compute_file_blake3_hex(shards[i].second);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mu);
                    if (!first_exc) first_exc = std::current_exception();
                }
            });
        }
        for (auto& th : workers) th.join();
        if (first_exc) std::rethrow_exception(first_exc);
    }

    Blake3Hasher hasher;
    hasher.update(std::string_view("hm_source_weights_blake3_v1\n"));
    for (size_t i = 0; i < shards.size(); ++i) {
        const std::string line = shards[i].first + "\t" + std::to_string(shard_sizes[i]) + "\t" +
                                 shard_hashes[i] + "\n";
        hasher.update(line);
    }
    return hasher.finalize().to_hex();
}

std::string expected_dory2_calib_site(const std::string& src_name, DType dt) {
    if (dt != DType::RHT128_LM5_G128) return "";
    if (src_name.ends_with(".mixer.v_proj.weight") ||
        src_name.ends_with(".mixer.k_proj.weight") ||
        src_name.ends_with(".mixer.q_proj.weight") ||
        src_name.ends_with(".mixer.z_proj.weight") ||
        src_name.ends_with(".mixer.up_proj.weight")) {
        return "mixer_in";
    }
    if (src_name.ends_with(".mixer.out_proj.weight") ||
        src_name.ends_with(".mixer.o_proj.weight")) {
        return "mixer_out";
    }
    if (src_name.ends_with(".loop_conditioning.down_proj.weight")) {
        return "adapter_down";
    }
    if (src_name.ends_with(".loop_conditioning.up_proj.weight")) {
        return "adapter_up";
    }
    throw std::runtime_error("Cannot determine RHT-128 site for Dory2 source tensor: " + src_name);
}

struct CalibTensorRecord {
    std::string src_name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    uint32_t group_size = 0;
    std::string site;
    uint32_t rht_seed = 0;
    uint64_t codes_offset = 0;
    uint64_t codes_bytes = 0;
    uint64_t scales_offset = 0;
    uint64_t scales_bytes = 0;
    std::string codes_blake3;
    std::string scales_blake3;
};

class CalibPackage {
public:
    CalibPackage() = default;
    CalibPackage(const CalibPackage&) = delete;
    CalibPackage& operator=(const CalibPackage&) = delete;
    ~CalibPackage() { close(); }

    void close() noexcept {
        if (addr_ && addr_ != MAP_FAILED) {
            ::munmap(addr_, size_);
        }
        addr_ = nullptr;
        size_ = 0;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        records_.clear();
        manifest_blake3_.clear();
        root_ = JsonValue{};
        bin_path_.clear();
    }

    const std::string& manifest_blake3() const noexcept { return manifest_blake3_; }

    const CalibTensorRecord& get(const std::string& src_name) const {
        auto it = records_.find(src_name);
        if (it == records_.end()) {
            throw std::runtime_error("Missing calibrated tensor record: " + src_name);
        }
        return it->second;
    }

    const uint8_t* codes_ptr(const CalibTensorRecord& rec) const noexcept {
        return static_cast<const uint8_t*>(addr_) + rec.codes_offset;
    }

    const uint8_t* scales_ptr(const CalibTensorRecord& rec) const noexcept {
        return static_cast<const uint8_t*>(addr_) + rec.scales_offset;
    }

    void validate_provenance_header(
        const std::filesystem::path& calib_dir,
        const std::filesystem::path& src_dir
    ) {
        close();

        const auto manifest_path = calib_dir / "calib_manifest.json";
        bin_path_ = calib_dir / "calib_tensors.bin";
        std::error_code ec;
        if (!std::filesystem::exists(manifest_path, ec) || !std::filesystem::is_regular_file(manifest_path, ec)) {
            throw std::runtime_error("Missing calib_manifest.json in --calib-dir: " + manifest_path.string());
        }
        if (!std::filesystem::exists(bin_path_, ec) || !std::filesystem::is_regular_file(bin_path_, ec)) {
            throw std::runtime_error("Missing calib_tensors.bin in --calib-dir: " + bin_path_.string());
        }

        manifest_blake3_ = compute_file_blake3_hex(manifest_path);

        std::ifstream mifs(manifest_path, std::ios::binary);
        if (!mifs) {
            throw std::runtime_error("Cannot open calib_manifest.json: " + manifest_path.string());
        }
        std::ostringstream moss;
        moss << mifs.rdbuf();
        root_ = JsonValue::parse(moss.str());
        const JsonValue& root = root_;
        if (!root.is_object()) {
            throw std::runtime_error("calib_manifest.json root must be a JSON object");
        }

        const std::string format = require_calib_str(root, "format");
        if (format != "hm_dory2_calib_v1") {
            throw std::runtime_error(
                "Unsupported calib_manifest.json format '" + format + "' (expected 'hm_dory2_calib_v1')");
        }
        const std::string target_mode = require_calib_str(root, "target_mode");
        if (target_mode != "5b6b") {
            throw std::runtime_error(
                "calib_manifest.json target_mode mismatch: got '" + target_mode + "' (expected '5b6b')");
        }
        const std::string sign_algo = require_calib_str(root, "sign_algo");
        if (sign_algo != "hm_rht_sign_v1") {
            throw std::runtime_error(
                "calib_manifest.json sign_algo mismatch: got '" + sign_algo + "' (expected 'hm_rht_sign_v1')");
        }
        const std::string codebook_id = require_calib_str(root, "codebook_id");
        if (codebook_id != "lm5_v1") {
            throw std::runtime_error(
                "calib_manifest.json codebook_id mismatch: got '" + codebook_id + "' (expected 'lm5_v1')");
        }

        // Strict calibration metadata provenance (P1.5)
        const std::string calib_corpus_sha256 = require_calib_str(root, "calib_corpus_sha256");
        if (!is_valid_lower_hex64(calib_corpus_sha256)) {
            throw std::runtime_error(
                "calib_manifest.json field 'calib_corpus_sha256' must be a 64-lowercase-hex SHA-256 digest");
        }
        const std::string calib_schedule = require_calib_str(root, "calib_schedule");
        if (calib_schedule.empty()) {
            throw std::runtime_error("calib_manifest.json field 'calib_schedule' must be non-empty");
        }
        const JsonValue& damp_val = root.at("hessian_damp");
        if (!damp_val.is_number()) {
            throw std::runtime_error("calib_manifest.json field 'hessian_damp' must be a positive finite number");
        }
        const double hessian_damp = damp_val.as_double();
        if (!std::isfinite(hessian_damp) || hessian_damp <= 0.0) {
            throw std::runtime_error(
                "calib_manifest.json field 'hessian_damp' must be finite and > 0 (got " +
                std::to_string(hessian_damp) + ")");
        }

        // Source BF16 weights shard fingerprint match (cryptographically binds package to source shards)
        const std::string calib_src_weights_b3 = require_calib_str(root, "source_weights_blake3");
        if (!is_valid_lower_hex64(calib_src_weights_b3)) {
            throw std::runtime_error(
                "calib_manifest.json field 'source_weights_blake3' must be a 64-lowercase-hex BLAKE3 digest");
        }
        const std::string expected_src_weights_b3 = compute_source_weights_blake3(src_dir);
        if (calib_src_weights_b3 != expected_src_weights_b3) {
            throw std::runtime_error(
                "calib_manifest.json source_weights_blake3 mismatch: calib=" + calib_src_weights_b3 +
                ", source shards=" + expected_src_weights_b3);
        }

        // Source config.json provenance match
        const std::string expected_cfg_b3 = compute_file_blake3_hex(src_dir / "config.json");
        const std::string calib_cfg_b3 = require_calib_str(root, "source_config_blake3");
        if (calib_cfg_b3 != expected_cfg_b3) {
            throw std::runtime_error(
                "calib_manifest.json source_config_blake3 mismatch: calib=" + calib_cfg_b3 +
                ", source config.json=" + expected_cfg_b3);
        }

        // Source tokenizer.json provenance match (when present)
        const auto tok_path = src_dir / "tokenizer.json";
        if (std::filesystem::exists(tok_path, ec) && std::filesystem::is_regular_file(tok_path, ec)) {
            const std::string expected_tok_b3 = compute_file_blake3_hex(tok_path);
            const std::string calib_tok_b3 = require_calib_str(root, "tokenizer_blake3");
            if (calib_tok_b3 != expected_tok_b3) {
                throw std::runtime_error(
                    "calib_manifest.json tokenizer_blake3 mismatch: calib=" + calib_tok_b3 +
                    ", source tokenizer.json=" + expected_tok_b3);
            }
        } else if (const auto* tb = root.find("tokenizer_blake3"); tb && !tb->is_null()) {
            if (!tb->is_string()) {
                throw std::runtime_error("calib_manifest.json field 'tokenizer_blake3' must be a string");
            }
            if (!tb->as_string().empty() && tb->as_string() != "missing") {
                throw std::runtime_error(
                    "calib_manifest.json specifies tokenizer_blake3='" + tb->as_string() +
                    "' but tokenizer.json is absent from source dir");
            }
        }

        // Whole-file calib_tensors.bin BLAKE3 verification
        const std::string expected_bin_b3 = compute_file_blake3_hex(bin_path_);
        const std::string calib_bin_b3 = require_calib_str(root, "tensors_bin_blake3");
        if (calib_bin_b3 != expected_bin_b3) {
            throw std::runtime_error(
                "calib_manifest.json tensors_bin_blake3 mismatch: manifest=" + calib_bin_b3 +
                ", disk=" + expected_bin_b3);
        }
    }

    void load_and_validate_tensors(
        const std::vector<Dory2ConversionItem>& plan,
        int nthreads
    ) {
        const JsonValue& root = root_;
        const auto& bin_path = bin_path_;

        // Map calib_tensors.bin read-only
        fd_ = ::open(bin_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open calib_tensors.bin: " + bin_path.string());
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            close();
            throw std::runtime_error("Invalid or empty calib_tensors.bin: " + bin_path.string());
        }
        size_ = static_cast<size_t>(st.st_size);
        addr_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (addr_ == MAP_FAILED) {
            addr_ = nullptr;
            close();
            throw std::runtime_error("mmap failed on calib_tensors.bin: " + bin_path.string());
        }

        // Build exact expected 1-to-1 source tensor catalog from the Dory2 5b6b conversion plan
        struct ExpectedCalib {
            DType dtype = DType::BF16;
            std::vector<int64_t> shape;
            uint32_t group_size = 0;
            std::string site;
            uint32_t rht_seed = 0;
            uint64_t codes_bytes = 0;
            uint64_t scales_bytes = 0;
        };
        std::unordered_map<std::string, ExpectedCalib> expected;
        expected.reserve(300);

        for (const auto& item : plan) {
            if (item.dst_dtype == DType::BF16) continue;
            if (item.dst_dtype != DType::RHT128_LM5_G128 &&
                item.dst_dtype != DType::AFFINE6_G64 &&
                item.dst_dtype != DType::AFFINE6_G64_T_INLINE) {
                throw std::runtime_error(
                    "Unexpected quantized dtype in Dory2 5b6b plan for " + item.dst_name + ": " +
                    std::string(dtype_name(item.dst_dtype)));
            }
            const size_t n_members = item.splits.empty() ? 1u : item.splits.size();
            if (item.src_names.size() != n_members) {
                throw std::runtime_error("Internal plan mismatch: src_names != splits for " + item.dst_name);
            }
            const int64_t K = item.dst_shape[1];
            for (size_t s = 0; s < n_members; ++s) {
                const std::string& src_name = item.src_names[s];
                const int64_t N = item.splits.empty() ? item.dst_shape[0] : item.splits[s].dim0_size;
                ExpectedCalib exp;
                exp.dtype = item.dst_dtype;
                exp.shape = {N, K};
                exp.group_size = (item.dst_dtype == DType::RHT128_LM5_G128) ? kRhtLm5GroupSize : kGroupSize;
                exp.site = expected_dory2_calib_site(src_name, item.dst_dtype);
                exp.rht_seed = item.rht_seed;
                exp.codes_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
                if (item.dst_dtype == DType::RHT128_LM5_G128) {
                    exp.scales_bytes = (exp.codes_bytes / kRhtLm5GroupSize) * sizeof(uint16_t);
                } else if (item.dst_dtype == DType::AFFINE6_G64) {
                    exp.scales_bytes = (exp.codes_bytes / kGroupSize) * sizeof(AffineScaleBias);
                } else {
                    exp.scales_bytes = static_cast<uint64_t>(K) * (static_cast<uint64_t>(N) / kGroupSize) *
                                       sizeof(AffineScaleBias);
                }
                if (!expected.emplace(src_name, std::move(exp)).second) {
                    throw std::runtime_error("Duplicate source tensor in Dory2 5b6b plan: " + src_name);
                }
            }
        }

        // Parse and validate every tensor entry in calib_manifest.json
        const JsonValue& tensors_val = root.at("tensors");
        if (!tensors_val.is_array()) {
            throw std::runtime_error("calib_manifest.json 'tensors' must be a JSON array");
        }
        const auto& tensors_arr = tensors_val.as_array();

        struct BinInterval {
            uint64_t begin = 0;
            uint64_t end = 0;
            std::string label;
        };
        std::vector<BinInterval> intervals;
        intervals.reserve(tensors_arr.size() * 2u);
        records_.reserve(expected.size());

        std::vector<std::string> record_order;
        record_order.reserve(tensors_arr.size());

        for (size_t idx = 0; idx < tensors_arr.size(); ++idx) {
            const JsonValue& to = tensors_arr[idx];
            if (!to.is_object()) {
                throw std::runtime_error(
                    "calib_manifest.json tensors[" + std::to_string(idx) + "] must be an object");
            }
            CalibTensorRecord rec;
            rec.src_name = require_calib_str(to, "src_name");
            if (rec.src_name.empty()) {
                throw std::runtime_error(
                    "calib_manifest.json tensors[" + std::to_string(idx) + "] has empty src_name");
            }
            if (records_.find(rec.src_name) != records_.end()) {
                throw std::runtime_error("Duplicate tensor in calib_manifest.json: " + rec.src_name);
            }
            auto exp_it = expected.find(rec.src_name);
            if (exp_it == expected.end()) {
                throw std::runtime_error("Unexpected tensor in calib_manifest.json: " + rec.src_name);
            }
            const ExpectedCalib& exp = exp_it->second;

            const std::string dt_str = require_calib_str(to, "dtype");
            if (!parse_dtype(dt_str, rec.dtype) || rec.dtype != exp.dtype) {
                throw std::runtime_error(
                    "calib_manifest.json dtype mismatch for '" + rec.src_name + "': got '" + dt_str +
                    "', expected '" + std::string(dtype_name(exp.dtype)) + "'");
            }

            const JsonValue& sh_val = to.at("shape");
            if (!sh_val.is_array() || sh_val.as_array().size() != exp.shape.size()) {
                throw std::runtime_error(
                    "calib_manifest.json shape rank mismatch for '" + rec.src_name + "'");
            }
            for (const auto& dv : sh_val.as_array()) {
                if (!dv.is_int() || dv.as_int() <= 0) {
                    throw std::runtime_error(
                        "calib_manifest.json non-positive/non-int shape dim for '" + rec.src_name + "'");
                }
                rec.shape.push_back(dv.as_int());
            }
            if (rec.shape != exp.shape) {
                throw std::runtime_error(
                    "calib_manifest.json shape mismatch for '" + rec.src_name + "': got [" +
                    std::to_string(rec.shape[0]) + "," + std::to_string(rec.shape[1]) +
                    "], expected [" + std::to_string(exp.shape[0]) + "," +
                    std::to_string(exp.shape[1]) + "]");
            }

            rec.group_size = require_calib_u32(to.at("group_size"), "group_size");
            if (rec.group_size != exp.group_size) {
                throw std::runtime_error(
                    "calib_manifest.json group_size mismatch for '" + rec.src_name + "': got " +
                    std::to_string(rec.group_size) + ", expected " + std::to_string(exp.group_size));
            }

            rec.site = require_calib_str(to, "site");
            if (rec.site != exp.site) {
                throw std::runtime_error(
                    "calib_manifest.json site mismatch for '" + rec.src_name + "': got '" + rec.site +
                    "', expected '" + exp.site + "'");
            }

            rec.rht_seed = require_calib_u32(to.at("rht_seed"), "rht_seed");
            if (rec.rht_seed != exp.rht_seed) {
                throw std::runtime_error(
                    "calib_manifest.json rht_seed mismatch for '" + rec.src_name + "': got " +
                    std::to_string(rec.rht_seed) + ", expected " + std::to_string(exp.rht_seed));
            }

            rec.codes_offset = require_calib_u64(to.at("codes_offset"), "codes_offset");
            rec.codes_bytes = require_calib_u64(to.at("codes_bytes"), "codes_bytes");
            rec.scales_offset = require_calib_u64(to.at("scales_offset"), "scales_offset");
            rec.scales_bytes = require_calib_u64(to.at("scales_bytes"), "scales_bytes");

            if (rec.codes_bytes != exp.codes_bytes) {
                throw std::runtime_error(
                    "calib_manifest.json codes_bytes mismatch for '" + rec.src_name + "': got " +
                    std::to_string(rec.codes_bytes) + ", expected " + std::to_string(exp.codes_bytes));
            }
            if (rec.scales_bytes != exp.scales_bytes) {
                throw std::runtime_error(
                    "calib_manifest.json scales_bytes mismatch for '" + rec.src_name + "': got " +
                    std::to_string(rec.scales_bytes) + ", expected " + std::to_string(exp.scales_bytes));
            }
            if ((rec.codes_offset % kCalibBinAlign) != 0u || (rec.scales_offset % kCalibBinAlign) != 0u) {
                throw std::runtime_error(
                    "calib_manifest.json misaligned offset (expected 64-byte alignment) for '" + rec.src_name + "'");
            }

            uint64_t codes_end = 0;
            uint64_t scales_end = 0;
            if (__builtin_add_overflow(rec.codes_offset, rec.codes_bytes, &codes_end) || codes_end > size_) {
                throw std::runtime_error(
                    "calib_manifest.json codes range out of bounds for '" + rec.src_name + "'");
            }
            if (__builtin_add_overflow(rec.scales_offset, rec.scales_bytes, &scales_end) || scales_end > size_) {
                throw std::runtime_error(
                    "calib_manifest.json scales range out of bounds for '" + rec.src_name + "'");
            }
            intervals.push_back({rec.codes_offset, codes_end, rec.src_name + ":codes"});
            intervals.push_back({rec.scales_offset, scales_end, rec.src_name + ":scales"});

            rec.codes_blake3 = require_calib_str(to, "codes_blake3");
            rec.scales_blake3 = require_calib_str(to, "scales_blake3");
            if (!is_valid_lower_hex64(rec.codes_blake3) || !is_valid_lower_hex64(rec.scales_blake3)) {
                throw std::runtime_error(
                    "calib_manifest.json invalid BLAKE3 hex digest for '" + rec.src_name + "'");
            }

            record_order.push_back(rec.src_name);
            records_.emplace(rec.src_name, std::move(rec));
        }

        // Strict 1-to-1 coverage: reject any missing quantized source tensor
        if (records_.size() != expected.size()) {
            std::vector<std::string> missing;
            for (const auto& [name, _] : expected) {
                if (records_.find(name) == records_.end()) missing.push_back(name);
            }
            std::sort(missing.begin(), missing.end());
            std::ostringstream oss;
            oss << "calib_manifest.json missing " << missing.size() << " of " << expected.size()
                << " required quantized source tensors (first missing: " << missing.front() << ")";
            throw std::runtime_error(oss.str());
        }

        // Enforce non-overlapping slices inside calib_tensors.bin
        std::sort(intervals.begin(), intervals.end(), [](const BinInterval& a, const BinInterval& b) {
            return (a.begin != b.begin) ? (a.begin < b.begin) : (a.end < b.end);
        });
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i].begin < intervals[i - 1].end) {
                throw std::runtime_error(
                    "calib_tensors.bin overlapping ranges: '" + intervals[i - 1].label +
                    "' overlaps '" + intervals[i].label + "'");
            }
        }

        // Parallel per-tensor BLAKE3 digest + code range + scale finiteness/non-negativity checks
        std::atomic<size_t> next_idx{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::exception_ptr first_err = nullptr;

        const int workers = std::max(1, std::min(nthreads, static_cast<int>(record_order.size())));
        auto verify_worker = [&]() {
            while (true) {
                if (failed.load(std::memory_order_acquire)) return;
                const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= record_order.size()) break;
                try {
                    const auto& rec = records_.at(record_order[i]);
                    const uint8_t* c_ptr = codes_ptr(rec);
                    const uint8_t* s_ptr = scales_ptr(rec);

                    const std::string c_hex = blake3(c_ptr, static_cast<size_t>(rec.codes_bytes)).to_hex();
                    if (c_hex != rec.codes_blake3) {
                        throw std::runtime_error(
                            "calib_tensors.bin codes_blake3 mismatch for '" + rec.src_name +
                            "': got " + c_hex + ", manifest=" + rec.codes_blake3);
                    }
                    const std::string s_hex = blake3(s_ptr, static_cast<size_t>(rec.scales_bytes)).to_hex();
                    if (s_hex != rec.scales_blake3) {
                        throw std::runtime_error(
                            "calib_tensors.bin scales_blake3 mismatch for '" + rec.src_name +
                            "': got " + s_hex + ", manifest=" + rec.scales_blake3);
                    }

                    const uint8_t max_code = (rec.dtype == DType::RHT128_LM5_G128) ? 31u : 63u;
                    for (uint64_t j = 0; j < rec.codes_bytes; ++j) {
                        if (c_ptr[j] > max_code) {
                            throw std::runtime_error(
                                "calib_tensors.bin code out of range for '" + rec.src_name + "' at index " +
                                std::to_string(j) + ": got " + std::to_string(c_ptr[j]) +
                                ", max=" + std::to_string(max_code));
                        }
                    }

                    if (rec.dtype == DType::RHT128_LM5_G128) {
                        const uint64_t n_scales = rec.scales_bytes / sizeof(uint16_t);
                        const auto* sc = reinterpret_cast<const uint16_t*>(s_ptr);
                        for (uint64_t j = 0; j < n_scales; ++j) {
                            const uint16_t bits = sc[j];
                            if ((bits & 0x7C00u) == 0x7C00u) {
                                throw std::runtime_error(
                                    "calib_tensors.bin non-finite FP16 scale for '" + rec.src_name +
                                    "' at group " + std::to_string(j));
                            }
                            if ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u) {
                                throw std::runtime_error(
                                    "calib_tensors.bin negative FP16 scale for '" + rec.src_name +
                                    "' at group " + std::to_string(j));
                            }
                        }
                    } else {
                        const uint64_t n_sb = rec.scales_bytes / sizeof(AffineScaleBias);
                        const auto* sb = reinterpret_cast<const AffineScaleBias*>(s_ptr);
                        for (uint64_t j = 0; j < n_sb; ++j) {
                            if ((sb[j].scale.bits & 0x7F80u) == 0x7F80u ||
                                (sb[j].bias.bits & 0x7F80u) == 0x7F80u) {
                                throw std::runtime_error(
                                    "calib_tensors.bin non-finite BF16 scale/bias for '" + rec.src_name +
                                    "' at group " + std::to_string(j));
                            }
                            if (bf16_to_float(sb[j].scale) < 0.0f) {
                                throw std::runtime_error(
                                    "calib_tensors.bin negative BF16 scale for '" + rec.src_name +
                                    "' at group " + std::to_string(j));
                            }
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(workers));
        for (int t = 0; t < workers; ++t) pool.emplace_back(verify_worker);
        for (auto& th : pool) th.join();
        if (first_err) {
            close();
            std::rethrow_exception(first_err);
        }
    }

private:
    int fd_ = -1;
    void* addr_ = nullptr;
    size_t size_ = 0;
    std::string manifest_blake3_;
    JsonValue root_;
    std::filesystem::path bin_path_;
    std::unordered_map<std::string, CalibTensorRecord> records_;
};

void pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        ssize_t r = ::pwrite(fd, p + written, nbytes - written, static_cast<off_t>(offset + written));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("pwrite returned 0 bytes (unexpected short write)");
        }
        written += static_cast<size_t>(r);
    }
}

int open_output_file(const std::filesystem::path& path, uint64_t total_size) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to create output file: " + path.string());
    }
    ::fcntl(fd, F_NOCACHE, 1);
    if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed on: " + path.string());
    }
    return fd;
}

std::string read_binary_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Exact PyTorch BF16 affine head:
//   raw = F.linear(c_bf16, W_bf16, b_bf16)   (FP32 dot + bias -> RNE BF16)
//   out = prior + raw                        (if prior != 0, FP32 add -> RNE BF16)
// Verified 0-ULP bit-exact against PyTorch `1.0 + F.linear(c, W, b)` on Dory2 BF16 checkpoint.
void bf16_linear_with_prior(
    const bf16_t* W,
    const bf16_t* b,
    const bf16_t* c,
    size_t out_dim,
    size_t in_dim,
    float prior,
    bf16_t* dst
) noexcept {
    for (size_t i = 0; i < out_dim; ++i) {
        const bf16_t* w_row = W + i * in_dim;
        float acc = 0.0f;
        for (size_t k = 0; k < in_dim; ++k) {
            acc += bf16_to_float(w_row[k]) * bf16_to_float(c[k]);
        }
        acc += bf16_to_float(b[i]);
        const bf16_t raw = float_to_bf16_rne(acc);
        dst[i] = (prior != 0.0f)
            ? float_to_bf16_rne(prior + bf16_to_float(raw))
            : raw;
    }
}

struct LoopCondVectors {
    std::vector<std::vector<bf16_t>> c_rec; // [rec_slots][C] for K=1..K_max, t=0..K-1
    std::vector<std::vector<bf16_t>> c_out; // [K_max][C]     c_out[K-1] == c_rec[K*(K-1)/2 + (K-1)]
    std::vector<int> rec_t;                 // loop index t for each recurrent slot 0..rec_slots-1
    std::vector<int> rec_k;                 // loop budget K for each recurrent slot 0..rec_slots-1
};

// Precompute loop_conditioner(progress, budget) using exact strict_bf16_cond arithmetic:
//   freqs = exp(-log(100.0) * arange(C/2, fp32) / (C/2))
//   phi(v) = [cos(100.0 * v * freqs), sin(100.0 * v * freqs)]  (FP32)
//   e = bf16([phi(progress), phi(budget)])
//   h = bf16(silu(bf16(W0 @ e + b0)))
//   c = bf16(W2 @ h + b2)
LoopCondVectors compute_loop_conditioner_vectors(
    const Dory2Config& cfg,
    const SafetensorsReader& reader
) {
    const size_t C = static_cast<size_t>(cfg.loop_conditioning_hidden_size);
    const size_t half = C / 2u;
    const int K_max = cfg.loop_conditioning_max_loops;
    if (C == 0 || (C % 2u) != 0 || K_max <= 0) {
        throw std::runtime_error("Invalid Dory2 loop_conditioning parameters");
    }

    const TensorView tv_w0 = reader.get_tensor("model.loop_conditioner.mlp.0.weight");
    const TensorView tv_b0 = reader.get_tensor("model.loop_conditioner.mlp.0.bias");
    const TensorView tv_w2 = reader.get_tensor("model.loop_conditioner.mlp.2.weight");
    const TensorView tv_b2 = reader.get_tensor("model.loop_conditioner.mlp.2.bias");
    const auto* w0 = reinterpret_cast<const bf16_t*>(tv_w0.data);
    const auto* b0 = reinterpret_cast<const bf16_t*>(tv_b0.data);
    const auto* w2 = reinterpret_cast<const bf16_t*>(tv_w2.data);
    const auto* b2 = reinterpret_cast<const bf16_t*>(tv_b2.data);

    std::vector<float> freqs(half);
    const float neg_log100 = static_cast<float>(-std::log(100.0));
    const float inv_half = 1.0f / static_cast<float>(half);
    for (size_t j = 0; j < half; ++j) {
        freqs[j] = std::exp((neg_log100 * static_cast<float>(j)) * inv_half);
    }

    auto fill_sinusoid_bf16 = [&](float v, bf16_t* dst) {
        for (size_t j = 0; j < half; ++j) {
            const float arg = 100.0f * v * freqs[j];
            dst[j] = float_to_bf16_rne(std::cos(arg));
            dst[half + j] = float_to_bf16_rne(std::sin(arg));
        }
    };

    const size_t rec_slots = static_cast<size_t>(cfg.total_rec_lut_slots());
    LoopCondVectors out;
    out.c_rec.resize(rec_slots);
    out.rec_t.resize(rec_slots);
    out.rec_k.resize(rec_slots);
    out.c_out.resize(static_cast<size_t>(K_max));

    std::vector<bf16_t> e_bf(2u * C);
    std::vector<bf16_t> h0_bf(C);
    std::vector<bf16_t> h1_bf(C);

    for (int K = 1; K <= K_max; ++K) {
        const float budget = static_cast<float>(std::min(K, K_max)) / static_cast<float>(K_max);
        for (int t = 0; t < K; ++t) {
            const size_t slot = static_cast<size_t>(K * (K - 1) / 2 + t);
            const float progress = static_cast<float>(t + 1) / static_cast<float>(K);
            fill_sinusoid_bf16(progress, e_bf.data());
            fill_sinusoid_bf16(budget, e_bf.data() + C);

            bf16_linear_with_prior(w0, b0, e_bf.data(), C, 2u * C, 0.0f, h0_bf.data());
            for (size_t i = 0; i < C; ++i) {
                const float x = bf16_to_float(h0_bf[i]);
                h1_bf[i] = float_to_bf16_rne(x / (1.0f + std::exp(-x)));
            }
            out.c_rec[slot].resize(C);
            bf16_linear_with_prior(w2, b2, h1_bf.data(), C, C, 0.0f, out.c_rec[slot].data());
            out.rec_t[slot] = t;
            out.rec_k[slot] = K;
        }
        const size_t last_slot = static_cast<size_t>(K * (K - 1) / 2 + (K - 1));
        out.c_out[static_cast<size_t>(K - 1)] = out.c_rec[last_slot];
    }

    return out;
}

struct WorkUnit {
    size_t plan_idx = 0;
    size_t src_sub_idx = 0;      // Index into item.src_names for fused/single weight ops
    size_t row_begin = 0;        // Row slice within source tensor
    size_t row_count = 0;
    uint64_t dst_row_offset = 0; // Starting row index in destination tensor
};

std::string compute_dory2_content_blake3(
    const HmqManifest& manifest,
    const std::filesystem::path& src_dir,
    const std::filesystem::path& weights_path,
    const std::filesystem::path& embed_path
) {
    Blake3Hasher h;
    h.update("HM_DORY2_CONTENT_V1");
    h.update_u32_le(manifest.converter_abi_version);
    const std::string_view qm = quant_mode_name(manifest.quant_mode);
    h.update_u32_le(static_cast<uint32_t>(qm.size()));
    h.update(qm);
    h.update_u32_le(manifest.head_bf16 ? 1u : 0u);
    h.update_u64_le(manifest.weights_file_bytes);
    h.update_u64_le(manifest.embed_file_bytes);

    // ABI v2+ provenance fields (omitted when converter_abi_version == 1 so v1 digests stay byte-identical!)
    if (manifest.converter_abi_version >= kDory2ConverterAbiV2) {
        h.update_u32_le(static_cast<uint32_t>(manifest.rht_sign_algo.size()));
        h.update(manifest.rht_sign_algo);
        h.update_u32_le(static_cast<uint32_t>(manifest.lm5_codebook_id.size()));
        h.update(manifest.lm5_codebook_id);
        h.update_u32_le(static_cast<uint32_t>(manifest.calibration_digest.size()));
        h.update(manifest.calibration_digest);
    }

    // Hash source config.json (+ generation_config.json if present)
    {
        const std::string cfg_bytes = read_binary_file(src_dir / "config.json");
        h.update_u64_le(cfg_bytes.size());
        h.update(cfg_bytes);
    }
    if (std::filesystem::exists(src_dir / "generation_config.json")) {
        const std::string gen_bytes = read_binary_file(src_dir / "generation_config.json");
        h.update_u64_le(gen_bytes.size());
        h.update(gen_bytes);
    } else {
        h.update_u64_le(0u);
    }

    // Hash canonical tensor metadata
    h.update_u64_le(manifest.tensors.size());
    for (const auto& t : manifest.tensors) {
        h.update_u32_le(static_cast<uint32_t>(t.name.size()));
        h.update(t.name);
        h.update_u32_le(static_cast<uint32_t>(t.role.size()));
        h.update(t.role);
        h.update_u32_le(static_cast<uint32_t>(t.file.size()));
        h.update(t.file);
        h.update_u32_le(static_cast<uint32_t>(t.dtype));
        h.update_u32_le(static_cast<uint32_t>(t.shape.size()));
        for (int64_t d : t.shape) h.update_u64_le(static_cast<uint64_t>(d));
        h.update_u64_le(t.data_offset);
        h.update_u64_le(t.data_bytes);
        h.update_u64_le(t.sb_offset);
        h.update_u64_le(t.sb_bytes);
        h.update_u32_le(t.group_size);
        if (manifest.converter_abi_version >= kDory2ConverterAbiV2) {
            h.update_u32_le(t.rht_seed);
        }
        h.update_u32_le(static_cast<uint32_t>(t.splits.size()));
        for (const auto& sp : t.splits) {
            h.update_u32_le(static_cast<uint32_t>(sp.name.size()));
            h.update(sp.name);
            h.update_u64_le(static_cast<uint64_t>(sp.dim0_size));
        }
    }

    // Hash full weights.hmq (and optional embed.bin) BLAKE3 digest
    const std::string w_hex = compute_file_blake3_hex(weights_path);
    h.update(w_hex);
    if (manifest.embed_file_bytes > 0 && std::filesystem::exists(embed_path)) {
        const std::string e_hex = compute_file_blake3_hex(embed_path);
        h.update(e_hex);
    }
    return h.finalize().to_hex();
}

} // namespace

ConvertStats convert_dory2_to_hmq(const ConvertOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    ConvertStats stats;

    const auto cfg_path = opts.src_dir / "config.json";
    if (!std::filesystem::exists(cfg_path)) {
        throw std::runtime_error("Missing config.json in source dir: " + opts.src_dir.string());
    }

    const bool is_5b6b = (opts.mode == QuantMode::Dory5b6b);
    if (is_5b6b) {
        if (opts.calib_dir.empty() && !opts.allow_rtn) {
            throw std::runtime_error(
                "Dory2 mode '5b6b' requires --calib-dir <path> (or explicit --allow-rtn for experimental uncalibrated testing)");
        }
    } else if (!opts.calib_dir.empty()) {
        throw std::runtime_error("--calib-dir is only supported with Dory2 --mode 5b6b");
    }

    const uint32_t abi_version = is_5b6b ? kDory2ConverterAbiV2 : kDory2ConverterAbiV1;
    const bool use_calib = is_5b6b && !opts.calib_dir.empty();
    const int nthreads = (opts.num_threads > 0)
                             ? opts.num_threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    Dory2Config cfg = parse_dory2_config_file(cfg_path);
    cfg.converter_abi_version = static_cast<int>(abi_version);
    cfg.vision_depth = 0;
    cfg.mtp_num_hidden_layers = 0;

    CalibPackage calib_pkg;
    if (use_calib) {
        if (opts.verbose) {
            std::printf("[HeavyMetal] Validating Dory2 5b6b calibration package: %s\n", opts.calib_dir.c_str());
            std::fflush(stdout);
        }
        calib_pkg.validate_provenance_header(opts.calib_dir, opts.src_dir);
    }

    SafetensorsReader reader;
    reader.open(opts.src_dir);
    stats.source_tensor_count = reader.metadata().size();

    auto plan = build_dory2_conversion_plan(
        cfg, reader.metadata(), opts.mode, opts.head_bf16, opts.cpu_embed
    );
    stats.output_tensor_count = plan.size();

    if (use_calib) {
        calib_pkg.load_and_validate_tensors(plan, nthreads);
    }

    std::filesystem::create_directories(opts.dst_dir);

    // Precompute the 10 recurrent + 4 output loop_conditioner vectors (strict_bf16_cond)
    const LoopCondVectors cond_vecs = compute_loop_conditioner_vectors(cfg, reader);

    // Lay out exact aligned offsets for weights.hmq and optional embed.bin
    uint64_t weights_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    uint64_t embed_cursor = 0;

    HmqManifest manifest;
    manifest.format_version = kHmqFormatVersion;
    manifest.converter_abi_version = abi_version;
    manifest.model_type = "dory2";
    manifest.quant_mode = opts.mode;
    manifest.group_size = kGroupSize;
    manifest.head_bf16 = opts.head_bf16 || (opts.mode == QuantMode::BF16);
    if (is_5b6b) {
        manifest.rht_sign_algo = "hm_rht_sign_v1";
        manifest.lm5_codebook_id = "lm5_v1";
        manifest.calibration_digest = use_calib ? calib_pkg.manifest_blake3() : "rtn_uncalibrated";
        cfg.rht_sign_algo = manifest.rht_sign_algo;
        cfg.lm5_codebook_id = manifest.lm5_codebook_id;
        cfg.calibration_digest = manifest.calibration_digest;
    }
    manifest.dory2_config = cfg;
    manifest.tensors.reserve(plan.size());

    int embed_plan_idx = -1;
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        uint64_t data_bytes = 0;
        uint64_t sb_bytes = 0;
        compute_tensor_storage_bytes(item.dst_dtype, item.dst_shape, data_bytes, sb_bytes);

        HmqTensorEntry entry;
        entry.name = item.dst_name;
        entry.role = item.role;
        entry.file = item.dst_file;
        entry.dtype = item.dst_dtype;
        entry.shape = item.dst_shape;
        entry.data_bytes = data_bytes;
        entry.sb_bytes = sb_bytes;
        entry.group_size = (item.dst_dtype == DType::RHT128_LM5_G128)
                               ? kRhtLm5GroupSize
                               : (entry.is_quantized() ? kGroupSize : 0u);
        entry.rht_seed = item.rht_seed;
        entry.splits = item.splits;

        if (item.dst_file == "embed.bin") {
            embed_plan_idx = static_cast<int>(i);
            entry.data_offset = embed_cursor;
            embed_cursor = align_up(embed_cursor + data_bytes, kPageSize);
        } else {
            weights_cursor = align_up(weights_cursor, kTensorAlign);
            entry.data_offset = weights_cursor;
            weights_cursor += data_bytes;
            if (sb_bytes > 0) {
                weights_cursor = align_up(weights_cursor, kTensorAlign);
                entry.sb_offset = weights_cursor;
                weights_cursor += sb_bytes;
            }
        }
        manifest.tensors.push_back(std::move(entry));
    }

    const uint64_t total_weights_bytes = align_up(weights_cursor, kPageSize);
    const uint64_t total_embed_bytes = align_up(embed_cursor, kPageSize);
    manifest.weights_file_bytes = total_weights_bytes;
    manifest.ple_file_bytes = 0;
    manifest.embed_file_bytes = total_embed_bytes;
    stats.weights_bytes = total_weights_bytes;
    stats.ple_bytes = 0;
    stats.embed_bytes = total_embed_bytes;

    if (opts.verbose) {
        std::printf("[HeavyMetal] Converting NVIDIA Dory 2.0 4B (mode=%s%s%s%s, abi=v%u) using %d CPU threads\n",
                    quant_mode_name(opts.mode).data(),
                    manifest.head_bf16 ? ", head=bf16" : (is_5b6b ? ", head=6b" : ", head=8b"),
                    opts.cpu_embed ? ", embed=cpu_mmap" : "",
                    is_5b6b ? (use_calib ? ", source=calibrated" : ", source=rtn_uncalibrated") : "",
                    abi_version,
                    nthreads);
        std::printf("  Source tensors : %zu across %zu safetensors shards (316 FiLM tensors constant-folded)\n",
                    stats.source_tensor_count, reader.shard_count());
        std::printf("  Output tensors : %zu (Shared-X fused + precomputed Loop-FiLM LUTs)\n",
                    stats.output_tensor_count);
        std::printf("  weights.hmq    : %.3f GiB (%llu B, 16 KiB page-aligned)\n",
                    static_cast<double>(total_weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_weights_bytes));
        if (total_embed_bytes > 0) {
            std::printf("  embed.bin      : %.3f GiB (%llu B, lossless BF16 CPU mmap)\n",
                        static_cast<double>(total_embed_bytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(total_embed_bytes));
        }
        std::fflush(stdout);
    }

    // Build parallel work queue for weights.hmq
    std::vector<WorkUnit> work;
    work.reserve(2048);
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        if (item.dst_file != "weights.hmq") continue;

        if (item.kind == Dory2OpKind::FusedAxis0Raw || item.kind == Dory2OpKind::QuantizeFusedAxis0) {
            uint64_t dst_row = 0;
            for (size_t s = 0; s < item.src_names.size(); ++s) {
                const auto& sm = reader.metadata().at(item.src_names[s]);
                const size_t nrows = static_cast<size_t>(sm.shape[0]);
                constexpr size_t kChunkRows = 4096;
                for (size_t r0 = 0; r0 < nrows; r0 += kChunkRows) {
                    const size_t rc = std::min(kChunkRows, nrows - r0);
                    work.push_back({i, s, r0, rc, dst_row + r0});
                }
                dst_row += nrows;
            }
        } else if (item.kind == Dory2OpKind::QuantizeSingle && item.dst_dtype == DType::AFFINE6_G64_T_INLINE) {
            // Chunk transposed neuron-major tiles along K (columns)
            const auto& entry = manifest.tensors[i];
            const size_t K = static_cast<size_t>(entry.shape[1]);
            constexpr size_t kChunkCols = 1024;
            for (size_t c0 = 0; c0 < K; c0 += kChunkCols) {
                const size_t cc = std::min(kChunkCols, K - c0);
                work.push_back({i, 0, c0, cc, c0});
            }
        } else if (item.kind == Dory2OpKind::QuantizeSingle) {
            const auto& entry = manifest.tensors[i];
            const size_t K = static_cast<size_t>(entry.shape.back());
            const size_t total_rows = static_cast<size_t>(entry.numel() / static_cast<int64_t>(K));
            const size_t chunk_rows = (total_rows > 8192) ? 8192 : total_rows;
            for (size_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
                const size_t rc = std::min(chunk_rows, total_rows - r0);
                work.push_back({i, 0, r0, rc, r0});
            }
        } else {
            // CopyRaw or Precompute*Lut
            work.push_back({i, 0, 0, 0, 0});
        }
    }

    const auto t_w0 = std::chrono::steady_clock::now();
    const auto weights_path = opts.dst_dir / "weights.hmq";
    int wfd = open_output_file(weights_path, total_weights_bytes);

    std::atomic<size_t> next_work{0};
    std::atomic<size_t> done_work{0};
    std::atomic<bool> has_err{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;

    const size_t D = static_cast<size_t>(cfg.hidden_size);
    const size_t C = static_cast<size_t>(cfg.loop_conditioning_hidden_size);
    const size_t R = static_cast<size_t>(cfg.loop_adapter_rank);
    const size_t rec_slots = static_cast<size_t>(cfg.total_rec_lut_slots());
    const size_t out_slots = static_cast<size_t>(cfg.loop_conditioning_max_loops);

    auto worker_fn = [&]() {
        std::vector<uint8_t> q_buf;
        std::vector<AffineScaleBias> sb_buf;
        std::vector<uint16_t> fp16_sc_buf;
        std::vector<bf16_t> lut_buf;

        while (true) {
            if (has_err.load(std::memory_order_acquire)) return;
            const size_t wi = next_work.fetch_add(1, std::memory_order_relaxed);
            if (wi >= work.size()) break;

            try {
                const auto& wu = work[wi];
                const auto& item = plan[wu.plan_idx];
                const auto& entry = manifest.tensors[wu.plan_idx];

                switch (item.kind) {
                    case Dory2OpKind::CopyRaw: {
                        const TensorView tv = reader.get_tensor(item.src_names[0]);
                        if (tv.dtype != DType::BF16 || tv.nbytes != entry.data_bytes) {
                            throw std::runtime_error("CopyRaw dtype/size mismatch for: " + entry.name);
                        }
                        constexpr size_t kCopyBlock = 16u * 1024u * 1024u;
                        size_t pos = 0;
                        while (pos < tv.nbytes) {
                            const size_t n = std::min(kCopyBlock, tv.nbytes - pos);
                            pwrite_all(wfd, tv.data + pos, n, entry.data_offset + pos);
                            pos += n;
                        }
                        break;
                    }
                    case Dory2OpKind::FusedAxis0Raw: {
                        const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                        const size_t K = static_cast<size_t>(entry.shape.back());
                        const size_t slice_bytes = wu.row_count * K * sizeof(bf16_t);
                        const uint8_t* src_ptr = tv.data + wu.row_begin * K * sizeof(bf16_t);
                        const uint64_t dst_off = entry.data_offset + wu.dst_row_offset * K * sizeof(bf16_t);
                        pwrite_all(wfd, src_ptr, slice_bytes, dst_off);
                        break;
                    }
                    case Dory2OpKind::QuantizeSingle:
                    case Dory2OpKind::QuantizeFusedAxis0: {
                        if (entry.dtype == DType::RHT128_LM5_G128) {
                            const size_t K = static_cast<size_t>(entry.shape[1]);
                            const size_t groups_per_row = K / kRhtLm5GroupSize;
                            const size_t out_sc_count = wu.row_count * groups_per_row;
                            const size_t out_q_bytes = out_sc_count * kRhtLm5GroupBytes;
                            q_buf.resize(out_q_bytes);

                            const uint64_t q_off = entry.data_offset + wu.dst_row_offset * groups_per_row * kRhtLm5GroupBytes;
                            const uint64_t sb_off = entry.sb_offset + wu.dst_row_offset * groups_per_row * sizeof(uint16_t);

                            if (use_calib) {
                                const auto& rec = calib_pkg.get(item.src_names[wu.src_sub_idx]);
                                const uint8_t* codes_src = calib_pkg.codes_ptr(rec) + wu.row_begin * K;
                                const uint16_t* scales_src =
                                    reinterpret_cast<const uint16_t*>(calib_pkg.scales_ptr(rec)) +
                                    wu.row_begin * groups_per_row;
                                for (size_t r = 0; r < wu.row_count; ++r) {
                                    const uint8_t* row_codes = codes_src + r * K;
                                    uint8_t* row_dst = q_buf.data() + r * groups_per_row * kRhtLm5GroupBytes;
                                    for (size_t g = 0; g < groups_per_row; ++g) {
                                        pack_rht128_lm5_group(
                                            row_codes + g * kRhtLm5GroupSize,
                                            row_dst + g * kRhtLm5GroupBytes
                                        );
                                    }
                                }
                                pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                pwrite_all(wfd, scales_src, out_sc_count * sizeof(uint16_t), sb_off);
                            } else {
                                const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                                const bf16_t* src_bf16 = reinterpret_cast<const bf16_t*>(tv.data) + wu.row_begin * K;
                                fp16_sc_buf.resize(out_sc_count);
                                quantize_rows_rht128_lm5(
                                    src_bf16, wu.row_count, K, entry.rht_seed,
                                    q_buf.data(), fp16_sc_buf.data()
                                );
                                pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                pwrite_all(wfd, fp16_sc_buf.data(), out_sc_count * sizeof(uint16_t), sb_off);
                            }
                            break;
                        }

                        if (entry.dtype == DType::AFFINE6_G64_T_INLINE) {
                            const size_t N = static_cast<size_t>(entry.shape[0]);
                            const size_t K = static_cast<size_t>(entry.shape[1]);
                            const size_t n_tiles = N / kAffine6TInlineTileRows;
                            const size_t n_groups = N / kGroupSize;
                            const size_t col_bytes = n_tiles * kAffine6TInlineTileBytes;
                            const size_t col_begin = wu.row_begin;
                            const size_t col_count = wu.row_count;
                            const size_t out_bytes = col_count * col_bytes;
                            q_buf.resize(out_bytes);

                            if (use_calib) {
                                const auto& rec = calib_pkg.get(item.src_names[0]);
                                const uint8_t* codes_base = calib_pkg.codes_ptr(rec);
                                const auto* sb_base = reinterpret_cast<const AffineScaleBias*>(calib_pkg.scales_ptr(rec));
                                for (size_t c = 0; c < col_count; ++c) {
                                    const size_t k = col_begin + c;
                                    const uint8_t* col_codes = codes_base + k * N;
                                    const AffineScaleBias* col_sb = sb_base + k * n_groups;
                                    uint8_t* col_dst = q_buf.data() + c * col_bytes;
                                    for (size_t t = 0; t < n_tiles; ++t) {
                                        pack_affine6_t_inline_tile(
                                            col_codes + t * kAffine6TInlineTileRows,
                                            col_sb + t * 4u,
                                            col_dst + t * kAffine6TInlineTileBytes
                                        );
                                    }
                                }
                            } else {
                                const TensorView tv = reader.get_tensor(item.src_names[0]);
                                const bf16_t* src_bf16 = reinterpret_cast<const bf16_t*>(tv.data);
                                bf16_t tile_bf16[kAffine6TInlineTileRows];
                                for (size_t c = 0; c < col_count; ++c) {
                                    const size_t k = col_begin + c;
                                    uint8_t* col_dst = q_buf.data() + c * col_bytes;
                                    for (size_t t = 0; t < n_tiles; ++t) {
                                        const size_t row_base = t * kAffine6TInlineTileRows;
                                        for (size_t i = 0; i < kAffine6TInlineTileRows; ++i) {
                                            tile_bf16[i] = src_bf16[(row_base + i) * K + k];
                                        }
                                        quantize_affine6_t_inline_tile(
                                            tile_bf16,
                                            col_dst + t * kAffine6TInlineTileBytes
                                        );
                                    }
                                }
                            }
                            const uint64_t dst_off = entry.data_offset + static_cast<uint64_t>(col_begin) * col_bytes;
                            pwrite_all(wfd, q_buf.data(), out_bytes, dst_off);
                            break;
                        }

                        const size_t K = static_cast<size_t>(entry.shape.back());
                        const size_t groups_per_row = K / kGroupSize;
                        const size_t out_sb_count = wu.row_count * groups_per_row;

                        size_t grp_bytes = kAffine8GroupBytes;
                        if (entry.dtype == DType::AFFINE6_G64) grp_bytes = kAffine6GroupBytes;
                        else if (entry.dtype == DType::AFFINE4_G64) grp_bytes = kAffine4GroupBytes;

                        const size_t out_q_bytes = wu.row_count * groups_per_row * grp_bytes;
                        q_buf.resize(out_q_bytes);

                        const uint64_t q_off = entry.data_offset + wu.dst_row_offset * groups_per_row * grp_bytes;
                        const uint64_t sb_off = entry.sb_offset + wu.dst_row_offset * groups_per_row * sizeof(AffineScaleBias);

                        if (use_calib && entry.dtype == DType::AFFINE6_G64) {
                            const auto& rec = calib_pkg.get(item.src_names[wu.src_sub_idx]);
                            const uint8_t* codes_src = calib_pkg.codes_ptr(rec) + wu.row_begin * K;
                            const AffineScaleBias* sb_src =
                                reinterpret_cast<const AffineScaleBias*>(calib_pkg.scales_ptr(rec)) +
                                wu.row_begin * groups_per_row;
                            for (size_t r = 0; r < wu.row_count; ++r) {
                                const uint8_t* row_codes = codes_src + r * K;
                                uint8_t* row_dst = q_buf.data() + r * groups_per_row * kAffine6GroupBytes;
                                for (size_t g = 0; g < groups_per_row; ++g) {
                                    pack_affine6_group(
                                        row_codes + g * kGroupSize,
                                        row_dst + g * kAffine6GroupBytes
                                    );
                                }
                            }
                            pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                            pwrite_all(wfd, sb_src, out_sb_count * sizeof(AffineScaleBias), sb_off);
                            break;
                        }

                        const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                        const bf16_t* src_bf16 = reinterpret_cast<const bf16_t*>(tv.data) + wu.row_begin * K;
                        sb_buf.resize(out_sb_count);

                        if (entry.dtype == DType::AFFINE8_G64) {
                            quantize_rows_affine8(src_bf16, wu.row_count, K, q_buf.data(), sb_buf.data());
                        } else if (entry.dtype == DType::AFFINE6_G64) {
                            quantize_rows_affine6(src_bf16, wu.row_count, K, q_buf.data(), sb_buf.data());
                        } else if (entry.dtype == DType::AFFINE4_G64) {
                            quantize_rows_affine4(src_bf16, wu.row_count, K, q_buf.data(), sb_buf.data());
                        } else {
                            throw std::runtime_error("Unsupported quantized dtype in Dory2 converter: " + entry.name);
                        }

                        pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                        pwrite_all(wfd, sb_buf.data(), out_sb_count * sizeof(AffineScaleBias), sb_off);
                        break;
                    }
                    case Dory2OpKind::PrecomputeSeamLut: {
                        // Shape [rec_slots, 4, D]:
                        //   ch 0: 1 + entry_gamma(c)
                        //   ch 1: entry_beta(c)
                        //   ch 2: input_mix(c)  (zeros if !loop_input_mixing)
                        //   ch 3: (t == 0 ? 1 : 0) + exit_gate(c)
                        const TensorView eg_w = reader.get_tensor(item.src_names[0]);
                        const TensorView eg_b = reader.get_tensor(item.src_names[1]);
                        const TensorView eb_w = reader.get_tensor(item.src_names[2]);
                        const TensorView eb_b = reader.get_tensor(item.src_names[3]);
                        const TensorView xg_w = reader.get_tensor(item.src_names[6]);
                        const TensorView xg_b = reader.get_tensor(item.src_names[7]);

                        const bf16_t* im_w_ptr = nullptr;
                        const bf16_t* im_b_ptr = nullptr;
                        if (cfg.loop_input_mixing) {
                            im_w_ptr = reinterpret_cast<const bf16_t*>(reader.get_tensor(item.src_names[4]).data);
                            im_b_ptr = reinterpret_cast<const bf16_t*>(reader.get_tensor(item.src_names[5]).data);
                        }

                        lut_buf.assign(rec_slots * 4u * D, bf16_t(0));
                        for (size_t s = 0; s < rec_slots; ++s) {
                            const bf16_t* c = cond_vecs.c_rec[s].data();
                            bf16_t* slot_dst = lut_buf.data() + s * 4u * D;
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(eg_w.data),
                                reinterpret_cast<const bf16_t*>(eg_b.data),
                                c, D, C, 1.0f, slot_dst + 0u * D
                            );
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(eb_w.data),
                                reinterpret_cast<const bf16_t*>(eb_b.data),
                                c, D, C, 0.0f, slot_dst + 1u * D
                            );
                            if (cfg.loop_input_mixing) {
                                bf16_linear_with_prior(
                                    im_w_ptr, im_b_ptr,
                                    c, D, C, 0.0f, slot_dst + 2u * D
                                );
                            }
                            const float exit_prior = (cond_vecs.rec_t[s] == 0) ? 1.0f : 0.0f;
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(xg_w.data),
                                reinterpret_cast<const bf16_t*>(xg_b.data),
                                c, D, C, exit_prior, slot_dst + 3u * D
                            );
                        }
                        const size_t nbytes = lut_buf.size() * sizeof(bf16_t);
                        if (nbytes != entry.data_bytes) {
                            throw std::runtime_error("Seam LUT byte size mismatch");
                        }
                        pwrite_all(wfd, lut_buf.data(), nbytes, entry.data_offset);
                        break;
                    }
                    case Dory2OpKind::PrecomputeLayerCondLut: {
                        // Shape [n_slots, 3, D]:
                        //   ch 0: 1 + gamma_head(c)
                        //   ch 1: beta_head(c)
                        //   ch 2: 1 + gate_head(c)
                        const TensorView gw = reader.get_tensor(item.src_names[0]);
                        const TensorView gb = reader.get_tensor(item.src_names[1]);
                        const TensorView bw = reader.get_tensor(item.src_names[2]);
                        const TensorView bb = reader.get_tensor(item.src_names[3]);
                        const TensorView tw = reader.get_tensor(item.src_names[4]);
                        const TensorView tb = reader.get_tensor(item.src_names[5]);

                        const auto& c_list = item.is_output_block ? cond_vecs.c_out : cond_vecs.c_rec;
                        const size_t n_slots = item.is_output_block ? out_slots : rec_slots;
                        lut_buf.resize(n_slots * 3u * D);
                        for (size_t s = 0; s < n_slots; ++s) {
                            const bf16_t* c = c_list[s].data();
                            bf16_t* slot_dst = lut_buf.data() + s * 3u * D;
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(gw.data),
                                reinterpret_cast<const bf16_t*>(gb.data),
                                c, D, C, 1.0f, slot_dst + 0u * D
                            );
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(bw.data),
                                reinterpret_cast<const bf16_t*>(bb.data),
                                c, D, C, 0.0f, slot_dst + 1u * D
                            );
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(tw.data),
                                reinterpret_cast<const bf16_t*>(tb.data),
                                c, D, C, 1.0f, slot_dst + 2u * D
                            );
                        }
                        const size_t nbytes = lut_buf.size() * sizeof(bf16_t);
                        if (nbytes != entry.data_bytes) {
                            throw std::runtime_error("Layer cond LUT byte size mismatch for: " + entry.name);
                        }
                        pwrite_all(wfd, lut_buf.data(), nbytes, entry.data_offset);
                        break;
                    }
                    case Dory2OpKind::PrecomputeLayerAgateLut: {
                        // Shape [n_slots, R]: adapter_gate(c) (NO 1+ prior!)
                        const TensorView aw = reader.get_tensor(item.src_names[0]);
                        const TensorView ab = reader.get_tensor(item.src_names[1]);
                        const auto& c_list = item.is_output_block ? cond_vecs.c_out : cond_vecs.c_rec;
                        const size_t n_slots = item.is_output_block ? out_slots : rec_slots;
                        lut_buf.resize(n_slots * R);
                        for (size_t s = 0; s < n_slots; ++s) {
                            bf16_linear_with_prior(
                                reinterpret_cast<const bf16_t*>(aw.data),
                                reinterpret_cast<const bf16_t*>(ab.data),
                                c_list[s].data(), R, C, 0.0f, lut_buf.data() + s * R
                            );
                        }
                        const size_t nbytes = lut_buf.size() * sizeof(bf16_t);
                        if (nbytes != entry.data_bytes) {
                            throw std::runtime_error("Layer agate LUT byte size mismatch for: " + entry.name);
                        }
                        pwrite_all(wfd, lut_buf.data(), nbytes, entry.data_offset);
                        break;
                    }
                }

                const size_t d = done_work.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opts.verbose && (d % 100 == 0 || d == work.size())) {
                    std::printf("\r  weights.hmq progress: %zu / %zu units (%.0f%%)",
                                d, work.size(),
                                100.0 * static_cast<double>(d) / static_cast<double>(work.size()));
                    std::fflush(stdout);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
                has_err.store(true, std::memory_order_release);
                return;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();
    if (opts.verbose) std::printf("\n");

    if (first_err) {
        ::close(wfd);
        std::rethrow_exception(first_err);
    }

    // Write 64-byte HMQ header at offset 0
    HmqFileHeader hdr{};
    std::memcpy(hdr.magic, kHmqMagic, sizeof(hdr.magic));
    hdr.version = kHmqFormatVersion;
    hdr.group_size = kGroupSize;
    hdr.quant_mode = static_cast<uint32_t>(opts.mode);
    hdr.tensor_align = static_cast<uint32_t>(kTensorAlign);
    hdr.tensor_count = manifest.tensors.size();
    hdr.payload_bytes = total_weights_bytes;
    try {
        pwrite_all(wfd, &hdr, sizeof(hdr), 0);
    } catch (...) {
        ::close(wfd);
        throw;
    }
    ::close(wfd);

    const auto t_w1 = std::chrono::steady_clock::now();
    stats.elapsed_weights_sec = std::chrono::duration<double>(t_w1 - t_w0).count();
    if (opts.verbose) {
        std::printf("  weights.hmq written in %.2f s (%.2f GB/s out)\n",
                    stats.elapsed_weights_sec,
                    static_cast<double>(total_weights_bytes) / 1e9 / std::max(1e-6, stats.elapsed_weights_sec));
        std::fflush(stdout);
    }

    // Write optional CPU-mmap embed.bin
    const auto embed_path = opts.dst_dir / "embed.bin";
    if (embed_plan_idx >= 0 && total_embed_bytes > 0) {
        const auto& emb_item = plan[static_cast<size_t>(embed_plan_idx)];
        int efd = open_output_file(embed_path, total_embed_bytes);
        try {
            const TensorView tv = reader.get_tensor(emb_item.src_names[0]);
            constexpr size_t kCopyBlock = 16u * 1024u * 1024u;
            size_t pos = 0;
            while (pos < tv.nbytes) {
                const size_t n = std::min(kCopyBlock, tv.nbytes - pos);
                pwrite_all(efd, tv.data + pos, n, pos);
                pos += n;
            }
            reader.release_tensor_pages(emb_item.src_names[0]);
        } catch (...) {
            ::close(efd);
            throw;
        }
        ::close(efd);
    }

    // Release source safetensors & calibration mappings before hashing destination files
    calib_pkg.close();
    reader.close();

    // Copy tokenizer & config assets so destination checkpoint is self-contained
    static const char* kAuxFiles[] = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    };
    for (const char* f : kAuxFiles) {
        const auto src_f = opts.src_dir / f;
        if (std::filesystem::exists(src_f)) {
            std::filesystem::copy_file(src_f, opts.dst_dir / f,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    // Compute provenance content_blake3 (P0.5 / ABI v2) and validate BEFORE saving manifest.json!
    manifest.content_blake3 = compute_dory2_content_blake3(manifest, opts.src_dir, weights_path, embed_path);
    manifest.dory2_config.content_blake3 = manifest.content_blake3;
    manifest.sync_dory2_compat_config();
    manifest.rebuild_index();
    manifest.validate(opts.dst_dir);
    manifest.save_to_file(opts.dst_dir / "manifest.json");

    const auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_total_sec = std::chrono::duration<double>(t_end - t_start).count();
    if (opts.verbose) {
        std::printf("  content_blake3 : %s\n", manifest.content_blake3.c_str());
        std::printf("[HeavyMetal] Dory 2.0 HMQ v1 conversion done in %.2f s -> %s\n",
                    stats.elapsed_total_sec, opts.dst_dir.c_str());
    }
    return stats;
}

} // namespace hm
