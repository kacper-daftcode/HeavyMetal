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

constexpr uint32_t kNemoChonkConverterAbiV2 = 2u;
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
        throw std::runtime_error(
            std::string("calib_manifest.json field '") + field + "' must be a non-negative integer");
    }
    return static_cast<uint64_t>(v.as_int());
}

uint32_t require_calib_u32(const JsonValue& v, const char* field) {
    const uint64_t u = require_calib_u64(v, field);
    if (u > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(
            std::string("calib_manifest.json field '") + field + "' overflows uint32");
    }
    return static_cast<uint32_t>(u);
}

std::string require_calib_str(const JsonValue& obj, const char* field) {
    const JsonValue& v = obj.at(field);
    if (!v.is_string()) {
        throw std::runtime_error(
            std::string("calib_manifest.json field '") + field + "' must be a string");
    }
    return v.as_string();
}

void pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        const ssize_t r = ::pwrite(fd, p + written, nbytes - written, static_cast<off_t>(offset + written));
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
#ifdef __APPLE__
    ::fcntl(fd, F_NOCACHE, 1);
#endif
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

struct NemoChonkCalibRecord {
    std::string src_name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    uint32_t group_size = 0;
    uint32_t rht_seed = 0;
    uint64_t codes_offset = 0;
    uint64_t codes_bytes = 0;
    uint64_t scales_offset = 0;
    uint64_t scales_bytes = 0;
    std::string codes_blake3;
    std::string scales_blake3;
};

class NemoChonkCalibPackage {
public:
    NemoChonkCalibPackage() = default;
    NemoChonkCalibPackage(const NemoChonkCalibPackage&) = delete;
    NemoChonkCalibPackage& operator=(const NemoChonkCalibPackage&) = delete;
    ~NemoChonkCalibPackage() { close(); }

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

    const NemoChonkCalibRecord& get(const std::string& src_name) const {
        auto it = records_.find(src_name);
        if (it == records_.end()) {
            throw std::runtime_error("Missing calibrated NemoChonk tensor record: " + src_name);
        }
        return it->second;
    }

    const uint8_t* codes_ptr(const NemoChonkCalibRecord& rec) const noexcept {
        return static_cast<const uint8_t*>(addr_) + rec.codes_offset;
    }

    const uint8_t* scales_ptr(const NemoChonkCalibRecord& rec) const noexcept {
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
        root_ = JsonValue::parse(read_binary_file(manifest_path));
        if (!root_.is_object()) {
            throw std::runtime_error("calib_manifest.json root must be a JSON object");
        }

        const std::string format = require_calib_str(root_, "format");
        if (format != "hm_nemochonk_calib_v1") {
            throw std::runtime_error(
                "Unsupported calib_manifest.json format '" + format + "' (expected 'hm_nemochonk_calib_v1')");
        }
        if (require_calib_str(root_, "target_mode") != "5b6b") {
            throw std::runtime_error("calib_manifest.json target_mode must be '5b6b'");
        }
        if (require_calib_str(root_, "sign_algo") != "hm_rht_sign_v1") {
            throw std::runtime_error("calib_manifest.json sign_algo must be 'hm_rht_sign_v1'");
        }
        if (require_calib_str(root_, "codebook_id") != "lm5_v1") {
            throw std::runtime_error("calib_manifest.json codebook_id must be 'lm5_v1'");
        }

        const std::string corpus_sha = require_calib_str(root_, "calib_corpus_sha256");
        if (!is_valid_lower_hex64(corpus_sha)) {
            throw std::runtime_error("calib_manifest.json 'calib_corpus_sha256' must be 64-lowercase-hex");
        }
        if (require_calib_str(root_, "calib_schedule").empty()) {
            throw std::runtime_error("calib_manifest.json 'calib_schedule' must be non-empty");
        }
        const JsonValue& damp_v = root_.at("hessian_damp");
        if (!damp_v.is_number() || !std::isfinite(damp_v.as_double()) || damp_v.as_double() <= 0.0) {
            throw std::runtime_error("calib_manifest.json 'hessian_damp' must be finite and > 0");
        }

        // Source params.json provenance match
        const std::string exp_params_b3 = compute_file_blake3_hex(src_dir / "params.json");
        const std::string got_params_b3 = require_calib_str(root_, "source_params_blake3");
        if (got_params_b3 != exp_params_b3) {
            throw std::runtime_error(
                "calib_manifest.json source_params_blake3 mismatch: calib=" + got_params_b3 +
                ", source params.json=" + exp_params_b3);
        }

        // Source index provenance match (if consolidated.safetensors.index.json exists)
        const auto idx_path = src_dir / "consolidated.safetensors.index.json";
        if (std::filesystem::exists(idx_path, ec)) {
            const std::string exp_idx_b3 = compute_file_blake3_hex(idx_path);
            const std::string got_idx_b3 = require_calib_str(root_, "source_weights_index_blake3");
            if (got_idx_b3 != exp_idx_b3) {
                throw std::runtime_error("calib_manifest.json source_weights_index_blake3 mismatch");
            }
        }

        // Source tekken.json provenance match (if present)
        const auto tek_path = src_dir / "tekken.json";
        if (std::filesystem::exists(tek_path, ec)) {
            const std::string exp_tek_b3 = compute_file_blake3_hex(tek_path);
            const std::string got_tek_b3 = require_calib_str(root_, "tekken_blake3");
            if (got_tek_b3 != exp_tek_b3) {
                throw std::runtime_error("calib_manifest.json tekken_blake3 mismatch");
            }
        }

        // Whole-file calib_tensors.bin BLAKE3 check
        const std::string exp_bin_b3 = compute_file_blake3_hex(bin_path_);
        const std::string got_bin_b3 = require_calib_str(root_, "tensors_bin_blake3");
        if (got_bin_b3 != exp_bin_b3) {
            throw std::runtime_error(
                "calib_manifest.json tensors_bin_blake3 mismatch: manifest=" + got_bin_b3 +
                ", disk=" + exp_bin_b3);
        }
    }

    void load_and_validate_tensors(
        const std::vector<NemoChonkConversionItem>& plan,
        int nthreads
    ) {
        fd_ = ::open(bin_path_.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open calib_tensors.bin: " + bin_path_.string());
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            close();
            throw std::runtime_error("Invalid or empty calib_tensors.bin: " + bin_path_.string());
        }
        size_ = static_cast<size_t>(st.st_size);
        addr_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (addr_ == MAP_FAILED) {
            addr_ = nullptr;
            close();
            throw std::runtime_error("mmap failed on calib_tensors.bin: " + bin_path_.string());
        }

        struct ExpectedCalib {
            DType dtype = DType::BF16;
            std::vector<int64_t> shape;
            uint32_t group_size = 0;
            uint32_t rht_seed = 0;
            uint64_t codes_bytes = 0;
            uint64_t scales_bytes = 0;
        };
        std::unordered_map<std::string, ExpectedCalib> expected;
        expected.reserve(400);

        for (const auto& item : plan) {
            if (item.kind != NemoChonkOpKind::QuantizeSingle &&
                item.kind != NemoChonkOpKind::QuantizeFusedAxis0) {
                continue;
            }
            if (item.dst_dtype != DType::RHT128_LM5_G128 &&
                item.dst_dtype != DType::AFFINE6_G64 &&
                item.dst_dtype != DType::AFFINE6_G64_T_INLINE) {
                throw std::runtime_error(
                    "Unexpected quantized dtype in NemoChonk 5b6b plan for " + item.dst_name);
            }
            const size_t n_members = item.splits.empty() ? 1u : item.splits.size();
            const int64_t K = item.dst_shape[1];
            for (size_t s = 0; s < n_members; ++s) {
                const std::string& src_name = item.src_names[s];
                const int64_t N = item.splits.empty() ? item.dst_shape[0] : item.splits[s].dim0_size;
                ExpectedCalib exp;
                exp.dtype = item.dst_dtype;
                exp.shape = {N, K};
                exp.group_size = (item.dst_dtype == DType::RHT128_LM5_G128) ? kRhtLm5GroupSize : kGroupSize;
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
                    throw std::runtime_error("Duplicate quantized source tensor in plan: " + src_name);
                }
            }
        }

        const JsonValue& tensors_val = root_.at("tensors");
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
            NemoChonkCalibRecord rec;
            rec.src_name = require_calib_str(to, "src_name");
            if (records_.find(rec.src_name) != records_.end()) {
                throw std::runtime_error("Duplicate tensor in calib_manifest.json: " + rec.src_name);
            }
            auto exp_it = expected.find(rec.src_name);
            if (exp_it == expected.end()) {
                // Allow a full calib package to contain optional lm_head / mtp tensors if user passed --head-bf16 / --no-mtp
                continue;
            }
            const ExpectedCalib& exp = exp_it->second;

            const std::string dt_str = require_calib_str(to, "dtype");
            if (!parse_dtype(dt_str, rec.dtype) || rec.dtype != exp.dtype) {
                throw std::runtime_error(
                    "calib_manifest.json dtype mismatch for '" + rec.src_name + "': got '" + dt_str +
                    "', expected '" + std::string(dtype_name(exp.dtype)) + "'");
            }
            for (const auto& dv : to.at("shape").as_array()) {
                rec.shape.push_back(dv.as_int());
            }
            if (rec.shape != exp.shape) {
                throw std::runtime_error("calib_manifest.json shape mismatch for '" + rec.src_name + "'");
            }
            rec.group_size = require_calib_u32(to.at("group_size"), "group_size");
            if (rec.group_size != exp.group_size) {
                throw std::runtime_error("calib_manifest.json group_size mismatch for '" + rec.src_name + "'");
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

            if (rec.codes_bytes != exp.codes_bytes || rec.scales_bytes != exp.scales_bytes) {
                throw std::runtime_error("calib_manifest.json payload byte size mismatch for '" + rec.src_name + "'");
            }
            if ((rec.codes_offset % kCalibBinAlign) != 0u || (rec.scales_offset % kCalibBinAlign) != 0u) {
                throw std::runtime_error("calib_manifest.json offset not 64-byte aligned for '" + rec.src_name + "'");
            }
            uint64_t codes_end = 0, scales_end = 0;
            if (__builtin_add_overflow(rec.codes_offset, rec.codes_bytes, &codes_end) || codes_end > size_ ||
                __builtin_add_overflow(rec.scales_offset, rec.scales_bytes, &scales_end) || scales_end > size_) {
                throw std::runtime_error("calib_manifest.json slice out of bounds for '" + rec.src_name + "'");
            }
            intervals.push_back({rec.codes_offset, codes_end, rec.src_name + ":codes"});
            intervals.push_back({rec.scales_offset, scales_end, rec.src_name + ":scales"});

            rec.codes_blake3 = require_calib_str(to, "codes_blake3");
            rec.scales_blake3 = require_calib_str(to, "scales_blake3");
            if (!is_valid_lower_hex64(rec.codes_blake3) || !is_valid_lower_hex64(rec.scales_blake3)) {
                throw std::runtime_error("calib_manifest.json invalid BLAKE3 digest for '" + rec.src_name + "'");
            }
            record_order.push_back(rec.src_name);
            records_.emplace(rec.src_name, std::move(rec));
        }

        if (records_.size() != expected.size()) {
            std::vector<std::string> missing;
            for (const auto& [name, _] : expected) {
                if (records_.find(name) == records_.end()) missing.push_back(name);
            }
            std::sort(missing.begin(), missing.end());
            throw std::runtime_error(
                "calib_manifest.json missing " + std::to_string(missing.size()) + " of " +
                std::to_string(expected.size()) + " required quantized tensors (first: " + missing.front() + ")");
        }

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

        // Parallel per-tensor BLAKE3 + code bounds + scale finiteness checks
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

                    if (blake3(c_ptr, static_cast<size_t>(rec.codes_bytes)).to_hex() != rec.codes_blake3) {
                        throw std::runtime_error("codes_blake3 mismatch for '" + rec.src_name + "'");
                    }
                    if (blake3(s_ptr, static_cast<size_t>(rec.scales_bytes)).to_hex() != rec.scales_blake3) {
                        throw std::runtime_error("scales_blake3 mismatch for '" + rec.src_name + "'");
                    }
                    const uint8_t max_code = (rec.dtype == DType::RHT128_LM5_G128) ? 31u : 63u;
                    for (uint64_t j = 0; j < rec.codes_bytes; ++j) {
                        if (c_ptr[j] > max_code) {
                            throw std::runtime_error("code out of range in '" + rec.src_name + "'");
                        }
                    }
                    if (rec.dtype == DType::RHT128_LM5_G128) {
                        const uint64_t n_sc = rec.scales_bytes / sizeof(uint16_t);
                        const auto* sc = reinterpret_cast<const uint16_t*>(s_ptr);
                        for (uint64_t j = 0; j < n_sc; ++j) {
                            const uint16_t bits = sc[j];
                            if ((bits & 0x7C00u) == 0x7C00u ||
                                ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u)) {
                                throw std::runtime_error("invalid FP16 scale in '" + rec.src_name + "'");
                            }
                        }
                    } else {
                        const uint64_t n_sb = rec.scales_bytes / sizeof(AffineScaleBias);
                        const auto* sb = reinterpret_cast<const AffineScaleBias*>(s_ptr);
                        for (uint64_t j = 0; j < n_sb; ++j) {
                            if ((sb[j].scale.bits & 0x7F80u) == 0x7F80u ||
                                (sb[j].bias.bits & 0x7F80u) == 0x7F80u ||
                                bf16_to_float(sb[j].scale) < 0.0f) {
                                throw std::runtime_error("invalid BF16 scale/bias in '" + rec.src_name + "'");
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
    std::unordered_map<std::string, NemoChonkCalibRecord> records_;
};

struct DenseWorkUnit {
    size_t plan_idx = 0;
    size_t src_sub_idx = 0;
    size_t row_begin = 0;
    size_t row_count = 0;
    uint64_t dst_row_offset = 0;
    bool is_last_chunk_of_src = false;
};

std::string compute_nemochonk_content_blake3(
    const HmqManifest& manifest,
    const std::filesystem::path& src_dir,
    const std::string& weights_hex,
    const std::string& vision_hex,
    const std::string& embed_hex
) {
    Blake3Hasher h;
    h.update("HM_NEMOCHONK_CONTENT_V2");
    h.update_u32_le(manifest.converter_abi_version);
    const std::string_view qm = quant_mode_name(manifest.quant_mode);
    h.update_u32_le(static_cast<uint32_t>(qm.size()));
    h.update(qm);
    h.update_u32_le(manifest.head_bf16 ? 1u : 0u);
    h.update_u64_le(manifest.weights_file_bytes);
    h.update_u64_le(manifest.vision_file_bytes);
    h.update_u64_le(manifest.embed_file_bytes);
    h.update_u32_le(static_cast<uint32_t>(manifest.rht_sign_algo.size()));
    h.update(manifest.rht_sign_algo);
    h.update_u32_le(static_cast<uint32_t>(manifest.lm5_codebook_id.size()));
    h.update(manifest.lm5_codebook_id);
    h.update_u32_le(static_cast<uint32_t>(manifest.calibration_digest.size()));
    h.update(manifest.calibration_digest);

    // Hash source params.json
    {
        const std::string params_bytes = read_binary_file(src_dir / "params.json");
        h.update_u64_le(params_bytes.size());
        h.update(params_bytes);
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
        h.update_u32_le(t.rht_seed);
        h.update_u32_le(static_cast<uint32_t>(t.splits.size()));
        for (const auto& sp : t.splits) {
            h.update_u32_le(static_cast<uint32_t>(sp.name.size()));
            h.update(sp.name);
            h.update_u64_le(static_cast<uint64_t>(sp.dim0_size));
        }
    }

    h.update(weights_hex);
    if (!vision_hex.empty()) h.update(vision_hex);
    if (!embed_hex.empty()) h.update(embed_hex);
    return h.finalize().to_hex();
}

} // namespace

ConvertStats convert_nemochonk_to_hmq(const ConvertOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    ConvertStats stats;

    const auto params_path = opts.src_dir / "params.json";
    if (!std::filesystem::exists(params_path)) {
        throw std::runtime_error("Missing params.json in NemoChonk source dir: " + opts.src_dir.string());
    }
    if (opts.mode != QuantMode::BF16 && opts.mode != QuantMode::Dory5b6b) {
        throw std::runtime_error(
            "Unsupported QuantMode '" + std::string(quant_mode_name(opts.mode)) +
            "' for NemoChonk (expected 'bf16' or '5b6b')");
    }

    const bool is_5b6b = (opts.mode == QuantMode::Dory5b6b);
    if (!is_5b6b && !opts.calib_dir.empty()) {
        throw std::runtime_error("--calib-dir is only supported with NemoChonk --mode 5b6b");
    }
    const bool use_calib = is_5b6b && !opts.calib_dir.empty();
    const int nthreads = (opts.num_threads > 0)
                             ? opts.num_threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    NemoChonkConfig cfg = parse_nemochonk_params_file(params_path);
    cfg.converter_abi_version = static_cast<int>(kNemoChonkConverterAbiV2);
    if (opts.no_mtp) cfg.mtp_n_layers = 0;

    NemoChonkCalibPackage calib_pkg;
    if (use_calib) {
        if (opts.verbose) {
            std::printf("[HeavyMetal] Validating NemoChonk 5b6b calibration package: %s\n", opts.calib_dir.c_str());
            std::fflush(stdout);
        }
        calib_pkg.validate_provenance_header(opts.calib_dir, opts.src_dir);
    }

    SafetensorsReader reader;
    reader.open(opts.src_dir);
    stats.source_tensor_count = reader.metadata().size();

    size_t skipped_qscale = 0;
    auto plan = build_nemochonk_conversion_plan(
        cfg, reader.metadata(), opts.mode, opts.head_bf16,
        opts.cpu_embed, opts.no_mtp, opts.no_vision, &skipped_qscale
    );
    stats.output_tensor_count = plan.size();

    if (use_calib) {
        calib_pkg.load_and_validate_tensors(plan, nthreads);
    }

    std::filesystem::create_directories(opts.dst_dir);

    // Lay out exact 128-byte aligned offsets for weights.hmq, vision.hmq, and embed.bin
    uint64_t weights_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    uint64_t vision_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    uint64_t embed_cursor = 0;
    uint64_t vision_tensor_count = 0;

    HmqManifest manifest;
    manifest.format_version = kHmqFormatVersion;
    manifest.converter_abi_version = kNemoChonkConverterAbiV2;
    manifest.model_type = "nemochonk";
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
    manifest.nemochonk_config = cfg;
    manifest.tensors.reserve(plan.size());

    int embed_plan_idx = -1;
    std::vector<size_t> expert_plan_indices;
    std::vector<size_t> vision_plan_indices;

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
        if (item.dst_dtype == DType::RHT128_LM5_G128) {
            entry.group_size = kRhtLm5GroupSize;
        } else if (item.dst_dtype == DType::MXFP4_G32 || item.dst_dtype == DType::MXFP4_G32_T) {
            entry.group_size = kMxfp4GroupSize;
        } else if (entry.is_quantized()) {
            entry.group_size = kGroupSize;
        } else {
            entry.group_size = 0u;
        }
        entry.rht_seed = item.rht_seed;
        entry.splits = item.splits;

        if (item.dst_file == "embed.bin") {
            embed_plan_idx = static_cast<int>(i);
            entry.data_offset = embed_cursor;
            embed_cursor = align_up(embed_cursor + data_bytes, kPageSize);
        } else if (item.dst_file == "vision.hmq") {
            vision_plan_indices.push_back(i);
            ++vision_tensor_count;
            vision_cursor = align_up(vision_cursor, kTensorAlign);
            entry.data_offset = vision_cursor;
            vision_cursor += data_bytes;
        } else {
            weights_cursor = align_up(weights_cursor, kTensorAlign);
            entry.data_offset = weights_cursor;
            weights_cursor += data_bytes;
            if (sb_bytes > 0) {
                weights_cursor = align_up(weights_cursor, kTensorAlign);
                entry.sb_offset = weights_cursor;
                weights_cursor += sb_bytes;
            }
            if (item.kind == NemoChonkOpKind::StackMxfp4RowMajor ||
                item.kind == NemoChonkOpKind::StackMxfp4Transposed) {
                expert_plan_indices.push_back(i);
            }
        }
        manifest.tensors.push_back(std::move(entry));
    }

    const uint64_t total_weights_bytes = align_up(weights_cursor, kPageSize);
    const uint64_t total_vision_bytes = (vision_tensor_count > 0) ? align_up(vision_cursor, kPageSize) : 0u;
    const uint64_t total_embed_bytes = align_up(embed_cursor, kPageSize);

    manifest.weights_file_bytes = total_weights_bytes;
    manifest.vision_file_bytes = total_vision_bytes;
    manifest.ple_file_bytes = 0;
    manifest.embed_file_bytes = total_embed_bytes;

    stats.weights_bytes = total_weights_bytes;
    stats.vision_bytes = total_vision_bytes;
    stats.embed_bytes = total_embed_bytes;
    stats.ple_bytes = 0;

    if (opts.verbose) {
        std::printf("[HeavyMetal] Converting Mistral 5 Nano / NemoChonk-Nano-95B (mode=%s%s%s%s, abi=v2) using %d threads\n",
                    quant_mode_name(opts.mode).data(),
                    manifest.head_bf16 ? ", head=bf16" : ", head=6b",
                    opts.cpu_embed ? ", embed=cpu_mmap" : ", embed=gpu",
                    is_5b6b ? (use_calib ? ", source=calibrated" : ", source=rtn_fallback") : "",
                    nthreads);
        if (is_5b6b && !use_calib) {
            std::printf("  [Note] Running fast pure-C++ RTN fallback (pass --calib-dir or run tools/nemochonk_calibrate.py for Hessian LDLQ/GPTQ!)\n");
        }
        std::printf("  Source tensors : %zu across %zu shards (%zu skipped *.qscale_weight metadata, 100%% accounted)\n",
                    stats.source_tensor_count, reader.shard_count(), skipped_qscale);
        std::printf("  Output tensors : %zu (%llu vision in vision.hmq)\n",
                    stats.output_tensor_count, static_cast<unsigned long long>(vision_tensor_count));
        std::printf("  weights.hmq    : %.3f GiB (%llu B, 16 KiB page-aligned)\n",
                    static_cast<double>(total_weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_weights_bytes));
        if (total_vision_bytes > 0) {
            std::printf("  vision.hmq     : %.3f GiB (%llu B, lossless BF16)\n",
                        static_cast<double>(total_vision_bytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(total_vision_bytes));
        }
        if (total_embed_bytes > 0) {
            std::printf("  embed.bin      : %.3f GiB (%llu B, lossless BF16 CPU mmap)\n",
                        static_cast<double>(total_embed_bytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(total_embed_bytes));
        }
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Phase A: Write all non-expert dense trunk / head / MTP tensors -> weights.hmq
    // -------------------------------------------------------------------------
    const auto t_w0 = std::chrono::steady_clock::now();
    const auto weights_path = opts.dst_dir / "weights.hmq";
    int wfd = open_output_file(weights_path, total_weights_bytes);

    std::vector<DenseWorkUnit> dense_work;
    dense_work.reserve(2048);
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        if (item.dst_file != "weights.hmq") continue;
        if (item.kind == NemoChonkOpKind::StackMxfp4RowMajor ||
            item.kind == NemoChonkOpKind::StackMxfp4Transposed) {
            continue; // Streamed layer-by-layer in Phase B!
        }

        if (item.kind == NemoChonkOpKind::FusedAxis0Bf16 ||
            item.kind == NemoChonkOpKind::QuantizeFusedAxis0) {
            uint64_t dst_row = 0;
            for (size_t s = 0; s < item.src_names.size(); ++s) {
                const auto& sm = reader.metadata().at(item.src_names[s]);
                const size_t nrows = static_cast<size_t>(sm.shape[0]);
                constexpr size_t kChunkRows = 4096;
                for (size_t r0 = 0; r0 < nrows; r0 += kChunkRows) {
                    const size_t rc = std::min(kChunkRows, nrows - r0);
                    dense_work.push_back({i, s, r0, rc, dst_row + r0, (r0 + rc >= nrows)});
                }
                dst_row += nrows;
            }
        } else if (item.kind == NemoChonkOpKind::QuantizeSingle &&
                   item.dst_dtype == DType::AFFINE6_G64_T_INLINE) {
            const auto& entry = manifest.tensors[i];
            const size_t K = static_cast<size_t>(entry.shape[1]);
            constexpr size_t kChunkCols = 1024;
            for (size_t c0 = 0; c0 < K; c0 += kChunkCols) {
                const size_t cc = std::min(kChunkCols, K - c0);
                dense_work.push_back({i, 0, c0, cc, c0, false});
            }
        } else if (item.kind == NemoChonkOpKind::QuantizeSingle) {
            const auto& entry = manifest.tensors[i];
            const size_t K = static_cast<size_t>(entry.shape.back());
            const size_t total_rows = static_cast<size_t>(entry.numel() / static_cast<int64_t>(K));
            const size_t chunk_rows = (total_rows > 8192) ? 8192 : total_rows;
            for (size_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
                const size_t rc = std::min(chunk_rows, total_rows - r0);
                dense_work.push_back({i, 0, r0, rc, r0, (r0 + rc >= total_rows)});
            }
        } else {
            dense_work.push_back({i, 0, 0, 0, 0, true});
        }
    }

    {
        std::atomic<size_t> next_work{0};
        std::atomic<bool> has_err{false};
        std::mutex err_mtx;
        std::exception_ptr first_err = nullptr;

        auto dense_worker = [&]() {
            std::vector<uint8_t> q_buf;
            std::vector<AffineScaleBias> sb_buf;
            std::vector<uint16_t> fp16_sc_buf;
            std::vector<float> fp32_buf;

            while (true) {
                if (has_err.load(std::memory_order_acquire)) return;
                const size_t wi = next_work.fetch_add(1, std::memory_order_relaxed);
                if (wi >= dense_work.size()) break;

                try {
                    const auto& wu = dense_work[wi];
                    const auto& item = plan[wu.plan_idx];
                    const auto& entry = manifest.tensors[wu.plan_idx];

                    switch (item.kind) {
                        case NemoChonkOpKind::CopyRaw: {
                            const TensorView tv = reader.get_tensor(item.src_names[0]);
                            if (tv.nbytes != entry.data_bytes) {
                                throw std::runtime_error("CopyRaw byte size mismatch for: " + entry.name);
                            }
                            constexpr size_t kCopyBlock = 16u * 1024u * 1024u;
                            size_t pos = 0;
                            while (pos < tv.nbytes) {
                                const size_t n = std::min(kCopyBlock, tv.nbytes - pos);
                                pwrite_all(wfd, tv.data + pos, n, entry.data_offset + pos);
                                pos += n;
                            }
                            reader.release_tensor_pages(item.src_names[0]);
                            break;
                        }
                        case NemoChonkOpKind::Bf16ToFp32: {
                            const TensorView tv = reader.get_tensor(item.src_names[0]);
                            const size_t n = static_cast<size_t>(entry.numel());
                            const auto* src = reinterpret_cast<const bf16_t*>(tv.data);
                            fp32_buf.resize(n);
                            for (size_t j = 0; j < n; ++j) fp32_buf[j] = bf16_to_float(src[j]);
                            pwrite_all(wfd, fp32_buf.data(), n * sizeof(float), entry.data_offset);
                            reader.release_tensor_pages(item.src_names[0]);
                            break;
                        }
                        case NemoChonkOpKind::FusedAxis0Bf16ToFp32: {
                            const size_t total_n = static_cast<size_t>(entry.numel());
                            fp32_buf.clear();
                            fp32_buf.reserve(total_n);
                            for (const auto& sname : item.src_names) {
                                const TensorView tv = reader.get_tensor(sname);
                                const size_t m = tv.nbytes / sizeof(bf16_t);
                                const auto* src = reinterpret_cast<const bf16_t*>(tv.data);
                                for (size_t j = 0; j < m; ++j) fp32_buf.push_back(bf16_to_float(src[j]));
                                reader.release_tensor_pages(sname);
                            }
                            if (fp32_buf.size() * sizeof(float) != entry.data_bytes) {
                                throw std::runtime_error("FusedAxis0Bf16ToFp32 size mismatch: " + entry.name);
                            }
                            pwrite_all(wfd, fp32_buf.data(), entry.data_bytes, entry.data_offset);
                            break;
                        }
                        case NemoChonkOpKind::FusedAxis0Bf16: {
                            const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                            const size_t K = static_cast<size_t>(entry.shape.back());
                            const size_t slice_bytes = wu.row_count * K * sizeof(bf16_t);
                            const uint8_t* src_ptr = tv.data + wu.row_begin * K * sizeof(bf16_t);
                            const uint64_t dst_off = entry.data_offset + wu.dst_row_offset * K * sizeof(bf16_t);
                            pwrite_all(wfd, src_ptr, slice_bytes, dst_off);
                            break;
                        }
                        case NemoChonkOpKind::QuantizeSingle:
                        case NemoChonkOpKind::QuantizeFusedAxis0: {
                            if (entry.dtype == DType::RHT128_LM5_G128) {
                                const size_t K = static_cast<size_t>(entry.shape[1]);
                                const size_t groups_per_row = K / kRhtLm5GroupSize;
                                const size_t out_sc_count = wu.row_count * groups_per_row;
                                const size_t out_q_bytes = out_sc_count * kRhtLm5GroupBytes;
                                q_buf.resize(out_q_bytes);
                                const uint64_t q_off =
                                    entry.data_offset + wu.dst_row_offset * groups_per_row * kRhtLm5GroupBytes;
                                const uint64_t sb_off =
                                    entry.sb_offset + wu.dst_row_offset * groups_per_row * sizeof(uint16_t);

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
                                                row_dst + g * kRhtLm5GroupBytes);
                                        }
                                    }
                                    pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                    pwrite_all(wfd, scales_src, out_sc_count * sizeof(uint16_t), sb_off);
                                } else {
                                    const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                                    const auto* src_bf16 =
                                        reinterpret_cast<const bf16_t*>(tv.data) + wu.row_begin * K;
                                    fp16_sc_buf.resize(out_sc_count);
                                    quantize_rows_rht128_lm5(
                                        src_bf16, wu.row_count, K, entry.rht_seed,
                                        q_buf.data(), fp16_sc_buf.data());
                                    pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                    pwrite_all(wfd, fp16_sc_buf.data(), out_sc_count * sizeof(uint16_t), sb_off);
                                }
                            } else if (entry.dtype == DType::AFFINE6_G64_T_INLINE) {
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
                                    const auto* sb_base =
                                        reinterpret_cast<const AffineScaleBias*>(calib_pkg.scales_ptr(rec));
                                    for (size_t c = 0; c < col_count; ++c) {
                                        const size_t k = col_begin + c;
                                        const uint8_t* col_codes = codes_base + k * N;
                                        const AffineScaleBias* col_sb = sb_base + k * n_groups;
                                        uint8_t* col_dst = q_buf.data() + c * col_bytes;
                                        for (size_t t = 0; t < n_tiles; ++t) {
                                            pack_affine6_t_inline_tile(
                                                col_codes + t * kAffine6TInlineTileRows,
                                                col_sb + t * 4u,
                                                col_dst + t * kAffine6TInlineTileBytes);
                                        }
                                    }
                                } else {
                                    const TensorView tv = reader.get_tensor(item.src_names[0]);
                                    const auto* src_bf16 = reinterpret_cast<const bf16_t*>(tv.data);
                                    bf16_t tile_bf16[kAffine6TInlineTileRows];
                                    for (size_t c = 0; c < col_count; ++c) {
                                        const size_t k = col_begin + c;
                                        uint8_t* col_dst = q_buf.data() + c * col_bytes;
                                        for (size_t t = 0; t < n_tiles; ++t) {
                                            const size_t row_base = t * kAffine6TInlineTileRows;
                                            for (size_t r = 0; r < kAffine6TInlineTileRows; ++r) {
                                                tile_bf16[r] = src_bf16[(row_base + r) * K + k];
                                            }
                                            quantize_affine6_t_inline_tile(
                                                tile_bf16, col_dst + t * kAffine6TInlineTileBytes);
                                        }
                                    }
                                }
                                const uint64_t dst_off =
                                    entry.data_offset + static_cast<uint64_t>(col_begin) * col_bytes;
                                pwrite_all(wfd, q_buf.data(), out_bytes, dst_off);
                            } else if (entry.dtype == DType::AFFINE6_G64) {
                                const size_t K = static_cast<size_t>(entry.shape.back());
                                const size_t groups_per_row = K / kGroupSize;
                                const size_t out_sb_count = wu.row_count * groups_per_row;
                                const size_t out_q_bytes = out_sb_count * kAffine6GroupBytes;
                                q_buf.resize(out_q_bytes);
                                const uint64_t q_off =
                                    entry.data_offset + wu.dst_row_offset * groups_per_row * kAffine6GroupBytes;
                                const uint64_t sb_off =
                                    entry.sb_offset + wu.dst_row_offset * groups_per_row * sizeof(AffineScaleBias);

                                if (use_calib) {
                                    const auto& rec = calib_pkg.get(item.src_names[wu.src_sub_idx]);
                                    const uint8_t* codes_src = calib_pkg.codes_ptr(rec) + wu.row_begin * K;
                                    const auto* sb_src =
                                        reinterpret_cast<const AffineScaleBias*>(calib_pkg.scales_ptr(rec)) +
                                        wu.row_begin * groups_per_row;
                                    for (size_t r = 0; r < wu.row_count; ++r) {
                                        const uint8_t* row_codes = codes_src + r * K;
                                        uint8_t* row_dst = q_buf.data() + r * groups_per_row * kAffine6GroupBytes;
                                        for (size_t g = 0; g < groups_per_row; ++g) {
                                            pack_affine6_group(
                                                row_codes + g * kGroupSize,
                                                row_dst + g * kAffine6GroupBytes);
                                        }
                                    }
                                    pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                    pwrite_all(wfd, sb_src, out_sb_count * sizeof(AffineScaleBias), sb_off);
                                } else {
                                    const TensorView tv = reader.get_tensor(item.src_names[wu.src_sub_idx]);
                                    const auto* src_bf16 =
                                        reinterpret_cast<const bf16_t*>(tv.data) + wu.row_begin * K;
                                    sb_buf.resize(out_sb_count);
                                    quantize_rows_affine6(
                                        src_bf16, wu.row_count, K, q_buf.data(), sb_buf.data());
                                    pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                                    pwrite_all(wfd, sb_buf.data(), out_sb_count * sizeof(AffineScaleBias), sb_off);
                                }
                            } else {
                                throw std::runtime_error(
                                    "Unsupported quantized dtype in NemoChonk converter: " + entry.name);
                            }
                            break;
                        }
                        case NemoChonkOpKind::StackMxfp4RowMajor:
                        case NemoChonkOpKind::StackMxfp4Transposed:
                            break;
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
        for (int t = 0; t < nthreads; ++t) pool.emplace_back(dense_worker);
        for (auto& th : pool) th.join();
        if (first_err) {
            ::close(wfd);
            std::rethrow_exception(first_err);
        }
    }

    // Release page cache for all dense source tensors before streaming 46.22 GiB of MXFP4 experts!
    for (const auto& item : plan) {
        if (item.dst_file == "weights.hmq") {
            for (const auto& sn : item.src_names) reader.release_tensor_pages(sn);
        }
    }

    if (opts.verbose) {
        const double dt_dense =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_w0).count();
        std::printf("  Dense trunk + head + MTP written in %.2f s\n", dt_dense);
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Phase B: Stream all 29 MoE layers (58 MXFP4 tensors, 46.22 GiB) layer-by-layer!
    // Each worker keeps only ~1.6 MiB thread-local scratch & releases source pages immediately.
    // -------------------------------------------------------------------------
    const size_t total_expert_tensors = expert_plan_indices.size();
    for (size_t ei = 0; ei < total_expert_tensors; ++ei) {
        const size_t pidx = expert_plan_indices[ei];
        const auto& item = plan[pidx];
        const auto& entry = manifest.tensors[pidx];
        const size_t E = static_cast<size_t>(entry.shape[0]);
        const size_t N = static_cast<size_t>(entry.shape[1]);
        const size_t K = static_cast<size_t>(entry.shape[2]);
        const size_t mat_q_bytes = (N * K) / 2u;
        const size_t mat_s_bytes = (N * K) / kMxfp4GroupSize;
        const bool do_transpose = (item.kind == NemoChonkOpKind::StackMxfp4Transposed);

        std::atomic<size_t> next_e{0};
        std::atomic<bool> has_err{false};
        std::mutex err_mtx;
        std::exception_ptr first_err = nullptr;

        auto expert_worker = [&]() {
            std::vector<uint8_t> dst_q;
            std::vector<uint8_t> dst_s;
            if (do_transpose) {
                dst_q.resize(mat_q_bytes);
                dst_s.resize(mat_s_bytes);
            }
            while (true) {
                if (has_err.load(std::memory_order_acquire)) return;
                const size_t e = next_e.fetch_add(1, std::memory_order_relaxed);
                if (e >= E) break;
                try {
                    const std::string q_name =
                        item.expert_src_prefix + ".experts." + std::to_string(e) + "." + item.expert_proj + ".weight";
                    const std::string s_name =
                        item.expert_src_prefix + ".experts." + std::to_string(e) + "." + item.expert_proj + ".weight_scale";
                    const TensorView tv_q = reader.get_tensor(q_name);
                    const TensorView tv_s = reader.get_tensor(s_name);
                    if (tv_q.nbytes != mat_q_bytes || tv_s.nbytes != mat_s_bytes) {
                        throw std::runtime_error("MXFP4 expert byte size mismatch: " + q_name);
                    }
                    const uint64_t q_off = entry.data_offset + static_cast<uint64_t>(e) * mat_q_bytes;
                    const uint64_t s_off = entry.sb_offset + static_cast<uint64_t>(e) * mat_s_bytes;
                    if (do_transpose) {
                        transpose_mxfp4_g32_to_t(tv_q.data, tv_s.data, N, K, dst_q.data(), dst_s.data());
                        pwrite_all(wfd, dst_q.data(), mat_q_bytes, q_off);
                        pwrite_all(wfd, dst_s.data(), mat_s_bytes, s_off);
                    } else {
                        pwrite_all(wfd, tv_q.data, mat_q_bytes, q_off);
                        pwrite_all(wfd, tv_s.data, mat_s_bytes, s_off);
                    }
                    reader.release_tensor_pages(q_name);
                    reader.release_tensor_pages(s_name);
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
        for (int t = 0; t < nthreads; ++t) pool.emplace_back(expert_worker);
        for (auto& th : pool) th.join();
        if (first_err) {
            ::close(wfd);
            std::rethrow_exception(first_err);
        }

        if (opts.verbose) {
            std::printf("\r  MXFP4 experts streamed: %zu / %zu (%s)%-12s",
                        ei + 1u, total_expert_tensors, entry.name.c_str(), "");
            std::fflush(stdout);
        }
    }
    if (opts.verbose && total_expert_tensors > 0) std::printf("\n");

    // Phase C: Write 64-byte HMQ header for weights.hmq
    {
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
    }

    const auto t_w1 = std::chrono::steady_clock::now();
    stats.elapsed_weights_sec = std::chrono::duration<double>(t_w1 - t_w0).count();
    if (opts.verbose) {
        std::printf("  weights.hmq complete in %.2f s (%.2f GB/s)\n",
                    stats.elapsed_weights_sec,
                    static_cast<double>(total_weights_bytes) / 1e9 / std::max(1e-6, stats.elapsed_weights_sec));
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Phase D: Write lossless BF16 vision.hmq (separate MTLBuffer file!)
    // -------------------------------------------------------------------------
    const auto vision_path = opts.dst_dir / "vision.hmq";
    if (total_vision_bytes > 0) {
        const auto t_v0 = std::chrono::steady_clock::now();
        int vfd = open_output_file(vision_path, total_vision_bytes);
        try {
            std::atomic<size_t> next_vi{0};
            std::atomic<bool> has_err{false};
            std::mutex err_mtx;
            std::exception_ptr first_err = nullptr;

            auto vision_worker = [&]() {
                while (true) {
                    if (has_err.load(std::memory_order_acquire)) return;
                    const size_t vi = next_vi.fetch_add(1, std::memory_order_relaxed);
                    if (vi >= vision_plan_indices.size()) break;
                    try {
                        const size_t pidx = vision_plan_indices[vi];
                        const auto& item = plan[pidx];
                        const auto& entry = manifest.tensors[pidx];
                        if (item.kind == NemoChonkOpKind::CopyRaw) {
                            const TensorView tv = reader.get_tensor(item.src_names[0]);
                            if (tv.nbytes != entry.data_bytes) {
                                throw std::runtime_error("Vision CopyRaw size mismatch: " + entry.name);
                            }
                            pwrite_all(vfd, tv.data, tv.nbytes, entry.data_offset);
                            reader.release_tensor_pages(item.src_names[0]);
                        } else if (item.kind == NemoChonkOpKind::FusedAxis0Bf16) {
                            uint64_t off = entry.data_offset;
                            for (const auto& sn : item.src_names) {
                                const TensorView tv = reader.get_tensor(sn);
                                pwrite_all(vfd, tv.data, tv.nbytes, off);
                                off += tv.nbytes;
                                reader.release_tensor_pages(sn);
                            }
                        } else {
                            throw std::runtime_error("Unexpected vision op kind for: " + entry.name);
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
            for (int t = 0; t < nthreads; ++t) pool.emplace_back(vision_worker);
            for (auto& th : pool) th.join();
            if (first_err) std::rethrow_exception(first_err);

            HmqFileHeader vhdr{};
            std::memcpy(vhdr.magic, kHmqMagic, sizeof(vhdr.magic));
            vhdr.version = kHmqFormatVersion;
            vhdr.group_size = kGroupSize;
            vhdr.quant_mode = static_cast<uint32_t>(QuantMode::BF16);
            vhdr.tensor_align = static_cast<uint32_t>(kTensorAlign);
            vhdr.tensor_count = vision_tensor_count;
            vhdr.payload_bytes = total_vision_bytes;
            pwrite_all(vfd, &vhdr, sizeof(vhdr), 0);
        } catch (...) {
            ::close(vfd);
            throw;
        }
        ::close(vfd);
        if (opts.verbose) {
            const double dt_v =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count();
            std::printf("  vision.hmq written in %.2f s (%.2f GB/s)\n",
                        dt_v, static_cast<double>(total_vision_bytes) / 1e9 / std::max(1e-6, dt_v));
            std::fflush(stdout);
        }
    }

    // -------------------------------------------------------------------------
    // Phase E: Write CPU-mmap embed.bin (1.500 GiB lossless BF16)
    // -------------------------------------------------------------------------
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

    // Release source & calibration mappings before hashing destination files
    calib_pkg.close();
    reader.close();

    // Copy params.json and tekken.json so destination directory is 100% self-contained
    static const char* kAuxFiles[] = {
        "params.json",
        "tekken.json",
    };
    for (const char* f : kAuxFiles) {
        const auto src_f = opts.src_dir / f;
        if (std::filesystem::exists(src_f)) {
            std::filesystem::copy_file(src_f, opts.dst_dir / f,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    // Compute BLAKE3-256 digests of weights.hmq, vision.hmq, and embed.bin (concurrently!)
    std::string weights_hex, vision_hex, embed_hex;
    {
        std::exception_ptr hash_err;
        std::mutex h_mtx;
        auto hash_task = [&](const std::filesystem::path& p, std::string& out) {
            try {
                out = compute_file_blake3_hex(p);
            } catch (...) {
                std::lock_guard<std::mutex> lk(h_mtx);
                if (!hash_err) hash_err = std::current_exception();
            }
        };
        std::vector<std::thread> hthreads;
        hthreads.emplace_back(hash_task, weights_path, std::ref(weights_hex));
        if (total_vision_bytes > 0) {
            hthreads.emplace_back(hash_task, vision_path, std::ref(vision_hex));
        }
        if (total_embed_bytes > 0) {
            hthreads.emplace_back(hash_task, embed_path, std::ref(embed_hex));
        }
        for (auto& th : hthreads) th.join();
        if (hash_err) std::rethrow_exception(hash_err);
    }

    manifest.vision_blake3 = vision_hex;
    manifest.content_blake3 =
        compute_nemochonk_content_blake3(manifest, opts.src_dir, weights_hex, vision_hex, embed_hex);
    manifest.nemochonk_config.content_blake3 = manifest.content_blake3;
    manifest.sync_nemochonk_compat_config();
    manifest.rebuild_index();
    manifest.validate(opts.dst_dir);
    manifest.save_to_file(opts.dst_dir / "manifest.json");

    const auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_total_sec = std::chrono::duration<double>(t_end - t_start).count();
    if (opts.verbose) {
        std::printf("  content_blake3 : %s\n", manifest.content_blake3.c_str());
        if (!vision_hex.empty()) {
            std::printf("  vision_blake3  : %s\n", vision_hex.c_str());
        }
        std::printf("[HeavyMetal] NemoChonk HMQ ABI v2 conversion done in %.2f s -> %s\n",
                    stats.elapsed_total_sec, opts.dst_dir.c_str());
        std::fflush(stdout);
    }
    return stats;
}

} // namespace hm
