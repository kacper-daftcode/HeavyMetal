#include "hm/safetensors.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hm {
namespace {

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    if (!ifs) throw std::runtime_error("Cannot open file: " + p.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

size_t dtype_elem_size(DType dt) {
    switch (dt) {
        case DType::UINT8:
            return 1;
        case DType::BF16:
        case DType::FP16:
            return 2;
        case DType::FP32:
        case DType::UINT32:
            return 4;
        case DType::INT64:
            return 8;
        default:
            throw std::runtime_error("Unsupported element dtype in safetensors: " +
                                     std::string(dtype_name(dt)));
    }
}

} // namespace

SafetensorsReader::~SafetensorsReader() {
    close();
}

void SafetensorsReader::close() {
    for (auto& s : shards_) {
        if (s.addr && s.addr != MAP_FAILED) {
            ::munmap(s.addr, s.file_size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
    shards_.clear();
    locs_.clear();
    meta_.clear();
}

void SafetensorsReader::open(const std::filesystem::path& model_dir) {
    close();
    const auto hf_index_path = model_dir / "model.safetensors.index.json";
    const auto mistral_index_path = model_dir / "consolidated.safetensors.index.json";
    std::vector<std::filesystem::path> shard_files;

    auto load_index = [&](const std::filesystem::path& index_path) {
        JsonValue idx = JsonValue::parse(read_file_str(index_path));
        const auto& wm = idx.at("weight_map").as_object();
        std::set<std::string> unique_files;
        for (const auto& [tname, fname] : wm) {
            unique_files.insert(fname.as_string());
        }
        for (const auto& f : unique_files) {
            shard_files.push_back(model_dir / f);
        }
    };

    if (std::filesystem::exists(hf_index_path)) {
        load_index(hf_index_path);
    } else if (std::filesystem::exists(mistral_index_path)) {
        load_index(mistral_index_path);
    } else if (std::filesystem::exists(model_dir / "model.safetensors")) {
        shard_files.push_back(model_dir / "model.safetensors");
    } else if (std::filesystem::exists(model_dir / "consolidated.safetensors")) {
        shard_files.push_back(model_dir / "consolidated.safetensors");
    } else {
        throw std::runtime_error(
            "No safetensors index or model/consolidated.safetensors found in: " + model_dir.string());
    }

    for (const auto& sp : shard_files) {
        map_shard(sp);
    }
}

void SafetensorsReader::open_file(const std::filesystem::path& file_path) {
    close();
    map_shard(file_path);
}

void SafetensorsReader::map_shard(const std::filesystem::path& shard_path) {
    int fd = ::open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open safetensors shard: " + shard_path.string());
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed on: " + shard_path.string());
    }
    if (st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("Safetensors file too small: " + shard_path.string());
    }
    const size_t file_size = static_cast<size_t>(st.st_size);

    void* addr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed on: " + shard_path.string());
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, addr, sizeof(uint64_t));
    if (header_len > file_size - 8) {
        ::munmap(addr, file_size);
        ::close(fd);
        throw std::runtime_error("Invalid safetensors header length in: " + shard_path.string());
    }

    const size_t shard_idx = shards_.size();
    const size_t base_off = 8 + static_cast<size_t>(header_len);

    // Register mapped shard BEFORE JSON parsing so munmap/close never leak on parse/validation error.
    try {
        MappedShard ms;
        ms.path = shard_path;
        ms.fd = fd;
        ms.addr = addr;
        ms.file_size = file_size;
        ms.data_base_offset = base_off;
        shards_.push_back(std::move(ms));
    } catch (...) {
        ::munmap(addr, file_size);
        ::close(fd);
        throw;
    }

    std::string_view hdr_sv(static_cast<const char*>(addr) + 8, static_cast<size_t>(header_len));
    JsonValue hdr = JsonValue::parse(hdr_sv);

    for (const auto& [k, v] : hdr.as_object()) {
        if (k == "__metadata__") continue;
        DType dt = DType::BF16;
        const std::string& dt_str = v.at("dtype").as_string();
        if (!parse_dtype(dt_str, dt)) {
            throw std::runtime_error("Unsupported safetensors dtype '" + dt_str + "' for tensor " + k);
        }
        const size_t elem_size = dtype_elem_size(dt);
        uint64_t numel = 1;
        std::vector<int64_t> shape;
        for (const auto& d : v.at("shape").as_array()) {
            const int64_t dim = d.as_int();
            if (dim < 0) {
                throw std::runtime_error("Negative dimension in safetensors tensor: " + k);
            }
            const uint64_t udim = static_cast<uint64_t>(dim);
            if (udim > 0 && numel > std::numeric_limits<uint64_t>::max() / udim) {
                throw std::runtime_error("Tensor numel overflow in safetensors: " + k);
            }
            numel *= udim;
            shape.push_back(dim);
        }
        if (numel > std::numeric_limits<size_t>::max() / elem_size) {
            throw std::runtime_error("Tensor byte size overflow in safetensors: " + k);
        }
        const size_t expected_nbytes = static_cast<size_t>(numel) * elem_size;

        const auto& offs = v.at("data_offsets").as_array();
        if (offs.size() != 2) {
            throw std::runtime_error("Invalid data_offsets for tensor: " + k);
        }
        const int64_t raw_begin = offs[0].as_int();
        const int64_t raw_end = offs[1].as_int();
        if (raw_begin < 0 || raw_end < raw_begin) {
            throw std::runtime_error("Invalid negative or inverted data_offsets for tensor: " + k);
        }
        const size_t rel_begin = static_cast<size_t>(raw_begin);
        const size_t rel_end = static_cast<size_t>(raw_end);
        if (rel_end > file_size - base_off) {
            throw std::runtime_error("Tensor data_offsets out of bounds: " + k);
        }
        const size_t nbytes = rel_end - rel_begin;
        if (nbytes != expected_nbytes) {
            throw std::runtime_error("Tensor byte size mismatch in safetensors for " + k +
                                     ": got " + std::to_string(nbytes) +
                                     ", expected " + std::to_string(expected_nbytes));
        }

        TensorLoc loc;
        loc.shard_idx = shard_idx;
        loc.offset_in_file = base_off + rel_begin;
        loc.nbytes = nbytes;
        loc.dtype = dt;
        loc.shape = shape;
        locs_.emplace(k, std::move(loc));

        SourceTensorMeta sm;
        sm.name = k;
        sm.dtype = dt;
        sm.shape = std::move(shape);
        meta_.emplace(k, std::move(sm));
    }
}

TensorView SafetensorsReader::get_tensor(const std::string& name) const {
    auto it = locs_.find(name);
    if (it == locs_.end()) {
        throw std::runtime_error("Tensor not found in safetensors: " + name);
    }
    const auto& loc = it->second;
    const auto& shard = shards_[loc.shard_idx];
    TensorView tv;
    tv.data = static_cast<const uint8_t*>(shard.addr) + loc.offset_in_file;
    tv.nbytes = loc.nbytes;
    tv.dtype = loc.dtype;
    tv.shape = loc.shape;
    return tv;
}

void SafetensorsReader::release_tensor_pages(const std::string& name) const {
    auto it = locs_.find(name);
    if (it == locs_.end()) return;
    const auto& loc = it->second;
    const auto& shard = shards_[loc.shard_idx];
    const uintptr_t base = reinterpret_cast<uintptr_t>(shard.addr);
    const uintptr_t start = (base + loc.offset_in_file + kPageSize - 1) & ~(kPageSize - 1);
    const uintptr_t end = (base + loc.offset_in_file + loc.nbytes) & ~(kPageSize - 1);
    if (end > start) {
        ::madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
    }
}

} // namespace hm
