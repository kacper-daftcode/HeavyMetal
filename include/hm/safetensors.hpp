#pragma once

#include "hm/model_spec.hpp"
#include "hm/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace hm {

struct TensorView {
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
};

// Zero-copy mmap reader for sharded or single-file HuggingFace safetensors checkpoints.
class SafetensorsReader {
public:
    SafetensorsReader() = default;
    ~SafetensorsReader();

    SafetensorsReader(const SafetensorsReader&) = delete;
    SafetensorsReader& operator=(const SafetensorsReader&) = delete;

    // Open a checkpoint directory containing model.safetensors.index.json or model.safetensors
    void open(const std::filesystem::path& model_dir);
    // Open a single explicit safetensors file (e.g. lora_edge0_8b.safetensors)
    void open_file(const std::filesystem::path& file_path);
    void close();

    const std::unordered_map<std::string, SourceTensorMeta>& metadata() const noexcept {
        return meta_;
    }

    TensorView get_tensor(const std::string& name) const;

    // Advise OS kernel that pages for this tensor are no longer needed in page cache
    void release_tensor_pages(const std::string& name) const;

    size_t shard_count() const noexcept { return shards_.size(); }

private:
    struct MappedShard {
        std::filesystem::path path;
        int fd = -1;
        void* addr = nullptr;
        size_t file_size = 0;
        size_t data_base_offset = 0; // 8 + header_len
    };

    struct TensorLoc {
        size_t shard_idx = 0;
        size_t offset_in_file = 0;
        size_t nbytes = 0;
        DType dtype = DType::BF16;
        std::vector<int64_t> shape;
    };

    void map_shard(const std::filesystem::path& shard_path);

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorLoc> locs_;
    std::unordered_map<std::string, SourceTensorMeta> meta_;
};

} // namespace hm
