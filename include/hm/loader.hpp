#pragma once

#include "hm/hmq_format.hpp"
#include "hm/metal_context.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace hm {

// GPU + CPU zero-copy view of one loaded tensor inside an HmqModel.
struct LoadedTensor {
    const HmqTensorEntry* entry = nullptr;
    const uint8_t* data_cpu = nullptr;
    const AffineScaleBias* sb_cpu = nullptr;
    void* mtl_buffer_raw = nullptr; // id<MTLBuffer> (__bridge void*) for file backing
    uint64_t data_offset = 0;
    uint64_t sb_offset = 0;
};

// Zero-copy mmap + Metal MTLBuffer(NoCopy) loader for HeavyMetal HMQ v1 models.
class HmqModelLoader {
public:
    HmqModelLoader();
    ~HmqModelLoader();

    HmqModelLoader(const HmqModelLoader&) = delete;
    HmqModelLoader& operator=(const HmqModelLoader&) = delete;

    // Maps weights.hmq and ple.bin into unified memory and wraps them as zero-copy MTLBuffers.
    void load(const MetalContext& ctx, const std::filesystem::path& model_dir, bool load_ple = true);
    void unload();

    const HmqManifest& manifest() const noexcept;
    LoadedTensor get_tensor(const std::string& name) const;

    // Verify a quantized tensor on GPU directly out of the zero-copy mmap MTLBuffer
    // against CPU reference dequantization (returns number of mismatched BF16 elements).
    size_t verify_tensor_gpu_vs_cpu(
        const MetalContext& ctx,
        const std::string& name,
        size_t max_rows = 256
    ) const;

    double last_load_ms() const noexcept;
    bool ple_gpu_mapped() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
