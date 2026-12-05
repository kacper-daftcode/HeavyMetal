#pragma once

#include "hm/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace hm {

struct DeviceInfo {
    std::string name;
    bool has_unified_memory = false;
    uint64_t recommended_working_set_bytes = 0;
    uint64_t max_threadgroup_memory_bytes = 0;
    uint64_t max_buffer_length_bytes = 0;
};

// Metal 4.1 execution context (PIMPL hides Objective-C Metal types from pure C++ callers).
class MetalContext {
public:
    explicit MetalContext(const std::filesystem::path& metallib_path = {});
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    const DeviceInfo& device_info() const noexcept;

    // Run GPU dequantization kernel on raw CPU/shared pointers (for M0 bit-exact verification)
    void dequantize_to_bf16(
        DType dtype,
        const uint8_t* q_ptr,
        size_t q_bytes,
        const AffineScaleBias* sb_ptr,
        size_t sb_bytes,
        uint32_t num_groups,
        bf16_t* out_bf16
    ) const;

    // Access internal Objective-C handles (opaque void* bridged via __bridge inside .mm files)
    void* mtl_device_raw() const noexcept;
    void* mtl_queue_raw() const noexcept;
    void* mtl_pipeline_raw(const std::string& kernel_name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
