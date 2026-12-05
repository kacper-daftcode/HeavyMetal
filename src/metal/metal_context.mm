#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/metal_context.hpp"

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace hm {

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    DeviceInfo info;
    mutable std::mutex pipe_mtx;
    mutable std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    id<MTLComputePipelineState> get_pipeline(const std::string& name) const {
        std::lock_guard<std::mutex> lk(pipe_mtx);
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;

        @autoreleasepool {
            NSString* fn_name = [NSString stringWithUTF8String:name.c_str()];
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            if (!fn) {
                throw std::runtime_error("Metal kernel function not found in metallib: " + name);
            }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error("Failed to create pipeline for " + name + ": " + msg);
            }
            pipelines.emplace(name, pso);
            return pso;
        }
    }
};

MetalContext::MetalContext(const std::filesystem::path& metallib_path)
    : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            throw std::runtime_error("MTLCreateSystemDefaultDevice() returned nil");
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }

        impl_->info.name = [[impl_->device name] UTF8String];
        impl_->info.has_unified_memory = [impl_->device hasUnifiedMemory];
        impl_->info.recommended_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
        impl_->info.max_threadgroup_memory_bytes = [impl_->device maxThreadgroupMemoryLength];
        impl_->info.max_buffer_length_bytes = [impl_->device maxBufferLength];

        std::filesystem::path lib_path = metallib_path;
        if (lib_path.empty()) {
#ifdef HM_DEFAULT_METALLIB_PATH
            lib_path = HM_DEFAULT_METALLIB_PATH;
#endif
        }
        if (lib_path.empty() || !std::filesystem::exists(lib_path)) {
            throw std::runtime_error("heavymetal.metallib not found at: " + lib_path.string());
        }

        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithURL:url error:&err];
        if (!impl_->library) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("Failed to load metallib " + lib_path.string() + ": " + msg);
        }
    }
}

MetalContext::~MetalContext() = default;

const DeviceInfo& MetalContext::device_info() const noexcept {
    return impl_->info;
}

void* MetalContext::mtl_device_raw() const noexcept {
    return (__bridge void*)impl_->device;
}

void* MetalContext::mtl_queue_raw() const noexcept {
    return (__bridge void*)impl_->queue;
}

void* MetalContext::mtl_pipeline_raw(const std::string& kernel_name) const {
    return (__bridge void*)impl_->get_pipeline(kernel_name);
}

void MetalContext::dequantize_to_bf16(
    DType dtype,
    const uint8_t* q_ptr,
    size_t q_bytes,
    const AffineScaleBias* sb_ptr,
    size_t sb_bytes,
    uint32_t num_groups,
    bf16_t* out_bf16
) const {
    if (dtype != DType::AFFINE6_G64 && dtype != DType::AFFINE8_G64) {
        throw std::runtime_error("dequantize_to_bf16 requires AFFINE6_G64 or AFFINE8_G64");
    }
    @autoreleasepool {
        const std::string kname = (dtype == DType::AFFINE6_G64)
                                      ? "hm_dequant_affine6_g64"
                                      : "hm_dequant_affine8_g64";
        id<MTLComputePipelineState> pso = impl_->get_pipeline(kname);

        id<MTLBuffer> q_buf = [impl_->device newBufferWithBytes:q_ptr
                                                         length:q_bytes
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb_buf = [impl_->device newBufferWithBytes:sb_ptr
                                                          length:sb_bytes
                                                         options:MTLResourceStorageModeShared];
        const size_t out_bytes = static_cast<size_t>(num_groups) * kGroupSize * sizeof(bf16_t);
        id<MTLBuffer> out_buf = [impl_->device newBufferWithLength:out_bytes
                                                           options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:q_buf offset:0 atIndex:0];
        [enc setBuffer:sb_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&num_groups length:sizeof(num_groups) atIndex:3];

        const NSUInteger tg = 256;
        const NSUInteger grid = ((num_groups + tg - 1) / tg) * tg;
        [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            std::string msg = err ? [[err localizedDescription] UTF8String] : "command buffer failed";
            throw std::runtime_error("Metal dequant kernel failed: " + msg);
        }
        std::memcpy(out_bf16, [out_buf contents], out_bytes);
    }
}

} // namespace hm
