#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "hm/metal_context.hpp"

#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

extern "C" {
extern const uint8_t hm_embedded_metallib_start[];
extern const uint8_t hm_embedded_metallib_end[];
}

namespace hm {
namespace {

std::filesystem::path current_executable_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return {};
    std::vector<char> buf(sz + 1, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return {};
    std::error_code ec;
    auto canonical = std::filesystem::weakly_canonical(std::filesystem::path(buf.data()), ec);
    if (ec) return std::filesystem::path(buf.data()).parent_path();
    return canonical.parent_path();
}

std::string query_macos_version_string() {
    @autoreleasepool {
        NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%ld.%ld.%ld",
                      static_cast<long>(v.majorVersion),
                      static_cast<long>(v.minorVersion),
                      static_cast<long>(v.patchVersion));
        return std::string(buf);
    }
}

bool device_supports_metal4(id<MTLDevice> device) {
    if (!device) return false;
#if defined(MTLGPUFamilyMetal4)
    return [device supportsFamily:MTLGPUFamilyMetal4];
#else
    // MTLGPUFamilyMetal4 == 5002 on macOS 26+ SDKs; fall back to runtime enum probe safely.
    if ([device respondsToSelector:@selector(supportsFamily:)]) {
        if ([device supportsFamily:(MTLGPUFamily)5002]) return true;
        // Metal 3 / Apple9+ check fallback for older SDK headers
        if ([device supportsFamily:MTLGPUFamilyMetal3]) return false;
    }
    return false;
#endif
}

DeviceInfo fill_device_info(id<MTLDevice> device) {
    DeviceInfo di;
    di.macos_version = query_macos_version_string();
    di.physical_memory_bytes = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
    if (!device) return di;
    di.name = [[device name] UTF8String];
    di.has_unified_memory = [device hasUnifiedMemory];
    di.supports_metal4 = device_supports_metal4(device);
    di.recommended_working_set_bytes = [device recommendedMaxWorkingSetSize];
    di.max_threadgroup_memory_bytes = [device maxThreadgroupMemoryLength];
    di.max_buffer_length_bytes = [device maxBufferLength];
    di.current_allocated_bytes = [device currentAllocatedSize];
    return di;
}

id<MTLLibrary> load_metallib_from_file(id<MTLDevice> device, const std::filesystem::path& path) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
    if (!lib) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error(
            "Failed to load Metal 4.1 library " + path.string() + ": " + msg +
            " (HeavyMetal requires Apple Silicon with Metal 4.1 on macOS 26+)"
        );
    }
    return lib;
}

} // namespace

DeviceInfo probe_metal_device() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        DeviceInfo di = fill_device_info(dev);
        const size_t emb_bytes = static_cast<size_t>(hm_embedded_metallib_end - hm_embedded_metallib_start);
        if (emb_bytes > 0) {
            di.loaded_embedded_metallib = true;
            di.metallib_source = "embedded (" + std::to_string(emb_bytes / 1024) + " KiB)";
        }
        return di;
    }
}

uint64_t query_gpu_allocated_bytes() noexcept {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        return static_cast<uint64_t>([dev currentAllocatedSize]);
    }
}

uint64_t query_process_rss_bytes() noexcept {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(),
                                 MACH_TASK_BASIC_INFO,
                                 reinterpret_cast<task_info_t>(&info),
                                 &count);
    if (kr != KERN_SUCCESS) return 0;
    return static_cast<uint64_t>(info.resident_size);
}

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
            throw std::runtime_error(
                "MTLCreateSystemDefaultDevice() returned nil (no Metal GPU available; "
                "ensure HeavyMetal runs in a user LaunchAgent / Aqua session on Apple Silicon)"
            );
        }
        if (![impl_->device hasUnifiedMemory]) {
            throw std::runtime_error(
                "Unsupported GPU (" + std::string([[impl_->device name] UTF8String]) +
                "): HeavyMetal requires Apple Silicon unified memory"
            );
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create MTLCommandQueue");
        }

        impl_->info = fill_device_info(impl_->device);

        // Resolution order:
        //   1. Explicit --metallib path
        //   2. HM_METALLIB environment variable
        //   3. Embedded metallib inside binary (__TEXT,__const)
        //   4. Adjacent executable directory / share directory / build-time fallback
        std::filesystem::path explicit_path = metallib_path;
        if (explicit_path.empty()) {
            if (const char* env_p = std::getenv("HM_METALLIB"); env_p && env_p[0] != '\0') {
                explicit_path = env_p;
            }
        }

        if (!explicit_path.empty()) {
            if (!std::filesystem::exists(explicit_path)) {
                throw std::runtime_error("Specified metallib not found at: " + explicit_path.string());
            }
            impl_->library = load_metallib_from_file(impl_->device, explicit_path);
            impl_->info.loaded_embedded_metallib = false;
            impl_->info.metallib_source = explicit_path.string();
            return;
        }

        const size_t emb_size = static_cast<size_t>(hm_embedded_metallib_end - hm_embedded_metallib_start);
        if (emb_size > 0) {
            // Static __TEXT,__const backing lives for the entire process lifetime; DISPATCH_DATA_DESTRUCTOR_DEFAULT
            // copies or we can pass a no-op destructor block for zero-copy!
            dispatch_data_t data = dispatch_data_create(
                hm_embedded_metallib_start,
                emb_size,
                nullptr,
                ^{ /* static embedded bytes, no free */ }
            );
            NSError* err = nil;
            impl_->library = [impl_->device newLibraryWithData:data error:&err];
            if (!impl_->library) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error(
                    "Failed to load embedded Metal 4.1 shader library on " + impl_->info.name +
                    " (macOS " + impl_->info.macos_version + "): " + msg +
                    " (HeavyMetal requires Apple Silicon + macOS 26+ with Metal 4.1)"
                );
            }
            impl_->info.loaded_embedded_metallib = true;
            impl_->info.metallib_source = "embedded";
            return;
        }

        std::vector<std::filesystem::path> candidates;
        if (auto exe_dir = current_executable_dir(); !exe_dir.empty()) {
            candidates.push_back(exe_dir / "heavymetal.metallib");
            candidates.push_back(exe_dir.parent_path() / "share" / "heavymetal" / "heavymetal.metallib");
        }
#ifdef HM_DEFAULT_METALLIB_PATH
        candidates.emplace_back(HM_DEFAULT_METALLIB_PATH);
#endif
        for (const auto& cand : candidates) {
            std::error_code ec;
            if (!cand.empty() && std::filesystem::exists(cand, ec)) {
                impl_->library = load_metallib_from_file(impl_->device, cand);
                impl_->info.loaded_embedded_metallib = false;
                impl_->info.metallib_source = cand.string();
                return;
            }
        }

        throw std::runtime_error(
            "heavymetal.metallib not found (no embedded metallib and not present near executable). "
            "Pass --metallib <path> or set HM_METALLIB."
        );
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
