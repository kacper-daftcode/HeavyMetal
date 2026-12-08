#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/loader.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace hm {

namespace {

struct MappedRegion {
    int fd = -1;
    void* addr = nullptr;
    size_t size = 0;
    id<MTLBuffer> mtl_buf = nil;
    // True once ownership of the mmap range is transferred to mtl_buf's deallocator block,
    // ensuring ::munmap only runs after Metal finishes all in-flight GPU command buffers.
    bool mmap_owned_by_mtl = false;

    MappedRegion() = default;
    MappedRegion(const MappedRegion&) = delete;
    MappedRegion& operator=(const MappedRegion&) = delete;

    void release() {
        const bool delegated = mmap_owned_by_mtl && (mtl_buf != nil);
        mtl_buf = nil;
        mmap_owned_by_mtl = false;
        if (!delegated && addr && addr != MAP_FAILED) {
            ::munmap(addr, size);
        }
        addr = nullptr;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        size = 0;
    }

    ~MappedRegion() { release(); }
};

void map_file_nocopy(
    id<MTLDevice> device,
    const std::filesystem::path& path,
    uint64_t expected_size,
    bool create_gpu_buffer,
    bool require_gpu_buffer,
    MappedRegion& out
) {
    out.release();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Cannot open model file: " + path.string());
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed on: " + path.string());
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (expected_size > 0 && file_size != expected_size) {
        ::close(fd);
        throw std::runtime_error(
            "File size mismatch for " + path.string() + ": got " + std::to_string(file_size) +
            ", expected " + std::to_string(expected_size)
        );
    }
    if (file_size % kPageSize != 0) {
        ::close(fd);
        throw std::runtime_error("Model file is not 16 KiB page-aligned: " + path.string());
    }

    // MAP_PRIVATE + PROT_READ|PROT_WRITE on an O_RDONLY fd allows Metal NoCopy without touching disk;
    // when CPU-only (create_gpu_buffer == false), pure PROT_READ avoids any GPU IOMMU wiring!
    const int prot = create_gpu_buffer ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* addr = ::mmap(nullptr, file_size, prot, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed on: " + path.string());
    }
    if (!create_gpu_buffer) {
        ::madvise(addr, file_size, MADV_RANDOM);
    }

    out.fd = fd;
    out.addr = addr;
    out.size = file_size;

    // Check against Metal maxBufferLength (on M5 Max 128 GB this is >= 64 GiB).
    // Transfer mmap ownership to Metal's deallocator so ::munmap only executes once all
    // in-flight GPU command buffers referencing mtl_buf have completed.
    if (create_gpu_buffer && file_size <= [device maxBufferLength]) {
        out.mtl_buf = [device newBufferWithBytesNoCopy:addr
                                                length:file_size
                                               options:MTLResourceStorageModeShared
                                           deallocator:^(void* ptr, NSUInteger len) {
                                               if (ptr && ptr != MAP_FAILED && len > 0) {
                                                   ::munmap(ptr, static_cast<size_t>(len));
                                               }
                                           }];
        out.mmap_owned_by_mtl = (out.mtl_buf != nil);
    }
    if (!out.mtl_buf && require_gpu_buffer) {
        out.release();
        throw std::runtime_error(
            "newBufferWithBytesNoCopy failed for " + path.string() +
            " (size=" + std::to_string(file_size) +
            ", maxBufferLength=" + std::to_string([device maxBufferLength]) + ")"
        );
    }
}

} // namespace

struct HmqModelLoader::Impl {
    HmqManifest manifest;
    MappedRegion weights_region; // weights.hmq (v1) or weights_base.hmq (v2)
    MappedRegion delta_region;   // weights_delta.hmq (v2 only)
    MappedRegion ple_region;
    MappedRegion embed_region;   // Optional CPU-only mmap embed.bin (0 B GPU RAM!)
    double last_load_ms = 0.0;
};

HmqModelLoader::HmqModelLoader() : impl_(std::make_unique<Impl>()) {}
HmqModelLoader::~HmqModelLoader() = default;

void HmqModelLoader::unload() {
    impl_->weights_region.release();
    impl_->delta_region.release();
    impl_->ple_region.release();
    impl_->embed_region.release();
    impl_->manifest = HmqManifest{};
    impl_->last_load_ms = 0.0;
}

void HmqModelLoader::load(
    const MetalContext& ctx,
    const std::filesystem::path& model_dir,
    bool load_ple,
    bool ple_gpu_nocopy
) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        impl_->manifest = HmqManifest::load_from_file(model_dir / "manifest.json");

        if (impl_->manifest.format_version == kHmqFormatVersionV2) {
            // HMQ v2: map weights_base.hmq + weights_delta.hmq as separate zero-copy MTLBuffers
            map_file_nocopy(device, model_dir / "weights_base.hmq",
                            impl_->manifest.weights_file_bytes, true, true, impl_->weights_region);
            const auto* bhdr = static_cast<const HmqFileHeader*>(impl_->weights_region.addr);
            if (std::memcmp(bhdr->magic, kHmqMagicV2, sizeof(kHmqMagicV2)) != 0 ||
                bhdr->version != kHmqFormatVersionV2) {
                unload();
                throw std::runtime_error("Invalid HMQ v2 magic/version header in weights_base.hmq");
            }
            if (impl_->manifest.delta_file_bytes > 0) {
                map_file_nocopy(device, model_dir / "weights_delta.hmq",
                                impl_->manifest.delta_file_bytes, true, true, impl_->delta_region);
                const auto* dhdr = static_cast<const HmqFileHeader*>(impl_->delta_region.addr);
                if (std::memcmp(dhdr->magic, kHmqMagicV2, sizeof(kHmqMagicV2)) != 0 ||
                    dhdr->version != kHmqFormatVersionV2) {
                    unload();
                    throw std::runtime_error("Invalid HMQ v2 magic/version header in weights_delta.hmq");
                }
            }
        } else {
            // HMQ v1: map single weights.hmq as zero-copy MTLBuffer
            map_file_nocopy(device, model_dir / "weights.hmq",
                            impl_->manifest.weights_file_bytes, true, true, impl_->weights_region);

            // Validate 64-byte HMQ header
            const auto* hdr = static_cast<const HmqFileHeader*>(impl_->weights_region.addr);
            if (std::memcmp(hdr->magic, kHmqMagic, sizeof(kHmqMagic)) != 0 ||
                hdr->version != kHmqFormatVersion) {
                unload();
                throw std::runtime_error("Invalid HMQ magic/version header in weights.hmq");
            }
        }

        // Map ple.bin (pure CPU mmap when ple_gpu_nocopy == false, or GPU NoCopy when true)
        const auto ple_path = model_dir / "ple.bin";
        if (load_ple && impl_->manifest.ple_file_bytes > 0 && std::filesystem::exists(ple_path)) {
            map_file_nocopy(device, ple_path,
                            impl_->manifest.ple_file_bytes, ple_gpu_nocopy, false, impl_->ple_region);
        }

        // Map optional embed.bin as pure CPU-only mmap (0 B GPU RAM)
        const auto embed_path = model_dir / "embed.bin";
        if (impl_->manifest.embed_file_bytes > 0 && std::filesystem::exists(embed_path)) {
            map_file_nocopy(device, embed_path,
                            impl_->manifest.embed_file_bytes, /*create_gpu_buffer=*/false,
                            /*require_gpu_buffer=*/false, impl_->embed_region);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    impl_->last_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

const HmqManifest& HmqModelLoader::manifest() const noexcept {
    return impl_->manifest;
}

double HmqModelLoader::last_load_ms() const noexcept {
    return impl_->last_load_ms;
}

bool HmqModelLoader::ple_gpu_mapped() const noexcept {
    return impl_->ple_region.mtl_buf != nil;
}

bool HmqModelLoader::ple_cpu_mapped() const noexcept {
    return impl_->ple_region.addr != nullptr;
}

bool HmqModelLoader::is_progressive_v2() const noexcept {
    return impl_->manifest.is_progressive_v2() && impl_->delta_region.mtl_buf != nil;
}

LoadedTensor HmqModelLoader::get_tensor(const std::string& name) const {
    const HmqTensorEntry* e = impl_->manifest.find(name);
    if (!e) {
        throw std::runtime_error("Tensor not found in HMQ manifest: " + name);
    }
    const MappedRegion& reg = (e->file == "ple.bin")   ? impl_->ple_region
                            : (e->file == "embed.bin") ? impl_->embed_region
                                                       : impl_->weights_region;
    if (!reg.addr) {
        throw std::runtime_error("Backing file not mapped for tensor: " + name + " (" + e->file + ")");
    }
    const auto* base = static_cast<const uint8_t*>(reg.addr);
    LoadedTensor lt;
    lt.entry = e;
    lt.data_cpu = base + e->data_offset;
    lt.sb_cpu = (e->sb_bytes > 0)
                    ? reinterpret_cast<const AffineScaleBias*>(base + e->sb_offset)
                    : nullptr;
    lt.mtl_buffer_raw = (__bridge void*)reg.mtl_buf;
    lt.data_offset = e->data_offset;
    lt.sb_offset = e->sb_offset;
    if (e->delta_bytes > 0) {
        if (!impl_->delta_region.addr) {
            throw std::runtime_error("Delta backing file not mapped for progressive tensor: " + name);
        }
        const auto* dbase = static_cast<const uint8_t*>(impl_->delta_region.addr);
        lt.delta_cpu = dbase + e->delta_offset;
        lt.delta_mtl_buffer_raw = (__bridge void*)impl_->delta_region.mtl_buf;
        lt.delta_offset = e->delta_offset;
    }
    return lt;
}

size_t HmqModelLoader::verify_tensor_gpu_vs_cpu(
    const MetalContext& ctx,
    const std::string& name,
    size_t max_rows
) const {
    LoadedTensor lt = get_tensor(name);
    const auto& e = *lt.entry;
    if (!e.is_quantized()) {
        throw std::runtime_error("verify_tensor_gpu_vs_cpu requires quantized tensor: " + name);
    }

    const size_t K = static_cast<size_t>(e.shape.back());
    const size_t total_rows = static_cast<size_t>(e.numel() / static_cast<int64_t>(K));
    const size_t rows = std::min(total_rows, max_rows);
    const size_t groups_per_row = K / kGroupSize;
    const uint32_t num_groups = static_cast<uint32_t>(rows * groups_per_row);
    const size_t grp_bytes = (e.dtype == DType::RHT_LM3_G64)
                                 ? kRhtLm3GroupBytes
                                 : (e.dtype == DType::RHT_LM2_G64)
                                       ? kAffine2GroupBytes
                                       : (e.dtype == DType::AFFINE6_G64)
                                             ? kAffine6GroupBytes
                                             : ((e.dtype == DType::AFFINE4_G64 || e.is_progressive())
                                                    ? kAffine4GroupBytes
                                                    : kAffine8GroupBytes);
    const size_t delta_grp_bytes = (e.dtype == DType::AFFINE6_PROG_G64)
                                       ? kAffine2GroupBytes
                                       : kAffine4GroupBytes;

    // CPU reference dequantization
    std::vector<bf16_t> cpu_out(rows * K);
    const auto* sc_bf16_cpu = reinterpret_cast<const bf16_t*>(lt.sb_cpu);
    for (size_t g = 0; g < num_groups; ++g) {
        if (e.dtype == DType::RHT_LM3_G64) {
            float tmp[64];
            dequantize_rht_lm3_group_rot(lt.data_cpu + g * grp_bytes, sc_bf16_cpu[g], tmp);
            for (int i = 0; i < 64; ++i) cpu_out[g * kGroupSize + i] = float_to_bf16_rne(tmp[i]);
        } else if (e.dtype == DType::RHT_LM2_G64) {
            float tmp[64];
            dequantize_rht_lm2_group_rot(lt.data_cpu + g * grp_bytes, sc_bf16_cpu[g], tmp);
            for (int i = 0; i < 64; ++i) cpu_out[g * kGroupSize + i] = float_to_bf16_rne(tmp[i]);
        } else if (e.dtype == DType::AFFINE4_G64) {
            dequantize_affine4_group(lt.data_cpu + g * grp_bytes, lt.sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE6_G64) {
            dequantize_affine6_group(lt.data_cpu + g * grp_bytes, lt.sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE8_G64) {
            dequantize_affine8_group(lt.data_cpu + g * grp_bytes, lt.sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE6_PROG_G64) {
            dequantize_affine6_prog_full(lt.data_cpu + g * grp_bytes, lt.delta_cpu + g * delta_grp_bytes,
                                         lt.sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else {
            dequantize_affine8_prog_full(lt.data_cpu + g * grp_bytes, lt.delta_cpu + g * delta_grp_bytes,
                                         lt.sb_cpu[g], cpu_out.data() + g * kGroupSize);
        }
    }

    // GPU dequantization reading directly from the zero-copy mmap MTLBuffer(s) at exact offsets!
    std::vector<bf16_t> gpu_out(rows * K);
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
        std::string kname;
        if (e.dtype == DType::RHT_LM3_G64) kname = "hm_dequant_rht_lm3_g64";
        else if (e.dtype == DType::RHT_LM2_G64) kname = "hm_dequant_rht_lm2_g64";
        else if (e.dtype == DType::AFFINE4_G64) kname = "hm_dequant_affine4_g64";
        else if (e.dtype == DType::AFFINE6_G64) kname = "hm_dequant_affine6_g64";
        else if (e.dtype == DType::AFFINE8_G64) kname = "hm_dequant_affine8_g64";
        else if (e.dtype == DType::AFFINE6_PROG_G64) kname = "hm_dequant_affine6_prog_g64";
        else kname = "hm_dequant_affine8_prog_g64";
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(kname);
        id<MTLBuffer> backing_buf = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;

        const size_t out_bytes = rows * K * sizeof(bf16_t);
        id<MTLBuffer> out_buf = [device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        if (e.is_progressive()) {
            id<MTLBuffer> delta_buf = (__bridge id<MTLBuffer>)lt.delta_mtl_buffer_raw;
            [enc setBuffer:backing_buf offset:lt.data_offset atIndex:0];
            [enc setBuffer:delta_buf offset:lt.delta_offset atIndex:1];
            [enc setBuffer:backing_buf offset:lt.sb_offset atIndex:2];
            [enc setBuffer:out_buf offset:0 atIndex:3];
            [enc setBytes:&num_groups length:sizeof(num_groups) atIndex:4];
        } else {
            [enc setBuffer:backing_buf offset:lt.data_offset atIndex:0];
            [enc setBuffer:backing_buf offset:lt.sb_offset atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&num_groups length:sizeof(num_groups) atIndex:3];
        }

        const NSUInteger tg = 256;
        const NSUInteger grid = ((num_groups + tg - 1) / tg) * tg;
        [enc dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("GPU dequant verification command buffer failed on: " + name);
        }
        std::memcpy(gpu_out.data(), [out_buf contents], out_bytes);
    }

    size_t mismatches = 0;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        if (cpu_out[i].bits != gpu_out[i].bits) ++mismatches;
    }
    return mismatches;
}

} // namespace hm
