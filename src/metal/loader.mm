#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/loader.hpp"
#include "hm/quant_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    std::filesystem::path model_dir;
    HmqManifest manifest;
    MappedRegion weights_region; // weights.hmq (v1) or weights_base.hmq (v2)
    MappedRegion delta_region;   // weights_delta.hmq (v2 only)
    MappedRegion ple_region;
    MappedRegion embed_region;   // Optional CPU-only mmap embed.bin (0 B GPU RAM!)
    MappedRegion vision_region;  // Optional separate GPU NoCopy vision.hmq (BF16)
    double last_load_ms = 0.0;
};

HmqModelLoader::HmqModelLoader() : impl_(std::make_unique<Impl>()) {}
HmqModelLoader::~HmqModelLoader() = default;

void HmqModelLoader::unload_vision_weights() {
    std::lock_guard<std::mutex> lock(vision_mu_);
    vision_gpu_mapped_.store(false, std::memory_order_release);
    impl_->vision_region.release();
}

void HmqModelLoader::unload() {
    unload_vision_weights();
    impl_->weights_region.release();
    impl_->delta_region.release();
    impl_->ple_region.release();
    impl_->embed_region.release();
    impl_->manifest = HmqManifest{};
    impl_->model_dir.clear();
    impl_->last_load_ms = 0.0;
}

void HmqModelLoader::load_vision_weights(const MetalContext& ctx) {
    if (vision_gpu_mapped_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(vision_mu_);
    if (vision_gpu_mapped_.load(std::memory_order_relaxed)) return;
    if (impl_->vision_region.mtl_buf != nil) {
        vision_gpu_mapped_.store(true, std::memory_order_release);
        return;
    }
    if (impl_->manifest.vision_file_bytes == 0 || impl_->model_dir.empty()) return;
    const auto vision_path = impl_->model_dir / "vision.hmq";
    if (!std::filesystem::exists(vision_path)) {
        throw std::runtime_error("vision.hmq missing from model dir: " + vision_path.string());
    }
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        map_file_nocopy(device, vision_path,
                        impl_->manifest.vision_file_bytes, /*create_gpu_buffer=*/true,
                        /*require_gpu_buffer=*/true, impl_->vision_region);
        const auto* vhdr = static_cast<const HmqFileHeader*>(impl_->vision_region.addr);
        if (std::memcmp(vhdr->magic, kHmqMagic, sizeof(kHmqMagic)) != 0 ||
            vhdr->version != kHmqFormatVersion) {
            impl_->vision_region.release();
            throw std::runtime_error("Invalid HMQ magic/version header in vision.hmq");
        }
    }
    vision_gpu_mapped_.store(true, std::memory_order_release);
}

void HmqModelLoader::load(
    const MetalContext& ctx,
    const std::filesystem::path& model_dir,
    bool load_ple,
    bool ple_gpu_nocopy,
    bool load_vision
) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        impl_->model_dir = model_dir;
        impl_->manifest = HmqManifest::load_from_file(model_dir / "manifest.json");
        impl_->manifest.validate(model_dir);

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

        // Map optional vision.hmq into a separate zero-copy GPU MTLBuffer when requested
        if (load_vision && impl_->manifest.vision_file_bytes > 0) {
            load_vision_weights(ctx);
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

bool HmqModelLoader::vision_gpu_mapped() const noexcept {
    return vision_gpu_mapped_.load(std::memory_order_acquire);
}

bool HmqModelLoader::is_progressive_v2() const noexcept {
    return impl_->manifest.is_progressive_v2() && impl_->delta_region.mtl_buf != nil;
}

LoadedTensor HmqModelLoader::get_tensor(const std::string& name) const {
    const HmqTensorEntry* e = impl_->manifest.find(name);
    if (!e) {
        throw std::runtime_error("Tensor not found in HMQ manifest: " + name);
    }
    std::unique_lock<std::mutex> vis_lock;
    const MappedRegion* reg_ptr = nullptr;
    if (e->file == "ple.bin") {
        reg_ptr = &impl_->ple_region;
    } else if (e->file == "embed.bin") {
        reg_ptr = &impl_->embed_region;
    } else if (e->file == "vision.hmq") {
        vis_lock = std::unique_lock<std::mutex>(vision_mu_);
        reg_ptr = &impl_->vision_region;
    } else if ((impl_->manifest.format_version == kHmqFormatVersionV2 && e->file == "weights_base.hmq") ||
               (impl_->manifest.format_version == kHmqFormatVersion && e->file == "weights.hmq")) {
        reg_ptr = &impl_->weights_region;
    } else {
        throw std::runtime_error("Unsupported backing file for tensor: " + name + " (" + e->file + ")");
    }
    const MappedRegion& reg = *reg_ptr;
    if (!reg.addr) {
        throw std::runtime_error("Backing file not mapped for tensor: " + name + " (" + e->file + ")");
    }
    uint64_t end_data = 0;
    if (__builtin_add_overflow(e->data_offset, e->data_bytes, &end_data) || end_data > reg.size) {
        throw std::runtime_error("Tensor data range out of bounds: " + name);
    }
    if (e->sb_bytes > 0) {
        uint64_t end_sb = 0;
        if (__builtin_add_overflow(e->sb_offset, e->sb_bytes, &end_sb) || end_sb > reg.size) {
            throw std::runtime_error("Tensor scale/bias range out of bounds: " + name);
        }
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
        uint64_t end_delta = 0;
        if (__builtin_add_overflow(e->delta_offset, e->delta_bytes, &end_delta) ||
            end_delta > impl_->delta_region.size) {
            throw std::runtime_error("Tensor delta range out of bounds: " + name);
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
    size_t max_rows,
    size_t start_row
) const {
    LoadedTensor lt = get_tensor(name);
    const auto& e = *lt.entry;
    if (!e.is_quantized()) {
        throw std::runtime_error("verify_tensor_gpu_vs_cpu requires quantized tensor: " + name);
    }
    if (e.shape.size() < 2) {
        throw std::runtime_error("verify_tensor_gpu_vs_cpu requires >= 2D tensor: " + name);
    }

    uint64_t numel_u64 = 0;
    if (!e.checked_numel(numel_u64)) {
        throw std::runtime_error("Invalid tensor shape in verify_tensor_gpu_vs_cpu: " + name);
    }

    // Dory2 ABI v2: RHT128_LM5_G128 (80 B packed codes + 2 B FP16 scale per 128 weights)
    if (e.dtype == DType::RHT128_LM5_G128) {
        if (e.shape.size() != 2 || e.rht_seed == 0u || !lt.mtl_buffer_raw || !lt.data_cpu || !lt.sb_cpu) {
            throw std::runtime_error("Invalid RHT128_LM5_G128 tensor metadata/buffer for: " + name);
        }
        const size_t total_rows = static_cast<size_t>(e.shape[0]);
        const size_t K = static_cast<size_t>(e.shape[1]);
        if (K == 0 || (K % kRhtLm5GroupSize) != 0) {
            throw std::runtime_error("RHT128_LM5_G128 K not divisible by 128: " + name);
        }
        if (start_row >= total_rows) {
            throw std::out_of_range(
                "verify_tensor_gpu_vs_cpu start_row (" + std::to_string(start_row) +
                ") >= total_rows (" + std::to_string(total_rows) + ") for " + name);
        }
        if (max_rows == 0) return 0;

        const size_t end_row = std::min(total_rows, start_row + max_rows);
        const size_t rows = end_row - start_row;
        const size_t groups_per_row = K / kRhtLm5GroupSize;
        const size_t row_q_bytes = groups_per_row * kRhtLm5GroupBytes;
        const size_t row_sb_bytes = groups_per_row * sizeof(uint16_t);
        const uint64_t q_byte_off = lt.data_offset + static_cast<uint64_t>(start_row) * row_q_bytes;
        const uint64_t sb_byte_off = lt.sb_offset + static_cast<uint64_t>(start_row) * row_sb_bytes;
        const size_t slice_q_bytes = rows * row_q_bytes;
        const size_t slice_sb_bytes = rows * row_sb_bytes;
        const uint8_t* data_cpu = lt.data_cpu + static_cast<uint64_t>(start_row) * row_q_bytes;
        const uint16_t* sc_fp16_cpu =
            reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(lt.sb_cpu) +
                                              static_cast<uint64_t>(start_row) * row_sb_bytes);

        size_t mismatches = 0;
        @autoreleasepool {
            id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
            id<MTLBuffer> backing_buf = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
            if ([backing_buf length] < q_byte_off + slice_q_bytes ||
                [backing_buf length] < sb_byte_off + slice_sb_bytes) {
                throw std::runtime_error("MTLBuffer too small for RHT128_LM5_G128 tensor: " + name);
            }
            const size_t blit_q_bytes = std::min<size_t>(slice_q_bytes, 65536u);
            const size_t blit_sb_bytes = std::min<size_t>(slice_sb_bytes, 65536u);
            id<MTLBuffer> gpu_q_buf = [device newBufferWithLength:blit_q_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> gpu_sb_buf = [device newBufferWithLength:blit_sb_bytes options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:backing_buf sourceOffset:q_byte_off toBuffer:gpu_q_buf destinationOffset:0 size:blit_q_bytes];
            [blit copyFromBuffer:backing_buf sourceOffset:sb_byte_off toBuffer:gpu_sb_buf destinationOffset:0 size:blit_sb_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("GPU blit verification failed on RHT128_LM5_G128 tensor: " + name);
            }
            if (std::memcmp([gpu_q_buf contents], data_cpu, blit_q_bytes) != 0) ++mismatches;
            if (std::memcmp([gpu_sb_buf contents], sc_fp16_cpu, blit_sb_bytes) != 0) ++mismatches;
        }

        const size_t num_groups = rows * groups_per_row;
        uint8_t idx[128];
        uint8_t repacked[kRhtLm5GroupBytes];
        float deq[128];
        for (size_t g = 0; g < num_groups; ++g) {
            const uint8_t* g_ptr = data_cpu + g * kRhtLm5GroupBytes;
            const uint16_t sc = sc_fp16_cpu[g];
            if ((sc & 0x7C00u) == 0x7C00u) {
                ++mismatches; // Inf or NaN FP16 scale
                continue;
            }
            if ((sc & 0x8000u) != 0u && (sc & 0x7FFFu) != 0u) {
                ++mismatches; // Negative FP16 scale
                continue;
            }
            unpack_rht128_lm5_group(g_ptr, idx);
            pack_rht128_lm5_group(idx, repacked);
            if (std::memcmp(g_ptr, repacked, kRhtLm5GroupBytes) != 0) {
                ++mismatches;
                continue;
            }
            dequantize_rht128_lm5_group_rot(g_ptr, sc, deq);
            for (int i = 0; i < 128; ++i) {
                if (!std::isfinite(deq[i])) {
                    ++mismatches;
                    break;
                }
            }
        }
        return mismatches;
    }

    // Dory2 ABI v2: AFFINE6_G64_T_INLINE (transposed K x (N/256) tiles of 208 B, inline BF16 sb)
    if (e.dtype == DType::AFFINE6_G64_T_INLINE) {
        if (e.shape.size() != 2 || e.sb_bytes != 0 || e.sb_offset != 0 || e.rht_seed != 0u ||
            !lt.mtl_buffer_raw || !lt.data_cpu) {
            throw std::runtime_error("Invalid AFFINE6_G64_T_INLINE tensor metadata/buffer for: " + name);
        }
        const size_t N = static_cast<size_t>(e.shape[0]);
        const size_t K = static_cast<size_t>(e.shape[1]);
        if (N == 0 || (N % kAffine6TInlineTileRows) != 0 || K == 0) {
            throw std::runtime_error("AFFINE6_G64_T_INLINE N not divisible by 256: " + name);
        }
        if (start_row >= N) {
            throw std::out_of_range(
                "verify_tensor_gpu_vs_cpu start_row (" + std::to_string(start_row) +
                ") >= total_rows (" + std::to_string(N) + ") for " + name);
        }
        if (max_rows == 0) return 0;

        const size_t end_row = std::min(N, start_row + max_rows);
        const size_t n_tiles = N / kAffine6TInlineTileRows;
        const size_t tile_begin = start_row / kAffine6TInlineTileRows;
        const size_t tile_end = std::min(n_tiles, (end_row + kAffine6TInlineTileRows - 1u) / kAffine6TInlineTileRows);
        const size_t col_bytes = n_tiles * kAffine6TInlineTileBytes;

        size_t mismatches = 0;
        @autoreleasepool {
            id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
            id<MTLBuffer> backing_buf = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
            if ([backing_buf length] < lt.data_offset + e.data_bytes) {
                throw std::runtime_error("MTLBuffer too small for AFFINE6_G64_T_INLINE tensor: " + name);
            }
            const size_t sample_bytes = std::min<size_t>(static_cast<size_t>(e.data_bytes), 65536u);
            const uint64_t tail_rel = static_cast<uint64_t>(e.data_bytes) - sample_bytes;
            id<MTLBuffer> gpu_head_buf = [device newBufferWithLength:sample_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> gpu_tail_buf = [device newBufferWithLength:sample_bytes options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.data_offset toBuffer:gpu_head_buf destinationOffset:0 size:sample_bytes];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.data_offset + tail_rel toBuffer:gpu_tail_buf destinationOffset:0 size:sample_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("GPU blit verification failed on AFFINE6_G64_T_INLINE tensor: " + name);
            }
            if (std::memcmp([gpu_head_buf contents], lt.data_cpu, sample_bytes) != 0) ++mismatches;
            if (std::memcmp([gpu_tail_buf contents], lt.data_cpu + tail_rel, sample_bytes) != 0) ++mismatches;
        }

        AffineScaleBias sb4[4];
        bf16_t deq256[kAffine6TInlineTileRows];
        for (size_t k = 0; k < K; ++k) {
            const uint8_t* col_ptr = lt.data_cpu + static_cast<uint64_t>(k) * col_bytes;
            for (size_t t = tile_begin; t < tile_end; ++t) {
                const uint8_t* tile_ptr = col_ptr + t * kAffine6TInlineTileBytes;
                std::memcpy(sb4, tile_ptr + 4u * kAffine6GroupBytes, sizeof(sb4));
                bool sb_ok = true;
                for (int g = 0; g < 4; ++g) {
                    if ((sb4[g].scale.bits & 0x7F80u) == 0x7F80u ||
                        (sb4[g].bias.bits & 0x7F80u) == 0x7F80u ||
                        bf16_to_float(sb4[g].scale) < 0.0f) {
                        sb_ok = false;
                        break;
                    }
                }
                if (!sb_ok) {
                    ++mismatches;
                    continue;
                }
                dequantize_affine6_t_inline_tile(tile_ptr, deq256);
                for (uint32_t i = 0; i < kAffine6TInlineTileRows; ++i) {
                    if ((deq256[i].bits & 0x7F80u) == 0x7F80u) {
                        ++mismatches;
                        break;
                    }
                }
            }
        }
        return mismatches;
    }

    // Native OCP MXFP4 (MXFP4_G32 & MXFP4_G32_T) zero-copy GPU blit + CPU dequant finiteness verification
    if (e.dtype == DType::MXFP4_G32 || e.dtype == DType::MXFP4_G32_T) {
        if (e.shape.size() < 2 || !lt.mtl_buffer_raw || !lt.data_cpu || !lt.sb_cpu ||
            e.group_size != kMxfp4GroupSize || e.rht_seed != 0u) {
            throw std::runtime_error("Invalid MXFP4 tensor metadata/buffer for: " + name);
        }
        const size_t K = static_cast<size_t>(e.shape.back());
        const size_t N = static_cast<size_t>(e.shape[e.shape.size() - 2]);
        if ((K % kMxfp4GroupSize) != 0 || (e.dtype == DType::MXFP4_G32_T && (N % 2u) != 0)) {
            throw std::runtime_error("Invalid MXFP4 dimensions for: " + name);
        }
        const size_t outer = static_cast<size_t>(numel_u64 / (static_cast<uint64_t>(N) * static_cast<uint64_t>(K)));
        const size_t mat_q_bytes = (N * K) / 2u;
        const size_t mat_s_bytes = (N * K) / kMxfp4GroupSize;
        const uint8_t* sb_u8 = reinterpret_cast<const uint8_t*>(lt.sb_cpu);

        size_t mismatches = 0;
        @autoreleasepool {
            id<MTLDevice> device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
            id<MTLBuffer> backing_buf = (__bridge id<MTLBuffer>)lt.mtl_buffer_raw;
            if ([backing_buf length] < lt.data_offset + e.data_bytes ||
                [backing_buf length] < lt.sb_offset + e.sb_bytes) {
                throw std::runtime_error("MTLBuffer too small for MXFP4 tensor: " + name);
            }
            const size_t sample_q = std::min<size_t>(static_cast<size_t>(e.data_bytes), 65536u);
            const size_t sample_s = std::min<size_t>(static_cast<size_t>(e.sb_bytes), 65536u);
            const uint64_t tail_q = e.data_bytes - sample_q;
            const uint64_t tail_s = e.sb_bytes - sample_s;
            id<MTLBuffer> gq0 = [device newBufferWithLength:sample_q options:MTLResourceStorageModeShared];
            id<MTLBuffer> gq1 = [device newBufferWithLength:sample_q options:MTLResourceStorageModeShared];
            id<MTLBuffer> gs0 = [device newBufferWithLength:sample_s options:MTLResourceStorageModeShared];
            id<MTLBuffer> gs1 = [device newBufferWithLength:sample_s options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.data_offset toBuffer:gq0 destinationOffset:0 size:sample_q];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.data_offset + tail_q toBuffer:gq1 destinationOffset:0 size:sample_q];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.sb_offset toBuffer:gs0 destinationOffset:0 size:sample_s];
            [blit copyFromBuffer:backing_buf sourceOffset:lt.sb_offset + tail_s toBuffer:gs1 destinationOffset:0 size:sample_s];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("GPU blit verification failed on MXFP4 tensor: " + name);
            }
            if (std::memcmp([gq0 contents], lt.data_cpu, sample_q) != 0) ++mismatches;
            if (std::memcmp([gq1 contents], lt.data_cpu + tail_q, sample_q) != 0) ++mismatches;
            if (std::memcmp([gs0 contents], sb_u8, sample_s) != 0) ++mismatches;
            if (std::memcmp([gs1 contents], sb_u8 + tail_s, sample_s) != 0) ++mismatches;
        }

        // Verify finiteness of E8M0 scales & dequantized values on first and last expert slices
        const size_t check_slices[2] = {0u, outer > 0 ? (outer - 1u) : 0u};
        const size_t n_checks = (outer > 1u) ? 2u : 1u;
        std::vector<float> tmp_f32(N * K);
        for (size_t ci = 0; ci < n_checks; ++ci) {
            const size_t s_idx = check_slices[ci];
            const uint8_t* qp = lt.data_cpu + s_idx * mat_q_bytes;
            const uint8_t* sp = sb_u8 + s_idx * mat_s_bytes;
            for (size_t i = 0; i < mat_s_bytes; ++i) {
                if (sp[i] == 255u) ++mismatches; // E8M0 NaN
            }
            if (e.dtype == DType::MXFP4_G32) {
                dequantize_mxfp4_g32_matrix(qp, sp, N, K, tmp_f32.data());
            } else {
                dequantize_mxfp4_g32_t_matrix(qp, sp, N, K, tmp_f32.data());
            }
            for (float v : tmp_f32) {
                if (!std::isfinite(v)) {
                    ++mismatches;
                    break;
                }
            }
        }
        return mismatches;
    }

    const size_t K = static_cast<size_t>(e.shape.back());
    if (K == 0 || (K % kGroupSize) != 0) {
        throw std::runtime_error("Quantized tensor K not divisible by group size: " + name);
    }
    const size_t total_rows = static_cast<size_t>(numel_u64 / static_cast<uint64_t>(K));
    if (start_row >= total_rows) {
        throw std::out_of_range(
            "verify_tensor_gpu_vs_cpu start_row (" + std::to_string(start_row) +
            ") >= total_rows (" + std::to_string(total_rows) + ") for " + name);
    }
    if (max_rows == 0) return 0;

    const size_t groups_per_row = K / kGroupSize;
    const size_t grp_bytes = (e.dtype == DType::RHT_LM3_G64)
                                 ? kRhtLm3GroupBytes
                                 : (e.dtype == DType::RHT_LM2_G64)
                                       ? kAffine2GroupBytes
                                       : (e.dtype == DType::AFFINE6_G64)
                                             ? kAffine6GroupBytes
                                             : ((e.dtype == DType::AFFINE4_G64 || e.is_progressive())
                                                    ? kAffine4GroupBytes
                                                    : kAffine8GroupBytes);
    const size_t sb_elem_bytes = e.is_rht_lloydmax() ? sizeof(bf16_t) : sizeof(AffineScaleBias);
    const size_t delta_grp_bytes = (e.dtype == DType::AFFINE6_PROG_G64)
                                       ? kAffine2GroupBytes
                                       : (e.is_progressive() ? kAffine4GroupBytes : 0u);

    const size_t row_q_bytes = groups_per_row * grp_bytes;
    const size_t row_sb_bytes = groups_per_row * sb_elem_bytes;
    const size_t row_delta_bytes = groups_per_row * delta_grp_bytes;

    // Align start_row down if needed so Metal setBuffer offsets satisfy uint4 (16 B) & scale (4 B) alignment.
    size_t eff_start_row = start_row;
    while (eff_start_row > 0 &&
           (((lt.data_offset + eff_start_row * row_q_bytes) % 16u) != 0u ||
            ((lt.sb_offset + eff_start_row * row_sb_bytes) % 4u) != 0u ||
            (e.is_progressive() && ((lt.delta_offset + eff_start_row * row_delta_bytes) % 16u) != 0u))) {
        --eff_start_row;
    }
    const size_t end_row = std::min(total_rows, start_row + max_rows);
    const size_t rows = end_row - eff_start_row;
    const uint64_t num_groups_u64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(groups_per_row);
    if (num_groups_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("verify_tensor_gpu_vs_cpu group count overflow on: " + name);
    }
    const uint32_t num_groups = static_cast<uint32_t>(num_groups_u64);

    const uint64_t q_byte_off = lt.data_offset + static_cast<uint64_t>(eff_start_row) * row_q_bytes;
    const uint64_t sb_byte_off = lt.sb_offset + static_cast<uint64_t>(eff_start_row) * row_sb_bytes;
    const uint64_t delta_byte_off = e.is_progressive()
                                        ? (lt.delta_offset + static_cast<uint64_t>(eff_start_row) * row_delta_bytes)
                                        : 0u;
    const uint8_t* data_cpu = lt.data_cpu + static_cast<uint64_t>(eff_start_row) * row_q_bytes;
    const uint8_t* sb_cpu_raw = reinterpret_cast<const uint8_t*>(lt.sb_cpu) +
                                static_cast<uint64_t>(eff_start_row) * row_sb_bytes;
    const AffineScaleBias* sb_cpu = reinterpret_cast<const AffineScaleBias*>(sb_cpu_raw);
    const bf16_t* sc_bf16_cpu = reinterpret_cast<const bf16_t*>(sb_cpu_raw);
    const uint8_t* delta_cpu = e.is_progressive()
                                   ? (lt.delta_cpu + static_cast<uint64_t>(eff_start_row) * row_delta_bytes)
                                   : nullptr;

    // CPU reference dequantization
    std::vector<bf16_t> cpu_out(rows * K);
    for (size_t g = 0; g < num_groups; ++g) {
        if (e.dtype == DType::RHT_LM3_G64) {
            float tmp[64];
            dequantize_rht_lm3_group_rot(data_cpu + g * grp_bytes, sc_bf16_cpu[g], tmp);
            for (int i = 0; i < 64; ++i) cpu_out[g * kGroupSize + i] = float_to_bf16_rne(tmp[i]);
        } else if (e.dtype == DType::RHT_LM2_G64) {
            float tmp[64];
            dequantize_rht_lm2_group_rot(data_cpu + g * grp_bytes, sc_bf16_cpu[g], tmp);
            for (int i = 0; i < 64; ++i) cpu_out[g * kGroupSize + i] = float_to_bf16_rne(tmp[i]);
        } else if (e.dtype == DType::AFFINE4_G64) {
            dequantize_affine4_group(data_cpu + g * grp_bytes, sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE6_G64) {
            dequantize_affine6_group(data_cpu + g * grp_bytes, sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE8_G64) {
            dequantize_affine8_group(data_cpu + g * grp_bytes, sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else if (e.dtype == DType::AFFINE6_PROG_G64) {
            dequantize_affine6_prog_full(data_cpu + g * grp_bytes, delta_cpu + g * delta_grp_bytes,
                                         sb_cpu[g], cpu_out.data() + g * kGroupSize);
        } else {
            dequantize_affine8_prog_full(data_cpu + g * grp_bytes, delta_cpu + g * delta_grp_bytes,
                                         sb_cpu[g], cpu_out.data() + g * kGroupSize);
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
            [enc setBuffer:backing_buf offset:q_byte_off atIndex:0];
            [enc setBuffer:delta_buf offset:delta_byte_off atIndex:1];
            [enc setBuffer:backing_buf offset:sb_byte_off atIndex:2];
            [enc setBuffer:out_buf offset:0 atIndex:3];
            [enc setBytes:&num_groups length:sizeof(num_groups) atIndex:4];
        } else {
            [enc setBuffer:backing_buf offset:q_byte_off atIndex:0];
            [enc setBuffer:backing_buf offset:sb_byte_off atIndex:1];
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
