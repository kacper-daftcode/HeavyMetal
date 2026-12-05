#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hm {

// Spatial-temporal grid dimensions (T, H, W) in vision patches before spatial merge.
// For static images: t = 1, h = resized_height / patch_size, w = resized_width / patch_size.
// Merged LLM vision token count = (t * h * w) / (spatial_merge_size^2).
struct GridTHW {
    int32_t t = 1;
    int32_t h = 0;
    int32_t w = 0;

    int64_t num_patches() const noexcept {
        return static_cast<int64_t>(t) * static_cast<int64_t>(h) * static_cast<int64_t>(w);
    }

    int64_t num_merged_tokens(int32_t spatial_merge_size = 2) const noexcept {
        const int64_t unit = static_cast<int64_t>(spatial_merge_size) * spatial_merge_size;
        return (unit > 0) ? (num_patches() / unit) : 0;
    }
};

// Decoded 8-bit tight interleaved RGB image buffer (height * width * 3 bytes, row-major).
struct DecodedImage {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> rgb;
};

// Preprocessing parameters matching Qwen4 preprocessor_config.json (Qwen2VLImageProcessorFast).
struct VisionPreprocessConfig {
    int32_t patch_size = 16;
    int32_t temporal_patch_size = 2;
    int32_t spatial_merge_size = 2;
    int64_t min_pixels = 65536;    // size.shortest_edge (256 * 256)
    int64_t max_pixels = 16777216; // size.longest_edge (4096 * 4096)
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};
    bool do_resize = true;
};

// Preprocessed BF16 patch tensor ready for VisionEncoder::encode_patches.
struct PreprocessedImage {
    GridTHW grid;
    int32_t resized_height = 0;
    int32_t resized_width = 0;
    int32_t patch_dim = 1536;    // 3 * temporal_patch_size * patch_size * patch_size
    std::vector<bf16_t> patches; // [grid.num_patches(), patch_dim] in 2x2 merge-block order
};

// Encoded vision embedding output for one image.
struct VisionEncodingResult {
    GridTHW grid;
    int32_t num_tokens = 0;         // grid.num_merged_tokens()
    int32_t out_hidden_size = 2048; // LLM hidden dimension after PatchMerger
    std::vector<bf16_t> embeddings; // [num_tokens, out_hidden_size] BF16
    std::string content_hash;       // 64-char hex SHA-256 content address
    bool cache_hit = false;
    double encode_ms = 0.0;
};

// Configuration & statistics for the content-addressed Image Embedding Cache.
struct ImageCacheConfig {
    bool enabled = true;
    size_t max_memory_bytes = 256ull * 1024ull * 1024ull; // L1 LRU memory budget
    size_t max_entries = 256;
    std::filesystem::path disk_cache_dir; // Optional L2 disk directory (empty = disabled)
};

struct ImageCacheStats {
    uint64_t l1_hits = 0;
    uint64_t l2_hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    size_t current_entries = 0;
    size_t current_bytes = 0;
};

// 3D Multimodal RoPE (MRoPE) position IDs matching Qwen4MoeModel.get_rope_index.
struct MropePositions {
    size_t seq_len = 0;
    std::vector<int32_t> pos_t; // [seq_len]
    std::vector<int32_t> pos_h; // [seq_len]
    std::vector<int32_t> pos_w; // [seq_len]
    int32_t rope_delta = 0;     // max_pos + 1 - seq_len (offset for incremental decode)
};

// ============================================================================
// Native macOS ImageIO / CoreGraphics Decoding & Qwen4 Image Preprocessing
// ============================================================================

// Decode PNG/JPEG/WebP/HEIC/TIFF/GIF/BMP bytes from memory into tight RGB888.
DecodedImage decode_image_bytes(const uint8_t* data, size_t size);
DecodedImage decode_image_file(const std::filesystem::path& path);

// Encode tight RGB888 into PNG bytes in memory (native ImageIO).
std::vector<uint8_t> encode_image_png(const uint8_t* rgb, int32_t width, int32_t height);

// Exact Qwen4 / Qwen2VL smart_resize: returns {resized_height, resized_width}, both divisible
// by factor (= patch_size * spatial_merge_size = 32), with total pixels in [min_pixels, max_pixels].
std::pair<int32_t, int32_t> smart_resize(
    int32_t height,
    int32_t width,
    int32_t factor = 32,
    int64_t min_pixels = 65536,
    int64_t max_pixels = 16777216
);

// Separable antialiased bicubic RGB resize (PIL / Torchvision BICUBIC compatible).
DecodedImage resize_rgb_bicubic(
    const uint8_t* rgb,
    int32_t src_width,
    int32_t src_height,
    int32_t dst_width,
    int32_t dst_height
);

// Full Qwen4 static-image preprocessing:
//   smart_resize -> bicubic -> normalize (mean/std) -> temporal duplication (x2)
//   -> 2x2 spatial-merge-block ordered BF16 patches [num_patches, 1536].
PreprocessedImage preprocess_image_rgb(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const VisionPreprocessConfig& cfg = {}
);

// Compute 64-char lowercase hex SHA-256 digest via macOS CommonCrypto CC_SHA256.
std::string sha256_hex(const void* data, size_t size);

// Compute exact 3D MRoPE (t, h, w) position IDs & rope_delta for a mixed text + vision sequence,
// matching Qwen4MoeModel.get_rope_index bit-for-bit:
//   - image_token_id (248056) runs receive 3D (t, h, w) coords from image_grids
//   - video_token_id (248057) runs receive 3D coords from temporally-split video_grids
//   - all other tokens (including vision_start=248053 & vision_end=248054) receive 1D (p, p, p)
MropePositions compute_mrope_positions(
    const std::vector<int32_t>& token_ids,
    const std::vector<GridTHW>& image_grids,
    const std::vector<GridTHW>& video_grids = {},
    int32_t spatial_merge_size = 2,
    int32_t image_token_id = 248056,
    int32_t video_token_id = 248057,
    int32_t vision_start_token_id = 248053,
    int32_t vision_end_token_id = 248054
);

// Expand single <|image_pad|> placeholders in a token stream to real merged token counts
// (matching Qwen4VLProcessor._expand_pad_ids).
std::vector<int32_t> expand_image_pad_tokens(
    const std::vector<int32_t>& token_ids,
    const std::vector<GridTHW>& image_grids,
    int32_t spatial_merge_size = 2,
    int32_t image_token_id = 248056
);

// ============================================================================
// Content-Addressed Image Embedding Cache (L1 In-Memory LRU + L2 Optional Disk)
// ============================================================================
class ImageEmbeddingCache {
public:
    explicit ImageEmbeddingCache(ImageCacheConfig cfg = {});
    ~ImageEmbeddingCache();

    ImageEmbeddingCache(const ImageEmbeddingCache&) = delete;
    ImageEmbeddingCache& operator=(const ImageEmbeddingCache&) = delete;

    bool get(const std::string& key, VisionEncodingResult& out);
    void put(const std::string& key, const VisionEncodingResult& value);
    void clear();
    ImageCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Qwen4MoeVision 27-Layer BF16 Vision Encoder (Metal 4.1 NAX, Zero-Copy HMQ)
// ============================================================================
struct VisionEncoderConfig {
    VisionPreprocessConfig preprocess;
    ImageCacheConfig cache;
    float layernorm_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

class VisionEncoder {
public:
    VisionEncoder(
        const MetalContext& ctx,
        const HmqModelLoader& loader,
        VisionEncoderConfig cfg = {}
    );
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Content-addressed cached encoding from raw image bytes (PNG/JPEG/WebP/HEIC) or file path.
    VisionEncodingResult encode_image(const uint8_t* image_bytes, size_t size);
    VisionEncodingResult encode_image(const std::vector<uint8_t>& image_bytes);
    VisionEncodingResult encode_file(const std::filesystem::path& image_path);

    // Content-addressed cached encoding from decoded tight RGB888 pixels.
    VisionEncodingResult encode_rgb(const uint8_t* rgb, int32_t width, int32_t height);

    // Direct GPU forward pass on pre-extracted patches [sum(t*h*w), 1536] BF16 for one or more
    // packed images/videos (executes all 27 layers + merger in a single Metal command buffer).
    // Returns concatenated merged embeddings [sum(merged_tokens), 2048] BF16.
    std::vector<bf16_t> encode_patches(
        const bf16_t* patches,
        const std::vector<GridTHW>& grids,
        double* out_gpu_ms = nullptr
    );

    const VisionEncoderConfig& config() const noexcept;
    ImageCacheStats cache_stats() const;
    void clear_cache();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
