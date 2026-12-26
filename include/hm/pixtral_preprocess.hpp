#pragma once

#include "hm/tekken_tokenizer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace hm {

// Exact CLIP / Pixtral RGB normalization constants from mistral_common.tokens.tokenizers.image.
inline constexpr std::array<float, 3> kPixtralDatasetMean = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr std::array<float, 3> kPixtralDatasetStd  = {0.26862954f, 0.26130258f, 0.27577711f};

// Configuration for Pixtral / Mistral 5 image preprocessing (matching tekken.json "image" & params.json).
struct PixtralImageConfig {
    int32_t image_patch_size = 14;
    int32_t max_image_size = 1540;
    int32_t spatial_merge_size = 2;
    int32_t image_token_id = 10;       // [IMG]
    int32_t image_break_token_id = 12; // [IMG_BREAK]
    int32_t image_end_token_id = 13;   // [IMG_END]
    std::array<float, 3> image_mean = kPixtralDatasetMean;
    std::array<float, 3> image_std  = kPixtralDatasetStd;

    int32_t merge_patch_pixels() const noexcept {
        return image_patch_size * spatial_merge_size; // 28
    }

    static PixtralImageConfig from_tokenizer(const TekkenTokenizer& tok) noexcept {
        PixtralImageConfig cfg;
        if (const auto& ic = tok.image_config(); ic.has_value()) {
            cfg.image_patch_size = ic->image_patch_size;
            cfg.max_image_size = ic->max_image_size;
            cfg.spatial_merge_size = ic->spatial_merge_size;
        }
        if (tok.img_id() >= 0) cfg.image_token_id = tok.img_id();
        if (tok.img_break_id() >= 0) cfg.image_break_token_id = tok.img_break_id();
        if (tok.img_end_id() >= 0) cfg.image_end_token_id = tok.img_end_id();
        return cfg;
    }
};

// Spatial token grid computed by Pixtral aspect-ratio preserving resize.
struct PixtralImageGrid {
    int32_t ncols = 0;          // width_tokens after spatial_merge_size
    int32_t nrows = 0;          // height_tokens after spatial_merge_size
    int32_t resized_width = 0;  // ncols * image_patch_size * spatial_merge_size
    int32_t resized_height = 0; // nrows * image_patch_size * spatial_merge_size
    int32_t patch_cols = 0;     // resized_width / image_patch_size
    int32_t patch_rows = 0;     // resized_height / image_patch_size

    int32_t num_image_tokens() const noexcept { return (ncols + 1) * nrows; }
    int32_t num_img_placeholders() const noexcept { return ncols * nrows; }
};

// Decoded tight interleaved RGB888 image (transparent areas composited over white, matching PIL).
struct PixtralDecodedImage {
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3]
};

// Complete Pixtral preprocessed image output matching mistral_common ImageEncoder.
struct PixtralPreprocessedImage {
    PixtralImageGrid grid;
    // ([IMG] * ncols + [IMG_BREAK]) * nrows with the final [IMG_BREAK] replaced by [IMG_END].
    std::vector<int32_t> tokens;
    // Normalized float32 pixels in CHW layout [3, resized_height, resized_width].
    std::vector<float> pixel_values_chw;
};

// Compute exact Pixtral token grid and target pixel dimensions (multiple of patch_size * spatial_merge_size).
PixtralImageGrid pixtral_compute_grid(
    int32_t width,
    int32_t height,
    const PixtralImageConfig& cfg = {}
);

// Emit exact ([IMG]*ncols + [IMG_BREAK])*nrows token sequence with final [IMG_BREAK] -> [IMG_END].
std::vector<int32_t> pixtral_make_image_tokens(
    const PixtralImageGrid& grid,
    const PixtralImageConfig& cfg = {}
);

// Pure C++20 implementation of OpenCV cv2.resize(..., interpolation=cv2.INTER_AREA) on float32 RGB.
// Returns interleaved float32 HWC [dst_height * dst_width * 3] matching OpenCV to < 1e-4 raw (< 1e-6 normalized).
std::vector<float> pixtral_resize_rgb_inter_area(
    const uint8_t* rgb,
    int32_t src_width,
    int32_t src_height,
    int32_t dst_width,
    int32_t dst_height
);

// Full Pixtral preprocessing from tight RGB888 pixels:
//   pixtral_compute_grid -> pixtral_resize_rgb_inter_area -> CLIP RGB normalize -> CHW float32.
PixtralPreprocessedImage pixtral_preprocess_rgb(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const PixtralImageConfig& cfg = {}
);

// Native macOS ImageIO / CoreGraphics image decoding (PNG/JPEG/WebP/HEIC/GIF/BMP/TIFF)
// compositing transparent regions over white to match mistral_common._convert_to_rgb.
PixtralDecodedImage pixtral_decode_image_bytes(const uint8_t* data, size_t size);
PixtralDecodedImage pixtral_decode_image_file(const std::filesystem::path& path);

// Native macOS ImageIO PNG encoder for tight RGB888 (useful for tests & roundtrip verification).
std::vector<uint8_t> pixtral_encode_png(const uint8_t* rgb, int32_t width, int32_t height);

// End-to-end Pixtral preprocessing directly from encoded image bytes or file path.
PixtralPreprocessedImage pixtral_preprocess_image_bytes(
    const uint8_t* data,
    size_t size,
    const PixtralImageConfig& cfg = {}
);
PixtralPreprocessedImage pixtral_preprocess_image_file(
    const std::filesystem::path& path,
    const PixtralImageConfig& cfg = {}
);

} // namespace hm
