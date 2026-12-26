#include "hm/pixtral_preprocess.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hm {
namespace {

constexpr uint64_t kPixtralMaxDecodeDim = 16384ULL;
constexpr uint64_t kPixtralMaxDecodePixels = 64'000'000ULL;

void release_cf_data(CFDataRef r) noexcept { CFRelease(r); }
void release_cf_dict(CFDictionaryRef r) noexcept { CFRelease(r); }
void release_img_src(CGImageSourceRef r) noexcept { CFRelease(r); }
void release_cg_image(CGImageRef r) noexcept { CGImageRelease(r); }
void release_cg_colorspace(CGColorSpaceRef r) noexcept { CGColorSpaceRelease(r); }
void release_cg_context(CGContextRef r) noexcept { CGContextRelease(r); }

template <typename T, void (*ReleaseFn)(T) noexcept>
struct ScopedRef {
    T ref = nullptr;
    ScopedRef() = default;
    explicit ScopedRef(T r) noexcept : ref(r) {}
    ~ScopedRef() {
        if (ref) ReleaseFn(ref);
    }
    ScopedRef(const ScopedRef&) = delete;
    ScopedRef& operator=(const ScopedRef&) = delete;
    void reset(T r = nullptr) noexcept {
        if (ref) ReleaseFn(ref);
        ref = r;
    }
    T get() const noexcept { return ref; }
    explicit operator bool() const noexcept { return ref != nullptr; }
};

using ScopedCFData = ScopedRef<CFDataRef, release_cf_data>;
using ScopedCFDictionary = ScopedRef<CFDictionaryRef, release_cf_dict>;
using ScopedImageSource = ScopedRef<CGImageSourceRef, release_img_src>;
using ScopedCGImage = ScopedRef<CGImageRef, release_cg_image>;
using ScopedCGColorSpace = ScopedRef<CGColorSpaceRef, release_cg_colorspace>;
using ScopedCGContext = ScopedRef<CGContextRef, release_cg_context>;

bool read_cf_dict_positive_u64(CFDictionaryRef dict, CFStringRef key, uint64_t& out) noexcept {
    if (!dict || !key) return false;
    const void* val = CFDictionaryGetValue(dict, key);
    if (!val || CFGetTypeID(val) != CFNumberGetTypeID()) return false;
    int64_t v = 0;
    if (!CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &v)) {
        double dv = 0.0;
        if (!CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberFloat64Type, &dv) ||
            !std::isfinite(dv) || dv <= 0.0 ||
            dv > static_cast<double>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        v = static_cast<int64_t>(dv);
    }
    if (v <= 0) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

void validate_decoded_dimensions(uint64_t w, uint64_t h, const char* stage) {
    if (w == 0 || h == 0) {
        throw std::invalid_argument(
            std::string("pixtral_decode_image_bytes: invalid image dimensions (") + stage + ")");
    }
    if (w > kPixtralMaxDecodeDim || h > kPixtralMaxDecodeDim) {
        throw std::invalid_argument(
            "pixtral_decode_image_bytes: image dimension exceeds maximum " +
            std::to_string(kPixtralMaxDecodeDim) + " (" + std::to_string(w) + "x" +
            std::to_string(h) + ")");
    }
    if (w > kPixtralMaxDecodePixels / h) {
        throw std::invalid_argument(
            "pixtral_decode_image_bytes: image pixel count exceeds maximum " +
            std::to_string(kPixtralMaxDecodePixels) + " (" + std::to_string(w) + "x" +
            std::to_string(h) + ")");
    }
    const uint64_t num_pixels = w * h;
    if (num_pixels > kPixtralMaxDecodePixels ||
        num_pixels > std::numeric_limits<size_t>::max() / 4ULL ||
        w > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        h > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument(
            "pixtral_decode_image_bytes: image dimensions overflow limits (" +
            std::to_string(w) + "x" + std::to_string(h) + ")");
    }
}

// Deterministic round-half-to-even matching Python's built-in round().
int64_t round_half_to_even(double x) noexcept {
    const double fl = std::floor(x);
    const double frac = x - fl;
    const int64_t i = static_cast<int64_t>(fl);
    if (frac > 0.5) return i + 1;
    if (frac < 0.5) return i;
    return (i & 1LL) ? (i + 1) : i;
}

struct AreaTap {
    int32_t src_idx = 0;
    float weight = 0.0f;
};

struct AreaSpan {
    uint32_t tap_offset = 0;
    uint32_t tap_count = 0;
};

// Exact port of OpenCV computeResizeAreaTab (modules/imgproc/src/resize.cpp).
void build_opencv_area_tab(
    int32_t ssize,
    int32_t dsize,
    double scale,
    std::vector<AreaSpan>& spans,
    std::vector<AreaTap>& taps
) {
    spans.resize(static_cast<size_t>(dsize));
    taps.clear();
    taps.reserve(static_cast<size_t>(dsize) * (static_cast<size_t>(std::ceil(scale)) + 2u));

    for (int32_t dx = 0; dx < dsize; ++dx) {
        const double fsx1 = static_cast<double>(dx) * scale;
        const double fsx2 = fsx1 + scale;
        const double cell_width = std::min(scale, static_cast<double>(ssize) - fsx1);

        int32_t sx1 = static_cast<int32_t>(std::ceil(fsx1));
        int32_t sx2 = static_cast<int32_t>(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);

        const uint32_t start_off = static_cast<uint32_t>(taps.size());
        if (sx1 - fsx1 > 1e-3) {
            taps.push_back(AreaTap{sx1 - 1, static_cast<float>((sx1 - fsx1) / cell_width)});
        }
        for (int32_t sx = sx1; sx < sx2; ++sx) {
            taps.push_back(AreaTap{sx, static_cast<float>(1.0 / cell_width)});
        }
        if (fsx2 - sx2 > 1e-3) {
            const double rem = std::min(std::min(fsx2 - sx2, 1.0), cell_width);
            taps.push_back(AreaTap{std::min(sx2, ssize - 1), static_cast<float>(rem / cell_width)});
        }
        spans[static_cast<size_t>(dx)] = AreaSpan{
            start_off,
            static_cast<uint32_t>(taps.size()) - start_off
        };
    }
}

struct LinearTap {
    int32_t s0 = 0;
    int32_t s1 = 0;
    float w0 = 1.0f;
    float w1 = 0.0f;
};

// Exact port of OpenCV INTER_AREA upscale / mixed-axis linear weights
// (modules/imgproc/src/resize.cpp).
void build_opencv_area_upscale_axis(
    int32_t ssize,
    int32_t dsize,
    double scale,
    double inv_scale,
    std::vector<LinearTap>& out
) {
    out.resize(static_cast<size_t>(dsize));
    for (int32_t dx = 0; dx < dsize; ++dx) {
        int32_t sx = static_cast<int32_t>(std::floor(static_cast<double>(dx) * scale));
        // Critical: OpenCV casts `(dx + 1) - (sx + 1) * inv_scale` to float32 BEFORE floor!
        float fx = static_cast<float>(static_cast<double>(dx + 1) - static_cast<double>(sx + 1) * inv_scale);
        fx = (fx <= 0.0f) ? 0.0f : (fx - std::floor(fx));
        if (sx < 0) {
            fx = 0.0f;
            sx = 0;
        }
        if (sx >= ssize - 1) {
            fx = 0.0f;
            sx = ssize - 1;
        }
        out[static_cast<size_t>(dx)] = LinearTap{
            sx,
            std::min(sx + 1, ssize - 1),
            1.0f - fx,
            fx
        };
    }
}

} // namespace

PixtralImageGrid pixtral_compute_grid(
    int32_t width,
    int32_t height,
    const PixtralImageConfig& cfg
) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("pixtral_compute_grid: width and height must be positive");
    }
    if (cfg.image_patch_size <= 0 || cfg.max_image_size <= 0 || cfg.spatial_merge_size <= 0) {
        throw std::invalid_argument("pixtral_compute_grid: invalid PixtralImageConfig");
    }

    int32_t w = width;
    int32_t h = height;
    const double ratio = std::max(
        static_cast<double>(h) / static_cast<double>(cfg.max_image_size),
        static_cast<double>(w) / static_cast<double>(cfg.max_image_size));
    if (ratio > 1.0) {
        w = std::max<int32_t>(static_cast<int32_t>(round_half_to_even(static_cast<double>(w) / ratio)), 1);
        h = std::max<int32_t>(static_cast<int32_t>(round_half_to_even(static_cast<double>(h) / ratio)), 1);
    }

    const int32_t factor = cfg.image_patch_size * cfg.spatial_merge_size;
    const int32_t ncols = (w - 1) / factor + 1;
    const int32_t nrows = (h - 1) / factor + 1;

    PixtralImageGrid grid;
    grid.ncols = ncols;
    grid.nrows = nrows;
    grid.resized_width = ncols * factor;
    grid.resized_height = nrows * factor;
    grid.patch_cols = ncols * cfg.spatial_merge_size;
    grid.patch_rows = nrows * cfg.spatial_merge_size;
    return grid;
}

std::vector<int32_t> pixtral_make_image_tokens(
    const PixtralImageGrid& grid,
    const PixtralImageConfig& cfg
) {
    if (grid.ncols <= 0 || grid.nrows <= 0) {
        throw std::invalid_argument("pixtral_make_image_tokens: grid dimensions must be positive");
    }
    const size_t total = static_cast<size_t>(grid.ncols + 1) * static_cast<size_t>(grid.nrows);
    std::vector<int32_t> tokens;
    tokens.reserve(total);
    for (int32_t r = 0; r < grid.nrows; ++r) {
        for (int32_t c = 0; c < grid.ncols; ++c) {
            tokens.push_back(cfg.image_token_id);
        }
        tokens.push_back((r + 1 == grid.nrows) ? cfg.image_end_token_id : cfg.image_break_token_id);
    }
    return tokens;
}

std::vector<float> pixtral_resize_rgb_inter_area(
    const uint8_t* rgb,
    int32_t src_width,
    int32_t src_height,
    int32_t dst_width,
    int32_t dst_height
) {
    if (!rgb || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        throw std::invalid_argument("pixtral_resize_rgb_inter_area: invalid dimensions or null buffer");
    }

    const size_t dst_elems = static_cast<size_t>(dst_height) * static_cast<size_t>(dst_width) * 3ull;
    std::vector<float> out(dst_elems);

    if (src_width == dst_width && src_height == dst_height) {
        for (size_t i = 0; i < dst_elems; ++i) {
            out[i] = static_cast<float>(rgb[i]);
        }
        return out;
    }

    // OpenCV computes inv_scale first, then scale = 1.0 / inv_scale!
    const double inv_scale_x = static_cast<double>(dst_width) / static_cast<double>(src_width);
    const double inv_scale_y = static_cast<double>(dst_height) / static_cast<double>(src_height);
    const double scale_x = 1.0 / inv_scale_x;
    const double scale_y = 1.0 / inv_scale_y;

    if (scale_x >= 1.0 && scale_y >= 1.0) {
        // Exact OpenCV downscale INTER_AREA (separable horizontal -> vertical float32)
        std::vector<AreaSpan> xspans, yspans;
        std::vector<AreaTap> xtaps, ytaps;
        build_opencv_area_tab(src_width, dst_width, scale_x, xspans, xtaps);
        build_opencv_area_tab(src_height, dst_height, scale_y, yspans, ytaps);

        const size_t tmp_row_stride = static_cast<size_t>(dst_width) * 3ull;
        const size_t src_row_stride = static_cast<size_t>(src_width) * 3ull;
        std::vector<float> tmp(static_cast<size_t>(src_height) * tmp_row_stride);

        for (int32_t sy = 0; sy < src_height; ++sy) {
            const uint8_t* src_row = rgb + static_cast<size_t>(sy) * src_row_stride;
            float* tmp_row = tmp.data() + static_cast<size_t>(sy) * tmp_row_stride;
            for (int32_t dx = 0; dx < dst_width; ++dx) {
                const AreaSpan sp = xspans[static_cast<size_t>(dx)];
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (uint32_t k = 0; k < sp.tap_count; ++k) {
                    const AreaTap& tap = xtaps[sp.tap_offset + k];
                    const uint8_t* px = src_row + static_cast<size_t>(tap.src_idx) * 3ull;
                    r += static_cast<float>(px[0]) * tap.weight;
                    g += static_cast<float>(px[1]) * tap.weight;
                    b += static_cast<float>(px[2]) * tap.weight;
                }
                const size_t dx3 = static_cast<size_t>(dx) * 3ull;
                tmp_row[dx3 + 0] = r;
                tmp_row[dx3 + 1] = g;
                tmp_row[dx3 + 2] = b;
            }
        }

        for (int32_t dy = 0; dy < dst_height; ++dy) {
            const AreaSpan sp = yspans[static_cast<size_t>(dy)];
            float* dst_row = out.data() + static_cast<size_t>(dy) * tmp_row_stride;
            std::fill(dst_row, dst_row + tmp_row_stride, 0.0f);
            for (uint32_t k = 0; k < sp.tap_count; ++k) {
                const AreaTap& tap = ytaps[sp.tap_offset + k];
                const float* tmp_row = tmp.data() + static_cast<size_t>(tap.src_idx) * tmp_row_stride;
                const float beta = tap.weight;
                for (size_t i = 0; i < tmp_row_stride; ++i) {
                    dst_row[i] += tmp_row[i] * beta;
                }
            }
        }
        return out;
    }

    // Exact OpenCV INTER_AREA upscale / mixed-axis branch
    std::vector<LinearTap> xtab, ytab;
    build_opencv_area_upscale_axis(src_width, dst_width, scale_x, inv_scale_x, xtab);
    build_opencv_area_upscale_axis(src_height, dst_height, scale_y, inv_scale_y, ytab);

    const size_t src_row_stride = static_cast<size_t>(src_width) * 3ull;
    const size_t dst_row_stride = static_cast<size_t>(dst_width) * 3ull;
    for (int32_t dy = 0; dy < dst_height; ++dy) {
        const LinearTap& yt = ytab[static_cast<size_t>(dy)];
        const uint8_t* row0 = rgb + static_cast<size_t>(yt.s0) * src_row_stride;
        const uint8_t* row1 = rgb + static_cast<size_t>(yt.s1) * src_row_stride;
        float* dst_row = out.data() + static_cast<size_t>(dy) * dst_row_stride;
        const float wy0 = yt.w0;
        const float wy1 = yt.w1;

        for (int32_t dx = 0; dx < dst_width; ++dx) {
            const LinearTap& xt = xtab[static_cast<size_t>(dx)];
            const size_t sx0 = static_cast<size_t>(xt.s0) * 3ull;
            const size_t sx1 = static_cast<size_t>(xt.s1) * 3ull;
            const float wx0 = xt.w0;
            const float wx1 = xt.w1;
            const size_t dx3 = static_cast<size_t>(dx) * 3ull;

            for (int c = 0; c < 3; ++c) {
                const float top = static_cast<float>(row0[sx0 + c]) * wx0 +
                                  static_cast<float>(row0[sx1 + c]) * wx1;
                const float bot = static_cast<float>(row1[sx0 + c]) * wx0 +
                                  static_cast<float>(row1[sx1 + c]) * wx1;
                dst_row[dx3 + c] = top * wy0 + bot * wy1;
            }
        }
    }
    return out;
}

PixtralPreprocessedImage pixtral_preprocess_rgb(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const PixtralImageConfig& cfg
) {
    PixtralPreprocessedImage out;
    out.grid = pixtral_compute_grid(width, height, cfg);
    out.tokens = pixtral_make_image_tokens(out.grid, cfg);

    const std::vector<float> hwc = pixtral_resize_rgb_inter_area(
        rgb, width, height, out.grid.resized_width, out.grid.resized_height);

    const size_t plane = static_cast<size_t>(out.grid.resized_height) *
                         static_cast<size_t>(out.grid.resized_width);
    out.pixel_values_chw.resize(3ull * plane);

    const float mean0 = cfg.image_mean[0];
    const float mean1 = cfg.image_mean[1];
    const float mean2 = cfg.image_mean[2];
    const float std0 = cfg.image_std[0];
    const float std1 = cfg.image_std[1];
    const float std2 = cfg.image_std[2];

    float* ch0 = out.pixel_values_chw.data();
    float* ch1 = ch0 + plane;
    float* ch2 = ch1 + plane;

    // Exact mistral_common normalize() arithmetic order:
    //   v = (px / 255.0f - mean) / std
    for (size_t i = 0; i < plane; ++i) {
        const size_t i3 = i * 3ull;
        ch0[i] = ((hwc[i3 + 0] / 255.0f) - mean0) / std0;
        ch1[i] = ((hwc[i3 + 1] / 255.0f) - mean1) / std1;
        ch2[i] = ((hwc[i3 + 2] / 255.0f) - mean2) / std2;
    }

    return out;
}

PixtralDecodedImage pixtral_decode_image_bytes(const uint8_t* data, size_t size) {
    if (!data || size == 0 || size > static_cast<size_t>(std::numeric_limits<CFIndex>::max())) {
        throw std::invalid_argument("pixtral_decode_image_bytes: empty or invalid input buffer");
    }

    ScopedCFData cf_data(CFDataCreateWithBytesNoCopy(
        kCFAllocatorDefault, data, static_cast<CFIndex>(size), kCFAllocatorNull));
    if (!cf_data) {
        throw std::runtime_error("pixtral_decode_image_bytes: CFDataCreateWithBytesNoCopy failed");
    }

    ScopedImageSource src(CGImageSourceCreateWithData(cf_data.get(), nullptr));
    if (!src) {
        throw std::invalid_argument("pixtral_decode_image_bytes: CGImageSourceCreateWithData failed");
    }

    // Inspect image header dimensions BEFORE decoding pixels to block decompression bombs / OOM DoS!
    {
        ScopedCFDictionary props(CGImageSourceCopyPropertiesAtIndex(src.get(), 0, nullptr));
        uint64_t hdr_w = 0;
        uint64_t hdr_h = 0;
        if (!props ||
            !read_cf_dict_positive_u64(props.get(), kCGImagePropertyPixelWidth, hdr_w) ||
            !read_cf_dict_positive_u64(props.get(), kCGImagePropertyPixelHeight, hdr_h)) {
            throw std::invalid_argument(
                "pixtral_decode_image_bytes: missing or invalid image dimensions in header");
        }
        validate_decoded_dimensions(hdr_w, hdr_h, "header");
    }

    ScopedCGImage cg_img(CGImageSourceCreateImageAtIndex(src.get(), 0, nullptr));
    if (!cg_img) {
        throw std::invalid_argument("pixtral_decode_image_bytes: unsupported or corrupt image bytes");
    }

    // Re-validate post-decode dimensions in uint64_t BEFORE narrowing to int32_t or allocating!
    const uint64_t decoded_w = static_cast<uint64_t>(CGImageGetWidth(cg_img.get()));
    const uint64_t decoded_h = static_cast<uint64_t>(CGImageGetHeight(cg_img.get()));
    validate_decoded_dimensions(decoded_w, decoded_h, "decoded");

    const int32_t out_w = static_cast<int32_t>(decoded_w);
    const int32_t out_h = static_cast<int32_t>(decoded_h);
    const uint64_t num_pixels_u64 = decoded_w * decoded_h;
    if (num_pixels_u64 > std::numeric_limits<uint64_t>::max() / 4ULL ||
        num_pixels_u64 > std::numeric_limits<size_t>::max() / 4ULL) {
        throw std::invalid_argument("pixtral_decode_image_bytes: RGBA buffer size overflow");
    }
    const size_t num_pixels = static_cast<size_t>(num_pixels_u64);
    std::vector<uint8_t> rgba(num_pixels * 4ull, 255u);

    // Prefer the image's native RGB colorspace so untagged PNGs decode bit-exact without ICC shifts;
    // fall back to sRGB / DeviceRGB for grayscale, indexed, CMYK, or unsupported profiles.
    ScopedCGContext cg_ctx;
    CGColorSpaceRef img_cs = CGImageGetColorSpace(cg_img.get());
    if (img_cs &&
        CGColorSpaceGetModel(img_cs) == kCGColorSpaceModelRGB &&
        CGColorSpaceGetNumberOfComponents(img_cs) == 3) {
        cg_ctx.reset(CGBitmapContextCreate(
            rgba.data(),
            static_cast<size_t>(out_w),
            static_cast<size_t>(out_h),
            8,
            static_cast<size_t>(out_w) * 4ull,
            img_cs,
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrderDefault
        ));
    }
    if (!cg_ctx) {
        ScopedCGColorSpace srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        if (!srgb) srgb.reset(CGColorSpaceCreateDeviceRGB());
        cg_ctx.reset(CGBitmapContextCreate(
            rgba.data(),
            static_cast<size_t>(out_w),
            static_cast<size_t>(out_h),
            8,
            static_cast<size_t>(out_w) * 4ull,
            srgb.get(),
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrderDefault
        ));
    }

    if (!cg_ctx) {
        throw std::runtime_error("pixtral_decode_image_bytes: CGBitmapContextCreate failed");
    }

    // Composite transparent regions onto opaque white background (matching PIL _convert_to_rgb).
    CGContextSetInterpolationQuality(cg_ctx.get(), kCGInterpolationNone);
    CGContextSetRGBFillColor(cg_ctx.get(), 1.0, 1.0, 1.0, 1.0);
    const CGRect rect = CGRectMake(0, 0, static_cast<CGFloat>(out_w), static_cast<CGFloat>(out_h));
    CGContextFillRect(cg_ctx.get(), rect);
    CGContextDrawImage(cg_ctx.get(), rect, cg_img.get());

    PixtralDecodedImage out;
    out.width = out_w;
    out.height = out_h;
    out.rgb.resize(num_pixels * 3ull);
    const uint8_t* src_p = rgba.data();
    uint8_t* dst_p = out.rgb.data();
    for (size_t i = 0; i < num_pixels; ++i) {
        dst_p[i * 3 + 0] = src_p[i * 4 + 0];
        dst_p[i * 3 + 1] = src_p[i * 4 + 1];
        dst_p[i * 3 + 2] = src_p[i * 4 + 2];
    }
    return out;
}

PixtralDecodedImage pixtral_decode_image_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("pixtral_decode_image_file: cannot open file: " + path.string());
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("pixtral_decode_image_file: empty file: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("pixtral_decode_image_file: read failed: " + path.string());
    }
    return pixtral_decode_image_bytes(buf.data(), buf.size());
}

std::vector<uint8_t> pixtral_encode_png(const uint8_t* rgb, int32_t width, int32_t height) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::invalid_argument("pixtral_encode_png: invalid RGB input");
    }
    const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> rgba(num_pixels * 4ull);
    for (size_t i = 0; i < num_pixels; ++i) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255u;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef cg_ctx = CGBitmapContextCreate(
        rgba.data(),
        static_cast<size_t>(width),
        static_cast<size_t>(height),
        8,
        static_cast<size_t>(width) * 4ull,
        cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrderDefault
    );
    if (cs) CGColorSpaceRelease(cs);
    if (!cg_ctx) {
        throw std::runtime_error("pixtral_encode_png: CGBitmapContextCreate failed");
    }

    CGImageRef cg_img = CGBitmapContextCreateImage(cg_ctx);
    CGContextRelease(cg_ctx);
    if (!cg_img) {
        throw std::runtime_error("pixtral_encode_png: CGBitmapContextCreateImage failed");
    }

    CFMutableDataRef out_data = CFDataCreateMutable(kCFAllocatorDefault, 0);
    CGImageDestinationRef dst = CGImageDestinationCreateWithData(out_data, CFSTR("public.png"), 1, nullptr);
    if (!dst) {
        CFRelease(out_data);
        CGImageRelease(cg_img);
        throw std::runtime_error("pixtral_encode_png: CGImageDestinationCreateWithData failed");
    }
    CGImageDestinationAddImage(dst, cg_img, nullptr);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(cg_img);
    if (!ok) {
        CFRelease(out_data);
        throw std::runtime_error("pixtral_encode_png: CGImageDestinationFinalize failed");
    }

    const size_t nbytes = static_cast<size_t>(CFDataGetLength(out_data));
    std::vector<uint8_t> result(nbytes);
    std::memcpy(result.data(), CFDataGetBytePtr(out_data), nbytes);
    CFRelease(out_data);
    return result;
}

PixtralPreprocessedImage pixtral_preprocess_image_bytes(
    const uint8_t* data,
    size_t size,
    const PixtralImageConfig& cfg
) {
    PixtralDecodedImage dec = pixtral_decode_image_bytes(data, size);
    return pixtral_preprocess_rgb(dec.rgb.data(), dec.width, dec.height, cfg);
}

PixtralPreprocessedImage pixtral_preprocess_image_file(
    const std::filesystem::path& path,
    const PixtralImageConfig& cfg
) {
    PixtralDecodedImage dec = pixtral_decode_image_file(path);
    return pixtral_preprocess_rgb(dec.rgb.data(), dec.width, dec.height, cfg);
}

} // namespace hm
