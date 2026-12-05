#import <CommonCrypto/CommonDigest.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "hm/vision.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace hm {
namespace {

// ============================================================================
// Metal Kernel Constant Structs (bit-for-bit identical to engine5_vision.metal)
// ============================================================================
struct VitLayerNormArgs {
    uint32_t S;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

struct VitLinearArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t act_type;     // 0=none, 1=gelu_pytorch_tanh, 2=gelu_exact
    uint32_t has_bias;     // 0 or 1
    uint32_t has_residual; // 0 or 1
    uint32_t _pad0;
    uint32_t _pad1;
};

struct VitPosEmbedArgs {
    uint32_t S;
    uint32_t D;
    uint32_t _p0;
    uint32_t _p1;
};

struct VitQkvRopeArgs {
    uint32_t S;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t _pad;
};

struct VitAttnArgs {
    uint32_t total_S;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_segments;
    float scale;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

struct UInt4 {
    uint32_t x, y, z, w;
};

struct Float4 {
    float x, y, z, w;
};

// ============================================================================
// Hashing & Formatting Helpers
// ============================================================================
std::string digest_to_hex(const unsigned char digest[CC_SHA256_DIGEST_LENGTH]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(CC_SHA256_DIGEST_LENGTH * 2, '0');
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2] = kHex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

void hash_preprocess_config(CC_SHA256_CTX& ctx, const VisionPreprocessConfig& cfg) {
    static constexpr char kTag[] = "hm-qwen4-vis-v1";
    CC_SHA256_Update(&ctx, kTag, sizeof(kTag));
    CC_SHA256_Update(&ctx, &cfg.patch_size, sizeof(cfg.patch_size));
    CC_SHA256_Update(&ctx, &cfg.temporal_patch_size, sizeof(cfg.temporal_patch_size));
    CC_SHA256_Update(&ctx, &cfg.spatial_merge_size, sizeof(cfg.spatial_merge_size));
    CC_SHA256_Update(&ctx, &cfg.min_pixels, sizeof(cfg.min_pixels));
    CC_SHA256_Update(&ctx, &cfg.max_pixels, sizeof(cfg.max_pixels));
    CC_SHA256_Update(&ctx, cfg.image_mean.data(), sizeof(cfg.image_mean));
    CC_SHA256_Update(&ctx, cfg.image_std.data(), sizeof(cfg.image_std));
    const uint8_t do_resize_u8 = cfg.do_resize ? 1u : 0u;
    CC_SHA256_Update(&ctx, &do_resize_u8, sizeof(do_resize_u8));
}

std::string hash_image_bytes_key(
    const uint8_t* bytes,
    size_t size,
    const VisionPreprocessConfig& cfg
) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    hash_preprocess_config(ctx, cfg);
    static constexpr char kKind[] = "bytes";
    CC_SHA256_Update(&ctx, kKind, sizeof(kKind));
    // Hash in chunks <= 1 GiB to avoid 32-bit CC_LONG truncation on large buffers
    size_t off = 0;
    while (off < size) {
        const size_t chunk = std::min<size_t>(size - off, 1ull << 30);
        CC_SHA256_Update(&ctx, bytes + off, static_cast<CC_LONG>(chunk));
        off += chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    return digest_to_hex(digest);
}

std::string hash_rgb_key(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const VisionPreprocessConfig& cfg
) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    hash_preprocess_config(ctx, cfg);
    static constexpr char kKind[] = "rgb888";
    CC_SHA256_Update(&ctx, kKind, sizeof(kKind));
    CC_SHA256_Update(&ctx, &width, sizeof(width));
    CC_SHA256_Update(&ctx, &height, sizeof(height));
    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height) * 3ull;
    // Hash in chunks <= 1 GiB to stay safe with CC_LONG (uint32_t)
    size_t off = 0;
    while (off < total) {
        const size_t chunk = std::min<size_t>(total - off, 1ull << 30);
        CC_SHA256_Update(&ctx, rgb + off, static_cast<CC_LONG>(chunk));
        off += chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    return digest_to_hex(digest);
}

// Deterministic round-half-to-even matching Python's built-in round()
int64_t round_half_to_even(double x) noexcept {
    const double fl = std::floor(x);
    const double frac = x - fl;
    const int64_t i = static_cast<int64_t>(fl);
    if (frac > 0.5) return i + 1;
    if (frac < 0.5) return i;
    return (i & 1LL) ? (i + 1) : i;
}

// Keys cubic convolution kernel (a = -0.5, matching PIL BICUBIC)
inline double cubic_keys_weight(double x) noexcept {
    x = std::fabs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
    return 0.0;
}

struct AxisWeights {
    int32_t start = 0;
    int32_t count = 0;
    std::vector<float> weights;
};

std::vector<AxisWeights> build_bicubic_weights(int32_t src_len, int32_t dst_len) {
    std::vector<AxisWeights> table(static_cast<size_t>(dst_len));
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = std::max(1.0, scale);
    const double inv_fscale = 1.0 / filter_scale;
    const double support = 2.0 * filter_scale;

    for (int32_t o = 0; o < dst_len; ++o) {
        const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
        const int32_t xmin = std::max<int32_t>(0, static_cast<int32_t>(std::floor(center - support)));
        const int32_t xmax = std::min<int32_t>(src_len - 1, static_cast<int32_t>(std::ceil(center + support)));
        const int32_t cnt = xmax - xmin + 1;

        AxisWeights& aw = table[static_cast<size_t>(o)];
        aw.start = xmin;
        aw.count = cnt;
        aw.weights.resize(static_cast<size_t>(cnt));

        double sum = 0.0;
        for (int32_t j = 0; j < cnt; ++j) {
            const double w = cubic_keys_weight((static_cast<double>(xmin + j) - center) * inv_fscale);
            aw.weights[static_cast<size_t>(j)] = static_cast<float>(w);
            sum += w;
        }
        if (sum > 0.0) {
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (float& w : aw.weights) w *= inv_sum;
        } else if (cnt > 0) {
            aw.weights[0] = 1.0f;
        }
    }
    return table;
}

// Binary L2 disk cache header
struct DiskCacheHeader {
    char magic[4]; // {'H', 'M', 'V', '1'}
    uint32_t version;
    int32_t grid_t;
    int32_t grid_h;
    int32_t grid_w;
    int32_t num_tokens;
    int32_t out_hidden_size;
    uint32_t reserved;
};
static_assert(sizeof(DiskCacheHeader) == 32);

inline id<MTLComputePipelineState> get_pso(const MetalContext& ctx, const char* name) {
    return (__bridge id<MTLComputePipelineState>)ctx.mtl_pipeline_raw(name);
}

} // namespace

// ============================================================================
// Public Free Functions
// ============================================================================

std::string sha256_hex(const void* data, size_t size) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < size) {
        const size_t chunk = std::min<size_t>(size - off, 1ull << 30);
        CC_SHA256_Update(&ctx, ptr + off, static_cast<CC_LONG>(chunk));
        off += chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    return digest_to_hex(digest);
}

DecodedImage decode_image_bytes(const uint8_t* data, size_t size) {
    if (!data || size == 0) {
        throw std::runtime_error("decode_image_bytes: empty input buffer");
    }

    CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
        kCFAllocatorDefault, data, static_cast<CFIndex>(size), kCFAllocatorNull);
    if (!cf_data) {
        throw std::runtime_error("decode_image_bytes: CFDataCreateWithBytesNoCopy failed");
    }

    CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
    CFRelease(cf_data);
    if (!src) {
        throw std::runtime_error("decode_image_bytes: CGImageSourceCreateWithData failed");
    }

    // Read EXIF orientation if present (1 = normal)
    int orientation = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
        CFTypeRef orient_val = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
        if (orient_val && CFGetTypeID(orient_val) == CFNumberGetTypeID()) {
            CFNumberGetValue(static_cast<CFNumberRef>(orient_val), kCFNumberIntType, &orientation);
        }
        CFRelease(props);
    }

    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg_img) {
        throw std::runtime_error("decode_image_bytes: failed to decode image (unsupported or corrupt format)");
    }

    const int32_t raw_w = static_cast<int32_t>(CGImageGetWidth(cg_img));
    const int32_t raw_h = static_cast<int32_t>(CGImageGetHeight(cg_img));
    if (raw_w <= 0 || raw_h <= 0) {
        CGImageRelease(cg_img);
        throw std::runtime_error("decode_image_bytes: invalid image dimensions");
    }

    const bool swap_wh = (orientation >= 5 && orientation <= 8);
    const int32_t out_w = swap_wh ? raw_h : raw_w;
    const int32_t out_h = swap_wh ? raw_w : raw_h;

    std::vector<uint8_t> rgba(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4ull, 0u);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();

    CGContextRef cg_ctx = CGBitmapContextCreate(
        rgba.data(),
        static_cast<size_t>(out_w),
        static_cast<size_t>(out_h),
        8,
        static_cast<size_t>(out_w) * 4ull,
        cs,
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrderDefault
    );
    CGColorSpaceRelease(cs);

    if (!cg_ctx) {
        CGImageRelease(cg_img);
        throw std::runtime_error("decode_image_bytes: CGBitmapContextCreate failed");
    }

    CGContextSetInterpolationQuality(cg_ctx, kCGInterpolationNone);
    // Apply EXIF orientation transform so pixels come out right-side-up
    const CGFloat fw = static_cast<CGFloat>(out_w);
    const CGFloat fh = static_cast<CGFloat>(out_h);
    switch (orientation) {
        case 2: // Flip horizontal
            CGContextTranslateCTM(cg_ctx, fw, 0);
            CGContextScaleCTM(cg_ctx, -1, 1);
            break;
        case 3: // Rotate 180
            CGContextTranslateCTM(cg_ctx, fw, fh);
            CGContextRotateCTM(cg_ctx, M_PI);
            break;
        case 4: // Flip vertical
            CGContextTranslateCTM(cg_ctx, 0, fh);
            CGContextScaleCTM(cg_ctx, 1, -1);
            break;
        case 5: // Transpose: (x, y) -> (fw - y, fh - x)
            CGContextTranslateCTM(cg_ctx, fw, fh);
            CGContextRotateCTM(cg_ctx, M_PI_2);
            CGContextScaleCTM(cg_ctx, -1, 1);
            break;
        case 6: // Rotate 90 CW
            CGContextTranslateCTM(cg_ctx, 0, fh);
            CGContextRotateCTM(cg_ctx, -M_PI_2);
            break;
        case 7: // Transverse: (x, y) -> (y, x)
            CGContextRotateCTM(cg_ctx, -M_PI_2);
            CGContextScaleCTM(cg_ctx, -1, 1);
            break;
        case 8: // Rotate 90 CCW
            CGContextTranslateCTM(cg_ctx, fw, 0);
            CGContextRotateCTM(cg_ctx, M_PI_2);
            break;
        default:
            break;
    }

    CGContextDrawImage(cg_ctx, CGRectMake(0, 0, static_cast<CGFloat>(raw_w), static_cast<CGFloat>(raw_h)), cg_img);
    CGContextRelease(cg_ctx);
    CGImageRelease(cg_img);

    DecodedImage out;
    out.width = out_w;
    out.height = out_h;
    const size_t num_pixels = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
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

DecodedImage decode_image_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("decode_image_file: cannot open file: " + path.string());
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("decode_image_file: empty file: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("decode_image_file: read failed: " + path.string());
    }
    return decode_image_bytes(buf.data(), buf.size());
}

std::vector<uint8_t> encode_image_png(const uint8_t* rgb, int32_t width, int32_t height) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("encode_image_png: invalid RGB input");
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
    CGColorSpaceRelease(cs);
    if (!cg_ctx) {
        throw std::runtime_error("encode_image_png: CGBitmapContextCreate failed");
    }

    CGImageRef cg_img = CGBitmapContextCreateImage(cg_ctx);
    CGContextRelease(cg_ctx);
    if (!cg_img) {
        throw std::runtime_error("encode_image_png: CGBitmapContextCreateImage failed");
    }

    CFMutableDataRef out_data = CFDataCreateMutable(kCFAllocatorDefault, 0);
    CGImageDestinationRef dst = CGImageDestinationCreateWithData(out_data, CFSTR("public.png"), 1, nullptr);
    if (!dst) {
        CFRelease(out_data);
        CGImageRelease(cg_img);
        throw std::runtime_error("encode_image_png: CGImageDestinationCreateWithData failed");
    }
    CGImageDestinationAddImage(dst, cg_img, nullptr);
    const bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(cg_img);
    if (!ok) {
        CFRelease(out_data);
        throw std::runtime_error("encode_image_png: CGImageDestinationFinalize failed");
    }

    const size_t nbytes = static_cast<size_t>(CFDataGetLength(out_data));
    std::vector<uint8_t> result(nbytes);
    std::memcpy(result.data(), CFDataGetBytePtr(out_data), nbytes);
    CFRelease(out_data);
    return result;
}

std::pair<int32_t, int32_t> smart_resize(
    int32_t height,
    int32_t width,
    int32_t factor,
    int64_t min_pixels,
    int64_t max_pixels
) {
    if (height <= 0 || width <= 0 || factor <= 0) {
        throw std::runtime_error("smart_resize: height, width, and factor must be positive");
    }
    const double ratio = static_cast<double>(std::max(height, width)) /
                         static_cast<double>(std::min(height, width));
    if (ratio > 200.0) {
        throw std::runtime_error("smart_resize: absolute aspect ratio must be <= 200");
    }

    int64_t h_bar = round_half_to_even(static_cast<double>(height) / factor) * factor;
    int64_t w_bar = round_half_to_even(static_cast<double>(width) / factor) * factor;
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(
            static_cast<double>(static_cast<int64_t>(height) * width) / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(
            static_cast<double>(min_pixels) / static_cast<double>(static_cast<int64_t>(height) * width));
        h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
    }
    return {static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

DecodedImage resize_rgb_bicubic(
    const uint8_t* rgb,
    int32_t src_width,
    int32_t src_height,
    int32_t dst_width,
    int32_t dst_height
) {
    if (!rgb || src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
        throw std::runtime_error("resize_rgb_bicubic: invalid dimensions");
    }
    DecodedImage out;
    out.width = dst_width;
    out.height = dst_height;
    const size_t dst_bytes = static_cast<size_t>(dst_width) * static_cast<size_t>(dst_height) * 3ull;
    out.rgb.resize(dst_bytes);

    if (src_width == dst_width && src_height == dst_height) {
        std::memcpy(out.rgb.data(), rgb, dst_bytes);
        return out;
    }

    const auto x_weights = build_bicubic_weights(src_width, dst_width);
    const auto y_weights = build_bicubic_weights(src_height, dst_height);

    // Pass 1: horizontal -> float [src_height, dst_width, 3]
    std::vector<float> tmp(static_cast<size_t>(src_height) * static_cast<size_t>(dst_width) * 3ull);
    for (int32_t y = 0; y < src_height; ++y) {
        const uint8_t* src_row = rgb + static_cast<size_t>(y) * static_cast<size_t>(src_width) * 3ull;
        float* tmp_row = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_width) * 3ull;
        for (int32_t x = 0; x < dst_width; ++x) {
            const AxisWeights& aw = x_weights[static_cast<size_t>(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t j = 0; j < aw.count; ++j) {
                const float w = aw.weights[static_cast<size_t>(j)];
                const uint8_t* px = src_row + static_cast<size_t>(aw.start + j) * 3ull;
                r += w * static_cast<float>(px[0]);
                g += w * static_cast<float>(px[1]);
                b += w * static_cast<float>(px[2]);
            }
            tmp_row[static_cast<size_t>(x) * 3 + 0] = r;
            tmp_row[static_cast<size_t>(x) * 3 + 1] = g;
            tmp_row[static_cast<size_t>(x) * 3 + 2] = b;
        }
    }

    // Pass 2: vertical -> uint8 [dst_height, dst_width, 3]
    const size_t tmp_stride = static_cast<size_t>(dst_width) * 3ull;
    for (int32_t y = 0; y < dst_height; ++y) {
        const AxisWeights& aw = y_weights[static_cast<size_t>(y)];
        uint8_t* dst_row = out.rgb.data() + static_cast<size_t>(y) * tmp_stride;
        for (int32_t x = 0; x < dst_width; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const size_t x3 = static_cast<size_t>(x) * 3ull;
            for (int32_t j = 0; j < aw.count; ++j) {
                const float w = aw.weights[static_cast<size_t>(j)];
                const float* px = tmp.data() + static_cast<size_t>(aw.start + j) * tmp_stride + x3;
                r += w * px[0];
                g += w * px[1];
                b += w * px[2];
            }
            dst_row[x3 + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(r)), 0, 255));
            dst_row[x3 + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(g)), 0, 255));
            dst_row[x3 + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(b)), 0, 255));
        }
    }
    return out;
}

PreprocessedImage preprocess_image_rgb(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const VisionPreprocessConfig& cfg
) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("preprocess_image_rgb: invalid input image");
    }
    const int32_t factor = cfg.patch_size * cfg.spatial_merge_size;

    int32_t dst_h = height;
    int32_t dst_w = width;
    if (cfg.do_resize) {
        auto [rh, rw] = smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels);
        dst_h = rh;
        dst_w = rw;
    } else if ((height % factor) != 0 || (width % factor) != 0) {
        throw std::runtime_error(
            "preprocess_image_rgb: do_resize=false requires height and width divisible by " +
            std::to_string(factor));
    }

    DecodedImage resized_storage;
    const uint8_t* src_rgb = rgb;
    if (dst_h != height || dst_w != width) {
        resized_storage = resize_rgb_bicubic(rgb, width, height, dst_w, dst_h);
        src_rgb = resized_storage.rgb.data();
    }

    const int32_t ps = cfg.patch_size;
    const int32_t tp = cfg.temporal_patch_size;
    const int32_t ms = cfg.spatial_merge_size;
    const int32_t grid_h = dst_h / ps;
    const int32_t grid_w = dst_w / ps;
    const int32_t blocks_h = grid_h / ms;
    const int32_t blocks_w = grid_w / ms;
    const int32_t patch_dim = 3 * tp * ps * ps;
    const size_t num_patches = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);

    PreprocessedImage out;
    out.grid = GridTHW{1, grid_h, grid_w};
    out.resized_height = dst_h;
    out.resized_width = dst_w;
    out.patch_dim = patch_dim;
    out.patches.resize(num_patches * static_cast<size_t>(patch_dim));

    // Precompute exact BF16 lookup table per channel for u8 in [0..255]
    bf16_t lut[3][256];
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.image_mean[c];
        const float inv_std = 1.0f / cfg.image_std[c];
        for (int v = 0; v < 256; ++v) {
            const float norm = (static_cast<float>(v) * (1.0f / 255.0f) - mean) * inv_std;
            lut[c][v] = float_to_bf16_rne(norm);
        }
    }

    // Exact Qwen2VLImageProcessor.patchify order:
    //   [bh, bw, mh, mw] -> flat patch index
    //   [c, tp, ph, pw]  -> flat feature index within patch (matching Conv3d(3, 1152, [2, 16, 16]))
    const size_t spatial_plane = static_cast<size_t>(ps) * static_cast<size_t>(ps);
    const size_t channel_stride = static_cast<size_t>(tp) * spatial_plane;

    for (int32_t bh = 0; bh < blocks_h; ++bh) {
        for (int32_t bw = 0; bw < blocks_w; ++bw) {
            for (int32_t mh = 0; mh < ms; ++mh) {
                for (int32_t mw = 0; mw < ms; ++mw) {
                    const size_t p_idx =
                        ((static_cast<size_t>(bh) * blocks_w + bw) * ms + mh) * ms + mw;
                    const int32_t y0 = (bh * ms + mh) * ps;
                    const int32_t x0 = (bw * ms + mw) * ps;
                    bf16_t* dst = out.patches.data() + p_idx * static_cast<size_t>(patch_dim);

                    for (int32_t ph = 0; ph < ps; ++ph) {
                        const uint8_t* row =
                            src_rgb + (static_cast<size_t>(y0 + ph) * dst_w + x0) * 3ull;
                        const size_t ph_off = static_cast<size_t>(ph) * ps;
                        for (int32_t pw = 0; pw < ps; ++pw) {
                            const bf16_t r = lut[0][row[pw * 3 + 0]];
                            const bf16_t g = lut[1][row[pw * 3 + 1]];
                            const bf16_t b = lut[2][row[pw * 3 + 2]];
                            for (int32_t t = 0; t < tp; ++t) {
                                const size_t t_off = static_cast<size_t>(t) * spatial_plane + ph_off + pw;
                                dst[0 * channel_stride + t_off] = r;
                                dst[1 * channel_stride + t_off] = g;
                                dst[2 * channel_stride + t_off] = b;
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

std::vector<int32_t> expand_image_pad_tokens(
    const std::vector<int32_t>& token_ids,
    const std::vector<GridTHW>& image_grids,
    int32_t spatial_merge_size,
    int32_t image_token_id
) {
    size_t img_idx = 0;
    std::vector<int32_t> out;
    out.reserve(token_ids.size());
    for (int32_t tid : token_ids) {
        if (tid == image_token_id) {
            if (img_idx >= image_grids.size()) {
                throw std::runtime_error("expand_image_pad_tokens: more <|image_pad|> tokens than image_grids");
            }
            const int64_t n = image_grids[img_idx++].num_merged_tokens(spatial_merge_size);
            out.insert(out.end(), static_cast<size_t>(n), image_token_id);
        } else {
            out.push_back(tid);
        }
    }
    if (img_idx != image_grids.size()) {
        throw std::runtime_error("expand_image_pad_tokens: unused image_grids remaining");
    }
    return out;
}

MropePositions compute_mrope_positions(
    const std::vector<int32_t>& token_ids,
    const std::vector<GridTHW>& image_grids,
    const std::vector<GridTHW>& video_grids,
    int32_t spatial_merge_size,
    int32_t image_token_id,
    int32_t video_token_id,
    int32_t vision_start_token_id,
    int32_t vision_end_token_id
) {
    (void)vision_start_token_id;
    (void)vision_end_token_id;

    const size_t seq_len = token_ids.size();
    MropePositions res;
    res.seq_len = seq_len;
    res.pos_t.resize(seq_len, 0);
    res.pos_h.resize(seq_len, 0);
    res.pos_w.resize(seq_len, 0);
    if (seq_len == 0) {
        res.rope_delta = 0;
        return res;
    }

    // Matching Qwen4MoeModel.get_rope_index: split video_grid_thw along T into per-frame (1, H, W)
    std::vector<GridTHW> split_video_grids;
    for (const auto& vg : video_grids) {
        for (int32_t ti = 0; ti < vg.t; ++ti) {
            split_video_grids.push_back(GridTHW{1, vg.h, vg.w});
        }
    }

    auto token_modality = [&](int32_t tid) -> int32_t {
        if (tid == image_token_id) return 1;
        if (tid == video_token_id) return 2;
        return 0; // text, including <|vision_start|> (248053) and <|vision_end|> (248054)
    };

    size_t img_cursor = 0;
    size_t vid_cursor = 0;
    int32_t current_pos = 0;
    int32_t max_pos = 0;

    size_t pos = 0;
    while (pos < seq_len) {
        const int32_t mod = token_modality(token_ids[pos]);
        size_t end = pos + 1;
        while (end < seq_len && token_modality(token_ids[end]) == mod) {
            ++end;
        }

        if (mod == 0) {
            for (size_t i = pos; i < end; ++i) {
                const int32_t p = current_pos + static_cast<int32_t>(i - pos);
                res.pos_t[i] = p;
                res.pos_h[i] = p;
                res.pos_w[i] = p;
                max_pos = std::max(max_pos, p);
            }
            current_pos += static_cast<int32_t>(end - pos);
        } else {
            size_t run_pos = pos;
            while (run_pos < end) {
                GridTHW g;
                if (mod == 1) {
                    if (img_cursor >= image_grids.size()) {
                        throw std::runtime_error("compute_mrope_positions: ran out of image_grids");
                    }
                    g = image_grids[img_cursor++];
                } else {
                    if (vid_cursor >= split_video_grids.size()) {
                        throw std::runtime_error("compute_mrope_positions: ran out of video_grids");
                    }
                    g = split_video_grids[vid_cursor++];
                }

                const int32_t llm_t = g.t;
                const int32_t llm_h = g.h / spatial_merge_size;
                const int32_t llm_w = g.w / spatial_merge_size;
                const size_t expected_tokens =
                    static_cast<size_t>(llm_t) * static_cast<size_t>(llm_h) * static_cast<size_t>(llm_w);
                if (run_pos + expected_tokens > end) {
                    throw std::runtime_error(
                        "compute_mrope_positions: vision token run shorter than grid merged tokens");
                }

                // Exact meshgrid(T, H, W, indexing="ij") order
                size_t idx = run_pos;
                for (int32_t ti = 0; ti < llm_t; ++ti) {
                    const int32_t pt = current_pos + ti;
                    for (int32_t hi = 0; hi < llm_h; ++hi) {
                        const int32_t ph = current_pos + hi;
                        for (int32_t wi = 0; wi < llm_w; ++wi) {
                            const int32_t pw = current_pos + wi;
                            res.pos_t[idx] = pt;
                            res.pos_h[idx] = ph;
                            res.pos_w[idx] = pw;
                            max_pos = std::max(max_pos, std::max(pt, std::max(ph, pw)));
                            ++idx;
                        }
                    }
                }
                run_pos += expected_tokens;
                current_pos += std::max(g.h, g.w) / spatial_merge_size;
            }
        }
        pos = end;
    }

    res.rope_delta = max_pos + 1 - static_cast<int32_t>(seq_len);
    return res;
}

// ============================================================================
// ImageEmbeddingCache (L1 In-Memory LRU + Optional L2 Disk Cache)
// ============================================================================
struct ImageEmbeddingCache::Impl {
    ImageCacheConfig cfg;
    mutable std::mutex mtx;

    using Entry = std::pair<std::string, VisionEncodingResult>;
    std::list<Entry> lru; // front = most recently used
    std::unordered_map<std::string, std::list<Entry>::iterator> index;
    ImageCacheStats stats;

    explicit Impl(ImageCacheConfig c) : cfg(std::move(c)) {
        if (cfg.enabled && !cfg.disk_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(cfg.disk_cache_dir, ec);
        }
    }

    static size_t entry_bytes(const VisionEncodingResult& v) noexcept {
        return v.embeddings.size() * sizeof(bf16_t) + v.content_hash.size() + sizeof(VisionEncodingResult);
    }

    std::filesystem::path disk_path(const std::string& key) const {
        return cfg.disk_cache_dir / (key + ".hmvis");
    }

    void insert_l1_locked(const std::string& key, VisionEncodingResult val) {
        const size_t nb = entry_bytes(val);
        if (cfg.max_memory_bytes > 0 && nb > cfg.max_memory_bytes) {
            return; // single entry exceeds budget
        }
        auto it = index.find(key);
        if (it != index.end()) {
            stats.current_bytes -= entry_bytes(it->second->second);
            it->second->second = std::move(val);
            stats.current_bytes += nb;
            lru.splice(lru.begin(), lru, it->second);
        } else {
            lru.emplace_front(key, std::move(val));
            index[key] = lru.begin();
            stats.current_bytes += nb;
            stats.current_entries = lru.size();
        }
        while (!lru.empty() &&
               ((cfg.max_entries > 0 && lru.size() > cfg.max_entries) ||
                (cfg.max_memory_bytes > 0 && stats.current_bytes > cfg.max_memory_bytes))) {
            const auto& back = lru.back();
            stats.current_bytes -= entry_bytes(back.second);
            index.erase(back.first);
            lru.pop_back();
            ++stats.evictions;
            stats.current_entries = lru.size();
        }
    }

    bool load_l2(const std::string& key, VisionEncodingResult& out) const {
        if (cfg.disk_cache_dir.empty()) return false;
        const auto p = disk_path(key);
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return false;
        DiskCacheHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (std::memcmp(hdr.magic, "HMV1", 4) != 0 || hdr.version != 1u) return false;
        if (hdr.num_tokens < 0 || hdr.out_hidden_size <= 0) return false;

        const size_t n_elems = static_cast<size_t>(hdr.num_tokens) * static_cast<size_t>(hdr.out_hidden_size);
        std::vector<bf16_t> emb(n_elems);
        if (n_elems > 0 && !ifs.read(reinterpret_cast<char*>(emb.data()),
                                     static_cast<std::streamsize>(n_elems * sizeof(bf16_t)))) {
            return false;
        }
        out.grid = GridTHW{hdr.grid_t, hdr.grid_h, hdr.grid_w};
        out.num_tokens = hdr.num_tokens;
        out.out_hidden_size = hdr.out_hidden_size;
        out.embeddings = std::move(emb);
        out.content_hash = key;
        out.cache_hit = true;
        return true;
    }

    void save_l2(const std::string& key, const VisionEncodingResult& val) const {
        if (cfg.disk_cache_dir.empty()) return;
        static std::atomic<uint64_t> tmp_seq{0};
        const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
        const size_t tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const auto p = disk_path(key);
        const auto tmp = cfg.disk_cache_dir /
            (key + "." + std::to_string(::getpid()) + "." + std::to_string(tid_hash) + "." +
             std::to_string(seq) + ".tmp");
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        DiskCacheHeader hdr{};
        std::memcpy(hdr.magic, "HMV1", 4);
        hdr.version = 1u;
        hdr.grid_t = val.grid.t;
        hdr.grid_h = val.grid.h;
        hdr.grid_w = val.grid.w;
        hdr.num_tokens = val.num_tokens;
        hdr.out_hidden_size = val.out_hidden_size;
        hdr.reserved = 0u;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!val.embeddings.empty()) {
            ofs.write(reinterpret_cast<const char*>(val.embeddings.data()),
                      static_cast<std::streamsize>(val.embeddings.size() * sizeof(bf16_t)));
        }
        ofs.close();
        if (ofs) {
            std::error_code ec;
            std::filesystem::rename(tmp, p, ec);
            if (ec) std::filesystem::remove(tmp, ec);
        } else {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
        }
    }
};

ImageEmbeddingCache::ImageEmbeddingCache(ImageCacheConfig cfg)
    : impl_(std::make_unique<Impl>(std::move(cfg))) {}

ImageEmbeddingCache::~ImageEmbeddingCache() = default;

bool ImageEmbeddingCache::get(const std::string& key, VisionEncodingResult& out) {
    if (!impl_->cfg.enabled) return false;
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        auto it = impl_->index.find(key);
        if (it != impl_->index.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
            out = it->second->second;
            out.cache_hit = true;
            ++impl_->stats.l1_hits;
            return true;
        }
    }

    // Check L2 disk cache outside L1 lock
    VisionEncodingResult disk_val;
    if (impl_->load_l2(key, disk_val)) {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        impl_->insert_l1_locked(key, disk_val);
        ++impl_->stats.l2_hits;
        out = std::move(disk_val);
        out.cache_hit = true;
        return true;
    }

    std::lock_guard<std::mutex> lk(impl_->mtx);
    ++impl_->stats.misses;
    return false;
}

void ImageEmbeddingCache::put(const std::string& key, const VisionEncodingResult& value) {
    if (!impl_->cfg.enabled) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        impl_->insert_l1_locked(key, value);
    }
    impl_->save_l2(key, value);
}

void ImageEmbeddingCache::clear() {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->lru.clear();
    impl_->index.clear();
    impl_->stats.current_entries = 0;
    impl_->stats.current_bytes = 0;
}

ImageCacheStats ImageEmbeddingCache::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->stats;
}

// ============================================================================
// VisionEncoder (27-Layer BF16 Qwen4MoeVision on Metal 4.1 NAX)
// ============================================================================
struct VisionBlockWeights {
    LoadedTensor norm1_w, norm1_b;
    LoadedTensor qkv_w, qkv_b;
    LoadedTensor proj_w, proj_b;
    LoadedTensor norm2_w, norm2_b;
    LoadedTensor fc1_w, fc1_b;
    LoadedTensor fc2_w, fc2_b;
};

struct VisionEncoder::Impl {
    const MetalContext& ctx;
    VisionEncoderConfig cfg;
    ImageEmbeddingCache cache;

    // Model architectural dimensions
    int32_t depth = 27;
    int32_t hidden_size = 1152;
    int32_t intermediate_size = 4304;
    int32_t num_heads = 16;
    int32_t head_dim = 72;
    int32_t patch_dim = 1536;
    int32_t num_pos_embed = 2304;
    int32_t num_grid_per_side = 48;
    int32_t spatial_merge_size = 2;
    int32_t out_hidden_size = 2048;

    // Zero-copy weight handles inside HmqModelLoader's mmap MTLBuffer
    LoadedTensor patch_w, patch_b;
    LoadedTensor pos_embed_w;
    std::vector<VisionBlockWeights> blocks;
    LoadedTensor merger_norm_w, merger_norm_b;
    LoadedTensor merger_fc1_w, merger_fc1_b;
    LoadedTensor merger_fc2_w, merger_fc2_b;

    // Cached Metal 4.1 pipeline states
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_layernorm = nil;
    id<MTLComputePipelineState> pso_layernorm_f32 = nil;
    id<MTLComputePipelineState> pso_linear = nil;
    id<MTLComputePipelineState> pso_linear_f32out = nil;
    id<MTLComputePipelineState> pso_pos_embed = nil;
    id<MTLComputePipelineState> pso_pos_embed_f32 = nil;
    id<MTLComputePipelineState> pso_qkv_rope = nil;
    id<MTLComputePipelineState> pso_full_attn = nil;

    // Reusable GPU scratch arena (grown lazily, serialized via gpu_mtx)
    std::mutex gpu_mtx;
    size_t cap_S = 0;
    size_t cap_segments = 0;
    id<MTLBuffer> buf_patches = nil;     // [S, 1536] bf16 (Shared: CPU upload)
    id<MTLBuffer> buf_h0 = nil;          // [S, 1152] float32 (Private: GPU-only FP32 residual stream)
    id<MTLBuffer> buf_h1 = nil;          // [S, 1152] float32 (Private: GPU-only FP32 residual stream)
    id<MTLBuffer> buf_norm = nil;        // [S, 1152] bf16 (Private: GPU-only norm / attn_out / merger input)
    id<MTLBuffer> buf_wide = nil;        // [S, max(3456, 4304)] bf16 (Private: GPU-only qkv & mlp_mid)
    id<MTLBuffer> buf_q = nil;           // [16, S, 72] bf16 (Private: GPU-only)
    id<MTLBuffer> buf_k = nil;           // [16, S, 72] bf16 (Private: GPU-only)
    id<MTLBuffer> buf_v = nil;           // [16, S, 72] bf16 (Private: GPU-only)
    id<MTLBuffer> buf_merger_mid = nil;  // [S/4, 4608] bf16 (Private: GPU-only)
    id<MTLBuffer> buf_out = nil;         // [S/4, 2048] bf16 (Shared: CPU readback)
    id<MTLBuffer> buf_interp_idx = nil;  // [S] uint4 (Shared: CPU upload)
    id<MTLBuffer> buf_interp_w = nil;    // [S] float4 (Shared: CPU upload)
    id<MTLBuffer> buf_cos = nil;         // [S, 72] float (Shared: CPU upload)
    id<MTLBuffer> buf_sin = nil;         // [S, 72] float (Shared: CPU upload)
    id<MTLBuffer> buf_cu_seqlens = nil;  // [num_segments + 1] uint32 (Shared: CPU upload)

    Impl(const MetalContext& c, const HmqModelLoader& loader, VisionEncoderConfig config)
        : ctx(c), cfg(std::move(config)), cache(cfg.cache) {
        const auto& mc = loader.manifest().config;
        depth = mc.vision_depth;
        hidden_size = mc.vision_hidden_size;
        intermediate_size = mc.vision_intermediate_size;
        num_heads = mc.vision_num_heads;
        head_dim = hidden_size / num_heads;
        spatial_merge_size = mc.vision_spatial_merge_size;
        out_hidden_size = mc.hidden_size;

        if (head_dim != 72) {
            throw std::runtime_error(
                "VisionEncoder: expected vision head_dim=72, got " + std::to_string(head_dim));
        }

        auto require_bf16 = [&](const std::string& name) -> LoadedTensor {
            LoadedTensor lt = loader.get_tensor(name);
            if (!lt.entry || lt.entry->dtype != DType::BF16) {
                throw std::runtime_error("VisionEncoder: expected BF16 tensor: " + name);
            }
            return lt;
        };

        patch_w = require_bf16("model.visual.patch_embed.proj.weight");
        patch_b = require_bf16("model.visual.patch_embed.proj.bias");
        pos_embed_w = require_bf16("model.visual.pos_embed.weight");

        num_pos_embed = static_cast<int32_t>(pos_embed_w.entry->shape[0]);
        num_grid_per_side = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(num_pos_embed))));
        if (num_grid_per_side * num_grid_per_side != num_pos_embed) {
            throw std::runtime_error("VisionEncoder: pos_embed rows must be a perfect square");
        }
        patch_dim = static_cast<int32_t>(patch_w.entry->numel() / hidden_size);

        blocks.resize(static_cast<size_t>(depth));
        for (int32_t l = 0; l < depth; ++l) {
            const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
            auto& b = blocks[static_cast<size_t>(l)];
            b.norm1_w = require_bf16(p + "norm1.weight");
            b.norm1_b = require_bf16(p + "norm1.bias");
            b.qkv_w = require_bf16(p + "attn.qkv.weight");
            b.qkv_b = require_bf16(p + "attn.qkv.bias");
            b.proj_w = require_bf16(p + "attn.proj.weight");
            b.proj_b = require_bf16(p + "attn.proj.bias");
            b.norm2_w = require_bf16(p + "norm2.weight");
            b.norm2_b = require_bf16(p + "norm2.bias");
            b.fc1_w = require_bf16(p + "mlp.linear_fc1.weight");
            b.fc1_b = require_bf16(p + "mlp.linear_fc1.bias");
            b.fc2_w = require_bf16(p + "mlp.linear_fc2.weight");
            b.fc2_b = require_bf16(p + "mlp.linear_fc2.bias");
        }

        merger_norm_w = require_bf16("model.visual.merger.norm.weight");
        merger_norm_b = require_bf16("model.visual.merger.norm.bias");
        merger_fc1_w = require_bf16("model.visual.merger.linear_fc1.weight");
        merger_fc1_b = require_bf16("model.visual.merger.linear_fc1.bias");
        merger_fc2_w = require_bf16("model.visual.merger.linear_fc2.weight");
        merger_fc2_b = require_bf16("model.visual.merger.linear_fc2.bias");
        out_hidden_size = static_cast<int32_t>(merger_fc2_w.entry->shape[0]);

        device = (__bridge id<MTLDevice>)ctx.mtl_device_raw();
        queue = (__bridge id<MTLCommandQueue>)ctx.mtl_queue_raw();
        pso_layernorm = get_pso(ctx, "hm_vit_layernorm_bf16");
        pso_layernorm_f32 = get_pso(ctx, "hm_vit_layernorm_f32_to_bf16");
        pso_linear = get_pso(ctx, "hm_vit_bf16_linear_bias_nax");
        pso_linear_f32out = get_pso(ctx, "hm_vit_bf16_linear_bias_nax_f32out");
        pso_pos_embed = get_pso(ctx, "hm_vit_add_pos_embed");
        pso_pos_embed_f32 = get_pso(ctx, "hm_vit_add_pos_embed_f32");
        pso_qkv_rope = get_pso(ctx, "hm_vit_qkv_rope");
        pso_full_attn = get_pso(ctx, "hm_vit_full_attn");
    }

    void ensure_scratch(size_t S, size_t num_segments) {
        const size_t merge_unit = static_cast<size_t>(spatial_merge_size) * spatial_merge_size;
        if (S > cap_S) {
            const size_t new_S = std::max<size_t>(S, 256);
            const size_t new_M = (new_S + merge_unit - 1) / merge_unit;
            const size_t wide_dim = static_cast<size_t>(std::max(3 * hidden_size, intermediate_size));
            const size_t merged_dim = static_cast<size_t>(hidden_size) * merge_unit;
            auto alloc_buf = [&](size_t bytes, MTLResourceOptions opts) -> id<MTLBuffer> {
                id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 64)
                                                      options:opts];
                if (!b) throw std::runtime_error("VisionEncoder: MTLBuffer allocation failed");
                return b;
            };
            auto alloc_shared = [&](size_t bytes) -> id<MTLBuffer> {
                return alloc_buf(bytes, MTLResourceStorageModeShared);
            };
            auto alloc_private = [&](size_t bytes) -> id<MTLBuffer> {
                return alloc_buf(bytes, MTLResourceStorageModePrivate);
            };
            buf_patches = alloc_shared(new_S * static_cast<size_t>(patch_dim) * sizeof(bf16_t));
            buf_h0 = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(float));
            buf_h1 = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(float));
            buf_norm = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(bf16_t));
            buf_wide = alloc_private(new_S * wide_dim * sizeof(bf16_t));
            buf_q = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(bf16_t));
            buf_k = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(bf16_t));
            buf_v = alloc_private(new_S * static_cast<size_t>(hidden_size) * sizeof(bf16_t));
            buf_merger_mid = alloc_private(new_M * merged_dim * sizeof(bf16_t));
            buf_out = alloc_shared(new_M * static_cast<size_t>(out_hidden_size) * sizeof(bf16_t));
            buf_interp_idx = alloc_shared(new_S * sizeof(UInt4));
            buf_interp_w = alloc_shared(new_S * sizeof(Float4));
            buf_cos = alloc_shared(new_S * static_cast<size_t>(head_dim) * sizeof(float));
            buf_sin = alloc_shared(new_S * static_cast<size_t>(head_dim) * sizeof(float));
            cap_S = new_S;
        }
        if (num_segments + 1 > cap_segments) {
            const size_t new_seg = std::max<size_t>(num_segments + 1, 16);
            buf_cu_seqlens = [device newBufferWithLength:new_seg * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
            if (!buf_cu_seqlens) throw std::runtime_error("VisionEncoder: cu_seqlens alloc failed");
            cap_segments = new_seg;
        }
    }

    void encode_layernorm_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_f32_buf,
        const LoadedTensor& w,
        const LoadedTensor& b,
        id<MTLBuffer> y_bf16_buf,
        uint32_t S,
        uint32_t D
    ) const {
        VitLayerNormArgs args{S, D, cfg.layernorm_eps, 0u};
        [enc setComputePipelineState:pso_layernorm_f32];
        [enc setBuffer:x_f32_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.mtl_buffer_raw offset:w.data_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)b.mtl_buffer_raw offset:b.data_offset atIndex:2];
        [enc setBuffer:y_bf16_buf offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_linear(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_buf,
        const LoadedTensor& w,
        const LoadedTensor& bias,
        id<MTLBuffer> residual_buf, // nil if no residual
        id<MTLBuffer> y_buf,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint32_t act_type,
        bool f32_out = false
    ) const {
        const uint32_t has_res = (residual_buf != nil) ? 1u : 0u;
        id<MTLBuffer> res_binding = (residual_buf != nil) ? residual_buf : y_buf;
        VitLinearArgs args{M, N, K, act_type, 1u, has_res, 0u, 0u};
        [enc setComputePipelineState:(f32_out ? pso_linear_f32out : pso_linear)];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)w.mtl_buffer_raw offset:w.data_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)bias.mtl_buffer_raw offset:bias.data_offset atIndex:2];
        [enc setBuffer:res_binding offset:0 atIndex:3];
        [enc setBuffer:y_buf offset:0 atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    std::vector<bf16_t> run_gpu_patches(
        const bf16_t* patches,
        const std::vector<GridTHW>& grids,
        double* out_gpu_ms
    ) {
        if (!patches || grids.empty()) {
            throw std::runtime_error("VisionEncoder::encode_patches: empty input");
        }
        const int32_t merge = spatial_merge_size;
        const int32_t merge_unit = merge * merge;

        size_t total_S = 0;
        std::vector<uint32_t> cu_seqlens;
        cu_seqlens.push_back(0u);
        uint32_t max_seg_len = 0;
        for (const auto& g : grids) {
            if (g.t <= 0 || g.h <= 0 || g.w <= 0 || (g.h % merge) != 0 || (g.w % merge) != 0) {
                throw std::runtime_error("VisionEncoder::encode_patches: invalid GridTHW");
            }
            const uint32_t frame_tokens = static_cast<uint32_t>(g.h) * static_cast<uint32_t>(g.w);
            max_seg_len = std::max(max_seg_len, frame_tokens);
            for (int32_t ti = 0; ti < g.t; ++ti) {
                total_S += frame_tokens;
                cu_seqlens.push_back(static_cast<uint32_t>(total_S));
            }
        }
        const uint32_t num_segments = static_cast<uint32_t>(cu_seqlens.size() - 1);
        const uint32_t S = static_cast<uint32_t>(total_S);
        const uint32_t M_merged = S / static_cast<uint32_t>(merge_unit);

        std::lock_guard<std::mutex> lk(gpu_mtx);
        @autoreleasepool {
            ensure_scratch(total_S, num_segments);

            // 1. Copy patch tensor & cu_seqlens directly into unified-memory Metal buffers
            std::memcpy([buf_patches contents], patches,
                        total_S * static_cast<size_t>(patch_dim) * sizeof(bf16_t));
            std::memcpy([buf_cu_seqlens contents], cu_seqlens.data(),
                        cu_seqlens.size() * sizeof(uint32_t));

            // 2. Populate exact bilinear pos_embed indices/weights & 2D axial RoPE cos/sin
            //    directly inside shared Metal buffers (matches modeling_qwen4_moe.py bit-for-bit)
            auto* interp_idx = static_cast<UInt4*>([buf_interp_idx contents]);
            auto* interp_w = static_cast<Float4*>([buf_interp_w contents]);
            auto* cos_ptr = static_cast<float*>([buf_cos contents]);
            auto* sin_ptr = static_cast<float*>([buf_sin contents]);

            // inv_freq[k] = 1 / (rope_theta ** (2*k / (head_dim/2))), k = 0..17
            const int32_t spatial_dim = head_dim / 2; // 36
            const int32_t n_freq = spatial_dim / 2;   // 18
            float inv_freq[32];
            for (int32_t k = 0; k < n_freq; ++k) {
                inv_freq[k] = 1.0f / std::pow(
                    cfg.rope_theta,
                    static_cast<float>(2 * k) / static_cast<float>(spatial_dim));
            }

            const int32_t side = num_grid_per_side;
            size_t s_idx = 0;
            for (const auto& g : grids) {
                const int32_t blocks_h = g.h / merge;
                const int32_t blocks_w = g.w / merge;
                const float h_denom = static_cast<float>(std::max(g.h - 1, 1));
                const float w_denom = static_cast<float>(std::max(g.w - 1, 1));
                for (int32_t ti = 0; ti < g.t; ++ti) {
                    for (int32_t bh = 0; bh < blocks_h; ++bh) {
                        for (int32_t bw = 0; bw < blocks_w; ++bw) {
                            for (int32_t mh = 0; mh < merge; ++mh) {
                                for (int32_t mw = 0; mw < merge; ++mw) {
                                    const int32_t row = bh * merge + mh;
                                    const int32_t col = bw * merge + mw;

                                    // Bilinear align_corners=True taps & weights
                                    const float h_src =
                                        static_cast<float>(row) * static_cast<float>(side - 1) / h_denom;
                                    const float w_src =
                                        static_cast<float>(col) * static_cast<float>(side - 1) / w_denom;
                                    const float h_fl = std::floor(h_src);
                                    const float w_fl = std::floor(w_src);
                                    const int32_t h0 = std::clamp(static_cast<int32_t>(h_fl), 0, side - 1);
                                    const int32_t h1 = std::clamp(static_cast<int32_t>(h_fl) + 1, 0, side - 1);
                                    const int32_t w0 = std::clamp(static_cast<int32_t>(w_fl), 0, side - 1);
                                    const int32_t w1 = std::clamp(static_cast<int32_t>(w_fl) + 1, 0, side - 1);
                                    const float hw0 = std::max(1.0f - std::fabs(h_src - h_fl), 0.0f);
                                    const float hw1 = std::max(1.0f - std::fabs(h_src - h_fl - 1.0f), 0.0f);
                                    const float ww0 = std::max(1.0f - std::fabs(w_src - w_fl), 0.0f);
                                    const float ww1 = std::max(1.0f - std::fabs(w_src - w_fl - 1.0f), 0.0f);

                                    interp_idx[s_idx] = UInt4{
                                        static_cast<uint32_t>(h0 * side + w0),
                                        static_cast<uint32_t>(h0 * side + w1),
                                        static_cast<uint32_t>(h1 * side + w0),
                                        static_cast<uint32_t>(h1 * side + w1),
                                    };
                                    interp_w[s_idx] = Float4{
                                        hw0 * ww0,
                                        hw0 * ww1,
                                        hw1 * ww0,
                                        hw1 * ww1,
                                    };

                                    // 2D axial RoPE: [h_freqs(18), w_freqs(18), h_freqs(18), w_freqs(18)]
                                    float* c_row = cos_ptr + s_idx * static_cast<size_t>(head_dim);
                                    float* s_row = sin_ptr + s_idx * static_cast<size_t>(head_dim);
                                    const float frow = static_cast<float>(row);
                                    const float fcol = static_cast<float>(col);
                                    for (int32_t k = 0; k < n_freq; ++k) {
                                        const float ah = frow * inv_freq[k];
                                        const float aw = fcol * inv_freq[k];
                                        const float ch = std::cos(ah);
                                        const float sh = std::sin(ah);
                                        const float cw = std::cos(aw);
                                        const float sw = std::sin(aw);
                                        c_row[k] = ch;
                                        c_row[spatial_dim + k] = ch;
                                        s_row[k] = sh;
                                        s_row[spatial_dim + k] = sh;
                                        c_row[n_freq + k] = cw;
                                        c_row[spatial_dim + n_freq + k] = cw;
                                        s_row[n_freq + k] = sw;
                                        s_row[spatial_dim + n_freq + k] = sw;
                                    }
                                    ++s_idx;
                                }
                            }
                        }
                    }
                }
            }

            // 3. Encode complete 27-layer ViT + PatchEmbed + PosEmbed + PatchMerger in 1 CommandBuffer
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            const uint32_t D = static_cast<uint32_t>(hidden_size);
            const uint32_t D3 = 3u * D;
            const uint32_t I = static_cast<uint32_t>(intermediate_size);
            const uint32_t P = static_cast<uint32_t>(patch_dim);
            const uint32_t H = static_cast<uint32_t>(num_heads);
            const uint32_t HD = static_cast<uint32_t>(head_dim);
            const uint32_t merged_D = D * static_cast<uint32_t>(merge_unit);
            const uint32_t out_D = static_cast<uint32_t>(out_hidden_size);

            // (a) PatchEmbed: [S, 1536] @ [1152, 1536]^T + bias -> FP32 buf_h0 [S, 1152]
            encode_linear(enc, buf_patches, patch_w, patch_b, nil, buf_h0, S, D, P, 0u, true);

            // (b) Add bilinear interpolated pos_embed in-place into FP32 buf_h0
            {
                VitPosEmbedArgs pa{S, D, 0u, 0u};
                [enc setComputePipelineState:pso_pos_embed_f32];
                [enc setBuffer:buf_h0 offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)pos_embed_w.mtl_buffer_raw
                        offset:pos_embed_w.data_offset
                       atIndex:1];
                [enc setBuffer:buf_interp_idx offset:0 atIndex:2];
                [enc setBuffer:buf_interp_w offset:0 atIndex:3];
                [enc setBytes:&pa length:sizeof(pa) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, S, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // (c) 27 Vision Transformer Blocks (FP32 residual stream ping-pong cur_h <-> alt_h)
            id<MTLBuffer> cur_h = buf_h0;
            id<MTLBuffer> alt_h = buf_h1;
            const VitQkvRopeArgs qkv_rope_args{S, H, HD, 0u};
            const uint32_t qkv_pairs = H * (HD / 2u);
            const VitAttnArgs attn_args{
                S, H, HD, num_segments, 1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u, 0u};
            const uint32_t max_q_blocks = (max_seg_len + 31u) / 32u;

            for (int32_t l = 0; l < depth; ++l) {
                const auto& blk = blocks[static_cast<size_t>(l)];

                // LayerNorm 1 (FP32 residual -> BF16 buf_norm)
                encode_layernorm_f32(enc, cur_h, blk.norm1_w, blk.norm1_b, buf_norm, S, D);

                // QKV projection -> BF16 buf_wide [S, 3456]
                encode_linear(enc, buf_norm, blk.qkv_w, blk.qkv_b, nil, buf_wide, S, D3, D, 0u, false);

                // QKV split + FP32 2D RoPE -> BF16 buf_q, buf_k, buf_v [16, S, 72]
                [enc setComputePipelineState:pso_qkv_rope];
                [enc setBuffer:buf_wide offset:0 atIndex:0];
                [enc setBuffer:buf_cos offset:0 atIndex:1];
                [enc setBuffer:buf_sin offset:0 atIndex:2];
                [enc setBuffer:buf_q offset:0 atIndex:3];
                [enc setBuffer:buf_k offset:0 atIndex:4];
                [enc setBuffer:buf_v offset:0 atIndex:5];
                [enc setBytes:&qkv_rope_args length:sizeof(qkv_rope_args) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(qkv_pairs, S, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Bidirectional NAX FlashAttention -> BF16 buf_norm [S, 1152]
                [enc setComputePipelineState:pso_full_attn];
                [enc setBuffer:buf_q offset:0 atIndex:0];
                [enc setBuffer:buf_k offset:0 atIndex:1];
                [enc setBuffer:buf_v offset:0 atIndex:2];
                [enc setBuffer:buf_cu_seqlens offset:0 atIndex:3];
                [enc setBuffer:buf_norm offset:0 atIndex:4];
                [enc setBytes:&attn_args length:sizeof(attn_args) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(max_q_blocks, H, num_segments)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Attention output projection + fused FP32 residual add -> FP32 alt_h
                encode_linear(enc, buf_norm, blk.proj_w, blk.proj_b, cur_h, alt_h, S, D, D, 0u, true);
                std::swap(cur_h, alt_h);

                // LayerNorm 2 (FP32 residual -> BF16 buf_norm)
                encode_layernorm_f32(enc, cur_h, blk.norm2_w, blk.norm2_b, buf_norm, S, D);

                // MLP FC1 + fused bias + fused gelu_pytorch_tanh (act=1) -> BF16 buf_wide [S, 4304]
                encode_linear(enc, buf_norm, blk.fc1_w, blk.fc1_b, nil, buf_wide, S, I, D, 1u, false);

                // MLP FC2 + fused bias + fused FP32 residual add -> FP32 alt_h [S, 1152]
                encode_linear(enc, buf_wide, blk.fc2_w, blk.fc2_b, cur_h, alt_h, S, D, I, 0u, true);
                std::swap(cur_h, alt_h);
            }

            // (d) PatchMerger: LayerNorm (pre-merge, use_postshuffle_norm=False) -> FC1 (GELU exact) -> FC2
            //     Patches are already laid out in 2x2 merge-block order, so buf_norm [S, D] is
            //     already byte-for-byte contiguous [S/4, 4*D] — pass directly to merger.fc1!
            encode_layernorm_f32(enc, cur_h, merger_norm_w, merger_norm_b, buf_norm, S, D);

            // Merger FC1: [S/4, 4608] @ [4608, 4608]^T + bias + exact GELU (act=2) -> buf_merger_mid
            encode_linear(enc, buf_norm, merger_fc1_w, merger_fc1_b, nil, buf_merger_mid,
                          M_merged, merged_D, merged_D, 2u);

            // Merger FC2: [S/4, 4608] @ [2048, 4608]^T + bias -> buf_out [S/4, 2048]
            encode_linear(enc, buf_merger_mid, merger_fc2_w, merger_fc2_b, nil, buf_out,
                          M_merged, out_D, merged_D, 0u);

            [enc endEncoding];

            const auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();

            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError* err = [cb error];
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal error";
                throw std::runtime_error("VisionEncoder Metal execution failed: " + msg);
            }

            if (out_gpu_ms) {
                const CFTimeInterval gpu_s = [cb GPUStartTime];
                const CFTimeInterval gpu_e = [cb GPUEndTime];
                if (gpu_e > gpu_s && gpu_s > 0.0) {
                    *out_gpu_ms = (gpu_e - gpu_s) * 1000.0;
                } else {
                    *out_gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }
            }

            std::vector<bf16_t> out(static_cast<size_t>(M_merged) * static_cast<size_t>(out_D));
            std::memcpy(out.data(), [buf_out contents], out.size() * sizeof(bf16_t));
            return out;
        }
    }
};

VisionEncoder::VisionEncoder(
    const MetalContext& ctx,
    const HmqModelLoader& loader,
    VisionEncoderConfig cfg
)
    : impl_(std::make_unique<Impl>(ctx, loader, std::move(cfg))) {}

VisionEncoder::~VisionEncoder() = default;

VisionEncodingResult VisionEncoder::encode_image(const uint8_t* image_bytes, size_t size) {
    if (!image_bytes || size == 0) {
        throw std::runtime_error("VisionEncoder::encode_image: empty image bytes");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::string key = hash_image_bytes_key(image_bytes, size, impl_->cfg.preprocess);

    VisionEncodingResult result;
    if (impl_->cache.get(key, result)) {
        const auto t1 = std::chrono::steady_clock::now();
        result.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return result;
    }

    DecodedImage decoded = decode_image_bytes(image_bytes, size);
    PreprocessedImage prep = preprocess_image_rgb(
        decoded.rgb.data(), decoded.width, decoded.height, impl_->cfg.preprocess);

    double gpu_ms = 0.0;
    std::vector<bf16_t> emb = impl_->run_gpu_patches(prep.patches.data(), {prep.grid}, &gpu_ms);
    const auto t1 = std::chrono::steady_clock::now();

    result.grid = prep.grid;
    result.num_tokens = static_cast<int32_t>(prep.grid.num_merged_tokens(impl_->spatial_merge_size));
    result.out_hidden_size = impl_->out_hidden_size;
    result.embeddings = std::move(emb);
    result.content_hash = key;
    result.cache_hit = false;
    result.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    impl_->cache.put(key, result);
    return result;
}

VisionEncodingResult VisionEncoder::encode_image(const std::vector<uint8_t>& image_bytes) {
    return encode_image(image_bytes.data(), image_bytes.size());
}

VisionEncodingResult VisionEncoder::encode_file(const std::filesystem::path& image_path) {
    std::ifstream ifs(image_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("VisionEncoder::encode_file: cannot open file: " + image_path.string());
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("VisionEncoder::encode_file: empty file: " + image_path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("VisionEncoder::encode_file: read failed: " + image_path.string());
    }
    return encode_image(buf.data(), buf.size());
}

VisionEncodingResult VisionEncoder::encode_rgb(const uint8_t* rgb, int32_t width, int32_t height) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::runtime_error("VisionEncoder::encode_rgb: invalid RGB input");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::string key = hash_rgb_key(rgb, width, height, impl_->cfg.preprocess);

    VisionEncodingResult result;
    if (impl_->cache.get(key, result)) {
        const auto t1 = std::chrono::steady_clock::now();
        result.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return result;
    }

    PreprocessedImage prep = preprocess_image_rgb(rgb, width, height, impl_->cfg.preprocess);
    double gpu_ms = 0.0;
    std::vector<bf16_t> emb = impl_->run_gpu_patches(prep.patches.data(), {prep.grid}, &gpu_ms);
    const auto t1 = std::chrono::steady_clock::now();

    result.grid = prep.grid;
    result.num_tokens = static_cast<int32_t>(prep.grid.num_merged_tokens(impl_->spatial_merge_size));
    result.out_hidden_size = impl_->out_hidden_size;
    result.embeddings = std::move(emb);
    result.content_hash = key;
    result.cache_hit = false;
    result.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    impl_->cache.put(key, result);
    return result;
}

std::vector<bf16_t> VisionEncoder::encode_patches(
    const bf16_t* patches,
    const std::vector<GridTHW>& grids,
    double* out_gpu_ms
) {
    return impl_->run_gpu_patches(patches, grids, out_gpu_ms);
}

const VisionEncoderConfig& VisionEncoder::config() const noexcept {
    return impl_->cfg;
}

ImageCacheStats VisionEncoder::cache_stats() const {
    return impl_->cache.stats();
}

void VisionEncoder::clear_cache() {
    impl_->cache.clear();
}

} // namespace hm
