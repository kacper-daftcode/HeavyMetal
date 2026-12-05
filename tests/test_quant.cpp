#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/quant_spec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define HM_ASSERT(cond)                                                                      \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

static void test_bf16_rne() {
    // Exact tie-to-even cases in BF16 (mantissa bit 16 = LSB, bit 15 = half)
    // 1.0f = 0x3F800000; LSB=0, +0x8000 = 0x3F808000 -> rounds DOWN to 0x3F80 (even)
    uint32_t tie_even_down = 0x3F808000u;
    HM_ASSERT(hm::float_to_bf16_rne(std::bit_cast<float>(tie_even_down)).bits == 0x3F80u);
    // 0x3F818000: LSB=1, exact half -> rounds UP to 0x3F82 (even)
    uint32_t tie_even_up = 0x3F818000u;
    HM_ASSERT(hm::float_to_bf16_rne(std::bit_cast<float>(tie_even_up)).bits == 0x3F82u);
    // Slightly above half with LSB=0 -> rounds UP
    uint32_t above_half = 0x3F808001u;
    HM_ASSERT(hm::float_to_bf16_rne(std::bit_cast<float>(above_half)).bits == 0x3F81u);
}

static void test_pack_unpack_affine6() {
    // Exhaustive pattern test across all 64 slots
    uint8_t in[64], out[64], packed[48];
    for (int seed = 0; seed < 128; ++seed) {
        for (int i = 0; i < 64; ++i) {
            in[i] = static_cast<uint8_t>((i * 7 + seed * 13) & 63);
        }
        hm::pack_affine6_group(in, packed);
        hm::unpack_affine6_group(packed, out);
        for (int i = 0; i < 64; ++i) {
            HM_ASSERT(in[i] == out[i]);
        }
    }
}

static void test_quant_edge_cases() {
    // 1. All-zero group
    hm::bf16_t zeros[64]{};
    uint8_t q6[48], q8[64];
    hm::AffineScaleBias sb6{}, sb8{};
    hm::bf16_t deq6[64], deq8[64];

    hm::quantize_affine6_group(zeros, q6, &sb6);
    hm::dequantize_affine6_group(q6, sb6, deq6);
    hm::quantize_affine8_group(zeros, q8, &sb8);
    hm::dequantize_affine8_group(q8, sb8, deq8);
    for (int i = 0; i < 64; ++i) {
        HM_ASSERT(hm::bf16_to_float(deq6[i]) == 0.0f);
        HM_ASSERT(hm::bf16_to_float(deq8[i]) == 0.0f);
    }

    // 2. Constant non-zero group (range == 0 -> scale == 0, bias == const)
    hm::bf16_t const_v[64];
    hm::bf16_t c = hm::float_to_bf16_rne(-3.25f);
    for (int i = 0; i < 64; ++i) const_v[i] = c;
    hm::quantize_affine6_group(const_v, q6, &sb6);
    hm::dequantize_affine6_group(q6, sb6, deq6);
    hm::quantize_affine8_group(const_v, q8, &sb8);
    hm::dequantize_affine8_group(q8, sb8, deq8);
    for (int i = 0; i < 64; ++i) {
        HM_ASSERT(deq6[i].bits == c.bits);
        HM_ASSERT(deq8[i].bits == c.bits);
    }

    // 3. Random normal weights: check bounded quantization error
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    hm::bf16_t rand_w[64];
    for (int g = 0; g < 256; ++g) {
        float wmin = 1e30f, wmax = -1e30f;
        for (int i = 0; i < 64; ++i) {
            rand_w[i] = hm::float_to_bf16_rne(dist(rng));
            float fv = hm::bf16_to_float(rand_w[i]);
            if (fv < wmin) wmin = fv;
            if (fv > wmax) wmax = fv;
        }
        hm::quantize_affine6_group(rand_w, q6, &sb6);
        hm::dequantize_affine6_group(q6, sb6, deq6);
        hm::quantize_affine8_group(rand_w, q8, &sb8);
        hm::dequantize_affine8_group(q8, sb8, deq8);

        const float step6 = (wmax - wmin) / 63.0f;
        const float step8 = (wmax - wmin) / 255.0f;
        // BF16 scale has 7-bit mantissa (~0.39% max relative rounding error),
        // which can shift the top bucket (q=255) by up to ~1.0 step + 0.5 step quantization + BF16 ULP.
        const float scale_tol6 = (wmax - wmin) * 0.005f;
        const float scale_tol8 = (wmax - wmin) * 0.005f;
        for (int i = 0; i < 64; ++i) {
            float ref = hm::bf16_to_float(rand_w[i]);
            float bf16_ulp = std::fabs(ref) * (1.0f / 128.0f);
            float e6 = std::fabs(hm::bf16_to_float(deq6[i]) - ref);
            float e8 = std::fabs(hm::bf16_to_float(deq8[i]) - ref);
            HM_ASSERT(e6 <= step6 * 0.55f + scale_tol6 + bf16_ulp + 1e-6f);
            HM_ASSERT(e8 <= step8 * 0.55f + scale_tol8 + bf16_ulp + 1e-6f);
        }
    }
}

static void test_json_roundtrip() {
    const std::string src = R"({"k1": 123, "k2": -4.5, "k3": [true, false, null, "hi\n\"q\""]})";
    auto v = hm::JsonValue::parse(src);
    HM_ASSERT(v.at("k1").as_int() == 123);
    HM_ASSERT(v.at("k2").as_double() == -4.5);
    HM_ASSERT(v.at("k3").as_array()[3].as_string() == "hi\n\"q\"");
    auto v2 = hm::JsonValue::parse(v.dump(2));
    HM_ASSERT(v2.at("k3").as_array()[3].as_string() == "hi\n\"q\"");
}

int main() {
    test_bf16_rne();
    test_pack_unpack_affine6();
    test_quant_edge_cases();
    test_json_roundtrip();
    std::printf("[test_quant] ALL PASSED\n");
    return 0;
}
