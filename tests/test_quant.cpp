#include "hm/converter.hpp"
#include "hm/hmq_format.hpp"
#include "hm/json.hpp"
#include "hm/model_spec.hpp"
#include "hm/quant_spec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <unistd.h>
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

static void test_progressive_v2_roundtrip() {
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    hm::bf16_t src[64];
    uint8_t q6_v1[48], q8_v1[64];
    uint8_t base6[32], delta6[16], base8[32], delta8[32];
    hm::AffineScaleBias sb6{}, sb8{};
    hm::bf16_t ref6[64], full6[64], lite6[64];
    hm::bf16_t ref8[64], full8[64], lite8[64];

    double bias_sum6 = 0.0, bias_sum8 = 0.0;
    size_t total_elems = 0;

    for (int g = 0; g < 256; ++g) {
        float wmin = 1e30f, wmax = -1e30f;
        for (int i = 0; i < 64; ++i) {
            src[i] = hm::float_to_bf16_rne(dist(rng));
            float fv = hm::bf16_to_float(src[i]);
            if (fv < wmin) wmin = fv;
            if (fv > wmax) wmax = fv;
        }
        hm::quantize_affine6_group(src, q6_v1, &sb6);
        hm::dequantize_affine6_group(q6_v1, sb6, ref6);
        hm::repack_affine6_v1_to_prog_group(q6_v1, base6, delta6);
        hm::dequantize_affine6_prog_full(base6, delta6, sb6, full6);
        hm::dequantize_affine6_prog_lite(base6, sb6, lite6);

        hm::quantize_affine8_group(src, q8_v1, &sb8);
        hm::dequantize_affine8_group(q8_v1, sb8, ref8);
        hm::repack_affine8_v1_to_prog_group(q8_v1, base8, delta8);
        hm::dequantize_affine8_prog_full(base8, delta8, sb8, full8);
        hm::dequantize_affine8_prog_lite(base8, sb8, lite8);

        const float range = std::max(1e-6f, wmax - wmin);
        for (int i = 0; i < 64; ++i) {
            // 0-ULP bit-exact full parity vs HMQ v1!
            HM_ASSERT(full6[i].bits == ref6[i].bits);
            HM_ASSERT(full8[i].bits == ref8[i].bits);

            // Centered 4-bit lite error bounded by ~3.5% of group range + BF16 ULP
            float r6 = hm::bf16_to_float(ref6[i]);
            float l6 = hm::bf16_to_float(lite6[i]);
            float r8 = hm::bf16_to_float(ref8[i]);
            float l8 = hm::bf16_to_float(lite8[i]);
            float tol = range * 0.036f + std::fabs(r6) * (1.0f / 64.0f) + 1e-5f;
            HM_ASSERT(std::fabs(l6 - r6) <= tol);
            HM_ASSERT(std::fabs(l8 - r8) <= tol);
            bias_sum6 += static_cast<double>(l6 - r6);
            bias_sum8 += static_cast<double>(l8 - r8);
            ++total_elems;
        }
    }

    // Centered midpoint (1.5*s and 7.5*s) guarantees near-zero mean bias across groups
    HM_ASSERT(std::fabs(bias_sum6 / static_cast<double>(total_elems)) < 5e-4);
    HM_ASSERT(std::fabs(bias_sum8 / static_cast<double>(total_elems)) < 5e-4);

    // HMQ v2 manifest JSON roundtrip
    hm::HmqManifest m;
    m.format_version = hm::kHmqFormatVersionV2;
    m.weights_file_bytes = 65536;
    m.delta_file_bytes = 32768;
    hm::HmqTensorEntry e;
    e.name = "test.weight";
    e.role = "routed";
    e.file = "weights_base.hmq";
    e.dtype = hm::DType::AFFINE6_PROG_G64;
    e.shape = {64, 64};
    e.data_offset = 128;
    e.data_bytes = 2048;
    e.sb_offset = 2176;
    e.sb_bytes = 256;
    e.group_size = 64;
    e.delta_file = "weights_delta.hmq";
    e.delta_offset = 128;
    e.delta_bytes = 1024;
    m.tensors.push_back(e);

    const std::filesystem::path tmp = "/tmp/hm_test_v2_manifest.json";
    m.save_to_file(tmp);
    hm::HmqManifest m2 = hm::HmqManifest::load_from_file(tmp);
    std::filesystem::remove(tmp);
    HM_ASSERT(m2.is_progressive_v2());
    HM_ASSERT(m2.delta_file_bytes == 32768);
    const auto* f = m2.find("test.weight");
    HM_ASSERT(f != nullptr);
    HM_ASSERT(f->is_progressive());
    HM_ASSERT(f->dtype == hm::DType::AFFINE6_PROG_G64);
    HM_ASSERT(f->delta_file == "weights_delta.hmq");
    HM_ASSERT(f->delta_offset == 128);
    HM_ASSERT(f->delta_bytes == 1024);
}

static void test_repack_routed_8b() {
    namespace fs = std::filesystem;
    std::string tmp = (fs::temp_directory_path() / "hm_repack_XXXXXX").string();
    HM_ASSERT(::mkdtemp(tmp.data()) != nullptr);
    struct TempDirGuard {
        fs::path path;
        ~TempDirGuard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } guard{fs::path(tmp)};
    const fs::path& src = guard.path;
    const fs::path dst = src / "v2";
    hm::HmqManifest m;
    m.quant_mode = hm::QuantMode::Affine8bAll;
    m.weights_file_bytes = hm::kPageSize;
    std::vector<uint8_t> weights(m.weights_file_bytes);
    uint64_t cursor = hm::kTensorAlign;
    auto add = [&](std::string name, std::string role, std::vector<int64_t> shape) {
        hm::HmqTensorEntry t;
        t.name = name;
        t.role = role;
        t.file = "weights.hmq";
        t.dtype = hm::DType::AFFINE8_G64;
        t.shape = shape;
        t.group_size = hm::kGroupSize;
        t.data_offset = cursor;
        t.data_bytes = t.numel();
        t.sb_offset = hm::align_up(cursor + t.data_bytes, hm::kTensorAlign);
        t.sb_bytes = t.data_bytes / t.group_size * sizeof(hm::AffineScaleBias);
        cursor = hm::align_up(t.sb_offset + t.sb_bytes, hm::kTensorAlign);
        HM_ASSERT(cursor <= weights.size());
        for (size_t j = t.data_offset; j < cursor; ++j) weights[j] = uint8_t(13 * j + j / 256);
        m.tensors.push_back(t);
    };
    add("model.language_model.layers.0.mlp.experts.gate_up_proj", "routed", {2, 2, 64});
    add("model.language_model.layers.0.mlp.experts.down_proj", "routed", {2, 1, 64});
    add("mtp.layers.0.mlp.experts.gate_up_proj", "mtp_routed", {2, 2, 64});
    add("mtp.layers.0.mlp.experts.down_proj", "mtp_routed", {2, 1, 64});
    add("lm_head.weight", "head", {2, 64});
    hm::HmqTensorEntry embed;
    embed.name = "model.language_model.embed_tokens.weight";
    embed.file = "embed.bin";
    embed.dtype = hm::DType::BF16;
    embed.shape = {2, 64};
    embed.data_bytes = 2 * 64 * sizeof(hm::bf16_t);
    m.embed_file_bytes = hm::kPageSize;
    m.tensors.push_back(embed);
    const std::vector<uint8_t> embeddings(m.embed_file_bytes, 0xA7);
    {
        std::ofstream out(src / "embed.bin", std::ios::binary);
        HM_ASSERT(out.write(reinterpret_cast<const char*>(embeddings.data()), embeddings.size()));
    }
    hm::HmqFileHeader header{};
    std::memcpy(header.magic, hm::kHmqMagic, sizeof(header.magic));
    header.version = hm::kHmqFormatVersion;
    header.group_size = hm::kGroupSize;
    header.quant_mode = static_cast<uint32_t>(m.quant_mode);
    header.tensor_align = hm::kTensorAlign;
    header.tensor_count = m.tensors.size();
    header.payload_bytes = weights.size();
    std::memcpy(weights.data(), &header, sizeof(header));
    {
        std::ofstream out(src / "weights.hmq", std::ios::binary);
        HM_ASSERT(out.write(reinterpret_cast<const char*>(weights.data()), weights.size()));
    }
    m.save_to_file(src / "manifest.json");
    hm::repack_hmq_v1_to_v2({src, dst, true, 2, false});
    const auto manifest = dst / "manifest.json";
    auto v2 = hm::HmqManifest::load_from_file(manifest);
    HM_ASSERT(v2.is_progressive_v2() && v2.tensors.size() == m.tensors.size());
    auto read = [](const fs::path& path) {
        std::vector<uint8_t> bytes(fs::file_size(path));
        std::ifstream in(path, std::ios::binary);
        HM_ASSERT(in.read(reinterpret_cast<char*>(bytes.data()), bytes.size()));
        return bytes;
    };
    const auto base = read(dst / "weights_base.hmq");
    const auto delta = read(dst / "weights_delta.hmq");
    HM_ASSERT(read(dst / "embed.bin") == embeddings);
    for (const auto& t : m.tensors) {
        const auto* w = v2.find(t.name);
        if (t.file == "embed.bin") {
            HM_ASSERT(w && w->file == t.file && w->data_offset == t.data_offset && w->data_bytes == t.data_bytes);
            continue;
        }
        HM_ASSERT(w && w->file == "weights_base.hmq");
        HM_ASSERT(w->sb_bytes == t.sb_bytes && w->sb_offset + w->sb_bytes <= base.size());
        HM_ASSERT(std::memcmp(&base[w->sb_offset], &weights[t.sb_offset], t.sb_bytes) == 0);
        HM_ASSERT(w->data_offset + w->data_bytes <= base.size());
        if (t.role == "head") {
            HM_ASSERT(w->dtype == hm::DType::AFFINE8_PROG_G64 && w->data_bytes == 64 && w->delta_bytes == 64);
            HM_ASSERT(w->delta_offset + w->delta_bytes <= delta.size());
            for (size_t j = 0; j < t.data_bytes; ++j) {
                const unsigned shift = 4 * (j % 2);
                const auto hi = (base[w->data_offset + j / 2] >> shift) & 15;
                const auto lo = (delta[w->delta_offset + j / 2] >> shift) & 15;
                HM_ASSERT(((hi << 4) | lo) == weights[t.data_offset + j]);
            }
        } else {
            HM_ASSERT(w->dtype == hm::DType::AFFINE8_G64 && w->data_bytes == t.data_bytes);
            HM_ASSERT(w->delta_bytes == 0 && w->delta_file.empty());
            HM_ASSERT(std::memcmp(&base[w->data_offset], &weights[t.data_offset], t.data_bytes) == 0);
        }
    }

    auto rejected = [&](const char* reason) {
        v2.save_to_file(manifest);
        try {
            (void)hm::HmqManifest::load_from_file(manifest);
        } catch (const std::runtime_error& e) {
            return std::string_view(e.what()).find(reason) != std::string_view::npos;
        }
        return false;
    };
    v2.tensors[0].dtype = hm::DType::AFFINE8_PROG_G64;
    HM_ASSERT(rejected("Unsupported Qwen4 routed format"));
    v2.tensors[0].dtype = hm::DType::AFFINE6_G64;
    HM_ASSERT(rejected("Incompatible Qwen4 routed formats"));
    v2.tensors[0].dtype = hm::DType::RHT_LM2_G64;
    v2.tensors[1].dtype = hm::DType::RHT_LM3_G64;
    v2.save_to_file(manifest);
    HM_ASSERT(hm::HmqManifest::load_from_file(manifest).tensors.size() == m.tensors.size());
}

void test_rht_lloydmax_and_ple4b() {
    std::mt19937 rng(20260405);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    // 1. FWHT-64 orthogonality & involution: H(H(v)) == v and ||H(v)||_2 == ||v||_2
    {
        float v[64], orig[64];
        double norm0 = 0.0;
        for (int i = 0; i < 64; ++i) {
            orig[i] = nd(rng);
            v[i] = orig[i];
            norm0 += double(orig[i]) * double(orig[i]);
        }
        hm::fwht64_inplace(v);
        double norm1 = 0.0;
        for (int i = 0; i < 64; ++i) norm1 += double(v[i]) * double(v[i]);
        HM_ASSERT(std::fabs(norm0 - norm1) < 1e-6);

        hm::fwht64_inplace(v);
        for (int i = 0; i < 64; ++i) {
            HM_ASSERT(std::fabs(v[i] - orig[i]) < 1e-5f);
        }
    }

    // 2. Pack / unpack exact bit roundtrip for LM3 (24 B) & LM2 (16 B)
    {
        uint8_t idx3[64], out3[64], pkt3[24];
        uint8_t idx2[64], out2[64], pkt2[16];
        for (int i = 0; i < 64; ++i) {
            idx3[i] = static_cast<uint8_t>((i * 5 + 3) & 7);
            idx2[i] = static_cast<uint8_t>((i * 3 + 1) & 3);
        }
        hm::pack_rht_lm3_group(idx3, pkt3);
        hm::unpack_rht_lm3_group(pkt3, out3);
        for (int i = 0; i < 64; ++i) HM_ASSERT(out3[i] == idx3[i]);

        hm::pack_rht_lm2_group(idx2, pkt2);
        hm::unpack_rht_lm2_group(pkt2, out2);
        for (int i = 0; i < 64; ++i) HM_ASSERT(out2[i] == idx2[i]);
    }

    // 3. RHT-64 + Lloyd-Max 3b & 2b SQNR and rotated dot-product preservation
    {
        const uint32_t seed = hm::rht_seed_for_layer(7);
        double sig_sq = 0.0, err3_sq = 0.0, err2_sq = 0.0;
        double w_sig_sq = 0.0, w_err3_sq = 0.0, w_err2_sq = 0.0;
        for (int g = 0; g < 256; ++g) {
            hm::bf16_t w_bf[64];
            float x[64], x_rot[64], w_rot_exact[64];
            for (int i = 0; i < 64; ++i) {
                w_bf[i] = hm::float_to_bf16_rne(nd(rng));
                x[i] = nd(rng);
                const float s = hm::rht_sign(seed, static_cast<uint32_t>(g * 64 + i));
                x_rot[i] = x[i] * s;
                w_rot_exact[i] = hm::bf16_to_float(w_bf[i]) * s;
            }
            hm::fwht64_inplace(x_rot);
            hm::fwht64_inplace(w_rot_exact);

            uint8_t q3[24], q2[16];
            hm::bf16_t s3, s2;
            hm::quantize_rht_lm3_group(w_bf, static_cast<uint32_t>(g * 64), seed, q3, &s3);
            hm::quantize_rht_lm2_group(w_bf, static_cast<uint32_t>(g * 64), seed, q2, &s2);

            float w3_rot[64], w2_rot[64];
            hm::dequantize_rht_lm3_group_rot(q3, s3, w3_rot);
            hm::dequantize_rht_lm2_group_rot(q2, s2, w2_rot);

            double dot_ref = 0.0, dot3 = 0.0, dot2 = 0.0;
            for (int i = 0; i < 64; ++i) {
                dot_ref += double(hm::bf16_to_float(w_bf[i])) * double(x[i]);
                dot3 += double(w3_rot[i]) * double(x_rot[i]);
                dot2 += double(w2_rot[i]) * double(x_rot[i]);
                w_sig_sq += double(w_rot_exact[i]) * double(w_rot_exact[i]);
                w_err3_sq += double(w3_rot[i] - w_rot_exact[i]) * double(w3_rot[i] - w_rot_exact[i]);
                w_err2_sq += double(w2_rot[i] - w_rot_exact[i]) * double(w2_rot[i] - w_rot_exact[i]);
            }
            sig_sq += dot_ref * dot_ref;
            err3_sq += (dot3 - dot_ref) * (dot3 - dot_ref);
            err2_sq += (dot2 - dot_ref) * (dot2 - dot_ref);
        }
        const double sqnr3_w = 10.0 * std::log10(w_sig_sq / std::max(w_err3_sq, 1e-18));
        const double sqnr2_w = 10.0 * std::log10(w_sig_sq / std::max(w_err2_sq, 1e-18));
        const double sqnr3_dot = 10.0 * std::log10(sig_sq / std::max(err3_sq, 1e-18));
        const double sqnr2_dot = 10.0 * std::log10(sig_sq / std::max(err2_sq, 1e-18));
        std::printf("  [RHT-LM] weight SQNR: 3b=%.2f dB, 2b=%.2f dB | dot SQNR: 3b=%.2f dB, 2b=%.2f dB\n",
                    sqnr3_w, sqnr2_w, sqnr3_dot, sqnr2_dot);
        HM_ASSERT(sqnr3_w > 14.0);
        HM_ASSERT(sqnr2_w > 9.0);
        HM_ASSERT(sqnr3_dot > 13.0);
        HM_ASSERT(sqnr2_dot > 8.5);

        // Zero group edge case
        hm::bf16_t zeros[64]{};
        uint8_t q3z[24], q2z[16];
        hm::bf16_t s3z, s2z;
        hm::quantize_rht_lm3_group(zeros, 0, seed, q3z, &s3z);
        hm::quantize_rht_lm2_group(zeros, 0, seed, q2z, &s2z);
        HM_ASSERT(s3z.bits == 0 && s2z.bits == 0);
    }

    // 4. 4-bit PLE row quantization (AFFINE4_G128, 68 B/row)
    {
        double sig_sq = 0.0, err_sq = 0.0;
        for (int r = 0; r < 64; ++r) {
            hm::bf16_t row[128], out_bf[128];
            for (int i = 0; i < 128; ++i) row[i] = hm::float_to_bf16_rne(nd(rng));
            uint8_t packed[hm::kPleQ4RowBytes];
            hm::quantize_affine4_row128(row, packed);
            hm::dequantize_affine4_row128(packed, out_bf);
            for (int i = 0; i < 128; ++i) {
                double a = hm::bf16_to_float(row[i]);
                double b = hm::bf16_to_float(out_bf[i]);
                sig_sq += a * a;
                err_sq += (a - b) * (a - b);
            }
        }
        const double sqnr_ple = 10.0 * std::log10(sig_sq / std::max(err_sq, 1e-18));
        HM_ASSERT(sqnr_ple > 17.5);

        // Constant row edge case
        hm::bf16_t cnst[128], cnst_out[128];
        for (int i = 0; i < 128; ++i) cnst[i] = hm::float_to_bf16_rne(-0.25f);
        uint8_t pk[hm::kPleQ4RowBytes];
        hm::quantize_affine4_row128(cnst, pk);
        hm::dequantize_affine4_row128(pk, cnst_out);
        for (int i = 0; i < 128; ++i) HM_ASSERT(cnst_out[i].bits == cnst[i].bits);
    }

    // 5. HmqManifest JSON roundtrip for 3b/2b3b + rht_seed + embed_file_bytes
    {
        hm::HmqManifest m;
        m.quant_mode = hm::QuantMode::Rht2b3b;
        m.weights_file_bytes = 123456;
        m.ple_file_bytes = 68 * 1024;
        m.embed_file_bytes = 99999;
        hm::HmqTensorEntry e;
        e.name = "model.language_model.layers.3.mlp.experts.gate_up_proj";
        e.role = "routed";
        e.file = "weights.hmq";
        e.dtype = hm::DType::RHT_LM2_G64;
        e.shape = {256, 1024, 2048};
        e.data_offset = 128;
        e.data_bytes = 1024;
        e.sb_offset = 1152;
        e.sb_bytes = 128;
        e.group_size = 64;
        e.rht_seed = hm::rht_seed_for_layer(3);
        m.tensors.push_back(e);

        const std::filesystem::path tmp = "/tmp/hm_test_rht_manifest.json";
        m.save_to_file(tmp);
        hm::HmqManifest m2 = hm::HmqManifest::load_from_file(tmp);
        std::filesystem::remove(tmp);
        HM_ASSERT(m2.quant_mode == hm::QuantMode::Rht2b3b);
        HM_ASSERT(m2.embed_file_bytes == 99999);
        const auto* f = m2.find(e.name);
        HM_ASSERT(f != nullptr);
        HM_ASSERT(f->dtype == hm::DType::RHT_LM2_G64);
        HM_ASSERT(f->is_rht_lloydmax());
        HM_ASSERT(f->rht_seed == hm::rht_seed_for_layer(3));
    }
}

static void test_dory5b6b_quant_primitives() {
    // 1. kLm5Codebook symmetry, monotonicity, midpoints, and bucketize_lm5
    for (int i = 0; i < 16; ++i) {
        HM_ASSERT(hm::kLm5Codebook[i] == -hm::kLm5Codebook[31 - i]);
    }
    for (int i = 0; i < 31; ++i) {
        HM_ASSERT(hm::kLm5Codebook[i] < hm::kLm5Codebook[i + 1]);
        const float expected_mid = 0.5f * (hm::kLm5Codebook[i] + hm::kLm5Codebook[i + 1]);
        HM_ASSERT(std::fabs(hm::kLm5Midpoints[i] - expected_mid) < 1e-6f);
    }
    HM_ASSERT(hm::kLm5Midpoints[15] == 0.0f);
    for (int i = 0; i < 32; ++i) {
        HM_ASSERT(hm::bucketize_lm5(hm::kLm5Codebook[i]) == static_cast<uint8_t>(i));
    }

    // 2. float_to_fp16_rne / fp16_to_float exact IEEE-754 RNE (subnormals, zeros, 0.1732f, overflow, all 65536 bit patterns)
    {
        // Explicit subnormal & special cases
        HM_ASSERT(hm::float_to_fp16_rne(0.0f) == 0x0000u);
        HM_ASSERT(hm::fp16_to_float(0x0000u) == 0.0f);
        HM_ASSERT(hm::float_to_fp16_rne(-0.0f) == 0x8000u);

        for (uint16_t bits : {uint16_t(0x0000u), uint16_t(0x0001u), uint16_t(0x0200u), uint16_t(0x03FFu), uint16_t(0x0400u), uint16_t(0x7BFFu)}) {
            const float f = hm::fp16_to_float(bits);
            HM_ASSERT(hm::float_to_fp16_rne(f) == bits);
            const _Float16 hw = static_cast<_Float16>(f);
            HM_ASSERT(hm::float_to_fp16_rne(f) == std::bit_cast<uint16_t>(hw));
        }

        // Exact 0.1732f check against IEEE-754 _Float16
        {
            const uint16_t got = hm::float_to_fp16_rne(0.1732f);
            const uint16_t exp = std::bit_cast<uint16_t>(static_cast<_Float16>(0.1732f));
            HM_ASSERT(got == exp);
            HM_ASSERT(std::fabs(hm::fp16_to_float(got) - 0.1732f) < 1e-4f);
        }

        // Subnormal RNE tie-to-even & subnormal->normal carry & overflow
        {
            const float tiny_samples[] = {
                std::ldexp(1.0f, -26),                       // underflow -> 0x0000
                std::ldexp(1.0f, -25),                       // exact half between 0 (even) and 1 -> 0x0000
                std::ldexp(1.0f, -25) * 1.0001f,             // > half -> 0x0001
                std::ldexp(1.0f, -24),                       // exact 0x0001
                std::ldexp(1.5f, -24),                       // exact half between 1 (odd) and 2 -> 0x0002
                std::ldexp(2.5f, -24),                       // exact half between 2 (even) and 3 -> 0x0002
                std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), // 0x03FF + 0.5 ULP -> rounds up to 0x0400
                65504.0f,                                    // max finite -> 0x7BFF
                65519.0f,                                    // < 65520 -> 0x7BFF
                65520.0f,                                    // exact half -> Inf 0x7C00
                1.0e10f,                                     // overflow -> Inf 0x7C00
                -1.0e10f,                                    // -overflow -> -Inf 0xFC00
            };
            for (float s : tiny_samples) {
                const uint16_t got = hm::float_to_fp16_rne(s);
                const uint16_t exp = std::bit_cast<uint16_t>(static_cast<_Float16>(s));
                HM_ASSERT(got == exp);
            }
        }

        // Exhaustive check across all 65536 FP16 patterns
        for (uint32_t b = 0; b <= 0xFFFFu; ++b) {
            const uint16_t h = static_cast<uint16_t>(b);
            const float f = hm::fp16_to_float(h);
            const uint16_t rt = hm::float_to_fp16_rne(f);
            if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u) {
                // NaN remains NaN
                HM_ASSERT((rt & 0x7C00u) == 0x7C00u && (rt & 0x03FFu) != 0u);
            } else {
                HM_ASSERT(rt == h);
            }
        }
    }

    // 3. fwht128_inplace orthogonality & involution (H_128^2 = I to < 1e-6)
    {
        std::mt19937 rng(20261225);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int trial = 0; trial < 32; ++trial) {
            float v[128], orig[128];
            double norm0 = 0.0;
            for (int i = 0; i < 128; ++i) {
                orig[i] = nd(rng);
                v[i] = orig[i];
                norm0 += double(orig[i]) * double(orig[i]);
            }
            hm::fwht128_inplace(v);
            double norm1 = 0.0;
            for (int i = 0; i < 128; ++i) norm1 += double(v[i]) * double(v[i]);
            HM_ASSERT(std::fabs(norm0 - norm1) < 1e-4);

            hm::fwht128_inplace(v);
            for (int i = 0; i < 128; ++i) {
                HM_ASSERT(std::fabs(v[i] - orig[i]) < 1e-6f);
            }
        }
    }

    // 4. dory2_rht128_seed determinism & non-zero distinctness across layers and sites
    {
        const hm::Dory2RhtSite sites[4] = {
            hm::Dory2RhtSite::MixerIn,
            hm::Dory2RhtSite::MixerOut,
            hm::Dory2RhtSite::AdapterDown,
            hm::Dory2RhtSite::AdapterUp,
        };
        for (int l = 14; l < 38; ++l) {
            uint32_t s[4];
            for (int k = 0; k < 4; ++k) {
                s[k] = hm::dory2_rht128_seed(l, sites[k]);
                HM_ASSERT(s[k] != 0u);
                HM_ASSERT(s[k] == hm::dory2_rht128_seed(l, sites[k]));
            }
            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {
                    HM_ASSERT(s[a] != s[b]);
                }
            }
        }
    }

    // 5. pack_rht128_lm5_group / unpack_rht128_lm5_group exact round-trip across all 32 codes
    {
        uint8_t in[128], out[128], packed[hm::kRhtLm5GroupBytes];
        for (int offset = 0; offset < 32; ++offset) {
            for (int i = 0; i < 128; ++i) {
                in[i] = static_cast<uint8_t>((i + offset) & 31);
            }
            hm::pack_rht128_lm5_group(in, packed);
            // Verify exact lo4 (bytes 0..63) and hi1 (bytes 64..79) ABI layout
            for (int j = 0; j < 64; ++j) {
                const uint8_t exp_lo = static_cast<uint8_t>((in[2 * j] & 0x0Fu) | ((in[2 * j + 1] & 0x0Fu) << 4u));
                HM_ASSERT(packed[j] == exp_lo);
            }
            for (int j = 0; j < 16; ++j) {
                uint8_t exp_hi = 0u;
                for (int b = 0; b < 8; ++b) {
                    exp_hi |= static_cast<uint8_t>(((in[8 * j + b] >> 4u) & 1u) << b);
                }
                HM_ASSERT(packed[64 + j] == exp_hi);
            }
            hm::unpack_rht128_lm5_group(packed, out);
            for (int i = 0; i < 128; ++i) {
                HM_ASSERT(out[i] == in[i]);
            }
        }

        // Dequant zero-scale exact 0.0f & non-zero scale exact codebook lookup
        float deq[128];
        hm::dequantize_rht128_lm5_group_rot(packed, 0x0000u, deq);
        for (int i = 0; i < 128; ++i) HM_ASSERT(deq[i] == 0.0f);

        const uint16_t sc_h = hm::float_to_fp16_rne(0.1732f);
        const float sc_f = hm::fp16_to_float(sc_h);
        hm::dequantize_rht128_lm5_group_rot(packed, sc_h, deq);
        for (int i = 0; i < 128; ++i) {
            HM_ASSERT(deq[i] == sc_f * hm::kLm5Codebook[out[i]]);
        }
    }

    // 6. quantize_rht128_lm5_group RTN SQNR + zero edge case
    {
        std::mt19937 rng(506070);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        const uint32_t seed = hm::dory2_rht128_seed(14, hm::Dory2RhtSite::MixerIn);

        hm::bf16_t zeros[128]{};
        uint8_t qz[hm::kRhtLm5GroupBytes];
        uint16_t sz = 0xFFFFu;
        hm::quantize_rht128_lm5_group(zeros, 0u, seed, qz, &sz);
        HM_ASSERT(sz == 0u);

        double sig_sq = 0.0, err_sq = 0.0;
        for (int g = 0; g < 64; ++g) {
            hm::bf16_t w_bf[128];
            float x[128], x_rot[128];
            for (int i = 0; i < 128; ++i) {
                w_bf[i] = hm::float_to_bf16_rne(nd(rng));
                x[i] = nd(rng);
                x_rot[i] = x[i] * hm::rht_sign(seed, static_cast<uint32_t>(g * 128 + i));
            }
            hm::fwht128_inplace(x_rot);

            uint8_t q5[hm::kRhtLm5GroupBytes];
            uint16_t sc5 = 0;
            hm::quantize_rht128_lm5_group(w_bf, static_cast<uint32_t>(g * 128), seed, q5, &sc5);

            float w_rot[128];
            hm::dequantize_rht128_lm5_group_rot(q5, sc5, w_rot);
            double dot_ref = 0.0, dot_q = 0.0;
            for (int i = 0; i < 128; ++i) {
                dot_ref += double(hm::bf16_to_float(w_bf[i])) * double(x[i]);
                dot_q += double(w_rot[i]) * double(x_rot[i]);
            }
            sig_sq += dot_ref * dot_ref;
            err_sq += (dot_q - dot_ref) * (dot_q - dot_ref);
        }
        const double sqnr_db = 10.0 * std::log10(sig_sq / std::max(err_sq, 1e-18));
        std::printf("  [RHT128-LM5] dot SQNR: %.2f dB\n", sqnr_db);
        HM_ASSERT(sqnr_db > 24.0);
    }

    // 7. pack_affine6_t_inline_tile / unpack_affine6_t_inline_tile / dequant exact round-trip across all 64 codes
    {
        uint8_t codes_in[256], codes_out[256];
        hm::AffineScaleBias sb_in[4], sb_out[4];
        uint8_t tile[hm::kAffine6TInlineTileBytes];

        for (int g = 0; g < 4; ++g) {
            sb_in[g].scale = hm::float_to_bf16_rne(0.01f * static_cast<float>(g + 1));
            sb_in[g].bias = hm::float_to_bf16_rne(-0.25f * static_cast<float>(g + 1));
        }
        for (int offset = 0; offset < 64; ++offset) {
            for (int i = 0; i < 256; ++i) {
                codes_in[i] = static_cast<uint8_t>((i + offset) & 63);
            }
            hm::pack_affine6_t_inline_tile(codes_in, sb_in, tile);
            hm::unpack_affine6_t_inline_tile(tile, codes_out, sb_out);
            for (int i = 0; i < 256; ++i) {
                HM_ASSERT(codes_out[i] == codes_in[i]);
            }
            for (int g = 0; g < 4; ++g) {
                HM_ASSERT(sb_out[g].scale.bits == sb_in[g].scale.bits);
                HM_ASSERT(sb_out[g].bias.bits == sb_in[g].bias.bits);
            }
            hm::bf16_t deq_tile[256], deq_ref[256];
            hm::dequantize_affine6_t_inline_tile(tile, deq_tile);
            for (int g = 0; g < 4; ++g) {
                hm::dequantize_affine6_group(tile + g * hm::kAffine6GroupBytes, sb_in[g], deq_ref + g * 64);
            }
            for (int i = 0; i < 256; ++i) {
                HM_ASSERT(deq_tile[i].bits == deq_ref[i].bits);
            }
        }
    }
}

static void test_nemochonk_mxfp4_and_plan() {
    // 1. E8M0 scale decoding exactness
    HM_ASSERT(hm::e8m0_to_float(0u) == std::ldexp(1.0f, -127));
    HM_ASSERT(hm::e8m0_to_float(1u) == std::ldexp(1.0f, -126));
    HM_ASSERT(hm::e8m0_to_float(127u) == 1.0f);
    HM_ASSERT(hm::e8m0_to_float(128u) == 2.0f);
    HM_ASSERT(hm::e8m0_to_float(254u) == std::ldexp(1.0f, 127));
    HM_ASSERT(std::isnan(hm::e8m0_to_float(255u)));

    // 2. Bit-exact MXFP4_G32 <-> MXFP4_G32_T transpose at exact expert w2 dimensions [768, 4096]
    {
        constexpr size_t N = 768;
        constexpr size_t K = 4096;
        constexpr size_t Q_BYTES = (N * K) / 2u;
        constexpr size_t S_BYTES = (N * K) / hm::kMxfp4GroupSize;

        std::mt19937 rng(20261226);
        std::vector<uint8_t> src_q(Q_BYTES), src_s(S_BYTES);
        for (size_t i = 0; i < Q_BYTES; ++i) src_q[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t i = 0; i < S_BYTES; ++i) src_s[i] = static_cast<uint8_t>(rng() % 255u); // 0..254 (no NaN)

        std::vector<uint8_t> t_q(Q_BYTES, 0), t_s(S_BYTES, 0);
        std::vector<uint8_t> rt_q(Q_BYTES, 0), rt_s(S_BYTES, 0);
        hm::transpose_mxfp4_g32_to_t(src_q.data(), src_s.data(), N, K, t_q.data(), t_s.data());
        hm::transpose_mxfp4_g32_t_to_rowmajor(t_q.data(), t_s.data(), N, K, rt_q.data(), rt_s.data());
        HM_ASSERT(rt_q == src_q);
        HM_ASSERT(rt_s == src_s);

        std::vector<float> ref_f32(N * K), t_f32(N * K);
        hm::dequantize_mxfp4_g32_matrix(src_q.data(), src_s.data(), N, K, ref_f32.data());
        hm::dequantize_mxfp4_g32_t_matrix(t_q.data(), t_s.data(), N, K, t_f32.data());
        for (size_t i = 0; i < N * K; ++i) {
            // Exact IEEE-754 bit equality (including -0.0f vs +0.0f!)
            HM_ASSERT(std::bit_cast<uint32_t>(ref_f32[i]) == std::bit_cast<uint32_t>(t_f32[i]));
        }
    }

    // 3. Storage byte formulas for MXFP4_G32 & MXFP4_G32_T
    {
        uint64_t d1 = 0, s1 = 0, d2 = 0, s2 = 0;
        hm::compute_tensor_storage_bytes(hm::DType::MXFP4_G32, {512, 4096, 768}, d1, s1);
        hm::compute_tensor_storage_bytes(hm::DType::MXFP4_G32_T, {512, 768, 4096}, d2, s2);
        HM_ASSERT(d1 == 512ULL * 4096ULL * 384ULL);
        HM_ASSERT(s1 == 512ULL * 4096ULL * 24ULL);
        HM_ASSERT(d2 == 512ULL * 4096ULL * 384ULL);
        HM_ASSERT(s2 == 512ULL * 128ULL * 768ULL);
    }

    // 4. Deterministic non-zero nemochonk_rht128_seed distinctness
    {
        const hm::NemoChonkRhtSite sites[7] = {
            hm::NemoChonkRhtSite::MixerIn,
            hm::NemoChonkRhtSite::MixerOut,
            hm::NemoChonkRhtSite::IdxQIn,
            hm::NemoChonkRhtSite::FfnIn,
            hm::NemoChonkRhtSite::ShortcutIn,
            hm::NemoChonkRhtSite::LatentUpIn,
            hm::NemoChonkRhtSite::MtpLinearIn,
        };
        for (int b = 0; b <= hm::kNemoChonkMtpBlockIdx; ++b) {
            uint32_t seeds[7];
            for (int i = 0; i < 7; ++i) {
                seeds[i] = hm::nemochonk_rht128_seed(b, sites[i]);
                HM_ASSERT(seeds[i] != 0u);
                HM_ASSERT(seeds[i] == hm::nemochonk_rht128_seed(b, sites[i]));
            }
            for (int i = 0; i < 7; ++i) {
                for (int j = i + 1; j < 7; ++j) {
                    HM_ASSERT(seeds[i] != seeds[j]);
                }
            }
        }
    }

    // 5. Full synthetic 60,861-tensor NemoChonk conversion plan verification (bf16 & 5b6b)
    {
        hm::NemoChonkConfig nc;
        nc.rebuild_blocks_from_pattern();
        HM_ASSERT(nc.n_sublayers == 72);
        HM_ASSERT(nc.n_blocks == 40);
        int cnt_gdp = 0, cnt_dsa = 0, cnt_dense = 0, cnt_moe = 0;
        for (int b = 0; b < nc.n_blocks; ++b) {
            if (nc.is_gdp_block(b)) ++cnt_gdp;
            if (nc.is_dsa_block(b)) ++cnt_dsa;
            if (nc.is_dense_ffn_block(b)) ++cnt_dense;
            if (nc.is_moe_block(b)) ++cnt_moe;
        }
        HM_ASSERT(cnt_gdp == 32 && cnt_dsa == 8 && cnt_dense == 4 && cnt_moe == 28);

        std::unordered_map<std::string, hm::SourceTensorMeta> src;
        src.reserve(61000);
        auto add_src = [&](const std::string& name, hm::DType dt, std::vector<int64_t> sh) {
            src.emplace(name, hm::SourceTensorMeta{name, dt, std::move(sh)});
        };

        for (int b = 0; b < nc.n_blocks; ++b) {
            const std::string mp = "layers." + std::to_string(nc.block_mixer_sublayer[static_cast<size_t>(b)]);
            add_src(mp + ".attention_norm.weight", hm::DType::BF16, {3072});
            add_src(mp + ".attention_connection.reader.read_logit", hm::DType::BF16, {3});
            add_src(mp + ".attention_connection.writer.write_logit", hm::DType::BF16, {3});
            add_src(mp + ".attention_connection.writer.discount.retention_logit", hm::DType::BF16, {3});
            if (nc.is_gdp_block(b)) {
                add_src(mp + ".attention.wq.weight", hm::DType::BF16, {3072, 3072});
                add_src(mp + ".attention.wk.weight", hm::DType::BF16, {9216, 3072});
                add_src(mp + ".attention.wv.weight", hm::DType::BF16, {4608, 3072});
                add_src(mp + ".attention.wo_gate.weight", hm::DType::BF16, {1536, 3072});
                add_src(mp + ".attention.w_decay.weight", hm::DType::BF16, {24, 3072});
                add_src(mp + ".attention.w_beta.weight", hm::DType::BF16, {72, 3072});
                add_src(mp + ".attention.q_conv1d.weight", hm::DType::BF16, {3072, 4});
                add_src(mp + ".attention.k_conv1d.weight", hm::DType::BF16, {9216, 4});
                add_src(mp + ".attention.v_conv1d.weight", hm::DType::BF16, {4608, 4});
                add_src(mp + ".attention.decay.A_log", hm::DType::BF16, {24});
                add_src(mp + ".attention.decay.dt_bias", hm::DType::BF16, {24});
                add_src(mp + ".attention.o_norm.weight", hm::DType::BF16, {1536});
                add_src(mp + ".attention.wo.weight", hm::DType::BF16, {3072, 1536});
            } else {
                add_src(mp + ".attention.wq.weight", hm::DType::BF16, {4096, 3072});
                add_src(mp + ".attention.wk.weight", hm::DType::BF16, {256, 3072});
                add_src(mp + ".attention.wv.weight", hm::DType::BF16, {256, 3072});
                add_src(mp + ".attention.wo.weight", hm::DType::BF16, {3072, 4096});
                add_src(mp + ".attention.wq.qscale_weight", hm::DType::FP32, {4096, 96});
                add_src(mp + ".attention.wk.qscale_weight", hm::DType::FP32, {256, 96});
                add_src(mp + ".attention.wv.qscale_weight", hm::DType::FP32, {256, 96});
                add_src(mp + ".attention.wo.qscale_weight", hm::DType::FP32, {3072, 128});
                add_src(mp + ".attention.indexer.q_input_norm.weight", hm::DType::BF16, {3072});
                add_src(mp + ".attention.indexer.q_input_norm.bias", hm::DType::BF16, {3072});
                add_src(mp + ".attention.indexer.wq_b.weight", hm::DType::BF16, {512, 3072});
                add_src(mp + ".attention.indexer.wq_b.qscale_weight", hm::DType::FP32, {512, 96});
                add_src(mp + ".attention.indexer.wk.weight", hm::DType::BF16, {128, 3072});
                add_src(mp + ".attention.indexer.weights_proj.weight", hm::DType::BF16, {4, 3072});
                add_src(mp + ".attention.indexer.k_norm.weight", hm::DType::BF16, {128});
                add_src(mp + ".attention.indexer.k_norm.bias", hm::DType::BF16, {128});
            }
            if (nc.is_dense_ffn_block(b)) {
                const std::string fp = "layers." + std::to_string(nc.block_ffn_sublayer[static_cast<size_t>(b)]);
                add_src(fp + ".ffn_norm.weight", hm::DType::BF16, {3072});
                add_src(fp + ".ffn_connection.reader.read_logit", hm::DType::BF16, {3});
                add_src(fp + ".ffn_connection.writer.write_logit", hm::DType::BF16, {3});
                add_src(fp + ".ffn_connection.writer.discount.retention_logit", hm::DType::BF16, {3});
                add_src(fp + ".ffn.ffn.w1.weight", hm::DType::BF16, {12288, 3072});
                add_src(fp + ".ffn.ffn.w1.qscale_weight", hm::DType::FP32, {12288, 96});
                add_src(fp + ".ffn.ffn.w2.weight", hm::DType::BF16, {3072, 12288});
                add_src(fp + ".ffn.ffn.w2.qscale_weight", hm::DType::FP32, {3072, 384});
            } else if (nc.is_moe_block(b)) {
                add_src(mp + ".ffn_norm.weight", hm::DType::BF16, {3072});
                add_src(mp + ".ffn_connection.reader.read_logit", hm::DType::BF16, {3});
                add_src(mp + ".ffn_connection.writer.write_logit", hm::DType::BF16, {3});
                add_src(mp + ".ffn_connection.writer.discount.retention_logit", hm::DType::BF16, {3});
                add_src(mp + ".shortcut_moe_reader.read_logit", hm::DType::BF16, {3});
                add_src(mp + ".shortcut_moe_pre_norm.weight", hm::DType::BF16, {3072});
                add_src(mp + ".gate.weight", hm::DType::BF16, {512, 3072});
                add_src(mp + ".router_biases", hm::DType::FP32, {512});
                add_src(mp + ".routed_expert_down_proj.weight", hm::DType::BF16, {768, 3072});
                add_src(mp + ".routed_expert_norm.weight", hm::DType::BF16, {768});
                add_src(mp + ".routed_expert_up_proj.weight", hm::DType::BF16, {3072, 768});
                add_src(mp + ".shared_experts.w1.weight", hm::DType::BF16, {4096, 3072});
                add_src(mp + ".shared_experts.w1.qscale_weight", hm::DType::FP32, {4096, 96});
                add_src(mp + ".shared_experts.w2.weight", hm::DType::BF16, {3072, 4096});
                add_src(mp + ".shared_experts.w2.qscale_weight", hm::DType::FP32, {3072, 128});
                for (int e = 0; e < 512; ++e) {
                    const std::string ep = mp + ".experts." + std::to_string(e) + ".";
                    add_src(ep + "w1.weight", hm::DType::UINT8, {4096, 384});
                    add_src(ep + "w1.weight_scale", hm::DType::UINT8, {4096, 24});
                    add_src(ep + "w2.weight", hm::DType::UINT8, {768, 2048});
                    add_src(ep + "w2.weight_scale", hm::DType::UINT8, {768, 128});
                }
            }
        }
        add_src("wide_residual_readout.read_logit", hm::DType::BF16, {3});
        add_src("norm.weight", hm::DType::BF16, {3072});
        add_src("output.weight", hm::DType::BF16, {262144, 3072});
        add_src("tok_embeddings.weight", hm::DType::BF16, {262144, 3072});

        // MTP
        add_src("mtp_norm_e.weight", hm::DType::BF16, {3072});
        add_src("mtp_norm_h.weight", hm::DType::BF16, {3072});
        add_src("mtp_norm.weight", hm::DType::BF16, {3072});
        add_src("mtp_linear.weight", hm::DType::BF16, {3072, 6144});
        add_src("mtp_linear.qscale_weight", hm::DType::FP32, {3072, 192});
        const std::string mp = "mtp_layers.0";
        add_src(mp + ".attention_norm.weight", hm::DType::BF16, {3072});
        add_src(mp + ".ffn_norm.weight", hm::DType::BF16, {3072});
        add_src(mp + ".shortcut_moe_pre_norm.weight", hm::DType::BF16, {3072});
        add_src(mp + ".attention.wq.weight", hm::DType::BF16, {4096, 3072});
        add_src(mp + ".attention.wk.weight", hm::DType::BF16, {256, 3072});
        add_src(mp + ".attention.wv.weight", hm::DType::BF16, {256, 3072});
        add_src(mp + ".attention.wo.weight", hm::DType::BF16, {3072, 4096});
        add_src(mp + ".attention.wq.qscale_weight", hm::DType::FP32, {4096, 96});
        add_src(mp + ".attention.wk.qscale_weight", hm::DType::FP32, {256, 96});
        add_src(mp + ".attention.wv.qscale_weight", hm::DType::FP32, {256, 96});
        add_src(mp + ".attention.wo.qscale_weight", hm::DType::FP32, {3072, 128});
        add_src(mp + ".attention.indexer.q_input_norm.weight", hm::DType::BF16, {3072});
        add_src(mp + ".attention.indexer.q_input_norm.bias", hm::DType::BF16, {3072});
        add_src(mp + ".attention.indexer.wq_b.weight", hm::DType::BF16, {512, 3072});
        add_src(mp + ".attention.indexer.wq_b.qscale_weight", hm::DType::FP32, {512, 96});
        add_src(mp + ".attention.indexer.wk.weight", hm::DType::BF16, {128, 3072});
        add_src(mp + ".attention.indexer.weights_proj.weight", hm::DType::BF16, {4, 3072});
        add_src(mp + ".attention.indexer.k_norm.weight", hm::DType::BF16, {128});
        add_src(mp + ".attention.indexer.k_norm.bias", hm::DType::BF16, {128});
        add_src(mp + ".gate.weight", hm::DType::BF16, {512, 3072});
        add_src(mp + ".router_biases", hm::DType::FP32, {512});
        add_src(mp + ".routed_expert_down_proj.weight", hm::DType::BF16, {768, 3072});
        add_src(mp + ".routed_expert_norm.weight", hm::DType::BF16, {768});
        add_src(mp + ".routed_expert_up_proj.weight", hm::DType::BF16, {3072, 768});
        add_src(mp + ".shared_experts.w1.weight", hm::DType::BF16, {4096, 3072});
        add_src(mp + ".shared_experts.w1.qscale_weight", hm::DType::FP32, {4096, 96});
        add_src(mp + ".shared_experts.w2.weight", hm::DType::BF16, {3072, 4096});
        add_src(mp + ".shared_experts.w2.qscale_weight", hm::DType::FP32, {3072, 128});
        for (int e = 0; e < 512; ++e) {
            const std::string ep = mp + ".experts." + std::to_string(e) + ".";
            add_src(ep + "w1.weight", hm::DType::UINT8, {4096, 384});
            add_src(ep + "w1.weight_scale", hm::DType::UINT8, {4096, 24});
            add_src(ep + "w2.weight", hm::DType::UINT8, {768, 2048});
            add_src(ep + "w2.weight_scale", hm::DType::UINT8, {768, 128});
        }

        // Vision
        add_src("vision_encoder.patch_conv.weight", hm::DType::BF16, {2048, 3, 14, 14});
        add_src("vision_encoder.ln_pre.weight", hm::DType::BF16, {2048});
        for (int v = 0; v < 30; ++v) {
            const std::string vp = "vision_encoder.transformer.layers." + std::to_string(v);
            add_src(vp + ".attention_norm.weight", hm::DType::BF16, {2048});
            add_src(vp + ".ffn_norm.weight", hm::DType::BF16, {2048});
            add_src(vp + ".attention.wq.weight", hm::DType::BF16, {2048, 2048});
            add_src(vp + ".attention.wk.weight", hm::DType::BF16, {2048, 2048});
            add_src(vp + ".attention.wv.weight", hm::DType::BF16, {2048, 2048});
            add_src(vp + ".attention.wo.weight", hm::DType::BF16, {2048, 2048});
            add_src(vp + ".feed_forward.w1.weight", hm::DType::BF16, {6144, 2048});
            add_src(vp + ".feed_forward.w2.weight", hm::DType::BF16, {2048, 6144});
            add_src(vp + ".feed_forward.w3.weight", hm::DType::BF16, {6144, 2048});
        }
        add_src("pre_mm_projector_norm.weight", hm::DType::BF16, {2048});
        add_src("patch_merger.merging_layer.weight", hm::DType::BF16, {2048, 8192});
        add_src("vision_language_adapter.w_in.weight", hm::DType::BF16, {3072, 2048});
        add_src("vision_language_adapter.w_out.weight", hm::DType::BF16, {3072, 3072});

        HM_ASSERT(src.size() == 60861u);

        size_t skipped = 0;
        auto plan_bf16 = hm::build_nemochonk_conversion_plan(
            nc, src, hm::QuantMode::BF16, false, true, false, false, &skipped);
        HM_ASSERT(skipped == 112u);
        HM_ASSERT(plan_bf16.size() == 962u);

        auto plan_5b6b = hm::build_nemochonk_conversion_plan(
            nc, src, hm::QuantMode::Dory5b6b, false, true, false, false, &skipped);
        HM_ASSERT(skipped == 112u);
        HM_ASSERT(plan_5b6b.size() == 962u);

        size_t n_lm5 = 0, n_a6t = 0, n_a6 = 0, n_mx1 = 0, n_mx2 = 0, n_vis = 0, n_emb = 0;
        for (const auto& it : plan_5b6b) {
            if (it.dst_dtype == hm::DType::RHT128_LM5_G128) ++n_lm5;
            if (it.dst_dtype == hm::DType::AFFINE6_G64_T_INLINE) ++n_a6t;
            if (it.dst_dtype == hm::DType::AFFINE6_G64) ++n_a6;
            if (it.dst_dtype == hm::DType::MXFP4_G32) ++n_mx1;
            if (it.dst_dtype == hm::DType::MXFP4_G32_T) ++n_mx2;
            if (it.dst_file == "vision.hmq") {
                HM_ASSERT(it.dst_dtype == hm::DType::BF16);
                ++n_vis;
            }
            if (it.dst_file == "embed.bin") ++n_emb;
        }
        HM_ASSERT(n_lm5 == 183u);
        HM_ASSERT(n_a6t == 33u);
        HM_ASSERT(n_a6 == 1u);
        HM_ASSERT(n_mx1 == 29u);
        HM_ASSERT(n_mx2 == 29u);
        HM_ASSERT(n_vis == 186u);
        HM_ASSERT(n_emb == 1u);

        // Fail-closed: unexpected extra tensor MUST throw
        add_src("unexpected.extra.weight", hm::DType::BF16, {4});
        bool threw = false;
        try {
            (void)hm::build_nemochonk_conversion_plan(nc, src, hm::QuantMode::BF16);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        HM_ASSERT(threw);
    }

    // 6. HmqManifest JSON roundtrip for NemoChonk + vision.hmq + MXFP4
    {
        hm::HmqManifest m;
        m.format_version = hm::kHmqFormatVersion;
        m.converter_abi_version = 2u;
        m.model_type = "nemochonk";
        m.quant_mode = hm::QuantMode::Dory5b6b;
        m.group_size = hm::kGroupSize;
        m.weights_file_bytes = 1048576;
        m.vision_file_bytes = 65536;
        m.vision_blake3 = std::string(64, 'a');
        m.embed_file_bytes = 32768;
        m.content_blake3 = std::string(64, 'b');
        m.rht_sign_algo = "hm_rht_sign_v1";
        m.lm5_codebook_id = "lm5_v1";
        m.calibration_digest = "rtn_uncalibrated";
        m.nemochonk_config.rebuild_blocks_from_pattern();
        m.nemochonk_config.content_blake3 = m.content_blake3;
        m.nemochonk_config.rht_sign_algo = m.rht_sign_algo;
        m.nemochonk_config.lm5_codebook_id = m.lm5_codebook_id;
        m.nemochonk_config.calibration_digest = m.calibration_digest;

        hm::HmqTensorEntry t1;
        t1.name = "layers.3.moe.experts_w2";
        t1.role = "routed";
        t1.file = "weights.hmq";
        t1.dtype = hm::DType::MXFP4_G32_T;
        t1.shape = {512, 768, 4096};
        t1.data_offset = 128;
        t1.data_bytes = 512ULL * 768ULL * 2048ULL;
        t1.sb_offset = 128 + t1.data_bytes;
        t1.sb_bytes = 512ULL * 768ULL * 128ULL;
        t1.group_size = hm::kMxfp4GroupSize;
        m.tensors.push_back(t1);

        const std::filesystem::path tmp = "/tmp/hm_test_nemochonk_manifest.json";
        m.save_to_file(tmp);
        hm::HmqManifest m2 = hm::HmqManifest::load_from_file(tmp);
        std::filesystem::remove(tmp);
        HM_ASSERT(m2.is_nemochonk());
        HM_ASSERT(m2.architecture() == hm::ModelArchitecture::NemoChonk);
        HM_ASSERT(m2.vision_file_bytes == 65536);
        HM_ASSERT(m2.vision_blake3 == std::string(64, 'a'));
        HM_ASSERT(m2.nemochonk_config.n_blocks == 40);
        const auto* f = m2.find("layers.3.moe.experts_w2");
        HM_ASSERT(f != nullptr && f->is_mxfp4() && f->is_quantized() && f->group_size == 32u);
    }
}

int main() {
    test_bf16_rne();
    test_pack_unpack_affine6();
    test_quant_edge_cases();
    test_json_roundtrip();
    test_progressive_v2_roundtrip();
    test_repack_routed_8b();
    test_rht_lloydmax_and_ple4b();
    test_dory5b6b_quant_primitives();
    test_nemochonk_mxfp4_and_plan();
    std::printf("[test_quant] ALL PASSED\n");
    return 0;
}
