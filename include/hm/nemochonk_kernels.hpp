#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace hm {

// ============================================================================
// HeavyMetal Engine 8 — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) Kernel Contract
// ============================================================================

inline constexpr uint32_t kNcHiddenSize          = 3072u;
inline constexpr uint32_t kNcNumStreams          = 3u;
inline constexpr float    kNcMaxForget           = 0.1f;
inline constexpr float    kNcRmsNormEps          = 1e-5f;
inline constexpr uint32_t kNcVocabSize           = 262144u;
inline constexpr float    kNcClampScale          = 16.0f;

// DenseFFN (4 blocks)
inline constexpr uint32_t kNcDenseHiddenDim      = 12288u;

// Shortcut Latent MoE (28 trunk blocks + 1 MTP layer)
inline constexpr uint32_t kNcMoeNumExperts       = 512u;
inline constexpr uint32_t kNcMoeTopK             = 10u;
inline constexpr float    kNcMoeRoutedScale      = 3.16f;
inline constexpr uint32_t kNcMoeLatentDim        = 768u;
inline constexpr uint32_t kNcMoeExpertHidden     = 4096u;
inline constexpr uint32_t kNcMoeSharedHidden     = 4096u;

// Gated DeltaProduct (GDP, 32 blocks — HEAD-MAJOR [n_heads=24, H=3, d]!)
inline constexpr uint32_t kNcGdpNumHeads         = 24u;
inline constexpr uint32_t kNcGdpKHeadDim         = 128u;
inline constexpr uint32_t kNcGdpVHeadDim         = 64u;
inline constexpr uint32_t kNcGdpNumHouseholder   = 3u;
inline constexpr uint32_t kNcGdpConvK            = 4u;
inline constexpr uint32_t kNcGdpConvDim          = 16896u; // [Q(3072) | K(9216) | V(4608)]
inline constexpr uint32_t kNcGdpWqkvGateDim      = 18432u; // [Q(3072) | K(9216) | V(4608) | Gate(1536)]
inline constexpr uint32_t kNcGdpDecayBetaDim     = 96u;    // [decay(24) | beta_logits(72)]
inline constexpr uint32_t kNcGdpGateColOffset    = 16896u;
inline constexpr uint32_t kNcGdpOutDim           = 1536u;  // 24 * 64
inline constexpr float    kNcGdpL2Eps            = 1e-6f;
inline constexpr uint64_t kNcGdpStateElems       = 24ULL * 64ULL * 128ULL;       // 196,608 FP32
inline constexpr uint64_t kNcGdpStateBytes       = kNcGdpStateElems * 4ULL;      // 786,432 B
inline constexpr uint64_t kNcGdpConvStateElems   = 16896ULL * 3ULL;              //  50,688 BF16
inline constexpr uint64_t kNcGdpConvStateBytes   = kNcGdpConvStateElems * 2ULL;  // 101,376 B

// DSA Sparse-MQA + Lightning Indexer (8 trunk blocks + 1 MTP layer)
inline constexpr uint32_t kNcDsaNumQHeads        = 16u;
inline constexpr uint32_t kNcDsaNumKvHeads       = 1u;
inline constexpr uint32_t kNcDsaHeadDim          = 256u;
inline constexpr uint32_t kNcDsaOutDim           = 4096u; // 16 * 256
inline constexpr uint32_t kNcDsaTopK             = 2048u;
inline constexpr float    kNcDsaAttnScale        = 0.0625f; // 1 / sqrt(256)
inline constexpr uint32_t kNcIdxNumHeads         = 4u;
inline constexpr uint32_t kNcIdxHeadDim          = 128u;
inline constexpr float    kNcIdxNormEps          = 1e-6f;
inline constexpr float    kNcIdxWeightsScale     = 0.044194173824159216f; // 128^-0.5 * 4^-0.5
inline constexpr uint32_t kNcKvPageTokens        = 64u;
inline constexpr uint64_t kNcKvBf16PlaneBytes    = 65536ULL; // [2, 64, 256] BF16
inline constexpr uint64_t kNcKvQ8PlaneBytes      = 33792ULL; // [2, 64, 256] int8 + [2, 64, 4] half (264 B/vec)
inline constexpr uint64_t kNcKvTkvPlaneBytes     = 16896ULL; // [2, 64, 33] uint32 (132 B/vec -> 1M ctx in 2.06 GiB!)
inline constexpr uint64_t kNcIdxPageBytes        = 8448ULL;  // [64, 128] u8 + [64] f32 (132 B/tok)
inline constexpr uint32_t kNcTkvLutSize          = 2048u;

// Pixtral 30L Vision Encoder (lossless BF16)
inline constexpr uint32_t kNcVisHiddenSize       = 2048u;
inline constexpr uint32_t kNcVisIntermSize       = 6144u;
inline constexpr uint32_t kNcVisNumHeads         = 16u;
inline constexpr uint32_t kNcVisHeadDim          = 128u;
inline constexpr uint32_t kNcVisPatchSize        = 14u;
inline constexpr uint32_t kNcVisPatchDim         = 588u; // 3 * 14 * 14
inline constexpr uint32_t kNcVisMergeSize        = 2u;
inline constexpr float    kNcVisRopeTheta        = 10000.0f;
inline constexpr float    kNcVisAttnScale        = 0.08838834764831845f; // 1 / sqrt(128)

enum class NcKvFormat : uint8_t {
    BF16        = 0,
    Q8_0_G64    = 1,
    TrellisKv4b = 2,
};

enum class NcIdxFormat : uint8_t {
    Q8_0      = 0,
    FP8_UE8M0 = 1,
};

enum class NcLinearEpilogue : uint8_t {
    None             = 0,
    BiasAdd          = 1,
    ResAdd           = 2,
    ClampedRelu2Mlp  = 3, // mlp.py: bf16(relu(16*tanh(bf16(sum)/16))^2)
    GeluTanh         = 4, // pixtral adapter: bf16(gelu_tanh(sum))
};

// Exact byte-size helpers for Engine 8 pools & scratch allocations
inline constexpr uint64_t nc_kv_page_bytes(uint32_t num_kv_planes, NcKvFormat fmt) noexcept {
    const uint64_t plane_b = (fmt == NcKvFormat::TrellisKv4b) ? kNcKvTkvPlaneBytes
                           : (fmt == NcKvFormat::Q8_0_G64)    ? kNcKvQ8PlaneBytes
                                                              : kNcKvBf16PlaneBytes;
    return uint64_t(num_kv_planes) * plane_b;
}

inline constexpr uint64_t nc_idx_page_bytes(uint32_t num_kv_planes) noexcept {
    return uint64_t(num_kv_planes) * kNcIdxPageBytes;
}

inline constexpr uint64_t nc_gdp_wy_scratch_bytes(uint32_t M) noexcept {
    const uint64_t nc = (uint64_t(M) + 15ULL) / 16ULL;
    const uint64_t q_b  = align_up(nc * 24ULL * 16ULL * 128ULL * 2ULL, 256ULL);
    const uint64_t k_b  = align_up(nc * 24ULL * 48ULL * 128ULL * 2ULL, 256ULL);
    const uint64_t kk_b = align_up(nc * 24ULL * 48ULL * 48ULL  * 4ULL, 256ULL);
    const uint64_t qk_b = align_up(nc * 24ULL * 16ULL * 48ULL  * 4ULL, 256ULL);
    return q_b + k_b + kk_b + qk_b;
}

inline constexpr uint64_t nc_dsa_splitkv_partial_o_bytes(uint32_t M, uint32_t num_splits) noexcept {
    return uint64_t(M) * uint64_t(kNcDsaNumQHeads) * uint64_t(num_splits) * uint64_t(kNcDsaHeadDim) * sizeof(float);
}

inline constexpr uint64_t nc_dsa_splitkv_partial_ml_bytes(uint32_t M, uint32_t num_splits) noexcept {
    return uint64_t(M) * uint64_t(kNcDsaNumQHeads) * uint64_t(num_splits) * 2ULL * sizeof(float);
}

inline constexpr uint64_t nc_argmax_partials_bytes(uint32_t M, uint32_t num_tgs_x = 128u) noexcept {
    return uint64_t(M) * uint64_t(num_tgs_x) * 8ULL;
}

inline constexpr uint32_t nc_moe_max_tiles(uint32_t M, uint32_t top_k = kNcMoeTopK, uint32_t num_experts = kNcMoeNumExperts) noexcept {
    const uint32_t total = M * top_k;
    const uint32_t act = (total < num_experts) ? total : num_experts;
    return act + (total / 32u);
}

// Bit-exact 4-bit L=12 Trellis-KV LUT builder (matches trellis_kv.mm & nemochonk_pytorch_ref.py bit-for-bit!)
std::vector<uint16_t> nc_build_trellis_lut_fp16();

// ============================================================================
// Typed Buffer Slice & Validated Dispatch Descriptors
// ============================================================================

struct NcBufferSlice {
    void* buf = nullptr; // opaque bridged id<MTLBuffer>
    uint64_t offset = 0;

    bool valid() const noexcept { return buf != nullptr; }

    NcBufferSlice subslice(uint64_t delta_bytes) const noexcept {
        return NcBufferSlice{buf, offset + delta_bytes};
    }

    static NcBufferSlice from_tensor(const LoadedTensor& t, uint64_t extra_bytes = 0) noexcept {
        return NcBufferSlice{t.mtl_buffer_raw, t.data_offset + extra_bytes};
    }

#ifdef __OBJC__
    static NcBufferSlice from(id<MTLBuffer> b, uint64_t off = 0) noexcept {
        return NcBufferSlice{(__bridge void*)b, off};
    }
#endif
};

// Descriptor for fused Wide-Residual write + 1 or 2 reads + RMSNorm + optional RHT-128
struct NcWideFusedDesc {
    NcBufferSlice streams;          // [M, 3, D] BF16 (read/write in-place)
    NcBufferSlice update_in;        // optional [M, D] BF16 (if has_write)
    NcBufferSlice extra_update;     // optional [M, D] BF16 (if has_write && extra_update.valid())
    NcBufferSlice write_logit;      // [3] FP32 (if has_write; zero-copy subslice of attn_conn.logits/ffn_conn.logits)
    NcBufferSlice retention_logit;  // [3] FP32 (if has_write)

    NcBufferSlice read_logit1;      // [3] FP32
    NcBufferSlice norm_w1;          // [D] BF16
    NcBufferSlice out1;             // optional [M, D] BF16 (if write_out1_plain)
    NcBufferSlice out1_rht;         // optional [M, D] BF16 (if rht_seed1 != 0)

    NcBufferSlice read_logit2;      // optional [3] FP32 (if has_read2)
    NcBufferSlice norm_w2;          // optional [D] BF16 (if has_read2)
    NcBufferSlice out2;             // optional [M, D] BF16 (if has_read2 && write_out2_plain)
    NcBufferSlice out2_rht;         // optional [M, D] BF16 (if has_read2 && rht_seed2 != 0)

    uint32_t M = 1;
    uint32_t hidden = kNcHiddenSize;
    float max_forget = kNcMaxForget;
    float eps = kNcRmsNormEps;
    uint32_t rht_seed1 = 0;
    uint32_t rht_seed2 = 0;
    bool has_write = false;
    bool has_read2 = false;
};

// Descriptor for dense linear projections (BF16 / RHT128_LM5_G128 / AFFINE{8,6,4}_G64 / AFFINE6_G64_T_INLINE / MXFP4_G32 / MXFP4_G32_T)
struct NcLinearDesc {
    NcBufferSlice x;                // [M, K] BF16
    const LoadedTensor* weight = nullptr;
    NcBufferSlice y;                // [M, out_stride] BF16 (or FP32 if out_is_f32)
    uint32_t M = 1;
    uint32_t out_stride = 0;        // 0 -> col_offset + N
    uint32_t col_offset = 0;
    bool out_is_f32 = false;
    NcLinearEpilogue epilogue = NcLinearEpilogue::None;
    NcBufferSlice epi_vec;          // optional [N] BF16 bias
    NcBufferSlice aux_in;           // optional [M, out_stride] BF16 residual
};

// Descriptor for Sparse AFFINE6_G64_T_INLINE w2 (DenseFFN & Shared)
struct NcSparseA6InlineDesc {
    NcBufferSlice active_idx;       // [K] uint32
    NcBufferSlice active_val;       // [K] float (M==1) or float4 (M=2..4)
    NcBufferSlice nnz_buf;          // [1] uint32
    const LoadedTensor* weight = nullptr; // [N, K] AFFINE6_G64_T_INLINE
    NcBufferSlice partials_f32;     // [num_splits, 4, N] FP32 (required when M > 1)
    NcBufferSlice y;                // [M, out_stride] BF16 or FP32
    NcBufferSlice epi_vec;          // optional
    NcBufferSlice aux_in;           // optional
    uint32_t M = 1;
    uint32_t out_stride = 0;
    uint32_t col_offset = 0;
    uint32_t num_splits = 8;
    bool out_is_f32 = false;
    NcLinearEpilogue epilogue = NcLinearEpilogue::None;
};

// Descriptor for Native OCP MXFP4 Shortcut Latent MoE (Decode M=1..4 sparse + Prefill M>=8 grouped NAX!)
struct NcMxfp4MoeDesc {
    NcBufferSlice latent_in;        // [M, 768] BF16
    NcBufferSlice w1_q;             // [E, 4096, 384] uint8 (MXFP4_G32)
    NcBufferSlice w1_s;             // [E, 4096, 24]  uint8 (E8M0)
    NcBufferSlice w2_q;             // [E, 4096, 384] uint8 (MXFP4_G32_T)
    NcBufferSlice w2_s;             // [E, 128, 768]  uint8 (E8M0)
    NcBufferSlice topk_ids;         // [M, top_k] int32
    NcBufferSlice topk_weights;     // [M, top_k] FP32
    NcBufferSlice latent_out;       // [M, 768] BF16 (or FP32 if out_is_f32)

    // Decode (M = 1..4) compaction + optional expert-parallel partials scratch
    NcBufferSlice nz_idx;           // [M * top_k * expert_hidden] uint32
    NcBufferSlice nz_val;           // [M * top_k * expert_hidden] float
    NcBufferSlice nnz_buf;          // [M * top_k] uint32 (must be zeroed before w1, e.g. by router!)
    NcBufferSlice decode_partials;  // optional [M * top_k * latent_dim] FP32 (if valid -> 60-TG 2-stage, else 0-scratch!)
    NcBufferSlice dense_h_debug;    // optional [M * top_k * expert_hidden] BF16

    // Prefill (M >= 5 or force_grouped_nax) bucket-sort & grouped-NAX scratch
    NcBufferSlice sorted_tok_ids;   // [M * top_k] uint32
    NcBufferSlice sorted_weights;   // [M * top_k] float
    NcBufferSlice inv_slot_map;     // [M * top_k] uint32
    NcBufferSlice tile_meta;        // [nc_moe_max_tiles(M)] uint4
    NcBufferSlice total_tiles;      // [1] uint32
    NcBufferSlice h_sorted;         // [M * top_k * expert_hidden] BF16
    NcBufferSlice y_sorted;         // [M * top_k * latent_dim] FP32

    uint32_t M = 1;
    uint32_t num_experts = kNcMoeNumExperts;
    uint32_t top_k = kNcMoeTopK;
    uint32_t latent_dim = kNcMoeLatentDim;
    uint32_t expert_hidden = kNcMoeExpertHidden;
    float clamp_scale = kNcClampScale;
    uint32_t w2_num_splits = 0; // 0 = auto (4 inside nz_idx); 8 = 240-TG high-MLP in decode_partials
    bool out_is_f32 = false;
    bool force_grouped_nax = false;
    bool force_decode_sparse = false;
};

// Descriptor for Head-Major H=3 Householder GDP (Decode M=1..4 + Verify Ring, Prefill Seq & WY-NAX)
struct NcGdpDesc {
    NcBufferSlice wqkv_gate;        // [M_total, wqkv_stride] BF16 (Q|K|V|Gate)
    NcBufferSlice decay_beta;       // [M_total, decay_beta_stride] BF16 ([decay(24)|beta(72)])
    NcBufferSlice conv_w;           // [16896, 4] BF16
    NcBufferSlice a_log;            // [24] FP32
    NcBufferSlice dt_bias;          // [24] FP32
    NcBufferSlice o_norm_w;         // [1536] BF16

    NcBufferSlice conv_in;          // [pool, 16896, 3] BF16
    NcBufferSlice conv_out;         // [pool, 16896, 3] BF16
    NcBufferSlice s_in;             // [pool, 24, 64, 128] FP32
    NcBufferSlice s_out;            // [pool, 24, 64, 128] FP32
    NcBufferSlice conv_act_scratch; // [M_total, 16896] BF16
    NcBufferSlice o_scratch;        // [M_total, 1536] BF16 (pre-gated-norm output)
    NcBufferSlice wy_scratch;       // >= nc_gdp_wy_scratch_bytes(M) when use_wy_prefill && M >= 16

    NcBufferSlice out_y;            // [M_total, 1536] BF16 (plain output)
    NcBufferSlice out_rht;          // optional [M_total, 1536] BF16 (when out_rht_seed != 0)

    NcBufferSlice slot_ids;         // optional [num_slots] int32
    NcBufferSlice cur_rings;        // optional [num_slots] uint32

    uint32_t M_per_slot = 1;
    uint32_t num_slots = 1;
    uint32_t ring_size = 0;
    uint64_t slot_s_stride_elems = kNcGdpStateElems;
    uint64_t slot_c_stride_elems = kNcGdpConvStateElems;
    uint32_t wqkv_stride = kNcGdpWqkvGateDim;
    uint32_t gate_col_offset = kNcGdpGateColOffset;
    uint32_t decay_beta_stride = kNcGdpDecayBetaDim;
    float rms_eps = kNcRmsNormEps;
    float l2_eps = kNcGdpL2Eps;
    float decay_lb = -1e30f;
    bool has_decay_lb = false;
    bool use_wy_prefill = true;
    bool force_prefill_path = false;
    uint32_t out_rht_seed = 0;
    bool write_plain_out = true;
};

// Descriptor for DSA Paged KV Pool (BF16 / Q8_0_G64 / TrellisKv4b)
struct NcDsaKvPoolDesc {
    NcBufferSlice kv_pool;          // [num_pages, num_kv_planes, plane_bytes]
    NcBufferSlice page_table;       // [max_slots, max_pages] int32
    NcBufferSlice trellis_lut;      // [2048] fp16 (required when kv_format == TrellisKv4b)
    uint32_t kv_plane_idx = 0;
    uint32_t num_kv_planes = 8;
    uint32_t max_pages = 0;
    NcKvFormat kv_format = NcKvFormat::Q8_0_G64;
};

// Descriptor for DSA Lightning Indexer K Write & Score + Top-K
struct NcIndexerDesc {
    NcBufferSlice idx_k_pool;       // [num_pages, num_kv_planes, 8448 B]
    NcBufferSlice page_table;       // [max_slots, max_pages] int32
    NcBufferSlice pos_table;        // [M] int32
    NcBufferSlice slot_table;       // optional [M] int32
    uint32_t kv_plane_idx = 0;
    uint32_t num_kv_planes = 8;
    uint32_t max_pages = 0;
    uint32_t fixed_slot_id = 0;
    NcIdxFormat idx_format = NcIdxFormat::Q8_0;
};

// Descriptor for DSA Sparse-MQA Attention (Dense fast-path <= 2048, Sparse top-2048 > 2048)
struct NcDsaAttnDesc {
    NcDsaKvPoolDesc kv;
    NcBufferSlice q_in;             // [M, q_stride] BF16
    NcBufferSlice attn_out;         // [M, 4096] BF16
    NcBufferSlice pos_table;        // [M] int32
    NcBufferSlice slot_table;       // optional [M] int32
    NcBufferSlice topk_indices;     // optional [M, topk_stride] int32 (required when use_sparse)
    NcBufferSlice partial_o;        // >= nc_dsa_splitkv_partial_o_bytes(M, num_splits)
    NcBufferSlice partial_ml;       // >= nc_dsa_splitkv_partial_ml_bytes(M, num_splits)

    uint32_t M = 1;
    uint32_t q_stride = kNcDsaOutDim;
    uint32_t fixed_slot_id = 0;
    uint32_t past_len = 0;          // for NAX Flash prefill (M >= 16, !use_sparse)
    uint32_t kv_len = 0;            // upper bound of valid KV tokens
    uint32_t topk = kNcDsaTopK;
    uint32_t topk_stride = kNcDsaTopK;
    uint32_t num_splits = 0;        // 0 = auto heuristic
    float attn_scale = kNcDsaAttnScale;
    uint32_t out_rht_seed = 0;
    bool use_sparse = false;
    bool force_splitkv = false;
};

// ============================================================================
// NemoChonkKernelDispatcher — Single-Concurrent-Encoder Metal 4.1 Dispatcher
// ============================================================================

class NemoChonkKernelDispatcher {
public:
    explicit NemoChonkKernelDispatcher(const MetalContext& ctx);

    // 1. Embedding, Wide-Residual, Norms & RHT-128
    void encode_embed(void* enc, NcBufferSlice token_ids, NcBufferSlice embed_w,
                      NcBufferSlice out_h, uint32_t M, uint32_t hidden = kNcHiddenSize,
                      uint32_t vocab_size = kNcVocabSize) const;

    void encode_wide_init(void* enc, NcBufferSlice embed, NcBufferSlice streams,
                          uint32_t M, uint32_t hidden = kNcHiddenSize,
                          uint32_t num_streams = kNcNumStreams) const;

    void encode_wide_write_read_rmsnorm(void* enc, const NcWideFusedDesc& desc) const;

    void encode_wide_readout_rmsnorm(void* enc, NcBufferSlice streams, NcBufferSlice read_logit,
                                     NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht,
                                     uint32_t M, uint32_t hidden = kNcHiddenSize,
                                     float eps = kNcRmsNormEps, uint32_t rht_seed = 0,
                                     bool write_plain = true) const;

    void encode_rmsnorm(void* enc, NcBufferSlice x, NcBufferSlice norm_w,
                        NcBufferSlice y_out, NcBufferSlice y_rht,
                        uint32_t M, uint32_t dim, float eps = kNcRmsNormEps,
                        uint32_t rht_seed = 0, bool write_plain = true) const;

    void encode_layernorm(void* enc, NcBufferSlice x, NcBufferSlice norm_w, NcBufferSlice norm_b,
                          NcBufferSlice y_out, NcBufferSlice y_rht,
                          uint32_t M, uint32_t dim, float eps = kNcIdxNormEps,
                          uint32_t rht_seed = 0, bool write_plain = true) const;

    void encode_rht128(void* enc, NcBufferSlice x, NcBufferSlice y,
                       uint32_t M, uint32_t K, uint32_t seed) const;

    void encode_add_bf16(void* enc, NcBufferSlice a, NcBufferSlice b,
                         NcBufferSlice dst, uint32_t M, uint32_t dim) const;

    // 2. Dense Linear Engine + ClampedReLU2 MLP + Sparse AFFINE6_G64_T_INLINE + Argmax
    void encode_linear(void* enc, const NcLinearDesc& desc) const;

    void encode_clamped_relu2_mlp(void* enc, NcBufferSlice x, NcBufferSlice y,
                                  uint32_t M, uint32_t dim, float clamp_scale = kNcClampScale) const;

    void encode_clamped_relu2_mlp_compact(void* enc, NcBufferSlice x, NcBufferSlice dense_out,
                                          NcBufferSlice active_idx, NcBufferSlice active_val,
                                          NcBufferSlice nnz_out, uint32_t M, uint32_t K,
                                          bool write_dense = false, float clamp_scale = kNcClampScale) const;

    void encode_linear_a6_inline_sparse(void* enc, const NcSparseA6InlineDesc& desc) const;

    // 96-TG Split-K Zero-Skipping AFFINE6_G64_T_INLINE (M=1..4, 0-ULP identical across M=1..4, no compaction needed!)
    void encode_linear_a6_inline_sk(void* enc, const NcLinearDesc& desc,
                                    NcBufferSlice partials_f32, uint32_t num_splits = 8) const;
    void encode_linear_a6_inline_sk_part(void* enc, const NcLinearDesc& desc,
                                         NcBufferSlice partials_f32, uint32_t num_splits = 8) const;
    void encode_linear_a6_inline_sk_reduce(void* enc, const NcLinearDesc& desc,
                                           NcBufferSlice partials_f32, uint32_t num_splits = 8) const;

    void encode_lm_head_a6_argmax_m1(void* enc, NcBufferSlice x, const LoadedTensor& lm_head_w,
                                     NcBufferSlice partials, NcBufferSlice out_id, NcBufferSlice out_val) const;
    void encode_lm_head_a6_argmax_m4(void* enc, NcBufferSlice x, const LoadedTensor& lm_head_w,
                                     NcBufferSlice partials, NcBufferSlice out_ids, NcBufferSlice out_vals,
                                     uint32_t M) const;

    void encode_argmax_f32(void* enc, NcBufferSlice logits_f32, NcBufferSlice out_ids,
                           NcBufferSlice out_vals, NcBufferSlice partials_scratch,
                           uint32_t M, uint32_t vocab_size = kNcVocabSize) const;

    // 3. Shortcut Latent MXFP4 MoE (Router + Decode Sparse + Prefill Grouped NAX)
    void encode_moe_router_topk(void* enc, NcBufferSlice shortcut_in, const LoadedTensor& gate_w,
                                NcBufferSlice router_biases, NcBufferSlice logits_scratch,
                                NcBufferSlice topk_ids, NcBufferSlice topk_weights,
                                NcBufferSlice nnz_to_zero, uint32_t M,
                                uint32_t num_experts = kNcMoeNumExperts,
                                uint32_t top_k = kNcMoeTopK,
                                float routed_scale = kNcMoeRoutedScale,
                                bool bias_in_logit = false) const;

    void encode_moe_router_topk_from_logits(void* enc, NcBufferSlice logits_f32,
                                            NcBufferSlice router_biases,
                                            NcBufferSlice topk_ids, NcBufferSlice topk_weights,
                                            NcBufferSlice nnz_to_zero, uint32_t M,
                                            uint32_t num_experts = kNcMoeNumExperts,
                                            uint32_t top_k = kNcMoeTopK,
                                            float routed_scale = kNcMoeRoutedScale,
                                            bool bias_in_logit = false) const;

    void encode_mxfp4_moe(void* enc, const NcMxfp4MoeDesc& desc) const;
    // Split-stage overlapped MoE decode (M <= 4) with fused w2_reduce + latent_norm (+RHT-128)
    void encode_mxfp4_moe_decode_w1(void* enc, const NcMxfp4MoeDesc& desc) const;
    void encode_mxfp4_moe_decode_w2_part(void* enc, const NcMxfp4MoeDesc& desc) const;
    void encode_mxfp4_moe_decode_reduce_norm(void* enc, const NcMxfp4MoeDesc& desc,
                                             NcBufferSlice norm_w, NcBufferSlice out_y,
                                             float eps, uint32_t rht_seed) const;

    // 4. Head-Major H=3 Householder GDP
    void encode_gdp(void* enc, const NcGdpDesc& desc) const;

    void encode_gdp_conv1d_silu_decode(void* enc, const NcGdpDesc& desc) const;
    void encode_gdp_conv1d_silu_prefill(void* enc, const NcGdpDesc& desc) const;
    void encode_gdp_decode_step(void* enc, const NcGdpDesc& desc) const;
    void encode_gdp_prefill_seq(void* enc, const NcGdpDesc& desc) const;
    void encode_gdp_prefill_wy_nax(void* enc, const NcGdpDesc& desc) const;
    void encode_gdp_gated_rmsnorm(void* enc, NcBufferSlice o_in, NcBufferSlice gate_in,
                                  NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht,
                                  uint32_t M, uint32_t gate_stride = kNcGdpWqkvGateDim,
                                  uint32_t gate_col_offset = kNcGdpGateColOffset,
                                  float eps = kNcRmsNormEps, uint32_t rht_seed = 0,
                                  bool write_plain = true) const;

    // 5. DSA Lightning Indexer + Sparse-MQA (BF16 / Q8_0_G64 / TrellisKv4b)
    void encode_indexer_k_write(void* enc, const NcIndexerDesc& idx,
                                NcBufferSlice k_raw, NcBufferSlice k_norm_w, NcBufferSlice k_norm_b,
                                uint32_t M, uint32_t in_stride = kNcIdxHeadDim,
                                float norm_eps = kNcIdxNormEps) const;

    void encode_indexer_score_topk(void* enc, const NcIndexerDesc& idx,
                                   NcBufferSlice q_idx, NcBufferSlice w_idx,
                                   NcBufferSlice scores_scratch, NcBufferSlice topk_indices,
                                   NcBufferSlice state_scratch, NcBufferSlice hist_scratch,
                                   uint32_t M, uint32_t max_kv_len, uint32_t topk = kNcDsaTopK,
                                   uint32_t q_stride = kNcIdxNumHeads * kNcIdxHeadDim,
                                   uint32_t w_stride = kNcIdxNumHeads,
                                   float weights_scale = kNcIdxWeightsScale,
                                   bool force_multitg_topk = false) const;

    void encode_dsa_kv_write(void* enc, const NcDsaKvPoolDesc& kv,
                             NcBufferSlice k_in, NcBufferSlice v_in,
                             NcBufferSlice pos_table, NcBufferSlice slot_table,
                             uint32_t M, uint32_t k_stride = kNcDsaHeadDim,
                             uint32_t v_stride = kNcDsaHeadDim,
                             uint32_t fixed_slot_id = 0) const;

    void encode_dsa_attn(void* enc, const NcDsaAttnDesc& desc) const;

    // 6. MTP & Pixtral 30L Vision
    void encode_mtp_concat_norm(void* enc, NcBufferSlice e_in, NcBufferSlice h_in,
                                NcBufferSlice norm_e_w, NcBufferSlice norm_h_w,
                                NcBufferSlice out_cat, NcBufferSlice out_rht,
                                uint32_t M, uint32_t dim = kNcHiddenSize,
                                float eps = kNcRmsNormEps, uint32_t rht_seed = 0,
                                bool write_plain = true) const;

    void encode_pixtral_patch_im2col(void* enc, NcBufferSlice img_chw, NcBufferSlice patches_out,
                                     uint32_t H, uint32_t W, uint32_t patch_size = kNcVisPatchSize) const;

    void encode_pixtral_rope2d(void* enc, NcBufferSlice q_in, NcBufferSlice k_in, NcBufferSlice v_in,
                               NcBufferSlice rows_tbl, NcBufferSlice cols_tbl,
                               NcBufferSlice q_out, NcBufferSlice k_out, NcBufferSlice v_out,
                               uint32_t S, uint32_t gh, uint32_t gw,
                               uint32_t num_heads = kNcVisNumHeads, uint32_t head_dim = kNcVisHeadDim,
                               float theta = kNcVisRopeTheta, uint32_t in_stride = 0u) const;

    void encode_pixtral_attn(void* enc, NcBufferSlice q, NcBufferSlice k, NcBufferSlice v,
                             NcBufferSlice cu_seqlens, NcBufferSlice out,
                             uint32_t total_S, uint32_t max_seg_len, uint32_t num_segments,
                             uint32_t num_heads = kNcVisNumHeads, uint32_t head_dim = kNcVisHeadDim,
                             float scale = kNcVisAttnScale) const;

    void encode_pixtral_swiglu(void* enc, NcBufferSlice gate, NcBufferSlice up,
                               NcBufferSlice out, uint32_t S, uint32_t dim = kNcVisIntermSize,
                               uint32_t in_stride = 0u) const;

    void encode_pixtral_patch_merger_gather(void* enc, NcBufferSlice feats, NcBufferSlice merged_out,
                                            uint32_t gh, uint32_t gw,
                                            uint32_t D = kNcVisHiddenSize,
                                            uint32_t merge_size = kNcVisMergeSize) const;

    void encode_pixtral_gelu_tanh(void* enc, NcBufferSlice x, NcBufferSlice y,
                                  uint32_t S, uint32_t dim) const;

#ifdef __OBJC__
    // Direct id<MTLComputeCommandEncoder> overloads
    void encode_embed(id<MTLComputeCommandEncoder> enc, NcBufferSlice token_ids, NcBufferSlice embed_w,
                      NcBufferSlice out_h, uint32_t M, uint32_t hidden = kNcHiddenSize,
                      uint32_t vocab_size = kNcVocabSize) const {
        encode_embed((__bridge void*)enc, token_ids, embed_w, out_h, M, hidden, vocab_size);
    }
    void encode_wide_init(id<MTLComputeCommandEncoder> enc, NcBufferSlice embed, NcBufferSlice streams,
                          uint32_t M, uint32_t hidden = kNcHiddenSize, uint32_t num_streams = kNcNumStreams) const {
        encode_wide_init((__bridge void*)enc, embed, streams, M, hidden, num_streams);
    }
    void encode_wide_write_read_rmsnorm(id<MTLComputeCommandEncoder> enc, const NcWideFusedDesc& desc) const {
        encode_wide_write_read_rmsnorm((__bridge void*)enc, desc);
    }
    void encode_wide_readout_rmsnorm(id<MTLComputeCommandEncoder> enc, NcBufferSlice streams, NcBufferSlice read_logit,
                                     NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht,
                                     uint32_t M, uint32_t hidden = kNcHiddenSize, float eps = kNcRmsNormEps,
                                     uint32_t rht_seed = 0, bool write_plain = true) const {
        encode_wide_readout_rmsnorm((__bridge void*)enc, streams, read_logit, norm_w, out_y, out_rht, M, hidden, eps, rht_seed, write_plain);
    }
    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice norm_w,
                        NcBufferSlice y_out, NcBufferSlice y_rht, uint32_t M, uint32_t dim,
                        float eps = kNcRmsNormEps, uint32_t rht_seed = 0, bool write_plain = true) const {
        encode_rmsnorm((__bridge void*)enc, x, norm_w, y_out, y_rht, M, dim, eps, rht_seed, write_plain);
    }
    void encode_layernorm(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice norm_w, NcBufferSlice norm_b,
                          NcBufferSlice y_out, NcBufferSlice y_rht, uint32_t M, uint32_t dim,
                          float eps = kNcIdxNormEps, uint32_t rht_seed = 0, bool write_plain = true) const {
        encode_layernorm((__bridge void*)enc, x, norm_w, norm_b, y_out, y_rht, M, dim, eps, rht_seed, write_plain);
    }
    void encode_rht128(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice y,
                       uint32_t M, uint32_t K, uint32_t seed) const {
        encode_rht128((__bridge void*)enc, x, y, M, K, seed);
    }
    void encode_add_bf16(id<MTLComputeCommandEncoder> enc, NcBufferSlice a, NcBufferSlice b,
                         NcBufferSlice dst, uint32_t M, uint32_t dim) const {
        encode_add_bf16((__bridge void*)enc, a, b, dst, M, dim);
    }
    void encode_linear(id<MTLComputeCommandEncoder> enc, const NcLinearDesc& desc) const {
        encode_linear((__bridge void*)enc, desc);
    }
    void encode_clamped_relu2_mlp(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice y,
                                  uint32_t M, uint32_t dim, float clamp_scale = kNcClampScale) const {
        encode_clamped_relu2_mlp((__bridge void*)enc, x, y, M, dim, clamp_scale);
    }
    void encode_clamped_relu2_mlp_compact(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice dense_out,
                                          NcBufferSlice active_idx, NcBufferSlice active_val, NcBufferSlice nnz_out,
                                          uint32_t M, uint32_t K, bool write_dense = false, float clamp_scale = kNcClampScale) const {
        encode_clamped_relu2_mlp_compact((__bridge void*)enc, x, dense_out, active_idx, active_val, nnz_out, M, K, write_dense, clamp_scale);
    }
    void encode_linear_a6_inline_sparse(id<MTLComputeCommandEncoder> enc, const NcSparseA6InlineDesc& desc) const {
        encode_linear_a6_inline_sparse((__bridge void*)enc, desc);
    }
    void encode_linear_a6_inline_sk(id<MTLComputeCommandEncoder> enc, const NcLinearDesc& desc,
                                    NcBufferSlice partials_f32, uint32_t num_splits = 8) const {
        encode_linear_a6_inline_sk((__bridge void*)enc, desc, partials_f32, num_splits);
    }
    void encode_linear_a6_inline_sk_part(id<MTLComputeCommandEncoder> enc, const NcLinearDesc& desc,
                                         NcBufferSlice partials_f32, uint32_t num_splits = 8) const {
        encode_linear_a6_inline_sk_part((__bridge void*)enc, desc, partials_f32, num_splits);
    }
    void encode_linear_a6_inline_sk_reduce(id<MTLComputeCommandEncoder> enc, const NcLinearDesc& desc,
                                           NcBufferSlice partials_f32, uint32_t num_splits = 8) const {
        encode_linear_a6_inline_sk_reduce((__bridge void*)enc, desc, partials_f32, num_splits);
    }
    void encode_lm_head_a6_argmax_m1(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, const LoadedTensor& lm_head_w,
                                     NcBufferSlice partials, NcBufferSlice out_id, NcBufferSlice out_val) const {
        encode_lm_head_a6_argmax_m1((__bridge void*)enc, x, lm_head_w, partials, out_id, out_val);
    }
    void encode_lm_head_a6_argmax_m4(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, const LoadedTensor& lm_head_w,
                                     NcBufferSlice partials, NcBufferSlice out_ids, NcBufferSlice out_vals,
                                     uint32_t M) const {
        encode_lm_head_a6_argmax_m4((__bridge void*)enc, x, lm_head_w, partials, out_ids, out_vals, M);
    }
    void encode_argmax_f32(id<MTLComputeCommandEncoder> enc, NcBufferSlice logits_f32, NcBufferSlice out_ids,
                           NcBufferSlice out_vals, NcBufferSlice partials_scratch, uint32_t M,
                           uint32_t vocab_size = kNcVocabSize) const {
        encode_argmax_f32((__bridge void*)enc, logits_f32, out_ids, out_vals, partials_scratch, M, vocab_size);
    }
    void encode_moe_router_topk(id<MTLComputeCommandEncoder> enc, NcBufferSlice shortcut_in, const LoadedTensor& gate_w,
                                NcBufferSlice router_biases, NcBufferSlice logits_scratch, NcBufferSlice topk_ids,
                                NcBufferSlice topk_weights, NcBufferSlice nnz_to_zero, uint32_t M,
                                uint32_t num_experts = kNcMoeNumExperts, uint32_t top_k = kNcMoeTopK,
                                float routed_scale = kNcMoeRoutedScale, bool bias_in_logit = false) const {
        encode_moe_router_topk((__bridge void*)enc, shortcut_in, gate_w, router_biases, logits_scratch,
                               topk_ids, topk_weights, nnz_to_zero, M, num_experts, top_k, routed_scale, bias_in_logit);
    }
    void encode_moe_router_topk_from_logits(id<MTLComputeCommandEncoder> enc, NcBufferSlice logits_f32,
                                            NcBufferSlice router_biases, NcBufferSlice topk_ids,
                                            NcBufferSlice topk_weights, NcBufferSlice nnz_to_zero, uint32_t M,
                                            uint32_t num_experts = kNcMoeNumExperts, uint32_t top_k = kNcMoeTopK,
                                            float routed_scale = kNcMoeRoutedScale, bool bias_in_logit = false) const {
        encode_moe_router_topk_from_logits((__bridge void*)enc, logits_f32, router_biases, topk_ids,
                                           topk_weights, nnz_to_zero, M, num_experts, top_k, routed_scale, bias_in_logit);
    }
    void encode_mxfp4_moe(id<MTLComputeCommandEncoder> enc, const NcMxfp4MoeDesc& desc) const {
        encode_mxfp4_moe((__bridge void*)enc, desc);
    }
    void encode_mxfp4_moe_decode_w1(id<MTLComputeCommandEncoder> enc, const NcMxfp4MoeDesc& desc) const {
        encode_mxfp4_moe_decode_w1((__bridge void*)enc, desc);
    }
    void encode_mxfp4_moe_decode_w2_part(id<MTLComputeCommandEncoder> enc, const NcMxfp4MoeDesc& desc) const {
        encode_mxfp4_moe_decode_w2_part((__bridge void*)enc, desc);
    }
    void encode_mxfp4_moe_decode_reduce_norm(id<MTLComputeCommandEncoder> enc, const NcMxfp4MoeDesc& desc,
                                             NcBufferSlice norm_w, NcBufferSlice out_y,
                                             float eps, uint32_t rht_seed) const {
        encode_mxfp4_moe_decode_reduce_norm((__bridge void*)enc, desc, norm_w, out_y, eps, rht_seed);
    }
    void encode_gdp(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp((__bridge void*)enc, desc);
    }
    void encode_gdp_conv1d_silu_decode(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp_conv1d_silu_decode((__bridge void*)enc, desc);
    }
    void encode_gdp_conv1d_silu_prefill(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp_conv1d_silu_prefill((__bridge void*)enc, desc);
    }
    void encode_gdp_decode_step(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp_decode_step((__bridge void*)enc, desc);
    }
    void encode_gdp_prefill_seq(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp_prefill_seq((__bridge void*)enc, desc);
    }
    void encode_gdp_prefill_wy_nax(id<MTLComputeCommandEncoder> enc, const NcGdpDesc& desc) const {
        encode_gdp_prefill_wy_nax((__bridge void*)enc, desc);
    }
    void encode_gdp_gated_rmsnorm(id<MTLComputeCommandEncoder> enc, NcBufferSlice o_in, NcBufferSlice gate_in,
                                  NcBufferSlice norm_w, NcBufferSlice out_y, NcBufferSlice out_rht, uint32_t M,
                                  uint32_t gate_stride = kNcGdpWqkvGateDim, uint32_t gate_col_offset = kNcGdpGateColOffset,
                                  float eps = kNcRmsNormEps, uint32_t rht_seed = 0, bool write_plain = true) const {
        encode_gdp_gated_rmsnorm((__bridge void*)enc, o_in, gate_in, norm_w, out_y, out_rht, M,
                                 gate_stride, gate_col_offset, eps, rht_seed, write_plain);
    }
    void encode_indexer_k_write(id<MTLComputeCommandEncoder> enc, const NcIndexerDesc& idx,
                                NcBufferSlice k_raw, NcBufferSlice k_norm_w, NcBufferSlice k_norm_b,
                                uint32_t M, uint32_t in_stride = kNcIdxHeadDim, float norm_eps = kNcIdxNormEps) const {
        encode_indexer_k_write((__bridge void*)enc, idx, k_raw, k_norm_w, k_norm_b, M, in_stride, norm_eps);
    }
    void encode_indexer_score_topk(id<MTLComputeCommandEncoder> enc, const NcIndexerDesc& idx,
                                   NcBufferSlice q_idx, NcBufferSlice w_idx, NcBufferSlice scores_scratch,
                                   NcBufferSlice topk_indices, NcBufferSlice state_scratch, NcBufferSlice hist_scratch,
                                   uint32_t M, uint32_t max_kv_len, uint32_t topk = kNcDsaTopK,
                                   uint32_t q_stride = kNcIdxNumHeads * kNcIdxHeadDim, uint32_t w_stride = kNcIdxNumHeads,
                                   float weights_scale = kNcIdxWeightsScale, bool force_multitg_topk = false) const {
        encode_indexer_score_topk((__bridge void*)enc, idx, q_idx, w_idx, scores_scratch, topk_indices,
                                  state_scratch, hist_scratch, M, max_kv_len, topk, q_stride, w_stride,
                                  weights_scale, force_multitg_topk);
    }
    void encode_dsa_kv_write(id<MTLComputeCommandEncoder> enc, const NcDsaKvPoolDesc& kv,
                             NcBufferSlice k_in, NcBufferSlice v_in, NcBufferSlice pos_table,
                             NcBufferSlice slot_table, uint32_t M, uint32_t k_stride = kNcDsaHeadDim,
                             uint32_t v_stride = kNcDsaHeadDim, uint32_t fixed_slot_id = 0) const {
        encode_dsa_kv_write((__bridge void*)enc, kv, k_in, v_in, pos_table, slot_table, M, k_stride, v_stride, fixed_slot_id);
    }
    void encode_dsa_attn(id<MTLComputeCommandEncoder> enc, const NcDsaAttnDesc& desc) const {
        encode_dsa_attn((__bridge void*)enc, desc);
    }
    void encode_mtp_concat_norm(id<MTLComputeCommandEncoder> enc, NcBufferSlice e_in, NcBufferSlice h_in,
                                NcBufferSlice norm_e_w, NcBufferSlice norm_h_w, NcBufferSlice out_cat,
                                NcBufferSlice out_rht, uint32_t M, uint32_t dim = kNcHiddenSize,
                                float eps = kNcRmsNormEps, uint32_t rht_seed = 0, bool write_plain = true) const {
        encode_mtp_concat_norm((__bridge void*)enc, e_in, h_in, norm_e_w, norm_h_w, out_cat, out_rht, M, dim, eps, rht_seed, write_plain);
    }
    void encode_pixtral_patch_im2col(id<MTLComputeCommandEncoder> enc, NcBufferSlice img_chw, NcBufferSlice patches_out,
                                     uint32_t H, uint32_t W, uint32_t patch_size = kNcVisPatchSize) const {
        encode_pixtral_patch_im2col((__bridge void*)enc, img_chw, patches_out, H, W, patch_size);
    }
    void encode_pixtral_rope2d(id<MTLComputeCommandEncoder> enc, NcBufferSlice q_in, NcBufferSlice k_in, NcBufferSlice v_in,
                               NcBufferSlice rows_tbl, NcBufferSlice cols_tbl, NcBufferSlice q_out,
                               NcBufferSlice k_out, NcBufferSlice v_out, uint32_t S, uint32_t gh, uint32_t gw,
                               uint32_t num_heads = kNcVisNumHeads, uint32_t head_dim = kNcVisHeadDim,
                               float theta = kNcVisRopeTheta, uint32_t in_stride = 0u) const {
        encode_pixtral_rope2d((__bridge void*)enc, q_in, k_in, v_in, rows_tbl, cols_tbl, q_out, k_out, v_out, S, gh, gw, num_heads, head_dim, theta, in_stride);
    }
    void encode_pixtral_attn(id<MTLComputeCommandEncoder> enc, NcBufferSlice q, NcBufferSlice k, NcBufferSlice v,
                             NcBufferSlice cu_seqlens, NcBufferSlice out, uint32_t total_S, uint32_t max_seg_len,
                             uint32_t num_segments, uint32_t num_heads = kNcVisNumHeads,
                             uint32_t head_dim = kNcVisHeadDim, float scale = kNcVisAttnScale) const {
        encode_pixtral_attn((__bridge void*)enc, q, k, v, cu_seqlens, out, total_S, max_seg_len, num_segments, num_heads, head_dim, scale);
    }
    void encode_pixtral_swiglu(id<MTLComputeCommandEncoder> enc, NcBufferSlice gate, NcBufferSlice up,
                               NcBufferSlice out, uint32_t S, uint32_t dim = kNcVisIntermSize,
                               uint32_t in_stride = 0u) const {
        encode_pixtral_swiglu((__bridge void*)enc, gate, up, out, S, dim, in_stride);
    }
    void encode_pixtral_patch_merger_gather(id<MTLComputeCommandEncoder> enc, NcBufferSlice feats, NcBufferSlice merged_out,
                                            uint32_t gh, uint32_t gw, uint32_t D = kNcVisHiddenSize,
                                            uint32_t merge_size = kNcVisMergeSize) const {
        encode_pixtral_patch_merger_gather((__bridge void*)enc, feats, merged_out, gh, gw, D, merge_size);
    }
    void encode_pixtral_gelu_tanh(id<MTLComputeCommandEncoder> enc, NcBufferSlice x, NcBufferSlice y,
                                  uint32_t S, uint32_t dim) const {
        encode_pixtral_gelu_tanh((__bridge void*)enc, x, y, S, dim);
    }
#endif

private:
    const MetalContext& ctx_;

    struct PsoTable {
        void* embed_bf16 = nullptr;
        void* wide_init = nullptr;
        void* wide_write_read_rmsnorm = nullptr;
        void* wide_readout_rmsnorm = nullptr;
        void* rmsnorm = nullptr;
        void* layernorm = nullptr;
        void* rht128_transform = nullptr;
        void* add_bf16 = nullptr;

        void* linear_bf16_gemv_m1 = nullptr;
        void* linear_bf16_gemv_sk_m1 = nullptr;
        void* linear_bf16_gemv_m4 = nullptr;
        void* linear_bf16_nax_m32 = nullptr;
        void* linear_bf16_nax_m64 = nullptr;

        void* linear_lm5_gemv_m1 = nullptr;
        void* linear_lm5_gemv_nr1_m1 = nullptr;
        void* linear_lm5_gemv_sk_m1 = nullptr;
        void* linear_lm5_gemv_m4 = nullptr;
        void* linear_lm5_nax_m32 = nullptr;
        void* linear_lm5_nax_m64 = nullptr;

        void* linear_a6_gemv_m1 = nullptr;
        void* lm_head_a6_argmax_stage1_m1 = nullptr;
        void* lm_head_a6_argmax_stage1_m4 = nullptr;
        void* linear_a6_gemv_sk_m1 = nullptr;
        void* linear_a6_gemv_m4 = nullptr;
        void* linear_a6_nax_m32 = nullptr;
        void* linear_a6_nax_m64 = nullptr;

        void* linear_a8_gemv_m1 = nullptr;
        void* linear_a8_gemv_m4 = nullptr;
        void* linear_a8_nax_m32 = nullptr;

        void* linear_a4_gemv_m1 = nullptr;
        void* linear_a4_nax_m32 = nullptr;

        void* clamped_relu2_mlp_bf16 = nullptr;
        void* clamped_relu2_mlp_compact = nullptr;
        void* linear_a6_inline_sparse_m1 = nullptr;
        void* linear_a6_inline_sparse_m4_part = nullptr;
        void* linear_a6_inline_sparse_m4_reduce = nullptr;
        void* linear_a6_inline_sk_m4_part = nullptr;
        void* linear_a6_inline_gemv_m4 = nullptr;
        void* linear_a6_inline_nax_m32 = nullptr;
        void* linear_a6_inline_nax_m64 = nullptr;

        void* argmax_f32_stage1 = nullptr;
        void* argmax_f32_stage2 = nullptr;
        void* argmax_f32 = nullptr;

        void* moe_router_topk_from_logits = nullptr;
        void* mxfp4_w1_clamped_relu2_compact = nullptr;
        void* mxfp4_w2_t_sparse_part = nullptr;
        void* mxfp4_w2_t_sparse_reduce = nullptr;
        void* mxfp4_w2_t_reduce_rmsnorm = nullptr;
        void* mxfp4_w2_t_sparse_accum = nullptr;
        void* moe_bucket_sort = nullptr;
        void* mxfp4_w1_grouped_nax = nullptr;
        void* mxfp4_w2_t_grouped_nax = nullptr;
        void* moe_scatter_accum = nullptr;
        void* mxfp4_linear_nax = nullptr;
        void* mxfp4_t_linear_nax = nullptr;

        void* gdp_conv1d_silu_decode = nullptr;
        void* gdp_conv1d_silu_prefill = nullptr;
        void* gdp_decode_step = nullptr;
        void* gdp_prefill_seq = nullptr;
        void* gdp_wy_prep_gram = nullptr;
        void* gdp_prefill_wy_nax = nullptr;
        void* gdp_gated_rmsnorm = nullptr;

        void* indexer_k_write = nullptr;
        void* indexer_score_pages = nullptr;
        void* indexer_topk_1tg = nullptr;
        void* indexer_topk_init = nullptr;
        void* indexer_topk_hist = nullptr;
        void* indexer_topk_scan = nullptr;
        void* indexer_topk_collect = nullptr;

        void* dsa_kv_write_bf16 = nullptr;
        void* dsa_kv_write_q8 = nullptr;
        void* dsa_kv_write_trellis4b_small = nullptr;
        void* dsa_kv_write_trellis4b = nullptr;
        void* dsa_sparse_mqa_decode_bf16 = nullptr;
        void* dsa_sparse_mqa_decode_q8 = nullptr;
        void* dsa_sparse_mqa_decode_trellis4b = nullptr;
        void* dsa_splitkv_reduce = nullptr;
        void* dsa_splitkv_reduce_trellis4b = nullptr;
        void* dsa_flash_prefill_bf16 = nullptr;
        void* dsa_flash_prefill_q8 = nullptr;

        void* mtp_concat_norm = nullptr;
        void* pixtral_patch_im2col = nullptr;
        void* pixtral_rope2d = nullptr;
        void* pixtral_attn = nullptr;
        void* pixtral_swiglu = nullptr;
        void* pixtral_patch_merger_gather = nullptr;
        void* pixtral_gelu_tanh = nullptr;
    } pso_;
};

} // namespace hm
