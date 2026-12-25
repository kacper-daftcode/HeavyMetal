#pragma once

#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace hm {

// ============================================================================
// HeavyMetal Engine 7 — NVIDIA Dory 2.0 4B (`Dory2ForCausalLM`) Kernel Contract
// ============================================================================

inline constexpr uint32_t kDoryHiddenSize         = 3072u;
inline constexpr uint32_t kDoryMlpIntermediate    = 12288u;
inline constexpr uint32_t kDoryVocabSize          = 131072u;
inline constexpr uint32_t kDoryAdapterRank        = 256u;
inline constexpr float    kDoryRmsNormEps         = 1e-5f;
inline constexpr float    kDoryGdpL2Eps           = 1e-6f;
inline constexpr float    kDoryGqaAttnScale       = 0.08838834764831843f; // 1 / sqrt(128)

// Gated DeltaProduct (GDP, 23 physical layers) dimensions
inline constexpr uint32_t kDoryGdpNumVHeads       = 96u;
inline constexpr uint32_t kDoryGdpVHeadDim        = 32u;
inline constexpr uint32_t kDoryGdpNumKHeads       = 8u;
inline constexpr uint32_t kDoryGdpKHeadDim        = 64u;
inline constexpr uint32_t kDoryGdpNumHouseholder  = 3u;
inline constexpr uint32_t kDoryGdpConvK           = 4u;
inline constexpr uint32_t kDoryGdpConvDim         = 11264u; // [V(9216) | K(1536) | Q(512)]
inline constexpr uint32_t kDoryGdpVkqzDim         = 14336u; // [V(9216) | K(1536) | Q(512) | Z(3072)]
inline constexpr uint32_t kDoryGdpVColOffset      = 0u;
inline constexpr uint32_t kDoryGdpKqzColOffset    = 9216u;
inline constexpr uint32_t kDoryGdpAbDim           = 384u;   // [A(96) | B(288)]
inline constexpr uint32_t kDoryGdpNumGroups       = 8u;
inline constexpr uint32_t kDoryGdpGroupNormSize   = 384u;
inline constexpr uint64_t kDoryGdpStateElems      = 96ULL * 32ULL * 64ULL;       // 196,608 FP32
inline constexpr uint64_t kDoryGdpStateBytes      = kDoryGdpStateElems * 4ULL;   // 786,432 B
inline constexpr uint64_t kDoryGdpConvStateElems  = 11264ULL * 3ULL;             //  33,792 BF16
inline constexpr uint64_t kDoryGdpConvStateBytes  = kDoryGdpConvStateElems * 2ULL; // 67,584 B

// Full Attention NoPE GQA (6 physical layers: 5, 12, 19, 26, 33, 42) dimensions
inline constexpr uint32_t kDoryGqaNumQHeads       = 24u;
inline constexpr uint32_t kDoryGqaNumKvHeads      = 8u;
inline constexpr uint32_t kDoryGqaHeadDim         = 128u;
inline constexpr uint32_t kDoryGqaQkvDim          = 5120u; // [Q(3072) | K(1024) | V(1024)]
inline constexpr uint32_t kDoryGqaKColOffset      = 3072u;
inline constexpr uint32_t kDoryGqaVColOffset      = 4096u;
inline constexpr uint32_t kDoryKvPageTokens       = 64u;
inline constexpr uint64_t kDoryKvBf16PlaneBytes   = 262144ULL; // [2, 8, 64, 128] BF16
inline constexpr uint64_t kDoryKvQ8PlaneBytes     = 135168ULL; // [2, 8, 64, 128] int8 + [2, 8, 64, 2] half
inline constexpr uint64_t kDoryKvQ8ScaleOffset    = 131072ULL; // byte offset of half scales inside Q8 plane slab

enum class DoryKvQuant : uint8_t {
    BF16     = 0,
    Q8_0_G64 = 1,
};

enum class DoryLinearEpilogue : uint8_t {
    None           = 0,
    Relu2          = 1, // mlp.up_proj: bf16(max(bf16(sum), 0)^2)
    BiasAdd        = 2, // sum + epi_vec[row] (e.g. state_update.proj)
    ResAdd         = 3, // aux_in + bf16(sum) (input layers / adapter_up)
    GateResAdd     = 4, // aux_in + bf16(epi_vec[row] * bf16(sum)) (conditioned layers)
    AdapterGateMul = 5, // bf16(epi_vec[row] * bf16(sum)) (adapter.down_proj)
};

// Precomputed LUT slot index helpers
inline constexpr uint32_t dory_rec_lut_slot(uint32_t num_loops, uint32_t loop_idx) noexcept {
    return (num_loops * (num_loops - 1u)) / 2u + loop_idx;
}

inline constexpr uint32_t dory_out_lut_slot(uint32_t num_loops) noexcept {
    return num_loops - 1u;
}

// Exact byte-size helpers for scratch & KV pool allocation
inline constexpr uint64_t dory_kv_page_bytes(uint32_t num_kv_planes, DoryKvQuant kv_quant) noexcept {
    const uint64_t plane_b = (kv_quant == DoryKvQuant::Q8_0_G64)
        ? kDoryKvQ8PlaneBytes
        : kDoryKvBf16PlaneBytes;
    return uint64_t(num_kv_planes) * plane_b;
}

inline constexpr uint64_t dory_gdp_wy_scratch_bytes(uint32_t M) noexcept {
    const uint64_t nc = (uint64_t(M) + 15ULL) / 16ULL;
    // Q_norm [nc,8,16,64] bf16 + K_norm [nc,8,48,64] bf16 + G_kk [nc,8,48,48] f32 + G_qk [nc,8,16,48] f32
    const uint64_t q_b  = align_up(nc * 8ULL * 16ULL * 64ULL * 2ULL, 256ULL);
    const uint64_t k_b  = align_up(nc * 8ULL * 48ULL * 64ULL * 2ULL, 256ULL);
    const uint64_t kk_b = align_up(nc * 8ULL * 48ULL * 48ULL * 4ULL, 256ULL);
    const uint64_t qk_b = align_up(nc * 8ULL * 16ULL * 48ULL * 4ULL, 256ULL);
    return q_b + k_b + kk_b + qk_b;
}

inline constexpr uint64_t dory_gqa_splitkv_partial_o_bytes(uint32_t total_tokens, uint32_t num_splits) noexcept {
    return uint64_t(total_tokens) * uint64_t(kDoryGqaNumQHeads) * uint64_t(num_splits) * uint64_t(kDoryGqaHeadDim) * sizeof(float);
}

inline constexpr uint64_t dory_gqa_splitkv_partial_ml_bytes(uint32_t total_tokens, uint32_t num_splits) noexcept {
    return uint64_t(total_tokens) * uint64_t(kDoryGqaNumQHeads) * uint64_t(num_splits) * 2ULL * sizeof(float);
}

inline constexpr uint64_t dory_argmax_partials_bytes(uint32_t M, uint32_t num_tgs_x = 128u) noexcept {
    return uint64_t(M) * uint64_t(num_tgs_x) * 8ULL; // sizeof(DoryArgmaxPair) = 8 B
}

inline constexpr uint64_t dory_sparse_inline_partials_bytes(
    uint32_t N = kDoryHiddenSize,
    uint32_t num_splits = 8u
) noexcept {
    return uint64_t(num_splits) * 4ULL * uint64_t(N) * sizeof(float);
}

// ============================================================================
// Typed Buffer View & Validated Dispatch Descriptors
// ============================================================================

struct DoryBufferSlice {
    void* buf = nullptr; // opaque bridged id<MTLBuffer>
    uint64_t offset = 0;

    bool valid() const noexcept { return buf != nullptr; }

    DoryBufferSlice subslice(uint64_t delta_bytes) const noexcept {
        return DoryBufferSlice{buf, offset + delta_bytes};
    }

    static DoryBufferSlice from_tensor(const LoadedTensor& t, uint64_t extra_bytes = 0) noexcept {
        return DoryBufferSlice{t.mtl_buffer_raw, t.data_offset + extra_bytes};
    }

#ifdef __OBJC__
    static DoryBufferSlice from(id<MTLBuffer> b, uint64_t off = 0) noexcept {
        return DoryBufferSlice{(__bridge void*)b, off};
    }
#endif
};

// Validated descriptor for BF16 / AFFINE8_G64 / AFFINE6_G64 / AFFINE4_G64 / RHT128_LM5_G128 / AFFINE6_G64_T_INLINE linear projections
struct DoryLinearDesc {
    DoryBufferSlice x;                              // [M, K] BF16
    const LoadedTensor* weight = nullptr;           // [N, K] BF16 | AFFINE8/6/4_G64 | RHT128_LM5_G128 | AFFINE6_G64_T_INLINE
    DoryBufferSlice y;                              // [M, out_stride] BF16 (or FP32 when out_is_f32)
    uint32_t M = 0;
    uint32_t out_stride = 0;                        // 0 -> col_offset + N
    uint32_t col_offset = 0;                        // Column offset in y (0 for v_proj, 9216 for kqz_proj)
    bool out_is_f32 = false;                        // true for FP32 logits (lm_head)
    DoryLinearEpilogue epilogue = DoryLinearEpilogue::None;
    DoryBufferSlice epi_vec;                        // [N] BF16: bias / gate / agate
    DoryBufferSlice aux_in;                         // [M, out_stride] BF16: residual / y0 (may alias y)

    void validate() const;
};

// Validated descriptor for 1D Randomized Hadamard-128 (`dory_rht128_bf16`)
struct DoryRht128Desc {
    DoryBufferSlice x;                              // [M, K] BF16
    DoryBufferSlice y;                              // [M, K] BF16 (may alias x for in-place)
    uint32_t M = 0;
    uint32_t K = 0;                                 // positive multiple of 128 (e.g. 256, 3072)
    uint32_t seed = 0;                              // non-zero deterministic RHT-128 sign seed

    void validate() const;
};

// Validated descriptor for Gated DeltaProduct (GDP) Householder-3 layer execution
struct DoryGdpDesc {
    DoryBufferSlice vkqz;                           // [M_total, 14336] BF16
    DoryBufferSlice ab;                             // [M_total, 384] BF16
    const LoadedTensor* conv_w = nullptr;           // [11264, 4] BF16
    const LoadedTensor* a_log = nullptr;            // [96] BF16
    const LoadedTensor* dt_bias = nullptr;          // [96] BF16
    const LoadedTensor* norm_w = nullptr;           // [3072] BF16 (mixer.norm.weight)

    // Strictly read-only conv_in & write-only conv_out (MUST NOT alias unless ring_size > M_per_slot!)
    DoryBufferSlice conv_in;                        // [pool, 11264, 3] BF16
    DoryBufferSlice conv_out;                       // [pool, 11264, 3] BF16
    DoryBufferSlice s_in;                           // [pool, 96, 32, 64] FP32
    DoryBufferSlice s_out;                          // [pool, 96, 32, 64] FP32 (may alias s_in when ring_size==0)

    DoryBufferSlice m_out_f32;                      // [M_total, 3072] FP32 scratch (o * silu(z))
    DoryBufferSlice gnorm_out;                      // [M_total, 3072] BF16 final grouped RMSNorm output

    // Prefill scratch (required when M_per_slot >= 5 or force_prefill_path)
    DoryBufferSlice conv_act_scratch;               // [M, 11264] BF16
    DoryBufferSlice wy_scratch;                     // >= dory_gdp_wy_scratch_bytes(M) when use_wy_prefill && M >= 16

    // Optional multi-slot / ring indexing (decode/verify)
    DoryBufferSlice slot_ids;                       // optional [num_slots] int32
    DoryBufferSlice cur_rings;                      // optional [num_slots] uint32 (required when ring_size > 0)

    uint32_t M_per_slot = 1;
    uint32_t num_slots = 1;
    uint32_t ring_size = 0;                         // 0 = flat; > M_per_slot = ring snapshots
    uint64_t slot_s_stride_elems = kDoryGdpStateElems;
    uint64_t slot_conv_stride_elems = kDoryGdpConvStateElems;
    uint32_t vkqz_stride = kDoryGdpVkqzDim;
    uint32_t ab_stride = kDoryGdpAbDim;
    float rms_eps = kDoryRmsNormEps;
    float l2_eps = kDoryGdpL2Eps;
    bool use_wy_prefill = true;                     // toggle: true = WY-NAX (M>=16), false = FP32 sequential oracle
    bool force_prefill_path = false;                // force conv1d_prefill + (seq|wy) even for M <= 4
    bool capture_ungated_o = false;                 // debug tap: also write raw ungated o [M,3072] at m_out_f32 + M*3072*4
    uint32_t out_rht_seed = 0;                      // non-zero -> fuse 0-ULP RHT-128 into grouped RMSNorm output

    void validate() const;
};

// Validated descriptor for Paged GQA KV Pool (supports BF16 & Q8_0 G64, per_loop & last_loop)
struct DoryKvPoolDesc {
    DoryBufferSlice kv_pool;                        // [num_pages, num_kv_planes, plane_bytes]
    DoryBufferSlice page_table;                     // [max_slots, max_pages] int32
    uint32_t kv_plane_idx = 0;                      // 0 .. num_kv_planes - 1
    uint32_t num_kv_planes = 6;                     // 6 (last_loop/K=1) or 3 + 3*max_loops (per_loop)
    uint32_t max_pages = 0;                         // row stride of page_table per slot
    DoryKvQuant kv_quant = DoryKvQuant::BF16;

    void validate() const;
};

// Validated descriptor for Full Attention NoPE GQA (Split-KV for M=1..15 / multi-slot; FlashAttn for M>=16)
struct DoryGqaDesc {
    DoryKvPoolDesc kv;
    DoryBufferSlice qkv;                            // [total_tokens, qkv_stride] BF16 (Q at col 0)
    uint32_t qkv_stride = kDoryGqaQkvDim;           // 5120 for fused qkv_proj, 3072 for standalone Q
    DoryBufferSlice attn_out;                       // [total_tokens, 3072] BF16

    // Token metadata (pos_table required for Split-KV; slot_table optional [total_tokens] int32)
    DoryBufferSlice pos_table;                      // [total_tokens] int32
    DoryBufferSlice slot_table;                     // optional [total_tokens] int32 (null -> fixed_slot_id)

    // Split-KV reduction scratch (required when num_splits > 1)
    DoryBufferSlice partial_o;                      // >= dory_gqa_splitkv_partial_o_bytes(total_tokens, num_splits)
    DoryBufferSlice partial_ml;                     // >= dory_gqa_splitkv_partial_ml_bytes(total_tokens, num_splits)

    uint32_t M_per_slot = 1;
    uint32_t num_slots = 1;
    uint32_t fixed_slot_id = 0;
    uint32_t past_len = 0;                          // Used for FlashAttention prefill (M >= 16)
    uint32_t max_seq_len = 0;                       // Upper bound of (q_pos + 1) across batch (for Split-KV sizing)
    uint32_t max_splits_cap = 32;                   // Cap on Split-KV splits (1..64)
    float attn_scale = kDoryGqaAttnScale;
    bool force_splitkv = false;                     // Force Split-KV even at M >= 16 (for parity tests)
    uint32_t out_rht_seed = 0;                      // non-zero -> fuse 0-ULP RHT-128 directly into attn_out!

    void validate() const;
};

// Validated descriptor for Lossless Zero-Atomic Coalesced Transposed BF16 ReLU^2-Sparse MLP down_proj (M = 1..4)
struct DorySparseDownDesc {
    DoryBufferSlice active_idx;  // [K] uint32 ascending active column indices
    DoryBufferSlice active_val;  // [K] float (M == 1) or float4 (M = 2..4)
    DoryBufferSlice nnz_buf;     // [1] uint32 non-zero count
    DoryBufferSlice w_t_bf16;    // [K, N] BF16 (lossless transposed sidecar)
    DoryBufferSlice y;           // [M, out_stride] BF16 or FP32
    DoryBufferSlice epi_vec;     // optional: bias / residual gate
    DoryBufferSlice aux_in;      // optional: residual input
    uint32_t M = 1;              // 1..4
    uint32_t N = kDoryHiddenSize;
    uint32_t K = kDoryMlpIntermediate;
    uint32_t out_stride = 0;     // 0 -> col_offset + N
    uint32_t col_offset = 0;
    bool out_is_f32 = false;
    DoryLinearEpilogue epilogue = DoryLinearEpilogue::None;

    void validate() const;
};

// Validated descriptor for Single-Buffer Inline-Scale Transposed 6-bit ReLU^2-Sparse MLP down_proj (M = 1..4)
struct DorySparseDownInlineDesc {
    DoryBufferSlice active_idx;           // [K] uint32 ascending active column indices
    DoryBufferSlice active_val;           // [K] float (M == 1) or float4 (M = 2..4)
    DoryBufferSlice nnz_buf;              // [1] uint32 non-zero count
    const LoadedTensor* weight = nullptr; // [N, K] AFFINE6_G64_T_INLINE (sb_bytes == 0)
    DoryBufferSlice partials_f32;         // [num_splits, 4, N] FP32 (required when M > 1)
    DoryBufferSlice y;                    // [M, out_stride] BF16 or FP32
    DoryBufferSlice epi_vec;              // optional: bias / residual gate
    DoryBufferSlice aux_in;               // optional: residual input
    uint32_t M = 1;                       // 1..4
    uint32_t out_stride = 0;              // 0 -> col_offset + N
    uint32_t col_offset = 0;
    uint32_t num_splits = 8;              // Split-NNZ factor for M = 2..4 (stride-4 layout)
    bool out_is_f32 = false;
    DoryLinearEpilogue epilogue = DoryLinearEpilogue::None;

    void validate() const;
};

// Validated descriptor for Per-Group-64 INT8 x INT8 -> INT32 NAX Prefill Linear (Wave 4 Opt 3)
struct DoryLinearI8Desc {
    DoryBufferSlice x_i8;                 // [M, K] symmetric int8 [-127, 127]
    DoryBufferSlice s_a;                  // [M, K/64] FP32 scales
    DoryBufferSlice sum_a;                // [M, K/64] int32 exact group sums
    const LoadedTensor* weight = nullptr; // 2D [N, K] AFFINE8_G64 or AFFINE6_G64
    DoryBufferSlice y;                    // [M, out_stride] BF16 or FP32
    DoryBufferSlice epi_vec;              // optional: bias / residual gate / adapter gate
    DoryBufferSlice aux_in;               // optional: residual input
    uint32_t M = 16;
    uint32_t out_stride = 0;              // 0 -> col_offset + N
    uint32_t col_offset = 0;
    bool out_is_f32 = false;
    DoryLinearEpilogue epilogue = DoryLinearEpilogue::None;

    void validate() const;
};

// ============================================================================
// DoryKernelDispatcher — Single-Concurrent-Encoder Metal 4.1 Host Dispatcher
//   Every encode_* method accepts an active id<MTLComputeCommandEncoder>
//   (via opaque void* for pure C++20 callers, or directly as id<MTLComputeCommandEncoder>
//   when compiled as Objective-C++).
// ============================================================================

class Dory2Engine;

class DoryKernelDispatcher {
    friend class Dory2Engine;
public:
    explicit DoryKernelDispatcher(const MetalContext& ctx);

    // 1. Embedding lookup: token_ids [M] -> out_h [M, hidden] BF16
    void encode_embed(
        void* mtl_encoder_raw,
        DoryBufferSlice token_ids,
        const LoadedTensor& embed_w,
        DoryBufferSlice out_h,
        uint32_t M
    ) const;

    // 2. RMSNorm (input layers 0..13 & final norm_f)
    void encode_rmsnorm(
        void* mtl_encoder_raw,
        DoryBufferSlice x,
        const LoadedTensor& norm_w,
        DoryBufferSlice y_out,
        uint32_t M,
        float eps = kDoryRmsNormEps
    ) const;

    // 2b. RMSNorm + FiLM conditioning (layers 14..51): y0 = scale * rmsnorm(x, w) + shift
    void encode_rmsnorm_film(
        void* mtl_encoder_raw,
        DoryBufferSlice x,
        const LoadedTensor& norm_w,
        const LoadedTensor& cond_lut,
        uint32_t slot_idx,
        DoryBufferSlice y_out,
        uint32_t M,
        float eps = kDoryRmsNormEps
    ) const;

    // 2c. Fused 0-ULP RMSNorm + FiLM + RHT-128: writes BOTH unrotated y0 AND rotated y0_rot
    void encode_rmsnorm_film_rht128(
        void* mtl_encoder_raw,
        DoryBufferSlice x,
        const LoadedTensor& norm_w,
        const LoadedTensor& cond_lut,
        uint32_t slot_idx,
        DoryBufferSlice y0_out,
        DoryBufferSlice y0_rot_out,
        uint32_t M,
        uint32_t rht_seed,
        float eps = kDoryRmsNormEps
    ) const;

    // 2d. Standalone 1D Randomized Hadamard-128 (K % 128 == 0, arbitrary M >= 1, in-place safe)
    void encode_rht128(
        void* mtl_encoder_raw,
        const DoryRht128Desc& desc
    ) const;

    // 3. Loop Seam Entry: writes u_loop = state + h_in, and x_out (bypassed at loop_idx==0, normalized+FiLM+input_mix at >0)
    void encode_loop_seam_entry(
        void* mtl_encoder_raw,
        DoryBufferSlice state,
        DoryBufferSlice h_in,
        const LoadedTensor& entry_norm_w,
        const LoadedTensor& seam_lut,
        DoryBufferSlice u_loop_out,
        DoryBufferSlice x_out,
        uint32_t M,
        uint32_t loop_idx,
        uint32_t rec_slot,
        float eps = kDoryRmsNormEps
    ) const;

    // 3b. State Update + Loop Seam Exit (runs after u_loop @ state_update.proj^T + bias)
    void encode_state_update_exit(
        void* mtl_encoder_raw,
        DoryBufferSlice proj_out,
        const LoadedTensor& base_alpha_raw,
        DoryBufferSlice state_in,
        DoryBufferSlice x_layer_out,
        const LoadedTensor& seam_lut,
        DoryBufferSlice state_out,
        uint32_t M,
        uint32_t rec_slot
    ) const;

    // 4. Elementwise / Adapter / Residual Helpers
    void encode_adapter_gate_mul(
        void* mtl_encoder_raw,
        DoryBufferSlice src,
        const LoadedTensor& agate_lut,
        uint32_t slot_idx,
        DoryBufferSlice dst,
        uint32_t M
    ) const;

    void encode_add_bf16(
        void* mtl_encoder_raw,
        DoryBufferSlice in_a,
        DoryBufferSlice in_b,
        DoryBufferSlice dst,
        uint32_t M,
        uint32_t dim
    ) const;

    void encode_residual_gate_add(
        void* mtl_encoder_raw,
        DoryBufferSlice residual,
        DoryBufferSlice mixer_out,
        const LoadedTensor* cond_lut, // nullptr for unconditioned input layers 0..13
        uint32_t slot_idx,
        DoryBufferSlice dst,
        uint32_t M,
        uint32_t dim
    ) const;

    void encode_relu2_bf16(
        void* mtl_encoder_raw,
        DoryBufferSlice src,
        DoryBufferSlice dst,
        uint32_t M,
        uint32_t dim
    ) const;

    // 5. High-Performance Linear Engine (BF16 / AFFINE8_G64 / AFFINE6_G64 / AFFINE4_G64)
    void encode_linear(
        void* mtl_encoder_raw,
        const DoryLinearDesc& desc
    ) const;

    // 5b. Fused 0-ULP Adapter Up + ResAdd + Double RHT-128 (M == 1, K == 256, N % 128 == 0, LM5)
    //     Writes BOTH unrotated y_unrot_out (for gdp.ab_proj) AND rotated y_rot_out (for mixer input)!
    void encode_adapter_up_resadd_rht128_lm5_m1(
        void* mtl_encoder_raw,
        DoryBufferSlice ad_mid,
        const LoadedTensor& adapter_up_w,
        DoryBufferSlice y0_in,
        DoryBufferSlice y_unrot_out,
        DoryBufferSlice y_rot_out,
        uint32_t mixer_in_rht_seed
    ) const;

    // 6. Gated DeltaProduct (GDP) Householder-3 Full Pipeline + Standalone Stages
    //    Automatically inserts internal MTLBarrierScopeBuffers between dependent GDP sub-stages!
    void encode_gdp(
        void* mtl_encoder_raw,
        const DoryGdpDesc& desc
    ) const;

    void encode_gdp_conv1d_silu_prefill(
        void* mtl_encoder_raw,
        DoryBufferSlice vkqz,
        const LoadedTensor& conv_w,
        DoryBufferSlice conv_in,
        DoryBufferSlice conv_out,
        DoryBufferSlice conv_act,
        uint32_t M,
        uint32_t vkqz_stride = kDoryGdpVkqzDim
    ) const;

    void encode_gdp_h3_prefill_seq(
        void* mtl_encoder_raw,
        DoryBufferSlice conv_act,
        DoryBufferSlice vkqz,
        DoryBufferSlice ab,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        DoryBufferSlice s_in,
        DoryBufferSlice s_out,
        DoryBufferSlice m_out_f32,
        uint32_t M,
        uint32_t vkqz_stride = kDoryGdpVkqzDim,
        uint32_t ab_stride = kDoryGdpAbDim,
        float l2_eps = kDoryGdpL2Eps,
        bool capture_ungated_o = false
    ) const;

    void encode_gdp_h3_prefill_wy_nax(
        void* mtl_encoder_raw,
        DoryBufferSlice conv_act,
        DoryBufferSlice vkqz,
        DoryBufferSlice ab,
        const LoadedTensor& a_log,
        const LoadedTensor& dt_bias,
        DoryBufferSlice wy_scratch,
        DoryBufferSlice s_in,
        DoryBufferSlice s_out,
        DoryBufferSlice m_out_f32,
        uint32_t M,
        uint32_t vkqz_stride = kDoryGdpVkqzDim,
        uint32_t ab_stride = kDoryGdpAbDim,
        float l2_eps = kDoryGdpL2Eps,
        bool capture_ungated_o = false
    ) const;

    void encode_gdp_group_rmsnorm(
        void* mtl_encoder_raw,
        DoryBufferSlice m_out_f32,
        const LoadedTensor& norm_w,
        DoryBufferSlice gnorm_out,
        uint32_t M,
        float eps = kDoryRmsNormEps,
        bool input_is_bf16 = false
    ) const;

    // 6b. Fused 0-ULP GDP Grouped RMSNorm (8x384) + RHT-128 (preserves exact BF16 rounding before FWHT-128)
    void encode_gdp_group_rmsnorm_rht128(
        void* mtl_encoder_raw,
        DoryBufferSlice m_out_f32,
        const LoadedTensor& norm_w,
        DoryBufferSlice gnorm_rot_out,
        uint32_t M,
        uint32_t rht_seed,
        float eps = kDoryRmsNormEps
    ) const;

    // 7. Full Attention NoPE GQA (Paged BF16 & Symmetric Q8_0 G64)
    void encode_kv_write(
        void* mtl_encoder_raw,
        const DoryKvPoolDesc& kv,
        DoryBufferSlice k_in,
        DoryBufferSlice v_in,
        uint32_t in_stride,
        DoryBufferSlice pos_table,
        DoryBufferSlice slot_table, // optional: null -> fixed_slot_id
        uint32_t M,
        uint32_t fixed_slot_id = 0
    ) const;

    void encode_gqa(
        void* mtl_encoder_raw,
        const DoryGqaDesc& desc
    ) const;

    // 8. Deterministic GPU Argmax over [M, vocab_size] FP32 logits
    //    Uses 2-stage parallel reduction when partials_scratch.valid() && M <= 8, else single-pass!
    void encode_argmax_f32(
        void* mtl_encoder_raw,
        DoryBufferSlice logits_f32,
        DoryBufferSlice out_ids,
        DoryBufferSlice out_vals,         // optional (null -> skip value write)
        DoryBufferSlice partials_scratch, // optional (>= dory_argmax_partials_bytes(M))
        uint32_t M,
        uint32_t vocab_size = kDoryVocabSize
    ) const;

    // 9. Lossless Transposed BF16 Zero-Atomic Coalesced ReLU^2-Sparse MLP down_proj (Wave 4B)
    void encode_build_down_t_bf16(
        void* mtl_encoder_raw,
        const LoadedTensor& down_w,
        DoryBufferSlice w_t_bf16
    ) const;

    void encode_compact_relu2_nonzero(
        void* mtl_encoder_raw,
        DoryBufferSlice h_bf16,
        DoryBufferSlice active_idx,
        DoryBufferSlice active_val,
        DoryBufferSlice nnz_out,
        uint32_t M,
        uint32_t K = kDoryMlpIntermediate
    ) const;

    void encode_mlp_down_sparse_bf16(
        void* mtl_encoder_raw,
        const DorySparseDownDesc& desc
    ) const;

    // 9b. Dory ABI v2 Single-Buffer Inline-Scale Transposed 6-bit ReLU^2-Sparse MLP down_proj (M = 1..4)
    void encode_mlp_down_sparse_a6_inline(
        void* mtl_encoder_raw,
        const DorySparseDownInlineDesc& desc
    ) const;

    // 9c. Split-K On-the-Fly Tiled BF16 NAX for AFFINE6_G64_T_INLINE (M = 5..127, 0 weight scratch!)
    void encode_linear_a6_inline_nax_sk(
        void* mtl_encoder_raw,
        const DoryLinearDesc& desc,
        DoryBufferSlice partials_f32,
        uint32_t num_splits = 4u
    ) const;

    // 10. Dynamic Per-Group-64 INT8 x INT8 -> INT32 NAX Prefill (Wave 4 Opt 3)
    void encode_quantize_act_i8_g64(
        void* mtl_encoder_raw,
        DoryBufferSlice x_bf16,
        DoryBufferSlice x_i8,
        DoryBufferSlice s_a,
        DoryBufferSlice sum_a,
        uint32_t M,
        uint32_t K
    ) const;

    void encode_linear_i8(
        void* mtl_encoder_raw,
        const DoryLinearI8Desc& desc
    ) const;

    // 10b. Full-K dynamic_extent NAX Prefill Helpers (60 TFLOPS Lossless BF16 & 115 TOPS Per-Row INT8)
    void encode_dequant_to_bf16(
        void* mtl_encoder_raw,
        const LoadedTensor& weight,
        DoryBufferSlice w_bf16_out
    ) const;

    void encode_linear_bf16_dynamic(
        void* mtl_encoder_raw,
        DoryBufferSlice w_bf16,
        const DoryLinearDesc& desc
    ) const;

    void encode_quantize_rows_sym_i8(
        void* mtl_encoder_raw,
        DoryBufferSlice x_bf16,
        DoryBufferSlice x_i8,
        DoryBufferSlice s_a,
        uint32_t M,
        uint32_t K
    ) const;

    void encode_dequant_to_row_i8(
        void* mtl_encoder_raw,
        const LoadedTensor& weight,
        DoryBufferSlice w_i8_out,
        DoryBufferSlice s_w_out
    ) const;

    void encode_linear_i8_dynamic(
        void* mtl_encoder_raw,
        DoryBufferSlice x_i8,
        DoryBufferSlice w_i8,
        DoryBufferSlice s_a,
        DoryBufferSlice s_w,
        const DoryLinearDesc& desc
    ) const;

#ifdef __OBJC__
    // Direct id<MTLComputeCommandEncoder> overloads for ObjC++ Engine 7 callers
    void encode_embed(id<MTLComputeCommandEncoder> enc, DoryBufferSlice token_ids,
                      const LoadedTensor& embed_w, DoryBufferSlice out_h, uint32_t M) const {
        encode_embed((__bridge void*)enc, token_ids, embed_w, out_h, M);
    }
    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x,
                        const LoadedTensor& norm_w, DoryBufferSlice y_out,
                        uint32_t M, float eps = kDoryRmsNormEps) const {
        encode_rmsnorm((__bridge void*)enc, x, norm_w, y_out, M, eps);
    }
    void encode_rmsnorm_film(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x,
                             const LoadedTensor& norm_w, const LoadedTensor& cond_lut,
                             uint32_t slot_idx, DoryBufferSlice y_out,
                             uint32_t M, float eps = kDoryRmsNormEps) const {
        encode_rmsnorm_film((__bridge void*)enc, x, norm_w, cond_lut, slot_idx, y_out, M, eps);
    }
    void encode_rmsnorm_film_rht128(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x,
                                    const LoadedTensor& norm_w, const LoadedTensor& cond_lut,
                                    uint32_t slot_idx, DoryBufferSlice y0_out,
                                    DoryBufferSlice y0_rot_out, uint32_t M,
                                    uint32_t rht_seed, float eps = kDoryRmsNormEps) const {
        encode_rmsnorm_film_rht128((__bridge void*)enc, x, norm_w, cond_lut, slot_idx,
                                   y0_out, y0_rot_out, M, rht_seed, eps);
    }
    void encode_rht128(id<MTLComputeCommandEncoder> enc, const DoryRht128Desc& desc) const {
        encode_rht128((__bridge void*)enc, desc);
    }
    void encode_loop_seam_entry(id<MTLComputeCommandEncoder> enc, DoryBufferSlice state,
                                DoryBufferSlice h_in, const LoadedTensor& entry_norm_w,
                                const LoadedTensor& seam_lut, DoryBufferSlice u_loop_out,
                                DoryBufferSlice x_out, uint32_t M, uint32_t loop_idx,
                                uint32_t rec_slot, float eps = kDoryRmsNormEps) const {
        encode_loop_seam_entry((__bridge void*)enc, state, h_in, entry_norm_w, seam_lut,
                               u_loop_out, x_out, M, loop_idx, rec_slot, eps);
    }
    void encode_state_update_exit(id<MTLComputeCommandEncoder> enc, DoryBufferSlice proj_out,
                                  const LoadedTensor& base_alpha_raw, DoryBufferSlice state_in,
                                  DoryBufferSlice x_layer_out, const LoadedTensor& seam_lut,
                                  DoryBufferSlice state_out, uint32_t M, uint32_t rec_slot) const {
        encode_state_update_exit((__bridge void*)enc, proj_out, base_alpha_raw, state_in,
                                 x_layer_out, seam_lut, state_out, M, rec_slot);
    }
    void encode_adapter_gate_mul(id<MTLComputeCommandEncoder> enc, DoryBufferSlice src,
                                 const LoadedTensor& agate_lut, uint32_t slot_idx,
                                 DoryBufferSlice dst, uint32_t M) const {
        encode_adapter_gate_mul((__bridge void*)enc, src, agate_lut, slot_idx, dst, M);
    }
    void encode_add_bf16(id<MTLComputeCommandEncoder> enc, DoryBufferSlice in_a,
                         DoryBufferSlice in_b, DoryBufferSlice dst,
                         uint32_t M, uint32_t dim) const {
        encode_add_bf16((__bridge void*)enc, in_a, in_b, dst, M, dim);
    }
    void encode_residual_gate_add(id<MTLComputeCommandEncoder> enc, DoryBufferSlice residual,
                                  DoryBufferSlice mixer_out, const LoadedTensor* cond_lut,
                                  uint32_t slot_idx, DoryBufferSlice dst,
                                  uint32_t M, uint32_t dim) const {
        encode_residual_gate_add((__bridge void*)enc, residual, mixer_out, cond_lut,
                                 slot_idx, dst, M, dim);
    }
    void encode_relu2_bf16(id<MTLComputeCommandEncoder> enc, DoryBufferSlice src,
                           DoryBufferSlice dst, uint32_t M, uint32_t dim) const {
        encode_relu2_bf16((__bridge void*)enc, src, dst, M, dim);
    }
    void encode_linear(id<MTLComputeCommandEncoder> enc, const DoryLinearDesc& desc) const {
        encode_linear((__bridge void*)enc, desc);
    }
    void encode_adapter_up_resadd_rht128_lm5_m1(
        id<MTLComputeCommandEncoder> enc,
        DoryBufferSlice ad_mid,
        const LoadedTensor& adapter_up_w,
        DoryBufferSlice y0_in,
        DoryBufferSlice y_unrot_out,
        DoryBufferSlice y_rot_out,
        uint32_t mixer_in_rht_seed
    ) const {
        encode_adapter_up_resadd_rht128_lm5_m1(
            (__bridge void*)enc, ad_mid, adapter_up_w, y0_in, y_unrot_out, y_rot_out, mixer_in_rht_seed);
    }
    void encode_gdp(id<MTLComputeCommandEncoder> enc, const DoryGdpDesc& desc) const {
        encode_gdp((__bridge void*)enc, desc);
    }
    void encode_gdp_conv1d_silu_prefill(id<MTLComputeCommandEncoder> enc, DoryBufferSlice vkqz,
                                        const LoadedTensor& conv_w, DoryBufferSlice conv_in,
                                        DoryBufferSlice conv_out, DoryBufferSlice conv_act,
                                        uint32_t M, uint32_t vkqz_stride = kDoryGdpVkqzDim) const {
        encode_gdp_conv1d_silu_prefill((__bridge void*)enc, vkqz, conv_w, conv_in, conv_out,
                                       conv_act, M, vkqz_stride);
    }
    void encode_gdp_h3_prefill_seq(id<MTLComputeCommandEncoder> enc, DoryBufferSlice conv_act,
                                   DoryBufferSlice vkqz, DoryBufferSlice ab,
                                   const LoadedTensor& a_log, const LoadedTensor& dt_bias,
                                   DoryBufferSlice s_in, DoryBufferSlice s_out,
                                   DoryBufferSlice m_out_f32, uint32_t M,
                                   uint32_t vkqz_stride = kDoryGdpVkqzDim,
                                   uint32_t ab_stride = kDoryGdpAbDim,
                                   float l2_eps = kDoryGdpL2Eps,
                                   bool capture_ungated_o = false) const {
        encode_gdp_h3_prefill_seq((__bridge void*)enc, conv_act, vkqz, ab, a_log, dt_bias,
                                  s_in, s_out, m_out_f32, M, vkqz_stride, ab_stride, l2_eps, capture_ungated_o);
    }
    void encode_gdp_h3_prefill_wy_nax(id<MTLComputeCommandEncoder> enc, DoryBufferSlice conv_act,
                                      DoryBufferSlice vkqz, DoryBufferSlice ab,
                                      const LoadedTensor& a_log, const LoadedTensor& dt_bias,
                                      DoryBufferSlice wy_scratch, DoryBufferSlice s_in,
                                      DoryBufferSlice s_out, DoryBufferSlice m_out_f32,
                                      uint32_t M, uint32_t vkqz_stride = kDoryGdpVkqzDim,
                                      uint32_t ab_stride = kDoryGdpAbDim,
                                      float l2_eps = kDoryGdpL2Eps,
                                      bool capture_ungated_o = false) const {
        encode_gdp_h3_prefill_wy_nax((__bridge void*)enc, conv_act, vkqz, ab, a_log, dt_bias,
                                     wy_scratch, s_in, s_out, m_out_f32, M, vkqz_stride, ab_stride, l2_eps, capture_ungated_o);
    }
    void encode_gdp_group_rmsnorm(id<MTLComputeCommandEncoder> enc, DoryBufferSlice m_out_f32,
                                  const LoadedTensor& norm_w, DoryBufferSlice gnorm_out,
                                  uint32_t M, float eps = kDoryRmsNormEps,
                                  bool input_is_bf16 = false) const {
        encode_gdp_group_rmsnorm((__bridge void*)enc, m_out_f32, norm_w, gnorm_out,
                                 M, eps, input_is_bf16);
    }
    void encode_gdp_group_rmsnorm_rht128(id<MTLComputeCommandEncoder> enc, DoryBufferSlice m_out_f32,
                                         const LoadedTensor& norm_w, DoryBufferSlice gnorm_rot_out,
                                         uint32_t M, uint32_t rht_seed,
                                         float eps = kDoryRmsNormEps) const {
        encode_gdp_group_rmsnorm_rht128((__bridge void*)enc, m_out_f32, norm_w, gnorm_rot_out,
                                        M, rht_seed, eps);
    }
    void encode_kv_write(id<MTLComputeCommandEncoder> enc, const DoryKvPoolDesc& kv,
                         DoryBufferSlice k_in, DoryBufferSlice v_in, uint32_t in_stride,
                         DoryBufferSlice pos_table, DoryBufferSlice slot_table,
                         uint32_t M, uint32_t fixed_slot_id = 0) const {
        encode_kv_write((__bridge void*)enc, kv, k_in, v_in, in_stride, pos_table,
                        slot_table, M, fixed_slot_id);
    }
    void encode_gqa(id<MTLComputeCommandEncoder> enc, const DoryGqaDesc& desc) const {
        encode_gqa((__bridge void*)enc, desc);
    }
    void encode_argmax_f32(id<MTLComputeCommandEncoder> enc, DoryBufferSlice logits_f32,
                           DoryBufferSlice out_ids, DoryBufferSlice out_vals,
                           DoryBufferSlice partials_scratch, uint32_t M,
                           uint32_t vocab_size = kDoryVocabSize) const {
        encode_argmax_f32((__bridge void*)enc, logits_f32, out_ids, out_vals,
                          partials_scratch, M, vocab_size);
    }
    void encode_build_down_t_bf16(id<MTLComputeCommandEncoder> enc, const LoadedTensor& down_w,
                                  DoryBufferSlice w_t_bf16) const {
        encode_build_down_t_bf16((__bridge void*)enc, down_w, w_t_bf16);
    }
    void encode_compact_relu2_nonzero(id<MTLComputeCommandEncoder> enc, DoryBufferSlice h_bf16,
                                      DoryBufferSlice active_idx, DoryBufferSlice active_val,
                                      DoryBufferSlice nnz_out, uint32_t M,
                                      uint32_t K = kDoryMlpIntermediate) const {
        encode_compact_relu2_nonzero((__bridge void*)enc, h_bf16, active_idx, active_val, nnz_out, M, K);
    }
    void encode_mlp_down_sparse_bf16(id<MTLComputeCommandEncoder> enc, const DorySparseDownDesc& desc) const {
        encode_mlp_down_sparse_bf16((__bridge void*)enc, desc);
    }
    void encode_mlp_down_sparse_a6_inline(id<MTLComputeCommandEncoder> enc,
                                          const DorySparseDownInlineDesc& desc) const {
        encode_mlp_down_sparse_a6_inline((__bridge void*)enc, desc);
    }
    void encode_linear_a6_inline_nax_sk(id<MTLComputeCommandEncoder> enc,
                                        const DoryLinearDesc& desc,
                                        DoryBufferSlice partials_f32,
                                        uint32_t num_splits = 4u) const {
        encode_linear_a6_inline_nax_sk((__bridge void*)enc, desc, partials_f32, num_splits);
    }
    void encode_quantize_act_i8_g64(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x_bf16,
                                    DoryBufferSlice x_i8, DoryBufferSlice s_a, DoryBufferSlice sum_a,
                                    uint32_t M, uint32_t K) const {
        encode_quantize_act_i8_g64((__bridge void*)enc, x_bf16, x_i8, s_a, sum_a, M, K);
    }
    void encode_linear_i8(id<MTLComputeCommandEncoder> enc, const DoryLinearI8Desc& desc) const {
        encode_linear_i8((__bridge void*)enc, desc);
    }
    void encode_dequant_to_bf16(id<MTLComputeCommandEncoder> enc, const LoadedTensor& weight,
                                DoryBufferSlice w_bf16_out) const {
        encode_dequant_to_bf16((__bridge void*)enc, weight, w_bf16_out);
    }
    void encode_linear_bf16_dynamic(id<MTLComputeCommandEncoder> enc, DoryBufferSlice w_bf16,
                                    const DoryLinearDesc& desc) const {
        encode_linear_bf16_dynamic((__bridge void*)enc, w_bf16, desc);
    }
    void encode_quantize_rows_sym_i8(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x_bf16,
                                     DoryBufferSlice x_i8, DoryBufferSlice s_a,
                                     uint32_t M, uint32_t K) const {
        encode_quantize_rows_sym_i8((__bridge void*)enc, x_bf16, x_i8, s_a, M, K);
    }
    void encode_dequant_to_row_i8(id<MTLComputeCommandEncoder> enc, const LoadedTensor& weight,
                                  DoryBufferSlice w_i8_out, DoryBufferSlice s_w_out) const {
        encode_dequant_to_row_i8((__bridge void*)enc, weight, w_i8_out, s_w_out);
    }
    void encode_linear_i8_dynamic(id<MTLComputeCommandEncoder> enc, DoryBufferSlice x_i8,
                                  DoryBufferSlice w_i8, DoryBufferSlice s_a, DoryBufferSlice s_w,
                                  const DoryLinearDesc& desc) const {
        encode_linear_i8_dynamic((__bridge void*)enc, x_i8, w_i8, s_a, s_w, desc);
    }
#endif

private:
    // Internal pre-validated hot-path dispatchers (exclusively for Dory2Engine after load-time & per-request checks)
    void encode_linear_impl(void* mtl_encoder_raw, const DoryLinearDesc& desc, bool validate) const;
    void encode_gdp_impl(void* mtl_encoder_raw, const DoryGdpDesc& desc, bool validate) const;
    void encode_kv_write_impl(void* mtl_encoder_raw, const DoryKvPoolDesc& kv,
                              DoryBufferSlice k_in, DoryBufferSlice v_in, uint32_t in_stride,
                              DoryBufferSlice pos_table, DoryBufferSlice slot_table,
                              uint32_t M, uint32_t fixed_slot_id, bool validate) const;
    void encode_gqa_impl(void* mtl_encoder_raw, const DoryGqaDesc& desc, bool validate) const;
    void encode_compact_relu2_nonzero_impl(void* mtl_encoder_raw, DoryBufferSlice h_bf16,
                                           DoryBufferSlice active_idx, DoryBufferSlice active_val,
                                           DoryBufferSlice nnz_out, uint32_t M, uint32_t K, bool validate) const;
    void encode_mlp_down_sparse_bf16_impl(void* mtl_encoder_raw, const DorySparseDownDesc& desc, bool validate) const;
    void encode_mlp_down_sparse_a6_inline_impl(void* mtl_encoder_raw, const DorySparseDownInlineDesc& desc, bool validate) const;
    void encode_linear_a6_inline_nax_sk_impl(void* mtl_encoder_raw, const DoryLinearDesc& desc,
                                             DoryBufferSlice partials_f32, uint32_t num_splits, bool validate) const;
    void encode_rht128_impl(void* mtl_encoder_raw, const DoryRht128Desc& desc, bool validate) const;
    void encode_adapter_up_resadd_rht128_lm5_m1_impl(
        void* mtl_encoder_raw,
        DoryBufferSlice ad_mid,
        const LoadedTensor& adapter_up_w,
        DoryBufferSlice y0_in,
        DoryBufferSlice y_unrot_out,
        DoryBufferSlice y_rot_out,
        uint32_t mixer_in_rht_seed,
        bool validate
    ) const;
    void encode_quantize_act_i8_g64_impl(void* mtl_encoder_raw, DoryBufferSlice x_bf16,
                                         DoryBufferSlice x_i8, DoryBufferSlice s_a, DoryBufferSlice sum_a,
                                         uint32_t M, uint32_t K, bool validate) const;
    void encode_linear_i8_impl(void* mtl_encoder_raw, const DoryLinearI8Desc& desc, bool validate) const;

    const MetalContext& ctx_;

    struct PsoTable {
        void* embed_bf16 = nullptr;
        void* rmsnorm_bf16 = nullptr;
        void* rmsnorm_film_bf16 = nullptr;
        void* loop_seam_entry = nullptr;
        void* state_update_exit = nullptr;
        void* adapter_gate_mul = nullptr;
        void* add_bf16 = nullptr;
        void* residual_gate_add = nullptr;
        void* relu2_bf16 = nullptr;

        void* linear_bf16_gemv_m1 = nullptr;
        void* linear_bf16_gemv_sk_m1 = nullptr;
        void* linear_bf16_gemv_k256_m1 = nullptr;
        void* linear_bf16_gemv_m4 = nullptr;
        void* linear_bf16_nax = nullptr;
        void* linear_bf16_nax_sk_part_m64 = nullptr;

        void* linear_a8_gemv_m1 = nullptr;
        void* linear_a8_gemv_sk_m1 = nullptr;
        void* linear_a8_gemv_k256_m1 = nullptr;
        void* linear_a8_gemv_m4 = nullptr;
        void* linear_a8_nax = nullptr;

        void* linear_a6_gemv_m1 = nullptr;
        void* linear_a6_gemv_k256_m1 = nullptr;
        void* linear_a6_gemv_sk_m1 = nullptr;
        void* linear_a6_gemv_m4 = nullptr;
        void* linear_a6_nax = nullptr;
        void* linear_a6_nax_m64 = nullptr;

        void* linear_a4_gemv_m1 = nullptr;
        void* linear_a4_gemv_m4 = nullptr;
        void* linear_a4_nax = nullptr;

        void* gdp_h3_decode = nullptr;
        void* gdp_group_rmsnorm = nullptr;
        void* gdp_group_rmsnorm_bf16 = nullptr;
        void* gdp_conv1d_silu_prefill = nullptr;
        void* gdp_h3_prefill_seq = nullptr;
        void* gdp_wy_prep_gram = nullptr;
        void* gdp_h3_prefill_wy_nax = nullptr;

        void* kv_write_bf16 = nullptr;
        void* kv_write_q8_g64 = nullptr;
        void* gqa_splitkv_bf16 = nullptr;
        void* gqa_splitkv_q8 = nullptr;
        void* gqa_splitkv_reduce = nullptr;
        void* gqa_flash_prefill_bf16 = nullptr;
        void* gqa_flash_prefill_q8 = nullptr;

        void* argmax_f32_stage1 = nullptr;
        void* argmax_f32_stage2 = nullptr;
        void* argmax_f32 = nullptr;

        void* build_down_t_bf16_from_bf16 = nullptr;
        void* build_down_t_bf16_from_a8 = nullptr;
        void* build_down_t_bf16_from_a6 = nullptr;
        void* build_down_t_bf16_from_a4 = nullptr;
        void* compact_relu2_nonzero = nullptr;
        void* compact_relu2_nonzero_m1_k12288 = nullptr;
        void* mlp_down_sparse_bf16_m1 = nullptr;
        void* mlp_down_sparse_bf16_m4 = nullptr;

        void* quantize_act_i8_g64 = nullptr;
        void* linear_a8_nax_i8_m32 = nullptr;
        void* linear_a8_nax_i8_m64 = nullptr;
        void* linear_a6_nax_i8_m32 = nullptr;
        void* linear_a6_nax_i8_m64 = nullptr;

        void* dequant_a8_to_bf16 = nullptr;
        void* dequant_a6_to_bf16 = nullptr;
        void* dequant_lm5_to_bf16 = nullptr;
        void* dequant_a6_inline_transpose_64x64 = nullptr;
        void* linear_bf16_nax_dynamic = nullptr;
        void* quantize_rows_sym_i8 = nullptr;
        void* dequant_a8_to_row_i8 = nullptr;
        void* dequant_a6_to_row_i8 = nullptr;
        void* linear_i8_nax_dynamic = nullptr;

        // Dory ABI v2 (`5b6b`): RHT-128 + LM5 + AFFINE6_G64_T_INLINE
        void* rht128_bf16 = nullptr;
        void* rmsnorm_film_rht128_bf16 = nullptr;
        void* gdp_group_rmsnorm_rht128_bf16 = nullptr;
        void* linear_lm5_gemv_m1 = nullptr;
        void* linear_lm5_gemv_nr1_m1 = nullptr;
        void* linear_lm5_gemv_k256_m1 = nullptr;
        void* linear_lm5_gemv_sk_m1 = nullptr;
        void* linear_lm5_gemv_m4 = nullptr;
        void* linear_lm5_nax = nullptr;
        void* linear_lm5_nax_m64 = nullptr;
        void* linear_lm5_nax_sk_part_m64 = nullptr;
        void* adapter_up_resadd_rht128_lm5_m1 = nullptr;
        void* linear_a6_inline_gemv_m1 = nullptr;
        void* linear_a6_inline_gemv_m4 = nullptr;
        void* linear_a6_inline_nax = nullptr;
        void* linear_a6_inline_nax_sk_part_m32 = nullptr;
        void* linear_a6_inline_nax_sk_part_m64 = nullptr;
        void* linear_a6_inline_nax_sk_reduce = nullptr;
        void* mlp_down_sparse_a6_inline_m1 = nullptr;
        void* mlp_down_sparse_a6_inline_m4_part = nullptr;
        void* mlp_down_sparse_a6_inline_m4_reduce = nullptr;
    } pso_;
};

} // namespace hm
