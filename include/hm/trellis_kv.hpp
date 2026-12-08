#pragma once

#include "hm/metal_context.hpp"
#include "hm/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace hm {

// ============================================================================
// Engine 4: 4-bit L=12 (128-state) Trellis-KV Quantizer & 1M Sparse QSA Pool
//   - 132 bytes per 256-dim vector (4 B header + 128 B packed 4-bit symbols)
//   - 11 QSA layers (10 trunk + 1 MTP) x 2 KV heads x K&V = 5,808 B/tok
//     (+ 352 B/tok FP8 indexer = 6,160 B/tok -> ~6.0 GiB per 1M tokens)
//   - Paged head-major layout: 64 tokens/page = 16 x 4-token blocks (16 B aligned)
// ============================================================================

inline constexpr uint32_t kTrellisHeadDim = 256;
inline constexpr uint32_t kTrellisNumStates = 128;
inline constexpr uint32_t kTrellisLutSize = 2048;        // 128 states * 16 symbols (4 KiB fp16)
inline constexpr uint32_t kTrellisVecU32 = 33;           // 1 u32 header + 32 u32 payload = 132 B
inline constexpr uint32_t kTrellisVecBytes = 132;
inline constexpr uint32_t kTrellisBlockTokens = 4;       // 4-token sparse indexer block (528 B/head)
inline constexpr uint32_t kTrellisPageSize = 64;         // 64 tokens/page = 16 blocks
inline constexpr uint32_t kTrellisDefaultLayers = 11;    // 10 trunk + 1 MTP QSA
inline constexpr uint32_t kTrellisDefaultKvHeads = 2;    // H_kv = 2
inline constexpr uint32_t kTrellisDefaultQHeads = 16;    // H_q = 16 (GQA-8)
inline constexpr uint32_t kTrellisMaxTopkBlocks = 512;   // 512 * 4 = 2,048 tokens/query @ 1M ctx

// Deterministic 256-bit Rademacher sign mask (bit-exact with GPU HM_TKV_SIGN_MASK)
inline constexpr std::array<uint32_t, 8> kTrellisSignMask = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

// Pure C++ IEEE-754 fp16 <-> fp32 helpers (bit-exact with Metal `half`)
float trellis_fp16_to_f32(uint16_t bits) noexcept;
uint16_t trellis_f32_to_fp16_rne(float f) noexcept;

// Build the deterministic 2048-entry Gaussian quantile LUT (fp16 bits, 4 KiB)
std::vector<uint16_t> build_trellis_lut_fp16();

// Exact CPU FWHT-256 forward & inverse transforms (bit-exact with GPU)
void trellis_fwht256_forward(const float* in256, float* out256) noexcept;
void trellis_fwht256_inverse(const float* in256, float* out256) noexcept;

// Exact CPU Viterbi encoder & O(1) parallel-formula decoder (for verification/tests)
void trellis_encode_vector_cpu(
    const float* in256,
    const uint16_t* lut_fp16,
    uint32_t* out_packed33
) noexcept;

void trellis_decode_vector_cpu(
    const uint32_t* packed33,
    const uint16_t* lut_fp16,
    float* out256,
    bool apply_inv_fwht = true
) noexcept;

struct TrellisKvPoolConfig {
    uint32_t num_layers = kTrellisDefaultLayers;     // 11 QSA layers
    uint32_t max_pages = 1024;                       // 16,384 pages = 1,048,576 tokens
    uint32_t num_kv_heads = kTrellisDefaultKvHeads;  // 2
    uint32_t page_size = kTrellisPageSize;           // 64 (multiple of 4)
    uint32_t max_batch_tokens = 32;                  // internal scratch sizing per chunk
    uint32_t max_splits = 64;                        // max flash-decoding splits
};

struct TrellisAttnParams {
    uint32_t layer = 0;
    uint32_t M = 1;                  // query tokens
    uint32_t kv_len = 0;             // total valid KV sequence length
    uint32_t num_q_heads = kTrellisDefaultQHeads;
    uint32_t num_topk_blocks = 0;    // 0 or topk_blocks_buf == nullptr => dense causal
    uint32_t topk_stride = kTrellisMaxTopkBlocks;
    uint32_t q_tok_stride = 0;       // bf16 elements between Q tokens (0 => num_q_heads * 256)
    uint32_t q_head_stride = 256;    // bf16 elements between Q heads (256 contiguous, 512 interleaved)
    uint32_t gate_tok_stride = 0;    // bf16 elements between gate tokens (0 => num_q_heads * 256)
    uint32_t gate_head_stride = 256;
    uint32_t out_tok_stride = 0;     // bf16 elements between Out tokens (0 => num_q_heads * 256)
    uint32_t base_pos = 0;           // used when positions_buf == nullptr (pos_m = base_pos + m)
    float scale = 0.0625f;           // 1 / sqrt(256)
    uint32_t force_splits = 0;       // 0 = auto heuristic, >0 = explicit Split-K split count
    uint32_t dedup_mode = 0;         // 0 = auto (3-path), 1 = direct, 2 = TG hash, 3 = device hash
    uint32_t scratch_m_offset = 0u;  // token slot offset in [0, max_batch_tokens) partitioning Split-K scratch
    uint32_t splitk_phase = 0u;      // 0 = attn + reduce, 1 = attn only (*out_num_splits), 2 = reduce only (force_splits)
};

// Unified-memory Trellis-KV paged pool + Metal 4.1 encoder helpers.
// Memory layout: [num_layers, max_pages, 2 (K/V), H_kv, page_size, 33 uint32]
//   - Every 4-token block is 528 B = 33 x uint4 (16-byte aligned).
//   - Every layer-page (K+V) is 33,792 B (128-byte aligned).
//   - Exposes exact byte offsets for Prefix Cache L1/L2 NVMe serialization.
class TrellisKvPool {
public:
    TrellisKvPool(const MetalContext& ctx, const TrellisKvPoolConfig& cfg);
    ~TrellisKvPool();

    TrellisKvPool(const TrellisKvPool&) = delete;
    TrellisKvPool& operator=(const TrellisKvPool&) = delete;

    const TrellisKvPoolConfig& config() const noexcept;

    // Storage geometry & L1/L2 NVMe Prefix Cache serialization offsets
    size_t page_bytes_per_layer() const noexcept; // 2 * H_kv * page_size * 132 (33,792 B)
    size_t page_bytes() const noexcept;           // num_layers * page_bytes_per_layer()
    size_t layer_bytes() const noexcept;          // max_pages * page_bytes_per_layer()
    size_t total_bytes() const noexcept;          // num_layers * layer_bytes()
    uint32_t page_stride_u32() const noexcept;    // 2 * H_kv * page_size * 33 (8,448 u32)

    size_t page_byte_offset(uint32_t layer, uint32_t page_id) const noexcept;
    size_t k_byte_offset(uint32_t layer, uint32_t page_id) const noexcept;
    size_t v_byte_offset(uint32_t layer, uint32_t page_id) const noexcept;

    // Opaque bridged id<MTLBuffer> handles & unified host pointers
    void* pool_buffer_raw() const noexcept;
    void* lut_buffer_raw() const noexcept;
    void* pool_host_ptr() noexcept;
    const void* pool_host_ptr() const noexcept;
    const uint16_t* lut_fp16_ptr() const noexcept;

    // Encode fused K+V store into any active id<MTLComputeCommandEncoder>
    void encode_store(
        void* mtl_encoder_raw,
        uint32_t layer,
        void* k_in_buf, uint64_t k_in_off,
        void* v_in_buf, uint64_t v_in_off,
        void* page_table_buf, uint64_t page_table_off,
        void* positions_buf, uint64_t positions_off,
        uint32_t M,
        uint32_t base_pos = 0,
        uint32_t k_tok_stride = 0,
        uint32_t v_tok_stride = 0
    ) const;

    // Encode sparse/dense GQA-8 attention directly on trellis-kv paged cache
    void encode_attention(
        void* mtl_encoder_raw,
        void* q_buf, uint64_t q_off,
        void* gate_buf, uint64_t gate_off,
        void* page_table_buf, uint64_t page_table_off,
        void* positions_buf, uint64_t positions_off,
        void* topk_blocks_buf, uint64_t topk_off,
        void* out_buf, uint64_t out_off,
        const TrellisAttnParams& params,
        uint32_t* out_num_splits = nullptr
    ) const;

    // Decode paged K or V vectors back to BF16 or FP32 (for parity/SQNR verification)
    void encode_decode_debug(
        void* mtl_encoder_raw,
        uint32_t layer,
        bool is_value,
        void* page_table_buf, uint64_t page_table_off,
        void* positions_buf, uint64_t positions_off,
        void* out_buf, uint64_t out_off,
        uint32_t M,
        uint32_t base_pos = 0,
        bool apply_inv_fwht = true,
        bool out_is_f32 = false
    ) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
