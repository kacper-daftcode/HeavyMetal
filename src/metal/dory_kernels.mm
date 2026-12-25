#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/dory_kernels.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace hm {
namespace {

// ============================================================================
// Exact Metal ABI Structs (must mirror src/kernels/engine7_dory.metal verbatim)
// ============================================================================

struct DoryEmbedArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t vocab_size;
    uint32_t pad0;
};

struct DoryNormArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t slot_idx;
    float eps;
};

struct DoryLoopSeamArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t loop_idx;
    uint32_t rec_slot;
    float eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DoryStateUpdateArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t rec_slot;
    uint32_t pad0;
};

struct DoryElemArgs {
    uint32_t M;
    uint32_t dim;
    uint32_t slot_idx;
    uint32_t flag;
};

struct DoryLinearArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_stride;
    uint32_t col_offset;
    uint32_t out_is_f32;
    uint32_t epi_mode;
    uint32_t pad0;
};

struct DoryGdpDecodeArgs {
    uint32_t num_slots;
    uint32_t M_per_slot;
    uint32_t ring_size;
    uint32_t use_slot_table;
    uint64_t slot_s_stride;
    uint64_t slot_c_stride;
    float l2_eps;
    uint32_t vkqz_stride;
    uint32_t ab_stride;
    uint32_t pad0;
};

struct DoryGdpGroupNormArgs {
    uint32_t M;
    uint32_t num_groups;
    uint32_t group_size;
    float eps;
};

struct DoryGdpPrefillArgs {
    uint32_t M;
    uint32_t num_chunks;
    uint32_t vkqz_stride;
    uint32_t ab_stride;
    float l2_eps;
    uint32_t write_ungated_o;
    uint32_t pad1;
    uint32_t pad2;
};

struct DoryKvWriteArgs {
    uint32_t M;
    uint32_t in_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
    uint32_t pad0;
};

struct DoryGqaSplitKvArgs {
    uint32_t num_slots;
    uint32_t M_per_slot;
    uint32_t qkv_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t num_splits;
    uint32_t fixed_slot_id;
    uint32_t use_slot_table;
    float attn_scale;
    uint32_t out_rht_seed;
    uint32_t pad1;
};

struct DoryGqaReduceArgs {
    uint32_t total_tokens;
    uint32_t num_splits;
    uint32_t out_rht_seed;
    uint32_t pad1;
};

struct DoryGqaFlashArgs {
    uint32_t M;
    uint32_t past_len;
    uint32_t qkv_stride;
    uint32_t kv_plane_idx;
    uint32_t num_kv_planes;
    uint32_t max_pages;
    uint32_t slot_id;
    float attn_scale;
};

struct DoryArgmaxArgs {
    uint32_t M;
    uint32_t vocab_size;
    uint32_t num_tgs_x;
    uint32_t write_vals;
};

struct DoryBuildDownTArgs {
    uint32_t N;
    uint32_t K;
    uint32_t pad0;
    uint32_t pad1;
};

struct DoryCompactArgs {
    uint32_t M;
    uint32_t K;
    uint32_t pad0;
    uint32_t pad1;
};

struct DoryQuantActArgs {
    uint32_t M;
    uint32_t K;
    uint32_t pad0;
    uint32_t pad1;
};

struct DoryRht128Args {
    uint32_t M;
    uint32_t K;
    uint32_t seed;
    uint32_t pad0;
};

struct DoryNormRhtArgs {
    uint32_t M;
    uint32_t hidden;
    uint32_t slot_idx;
    float eps;
    uint32_t seed;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DoryGdpGroupNormRhtArgs {
    uint32_t M;
    uint32_t num_groups;
    uint32_t group_size;
    float eps;
    uint32_t seed;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct DorySparseInlineArgs {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_stride;
    uint32_t col_offset;
    uint32_t out_is_f32;
    uint32_t epi_mode;
    uint32_t num_splits;
};

struct DoryAdapterUpRhtArgs {
    uint32_t N;
    uint32_t K;
    uint32_t seed_ad_up;
    uint32_t seed_mixer_in;
};

static_assert(sizeof(DoryAdapterUpRhtArgs) == 16);

static_assert(sizeof(DoryEmbedArgs) == 16);
static_assert(sizeof(DoryNormArgs) == 16);
static_assert(sizeof(DoryLoopSeamArgs) == 32);
static_assert(sizeof(DoryStateUpdateArgs) == 16);
static_assert(sizeof(DoryElemArgs) == 16);
static_assert(sizeof(DoryLinearArgs) == 32);
static_assert(sizeof(DoryGdpDecodeArgs) == 48);
static_assert(sizeof(DoryGdpGroupNormArgs) == 16);
static_assert(sizeof(DoryGdpPrefillArgs) == 32);
static_assert(sizeof(DoryKvWriteArgs) == 32);
static_assert(sizeof(DoryGqaSplitKvArgs) == 48);
static_assert(sizeof(DoryGqaReduceArgs) == 16);
static_assert(sizeof(DoryGqaFlashArgs) == 32);
static_assert(sizeof(DoryArgmaxArgs) == 16);
static_assert(sizeof(DoryBuildDownTArgs) == 16);
static_assert(sizeof(DoryCompactArgs) == 16);
static_assert(sizeof(DoryQuantActArgs) == 16);
static_assert(sizeof(DoryRht128Args) == 16);
static_assert(sizeof(DoryNormRhtArgs) == 32);
static_assert(sizeof(DoryGdpGroupNormRhtArgs) == 32);
static_assert(sizeof(DorySparseInlineArgs) == 32);

inline id<MTLComputePipelineState> as_pso(void* raw) noexcept {
    return (__bridge id<MTLComputePipelineState>)raw;
}

inline id<MTLBuffer> as_buf(void* raw) noexcept {
    return (__bridge id<MTLBuffer>)raw;
}

inline id<MTLComputeCommandEncoder> require_enc(void* raw, const char* fn) {
    if (raw == nullptr) {
        throw std::invalid_argument(std::string(fn) + ": null MTLComputeCommandEncoder");
    }
    return (__bridge id<MTLComputeCommandEncoder>)raw;
}

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* label) {
    uint64_t out = 0;
    if (__builtin_mul_overflow(a, b, &out)) {
        throw std::invalid_argument(std::string(label) + ": integer overflow in multiplication");
    }
    return out;
}

inline uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* label) {
    uint64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) {
        throw std::invalid_argument(std::string(label) + ": integer overflow in addition");
    }
    return out;
}

inline void require_slice_bounds(const DoryBufferSlice& s, uint64_t required_bytes, const char* label) {
    if (!s.valid()) {
        throw std::invalid_argument(std::string(label) + ": null MTLBuffer");
    }
    const uint64_t len = [as_buf(s.buf) length];
    if (s.offset > len || required_bytes > (len - s.offset)) {
        throw std::invalid_argument(
            std::string(label) + ": buffer too small (offset=" + std::to_string(s.offset) +
            ", required=" + std::to_string(required_bytes) + ", length=" + std::to_string(len) + ")"
        );
    }
}

inline void require_bf16_tensor(const LoadedTensor& t, const char* label) {
    if (t.entry == nullptr || t.mtl_buffer_raw == nullptr) {
        throw std::invalid_argument(std::string(label) + ": null LoadedTensor");
    }
    if (t.entry->dtype != DType::BF16) {
        throw std::invalid_argument(std::string(label) + ": expected BF16 tensor, got " +
                                    std::string(dtype_name(t.entry->dtype)));
    }
    uint64_t numel = 0u;
    if (!t.entry->checked_numel(numel) || numel == 0u) {
        throw std::invalid_argument(std::string(label) + ": invalid or empty BF16 tensor shape");
    }
    const uint64_t req_bytes = checked_mul_u64(numel, sizeof(uint16_t), label);
    if (t.entry->data_bytes != 0u && t.entry->data_bytes < req_bytes) {
        throw std::invalid_argument(std::string(label) + ": declared data_bytes smaller than shape");
    }
    require_slice_bounds(DoryBufferSlice{t.mtl_buffer_raw, t.data_offset}, req_bytes, label);
}

inline void require_slice_offset_in_bounds(const DoryBufferSlice& s, const char* label) {
    if (!s.valid()) {
        throw std::invalid_argument(std::string(label) + ": null MTLBuffer");
    }
    const uint64_t len = [as_buf(s.buf) length];
    if (s.offset > len) {
        throw std::invalid_argument(
            std::string(label) + ": slice offset (" + std::to_string(s.offset) +
            ") exceeds buffer length (" + std::to_string(len) + ")"
        );
    }
}

inline bool ranges_overlap_same_buf(
    const DoryBufferSlice& a, uint64_t a_bytes,
    const DoryBufferSlice& b, uint64_t b_bytes,
    const char* label
) {
    if (!a.valid() || !b.valid() || a.buf != b.buf || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    const uint64_t a_end = checked_add_u64(a.offset, a_bytes, label);
    const uint64_t b_end = checked_add_u64(b.offset, b_bytes, label);
    return (a.offset < b_end) && (b.offset < a_end);
}

inline const uint8_t* slice_host_ptr(const DoryBufferSlice& s) noexcept {
    if (!s.valid()) return nullptr;
    id<MTLBuffer> b = as_buf(s.buf);
    if (b.storageMode == MTLStorageModePrivate) return nullptr;
    const void* raw = [b contents];
    if (raw == nullptr) return nullptr;
    return static_cast<const uint8_t*>(raw) + s.offset;
}

inline const uint8_t* require_host_metadata_ptr(const DoryBufferSlice& s, const char* label) {
    const uint8_t* ptr = slice_host_ptr(s);
    if (ptr == nullptr) {
        throw std::invalid_argument(
            std::string(label) +
            ": Checked dispatcher requires host-readable shared metadata buffer for index/bounds validation");
    }
    return ptr;
}

inline uint64_t kv_pool_physical_pages(const DoryKvPoolDesc& kv) {
    const uint64_t plane_b = (kv.kv_quant == DoryKvQuant::Q8_0_G64)
        ? kDoryKvQ8PlaneBytes
        : kDoryKvBf16PlaneBytes;
    const uint64_t page_b = checked_mul_u64(kv.num_kv_planes, plane_b, "DoryKvPoolDesc.page_bytes");
    require_slice_offset_in_bounds(kv.kv_pool, "DoryKvPoolDesc.kv_pool");
    const uint64_t avail = [as_buf(kv.kv_pool.buf) length] - kv.kv_pool.offset;
    return (page_b > 0u) ? (avail / page_b) : 0u;
}

} // namespace

// ============================================================================
// Descriptor Validation Methods (Codex Wave 3 & Critical Review #3 P0.4)
// ============================================================================

void DoryLinearDesc::validate() const {
    if (M == 0u) return;
    if (!x.valid() || !y.valid() || weight == nullptr ||
        weight->entry == nullptr || weight->mtl_buffer_raw == nullptr) {
        throw std::invalid_argument("DoryLinearDesc: null input, output, or weight buffer");
    }
    const auto& e = *weight->entry;
    if (e.shape.size() != 2u || e.shape[0] <= 0 || e.shape[1] <= 0) {
        throw std::invalid_argument("DoryLinearDesc: weight must be a 2D [N, K] tensor (" + e.name + ")");
    }
    const uint64_t N64 = static_cast<uint64_t>(e.shape[0]);
    const uint64_t K64 = static_cast<uint64_t>(e.shape[1]);
    if (N64 > UINT32_MAX || K64 > UINT32_MAX) {
        throw std::invalid_argument("DoryLinearDesc: weight shape exceeds uint32 (" + e.name + ")");
    }
    const uint32_t N = static_cast<uint32_t>(N64);
    const uint32_t K = static_cast<uint32_t>(K64);

    const bool is_bf16 = (e.dtype == DType::BF16);
    const bool is_affine_g64 = (e.dtype == DType::AFFINE8_G64 ||
                                e.dtype == DType::AFFINE6_G64 ||
                                e.dtype == DType::AFFINE4_G64);
    const bool is_lm5 = (e.dtype == DType::RHT128_LM5_G128);
    const bool is_a6_inline = (e.dtype == DType::AFFINE6_G64_T_INLINE);
    if (!is_bf16 && !is_affine_g64 && !is_lm5 && !is_a6_inline) {
        throw std::invalid_argument("DoryLinearDesc: unsupported weight dtype " +
                                    std::string(dtype_name(e.dtype)) + " on " + e.name);
    }
    if (is_affine_g64 && (K & 63u) != 0u) {
        throw std::invalid_argument("DoryLinearDesc: quantized g=64 weight K must be a multiple of 64 (" + e.name + ")");
    }
    if (is_lm5) {
        if ((K % kRhtLm5GroupSize) != 0u) {
            throw std::invalid_argument("DoryLinearDesc: RHT128_LM5_G128 weight K must be a multiple of 128 (" + e.name + ")");
        }
        if (e.rht_seed == 0u) {
            throw std::invalid_argument("DoryLinearDesc: RHT128_LM5_G128 weight requires non-zero rht_seed (" + e.name + ")");
        }
    }
    if (is_a6_inline) {
        if ((N % kAffine6TInlineTileRows) != 0u || (K & 63u) != 0u) {
            throw std::invalid_argument(
                "DoryLinearDesc: AFFINE6_G64_T_INLINE requires N % 256 == 0 and K % 64 == 0 (" + e.name + ")");
        }
        if (e.sb_bytes != 0u || e.sb_offset != 0u || weight->sb_offset != 0u) {
            throw std::invalid_argument(
                "DoryLinearDesc: AFFINE6_G64_T_INLINE must have sb_bytes == 0 and sb_offset == 0 (" + e.name + ")");
        }
    }
    if (is_bf16 && M <= 4u && (K & 7u) != 0u) {
        throw std::invalid_argument("DoryLinearDesc: BF16 GEMV requires K % 8 == 0 (" + e.name + ")");
    }
    if (is_affine_g64 && e.sb_bytes == 0u) {
        throw std::invalid_argument("DoryLinearDesc: quantized weight missing scale/bias table (" + e.name + ")");
    }

    // Physical weight buffer bounds verification (data + scale/bias planes)
    const uint64_t numel = checked_mul_u64(N64, K64, "DoryLinearDesc.weight.numel");
    uint64_t w_data_req = 0;
    uint64_t w_sb_req = 0;
    if (is_bf16) {
        w_data_req = checked_mul_u64(numel, sizeof(uint16_t), "DoryLinearDesc.weight.data");
    } else if (is_affine_g64) {
        const uint64_t n_grp = numel / kGroupSize;
        const uint64_t grp_b = (e.dtype == DType::AFFINE8_G64) ? kAffine8GroupBytes
                             : (e.dtype == DType::AFFINE6_G64) ? kAffine6GroupBytes
                                                               : kAffine4GroupBytes;
        w_data_req = checked_mul_u64(n_grp, grp_b, "DoryLinearDesc.weight.data");
        w_sb_req = checked_mul_u64(n_grp, sizeof(AffineScaleBias), "DoryLinearDesc.weight.sb");
    } else if (is_lm5) {
        const uint64_t n_grp = numel / kRhtLm5GroupSize;
        w_data_req = checked_mul_u64(n_grp, kRhtLm5GroupBytes, "DoryLinearDesc.weight.data");
        w_sb_req = checked_mul_u64(n_grp, sizeof(uint16_t), "DoryLinearDesc.weight.sb");
        if (e.sb_bytes != w_sb_req) {
            throw std::invalid_argument(
                "DoryLinearDesc: RHT128_LM5_G128 sb_bytes mismatch (got " + std::to_string(e.sb_bytes) +
                ", expected " + std::to_string(w_sb_req) + " on " + e.name + ")");
        }
    } else {
        // AFFINE6_G64_T_INLINE: K x (N/256) x 208 B, inline scale/bias
        const uint64_t total_tiles = checked_mul_u64(K64, N64 / kAffine6TInlineTileRows, "DoryLinearDesc.weight.tiles");
        w_data_req = checked_mul_u64(total_tiles, kAffine6TInlineTileBytes, "DoryLinearDesc.weight.data");
    }
    require_slice_bounds(
        DoryBufferSlice{weight->mtl_buffer_raw, weight->data_offset},
        w_data_req, "DoryLinearDesc.weight.data");
    if (is_affine_g64 || is_lm5) {
        require_slice_bounds(
            DoryBufferSlice{weight->mtl_buffer_raw, weight->sb_offset},
            w_sb_req, "DoryLinearDesc.weight.sb");
    }

    const uint64_t end_col = checked_add_u64(col_offset, N64, "DoryLinearDesc.col_offset+N");
    const uint64_t stride64 = (out_stride != 0u) ? uint64_t(out_stride) : end_col;
    if (stride64 > UINT32_MAX || end_col > stride64) {
        throw std::invalid_argument("DoryLinearDesc: col_offset + N exceeds out_stride");
    }

    const bool needs_epi_vec = (epilogue == DoryLinearEpilogue::BiasAdd ||
                                epilogue == DoryLinearEpilogue::GateResAdd ||
                                epilogue == DoryLinearEpilogue::AdapterGateMul);
    const bool needs_aux_in  = (epilogue == DoryLinearEpilogue::ResAdd ||
                                epilogue == DoryLinearEpilogue::GateResAdd);
    if (needs_epi_vec && !epi_vec.valid()) {
        throw std::invalid_argument("DoryLinearDesc: epilogue requires valid epi_vec buffer");
    }
    if (needs_aux_in && !aux_in.valid()) {
        throw std::invalid_argument("DoryLinearDesc: epilogue requires valid aux_in buffer");
    }
    if (out_is_f32 && epilogue != DoryLinearEpilogue::None && epilogue != DoryLinearEpilogue::BiasAdd) {
        throw std::invalid_argument("DoryLinearDesc: out_is_f32 only valid with None or BiasAdd epilogue");
    }

    const uint64_t x_bytes = checked_mul_u64(
        checked_mul_u64(M, K64, "DoryLinearDesc.x"), sizeof(uint16_t), "DoryLinearDesc.x");
    const uint64_t y_elem_sz = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t y_bytes = checked_mul_u64(
        checked_mul_u64(M, stride64, "DoryLinearDesc.y"), y_elem_sz, "DoryLinearDesc.y");
    require_slice_bounds(x, x_bytes, "DoryLinearDesc.x");
    require_slice_bounds(y, y_bytes, "DoryLinearDesc.y");
    if (needs_epi_vec) {
        require_slice_bounds(epi_vec, checked_mul_u64(N64, sizeof(uint16_t), "DoryLinearDesc.epi_vec"),
                             "DoryLinearDesc.epi_vec");
    }
    if (needs_aux_in) {
        const uint64_t aux_bytes = checked_mul_u64(
            checked_mul_u64(M, stride64, "DoryLinearDesc.aux_in"), sizeof(uint16_t), "DoryLinearDesc.aux_in");
        require_slice_bounds(aux_in, aux_bytes, "DoryLinearDesc.aux_in");
    }
}

void DoryRht128Desc::validate() const {
    if (M == 0u) return;
    if (K == 0u || (K % kRhtLm5GroupSize) != 0u) {
        throw std::invalid_argument("DoryRht128Desc: K must be a positive multiple of 128");
    }
    if (seed == 0u) {
        throw std::invalid_argument("DoryRht128Desc: seed must be non-zero");
    }
    const uint64_t bytes = checked_mul_u64(
        checked_mul_u64(M, K, "DoryRht128Desc.bytes"), sizeof(uint16_t), "DoryRht128Desc.bytes");
    require_slice_bounds(x, bytes, "DoryRht128Desc.x");
    require_slice_bounds(y, bytes, "DoryRht128Desc.y");
    if (x.buf == y.buf && x.offset != y.offset &&
        ranges_overlap_same_buf(x, bytes, y, bytes, "DoryRht128Desc.overlap")) {
        throw std::invalid_argument("DoryRht128Desc: x and y partially overlap on the same MTLBuffer");
    }
}

void DoryGdpDesc::validate() const {
    if (M_per_slot == 0u || num_slots == 0u) return;
    if (conv_w == nullptr || a_log == nullptr || dt_bias == nullptr || norm_w == nullptr) {
        throw std::invalid_argument("DoryGdpDesc: null GDP weight tensor pointer");
    }
    require_bf16_tensor(*conv_w, "DoryGdpDesc.conv_w");
    require_bf16_tensor(*a_log, "DoryGdpDesc.a_log");
    require_bf16_tensor(*dt_bias, "DoryGdpDesc.dt_bias");
    require_bf16_tensor(*norm_w, "DoryGdpDesc.norm_w");

    if (conv_w->entry->numel() != int64_t(kDoryGdpConvDim) * int64_t(kDoryGdpConvK)) {
        throw std::invalid_argument("DoryGdpDesc.conv_w: expected [11264, 4] BF16");
    }
    if (a_log->entry->numel() != int64_t(kDoryGdpNumVHeads) ||
        dt_bias->entry->numel() != int64_t(kDoryGdpNumVHeads)) {
        throw std::invalid_argument("DoryGdpDesc: A_log / dt_bias must have 96 elements");
    }
    if (norm_w->entry->numel() != int64_t(kDoryHiddenSize)) {
        throw std::invalid_argument("DoryGdpDesc.norm_w: expected 3072 elements");
    }
    require_slice_bounds(DoryBufferSlice::from_tensor(*conv_w),
                         uint64_t(kDoryGdpConvDim) * uint64_t(kDoryGdpConvK) * sizeof(uint16_t),
                         "DoryGdpDesc.conv_w");
    require_slice_bounds(DoryBufferSlice::from_tensor(*a_log),
                         uint64_t(kDoryGdpNumVHeads) * sizeof(uint16_t), "DoryGdpDesc.a_log");
    require_slice_bounds(DoryBufferSlice::from_tensor(*dt_bias),
                         uint64_t(kDoryGdpNumVHeads) * sizeof(uint16_t), "DoryGdpDesc.dt_bias");
    require_slice_bounds(DoryBufferSlice::from_tensor(*norm_w),
                         uint64_t(kDoryHiddenSize) * sizeof(uint16_t), "DoryGdpDesc.norm_w");

    if (vkqz_stride < kDoryGdpVkqzDim || ab_stride < kDoryGdpAbDim) {
        throw std::invalid_argument("DoryGdpDesc: vkqz_stride < 14336 or ab_stride < 384");
    }
    if (slot_s_stride_elems < kDoryGdpStateElems || slot_conv_stride_elems < kDoryGdpConvStateElems) {
        throw std::invalid_argument("DoryGdpDesc: slot_s_stride_elems or slot_conv_stride_elems below minimum state size");
    }
    if ((slot_s_stride_elems & 3ULL) != 0ULL) {
        throw std::invalid_argument("DoryGdpDesc: slot_s_stride_elems must be a multiple of 4 (float4 alignment)");
    }

    const uint64_t M_total = checked_mul_u64(num_slots, M_per_slot, "DoryGdpDesc.M_total");
    require_slice_bounds(
        vkqz, checked_mul_u64(checked_mul_u64(M_total, vkqz_stride, "DoryGdpDesc.vkqz"),
                              sizeof(uint16_t), "DoryGdpDesc.vkqz"), "DoryGdpDesc.vkqz");
    require_slice_bounds(
        ab, checked_mul_u64(checked_mul_u64(M_total, ab_stride, "DoryGdpDesc.ab"),
                            sizeof(uint16_t), "DoryGdpDesc.ab"), "DoryGdpDesc.ab");
    const uint64_t m_out_mult = capture_ungated_o ? 2ULL : 1ULL;
    require_slice_bounds(
        m_out_f32, checked_mul_u64(checked_mul_u64(M_total, m_out_mult, "DoryGdpDesc.m_out_f32"),
                                   uint64_t(kDoryHiddenSize) * sizeof(float), "DoryGdpDesc.m_out_f32"),
        "DoryGdpDesc.m_out_f32");
    require_slice_bounds(
        gnorm_out, checked_mul_u64(M_total, uint64_t(kDoryHiddenSize) * sizeof(uint16_t), "DoryGdpDesc.gnorm_out"),
        "DoryGdpDesc.gnorm_out");

    if (!conv_in.valid() || !conv_out.valid() || !s_in.valid() || !s_out.valid()) {
        throw std::invalid_argument("DoryGdpDesc: null conv_in, conv_out, s_in, or s_out buffer");
    }

    // Validate indirect slot_ids buffer & determine max physical slot accessed
    uint64_t max_slot_id = uint64_t(num_slots - 1u);
    if (slot_ids.valid()) {
        require_slice_bounds(slot_ids, checked_mul_u64(num_slots, sizeof(int32_t), "DoryGdpDesc.slot_ids"),
                             "DoryGdpDesc.slot_ids");
        const uint8_t* raw = require_host_metadata_ptr(slot_ids, "DoryGdpDesc.slot_ids");
        max_slot_id = 0u;
        std::unordered_set<int32_t> seen;
        seen.reserve(num_slots);
        for (uint32_t s = 0; s < num_slots; ++s) {
            int32_t sid = 0;
            std::memcpy(&sid, raw + size_t(s) * sizeof(int32_t), sizeof(int32_t));
            if (sid < 0) {
                throw std::invalid_argument("DoryGdpDesc.slot_ids: negative slot_id");
            }
            if (!seen.insert(sid).second) {
                throw std::invalid_argument("DoryGdpDesc.slot_ids: duplicate slot_id in batch");
            }
            max_slot_id = std::max(max_slot_id, uint64_t(sid));
        }
    }

    if (ring_size > 0u) {
        if (M_per_slot >= ring_size) {
            throw std::invalid_argument("DoryGdpDesc: ring_size must be > M_per_slot");
        }
        if (force_prefill_path || capture_ungated_o) {
            throw std::invalid_argument("DoryGdpDesc: prefill/debug-o path incompatible with ring_size > 0");
        }
        if (!cur_rings.valid()) {
            throw std::invalid_argument("DoryGdpDesc: cur_rings buffer required when ring_size > 0");
        }
        require_slice_bounds(cur_rings, checked_mul_u64(num_slots, sizeof(uint32_t), "DoryGdpDesc.cur_rings"),
                             "DoryGdpDesc.cur_rings");
        const uint8_t* raw = require_host_metadata_ptr(cur_rings, "DoryGdpDesc.cur_rings");
        for (uint32_t s = 0; s < num_slots; ++s) {
            uint32_t cr = 0;
            std::memcpy(&cr, raw + size_t(s) * sizeof(uint32_t), sizeof(uint32_t));
            if (cr >= ring_size) {
                throw std::invalid_argument(
                    "DoryGdpDesc.cur_rings: cur_ring=" + std::to_string(cr) +
                    " >= ring_size=" + std::to_string(ring_size));
            }
        }
    }

    // Physical buffer capacity checks for s_in / s_out / conv_in / conv_out!
    const uint64_t ring_mult = (ring_size > 0u) ? uint64_t(ring_size) : 1ULL;
    const uint64_t last_entry = checked_add_u64(
        checked_mul_u64(max_slot_id, ring_mult, "DoryGdpDesc.last_entry"),
        ring_mult - 1ULL, "DoryGdpDesc.last_entry");
    const uint64_t s_req_elems = checked_add_u64(
        checked_mul_u64(last_entry, slot_s_stride_elems, "DoryGdpDesc.s_req"),
        kDoryGdpStateElems, "DoryGdpDesc.s_req");
    const uint64_t c_req_elems = checked_add_u64(
        checked_mul_u64(last_entry, slot_conv_stride_elems, "DoryGdpDesc.c_req"),
        kDoryGdpConvStateElems, "DoryGdpDesc.c_req");
    const uint64_t s_req_bytes = checked_mul_u64(s_req_elems, sizeof(float), "DoryGdpDesc.s_req_bytes");
    const uint64_t c_req_bytes = checked_mul_u64(c_req_elems, sizeof(uint16_t), "DoryGdpDesc.c_req_bytes");

    require_slice_bounds(s_in, s_req_bytes, "DoryGdpDesc.s_in");
    require_slice_bounds(s_out, s_req_bytes, "DoryGdpDesc.s_out");
    require_slice_bounds(conv_in, c_req_bytes, "DoryGdpDesc.conv_in");
    require_slice_bounds(conv_out, c_req_bytes, "DoryGdpDesc.conv_out");

    // Codex P0.6 + Critical Review #3/#4 P0.4:
    //   - Non-ring mode (ring_size <= 1): conv_in/conv_out MUST be strictly disjoint;
    //     s_in/s_out MUST be identical (exact in-place) OR strictly disjoint.
    //   - Ring mode (ring_size > 1): BOTH conv_in/conv_out AND s_in/s_out MUST be either
    //     the exact same ring base (identical buffer & offset, writing distinct ring slot
    //     (cur_ring + 1 + m) % ring_size) OR strictly disjoint byte ranges (reject shifted overlaps!).
    if (ring_size <= 1u) {
        if (ranges_overlap_same_buf(conv_in, c_req_bytes, conv_out, c_req_bytes, "DoryGdpDesc.conv_overlap")) {
            throw std::invalid_argument(
                "DoryGdpDesc: conv_in and conv_out byte ranges overlap (cross-TG conv1d race)"
            );
        }
        if (s_in.buf == s_out.buf && s_in.offset != s_out.offset &&
            ranges_overlap_same_buf(s_in, s_req_bytes, s_out, s_req_bytes, "DoryGdpDesc.s_overlap")) {
            throw std::invalid_argument(
                "DoryGdpDesc: s_in and s_out partially overlap on the same MTLBuffer"
            );
        }
    } else {
        if (conv_in.buf == conv_out.buf && conv_in.offset != conv_out.offset &&
            ranges_overlap_same_buf(conv_in, c_req_bytes, conv_out, c_req_bytes, "DoryGdpDesc.conv_ring_overlap")) {
            throw std::invalid_argument(
                "DoryGdpDesc: conv_in and conv_out ring slices partially overlap on the same MTLBuffer"
            );
        }
        if (s_in.buf == s_out.buf && s_in.offset != s_out.offset &&
            ranges_overlap_same_buf(s_in, s_req_bytes, s_out, s_req_bytes, "DoryGdpDesc.s_ring_overlap")) {
            throw std::invalid_argument(
                "DoryGdpDesc: s_in and s_out ring slices partially overlap on the same MTLBuffer"
            );
        }
    }

    const bool use_prefill = (ring_size == 0u) && (force_prefill_path || capture_ungated_o || (M_per_slot > 4u));
    if (use_prefill) {
        if (num_slots != 1u || ring_size != 0u) {
            throw std::invalid_argument("DoryGdpDesc: prefill path requires num_slots == 1 and ring_size == 0");
        }
        require_slice_bounds(
            conv_act_scratch,
            checked_mul_u64(M_per_slot, uint64_t(kDoryGdpConvDim) * sizeof(uint16_t), "DoryGdpDesc.conv_act_scratch"),
            "DoryGdpDesc.conv_act_scratch");
        if (use_wy_prefill && M_per_slot >= 16u) {
            require_slice_bounds(wy_scratch, dory_gdp_wy_scratch_bytes(M_per_slot), "DoryGdpDesc.wy_scratch");
        }
    }
}

void DoryKvPoolDesc::validate() const {
    if (!kv_pool.valid() || !page_table.valid()) {
        throw std::invalid_argument("DoryKvPoolDesc: null kv_pool or page_table buffer");
    }
    if (num_kv_planes == 0u || kv_plane_idx >= num_kv_planes) {
        throw std::invalid_argument("DoryKvPoolDesc: invalid kv_plane_idx / num_kv_planes");
    }
    if (max_pages == 0u) {
        throw std::invalid_argument("DoryKvPoolDesc: max_pages must be > 0");
    }
    const uint64_t plane_b = (kv_quant == DoryKvQuant::Q8_0_G64)
        ? kDoryKvQ8PlaneBytes
        : kDoryKvBf16PlaneBytes;
    const uint64_t page_b = checked_mul_u64(num_kv_planes, plane_b, "DoryKvPoolDesc.page_bytes");
    require_slice_bounds(kv_pool, page_b, "DoryKvPoolDesc.kv_pool");
    require_slice_bounds(page_table, checked_mul_u64(max_pages, sizeof(int32_t), "DoryKvPoolDesc.page_table"),
                         "DoryKvPoolDesc.page_table");
    (void)require_host_metadata_ptr(page_table, "DoryKvPoolDesc.page_table");
}

void DoryGqaDesc::validate() const {
    if (M_per_slot == 0u || num_slots == 0u) return;
    kv.validate();
    if (qkv_stride < kDoryHiddenSize) {
        throw std::invalid_argument("DoryGqaDesc: qkv_stride must be >= 3072");
    }
    const uint64_t total_tokens = checked_mul_u64(num_slots, M_per_slot, "DoryGqaDesc.total_tokens");
    require_slice_bounds(
        qkv, checked_mul_u64(checked_mul_u64(total_tokens, qkv_stride, "DoryGqaDesc.qkv"),
                             sizeof(uint16_t), "DoryGqaDesc.qkv"), "DoryGqaDesc.qkv");
    require_slice_bounds(
        attn_out, checked_mul_u64(total_tokens, uint64_t(kDoryHiddenSize) * sizeof(uint16_t), "DoryGqaDesc.attn_out"),
        "DoryGqaDesc.attn_out");
    if (partial_o.valid()) {
        require_slice_offset_in_bounds(partial_o, "DoryGqaDesc.partial_o");
    }
    if (partial_ml.valid()) {
        require_slice_offset_in_bounds(partial_ml, "DoryGqaDesc.partial_ml");
    }

    const uint64_t phys_pages = kv_pool_physical_pages(kv);
    const uint8_t* pt_raw = require_host_metadata_ptr(kv.page_table, "DoryGqaDesc.page_table");
    const bool use_splitkv = force_splitkv || (num_slots > 1u) || (M_per_slot <= 15u);

    if (use_splitkv) {
        require_slice_bounds(pos_table, checked_mul_u64(total_tokens, sizeof(int32_t), "DoryGqaDesc.pos_table"),
                             "DoryGqaDesc.pos_table");
        if (slot_table.valid()) {
            require_slice_bounds(slot_table, checked_mul_u64(total_tokens, sizeof(int32_t), "DoryGqaDesc.slot_table"),
                                 "DoryGqaDesc.slot_table");
        }

        const uint8_t* pos_raw = require_host_metadata_ptr(pos_table, "DoryGqaDesc.pos_table");
        const uint8_t* slot_raw = slot_table.valid()
            ? require_host_metadata_ptr(slot_table, "DoryGqaDesc.slot_table")
            : nullptr;
        uint64_t max_slot = slot_table.valid() ? 0ULL : uint64_t(fixed_slot_id);

        if (slot_raw != nullptr) {
            for (uint64_t i = 0; i < total_tokens; ++i) {
                int32_t sid = 0;
                std::memcpy(&sid, slot_raw + i * sizeof(int32_t), sizeof(int32_t));
                if (sid < 0) {
                    throw std::invalid_argument("DoryGqaDesc.slot_table: negative slot_id");
                }
                max_slot = std::max(max_slot, uint64_t(sid));
            }
        }
        const uint64_t pt_slots_req = checked_mul_u64(
            checked_add_u64(max_slot, 1ULL, "DoryGqaDesc.page_table"),
            checked_mul_u64(kv.max_pages, sizeof(int32_t), "DoryGqaDesc.page_table"),
            "DoryGqaDesc.page_table");
        require_slice_bounds(kv.page_table, pt_slots_req, "DoryGqaDesc.page_table");

        for (uint64_t i = 0; i < total_tokens; ++i) {
            int32_t pos = 0;
            std::memcpy(&pos, pos_raw + i * sizeof(int32_t), sizeof(int32_t));
            if (pos < 0) {
                throw std::invalid_argument("DoryGqaDesc.pos_table: negative token position");
            }
            const uint32_t max_lpg = uint32_t(pos) >> 6u;
            if (max_lpg >= kv.max_pages) {
                throw std::invalid_argument("DoryGqaDesc.pos_table: position exceeds kv.max_pages");
            }
            uint32_t sid = fixed_slot_id;
            if (slot_raw != nullptr) {
                int32_t s_i32 = 0;
                std::memcpy(&s_i32, slot_raw + i * sizeof(int32_t), sizeof(int32_t));
                sid = static_cast<uint32_t>(s_i32);
            }
            const size_t row_off = size_t(sid) * size_t(kv.max_pages);
            for (uint32_t lp = 0; lp <= max_lpg; ++lp) {
                int32_t pid = 0;
                std::memcpy(&pid, pt_raw + (row_off + lp) * sizeof(int32_t), sizeof(int32_t));
                if (pid < 0 || uint64_t(pid) >= phys_pages) {
                    throw std::invalid_argument(
                        "DoryGqaDesc: page_table entry out of physical KV pool bounds");
                }
            }
        }
    } else {
        if (num_slots != 1u) {
            throw std::invalid_argument("DoryGqaDesc: FlashAttention prefill requires num_slots == 1");
        }
        const uint64_t total_kv = checked_add_u64(past_len, M_per_slot, "DoryGqaDesc.past_len+M");
        const uint64_t needed_pages = (total_kv + uint64_t(kDoryKvPageTokens) - 1ULL) / uint64_t(kDoryKvPageTokens);
        if (needed_pages > uint64_t(kv.max_pages)) {
            throw std::invalid_argument("DoryGqaDesc: past_len + M exceeds kv.max_pages");
        }
        const uint64_t pt_req = checked_mul_u64(
            checked_add_u64(fixed_slot_id, 1ULL, "DoryGqaDesc.page_table"),
            checked_mul_u64(kv.max_pages, sizeof(int32_t), "DoryGqaDesc.page_table"),
            "DoryGqaDesc.page_table");
        require_slice_bounds(kv.page_table, pt_req, "DoryGqaDesc.page_table");
        const size_t row_off = size_t(fixed_slot_id) * size_t(kv.max_pages);
        for (uint64_t lp = 0; lp < needed_pages; ++lp) {
            int32_t pid = 0;
            std::memcpy(&pid, pt_raw + (row_off + lp) * sizeof(int32_t), sizeof(int32_t));
            if (pid < 0 || uint64_t(pid) >= phys_pages) {
                throw std::invalid_argument(
                    "DoryGqaDesc: FlashAttn page_table entry out of physical KV pool bounds");
            }
        }
    }
}

// ============================================================================
// DoryKernelDispatcher Construction (PSO Pre-Loading)
// ============================================================================

DoryKernelDispatcher::DoryKernelDispatcher(const MetalContext& ctx) : ctx_(ctx) {
    pso_.embed_bf16             = ctx_.mtl_pipeline_raw("dory_embed_bf16");
    pso_.rmsnorm_bf16           = ctx_.mtl_pipeline_raw("dory_rmsnorm_bf16");
    pso_.rmsnorm_film_bf16      = ctx_.mtl_pipeline_raw("dory_rmsnorm_film_bf16");
    pso_.loop_seam_entry        = ctx_.mtl_pipeline_raw("dory_loop_seam_entry");
    pso_.state_update_exit      = ctx_.mtl_pipeline_raw("dory_state_update_exit");
    pso_.adapter_gate_mul       = ctx_.mtl_pipeline_raw("dory_adapter_gate_mul");
    pso_.add_bf16               = ctx_.mtl_pipeline_raw("dory_add_bf16");
    pso_.residual_gate_add      = ctx_.mtl_pipeline_raw("dory_residual_gate_add");
    pso_.relu2_bf16             = ctx_.mtl_pipeline_raw("dory_relu2_bf16");

    pso_.linear_bf16_gemv_m1      = ctx_.mtl_pipeline_raw("dory_linear_bf16_gemv_m1");
    pso_.linear_bf16_gemv_sk_m1   = ctx_.mtl_pipeline_raw("dory_linear_bf16_gemv_sk_m1");
    pso_.linear_bf16_gemv_k256_m1 = ctx_.mtl_pipeline_raw("dory_linear_bf16_gemv_k256_m1");
    pso_.linear_bf16_gemv_m4         = ctx_.mtl_pipeline_raw("dory_linear_bf16_gemv_m4");
    pso_.linear_bf16_nax             = ctx_.mtl_pipeline_raw("dory_linear_bf16_nax");
    pso_.linear_bf16_nax_sk_part_m64 = ctx_.mtl_pipeline_raw("dory_linear_bf16_nax_sk_part_m64");

    pso_.linear_a8_gemv_m1        = ctx_.mtl_pipeline_raw("dory_linear_a8_gemv_m1");
    pso_.linear_a8_gemv_sk_m1     = ctx_.mtl_pipeline_raw("dory_linear_a8_gemv_sk_m1");
    pso_.linear_a8_gemv_k256_m1   = ctx_.mtl_pipeline_raw("dory_linear_a8_gemv_k256_m1");
    pso_.linear_a8_gemv_m4        = ctx_.mtl_pipeline_raw("dory_linear_a8_gemv_m4");
    pso_.linear_a8_nax            = ctx_.mtl_pipeline_raw("dory_linear_a8_nax");

    pso_.linear_a6_gemv_m1      = ctx_.mtl_pipeline_raw("dory_linear_a6_gemv_m1");
    pso_.linear_a6_gemv_k256_m1 = ctx_.mtl_pipeline_raw("dory_linear_a6_gemv_k256_m1");
    pso_.linear_a6_gemv_sk_m1   = ctx_.mtl_pipeline_raw("dory_linear_a6_gemv_sk_m1");
    pso_.linear_a6_gemv_m4      = ctx_.mtl_pipeline_raw("dory_linear_a6_gemv_m4");
    pso_.linear_a6_nax          = ctx_.mtl_pipeline_raw("dory_linear_a6_nax");
    pso_.linear_a6_nax_m64      = ctx_.mtl_pipeline_raw("dory_linear_a6_nax_m64");

    pso_.linear_a4_gemv_m1      = ctx_.mtl_pipeline_raw("dory_linear_a4_gemv_m1");
    pso_.linear_a4_gemv_m4      = ctx_.mtl_pipeline_raw("dory_linear_a4_gemv_m4");
    pso_.linear_a4_nax          = ctx_.mtl_pipeline_raw("dory_linear_a4_nax");

    pso_.gdp_h3_decode          = ctx_.mtl_pipeline_raw("dory_gdp_h3_decode");
    pso_.gdp_group_rmsnorm      = ctx_.mtl_pipeline_raw("dory_gdp_group_rmsnorm");
    pso_.gdp_group_rmsnorm_bf16 = ctx_.mtl_pipeline_raw("dory_gdp_group_rmsnorm_bf16");
    pso_.gdp_conv1d_silu_prefill= ctx_.mtl_pipeline_raw("dory_gdp_conv1d_silu_prefill");
    pso_.gdp_h3_prefill_seq     = ctx_.mtl_pipeline_raw("dory_gdp_h3_prefill_seq");
    pso_.gdp_wy_prep_gram       = ctx_.mtl_pipeline_raw("dory_gdp_wy_prep_gram");
    pso_.gdp_h3_prefill_wy_nax  = ctx_.mtl_pipeline_raw("dory_gdp_h3_prefill_wy_nax");

    pso_.kv_write_bf16          = ctx_.mtl_pipeline_raw("dory_kv_write_bf16");
    pso_.kv_write_q8_g64        = ctx_.mtl_pipeline_raw("dory_kv_write_q8_g64");
    pso_.gqa_splitkv_bf16       = ctx_.mtl_pipeline_raw("dory_gqa_splitkv_bf16");
    pso_.gqa_splitkv_q8         = ctx_.mtl_pipeline_raw("dory_gqa_splitkv_q8");
    pso_.gqa_splitkv_reduce     = ctx_.mtl_pipeline_raw("dory_gqa_splitkv_reduce");
    pso_.gqa_flash_prefill_bf16 = ctx_.mtl_pipeline_raw("dory_gqa_flash_prefill_bf16");
    pso_.gqa_flash_prefill_q8   = ctx_.mtl_pipeline_raw("dory_gqa_flash_prefill_q8");

    pso_.argmax_f32_stage1      = ctx_.mtl_pipeline_raw("dory_argmax_f32_stage1");
    pso_.argmax_f32_stage2      = ctx_.mtl_pipeline_raw("dory_argmax_f32_stage2");
    pso_.argmax_f32             = ctx_.mtl_pipeline_raw("dory_argmax_f32");

    pso_.build_down_t_bf16_from_bf16 = ctx_.mtl_pipeline_raw("dory_build_down_t_bf16_from_bf16");
    pso_.build_down_t_bf16_from_a8   = ctx_.mtl_pipeline_raw("dory_build_down_t_bf16_from_a8");
    pso_.build_down_t_bf16_from_a6   = ctx_.mtl_pipeline_raw("dory_build_down_t_bf16_from_a6");
    pso_.build_down_t_bf16_from_a4   = ctx_.mtl_pipeline_raw("dory_build_down_t_bf16_from_a4");
    pso_.compact_relu2_nonzero           = ctx_.mtl_pipeline_raw("dory_compact_relu2_nonzero");
    pso_.compact_relu2_nonzero_m1_k12288 = ctx_.mtl_pipeline_raw("dory_compact_relu2_nonzero_m1_k12288");
    pso_.mlp_down_sparse_bf16_m1         = ctx_.mtl_pipeline_raw("dory_mlp_down_sparse_bf16_m1");
    pso_.mlp_down_sparse_bf16_m4     = ctx_.mtl_pipeline_raw("dory_mlp_down_sparse_bf16_m4");

    pso_.quantize_act_i8_g64       = ctx_.mtl_pipeline_raw("dory_quantize_act_i8_g64");
    pso_.linear_a8_nax_i8_m32      = ctx_.mtl_pipeline_raw("dory_linear_a8_nax_i8_m32");
    pso_.linear_a8_nax_i8_m64      = ctx_.mtl_pipeline_raw("dory_linear_a8_nax_i8_m64");
    pso_.linear_a6_nax_i8_m32      = ctx_.mtl_pipeline_raw("dory_linear_a6_nax_i8_m32");
    pso_.linear_a6_nax_i8_m64      = ctx_.mtl_pipeline_raw("dory_linear_a6_nax_i8_m64");

    pso_.dequant_a8_to_bf16        = ctx_.mtl_pipeline_raw("dory_dequant_a8_to_bf16");
    pso_.dequant_a6_to_bf16        = ctx_.mtl_pipeline_raw("dory_dequant_a6_to_bf16");
    pso_.dequant_lm5_to_bf16       = ctx_.mtl_pipeline_raw("dory_dequant_lm5_to_bf16");
    pso_.dequant_a6_inline_transpose_64x64 = ctx_.mtl_pipeline_raw("dory_dequant_a6_inline_transpose_64x64");
    pso_.linear_bf16_nax_dynamic   = ctx_.mtl_pipeline_raw("dory_linear_bf16_nax_dynamic");
    pso_.quantize_rows_sym_i8      = ctx_.mtl_pipeline_raw("dory_quantize_rows_sym_i8");
    pso_.dequant_a8_to_row_i8      = ctx_.mtl_pipeline_raw("dory_dequant_a8_to_row_i8");
    pso_.dequant_a6_to_row_i8      = ctx_.mtl_pipeline_raw("dory_dequant_a6_to_row_i8");
    pso_.linear_i8_nax_dynamic     = ctx_.mtl_pipeline_raw("dory_linear_i8_nax_dynamic");

    pso_.rht128_bf16                   = ctx_.mtl_pipeline_raw("dory_rht128_bf16");
    pso_.rmsnorm_film_rht128_bf16      = ctx_.mtl_pipeline_raw("dory_rmsnorm_film_rht128_bf16");
    pso_.gdp_group_rmsnorm_rht128_bf16 = ctx_.mtl_pipeline_raw("dory_gdp_group_rmsnorm_rht128_bf16");
    pso_.linear_lm5_gemv_m1            = ctx_.mtl_pipeline_raw("dory_linear_lm5_gemv_m1");
    pso_.linear_lm5_gemv_nr1_m1        = ctx_.mtl_pipeline_raw("dory_linear_lm5_gemv_nr1_m1");
    pso_.linear_lm5_gemv_k256_m1       = ctx_.mtl_pipeline_raw("dory_linear_lm5_gemv_k256_m1");
    pso_.linear_lm5_gemv_sk_m1         = ctx_.mtl_pipeline_raw("dory_linear_lm5_gemv_sk_m1");
    pso_.linear_lm5_gemv_m4            = ctx_.mtl_pipeline_raw("dory_linear_lm5_gemv_m4");
    pso_.linear_lm5_nax                = ctx_.mtl_pipeline_raw("dory_linear_lm5_nax");
    pso_.linear_lm5_nax_m64            = ctx_.mtl_pipeline_raw("dory_linear_lm5_nax_m64");
    pso_.linear_lm5_nax_sk_part_m64    = ctx_.mtl_pipeline_raw("dory_linear_lm5_nax_sk_part_m64");
    pso_.adapter_up_resadd_rht128_lm5_m1 = ctx_.mtl_pipeline_raw("dory_adapter_up_resadd_rht128_lm5_m1");
    pso_.linear_a6_inline_gemv_m1      = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_gemv_m1");
    pso_.linear_a6_inline_gemv_m4      = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_gemv_m4");
    pso_.linear_a6_inline_nax          = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_nax");
    pso_.linear_a6_inline_nax_sk_part_m32 = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_nax_sk_part_m32");
    pso_.linear_a6_inline_nax_sk_part_m64 = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_nax_sk_part_m64");
    pso_.linear_a6_inline_nax_sk_reduce   = ctx_.mtl_pipeline_raw("dory_linear_a6_inline_nax_sk_reduce");
    pso_.mlp_down_sparse_a6_inline_m1        = ctx_.mtl_pipeline_raw("dory_mlp_down_sparse_a6_inline_m1");
    pso_.mlp_down_sparse_a6_inline_m4_part   = ctx_.mtl_pipeline_raw("dory_mlp_down_sparse_a6_inline_m4_part");
    pso_.mlp_down_sparse_a6_inline_m4_reduce = ctx_.mtl_pipeline_raw("dory_mlp_down_sparse_a6_inline_m4_reduce");
}

// ============================================================================
// 1. Embedding Lookup
// ============================================================================
void DoryKernelDispatcher::encode_embed(
    void* mtl_encoder_raw,
    DoryBufferSlice token_ids,
    const LoadedTensor& embed_w,
    DoryBufferSlice out_h,
    uint32_t M
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_embed");
    require_bf16_tensor(embed_w, "encode_embed.embed_w");
    if (embed_w.entry->shape.size() != 2u) {
        throw std::invalid_argument("encode_embed: embed_w must be 2D [vocab, hidden]");
    }
    const uint32_t vocab_size = static_cast<uint32_t>(embed_w.entry->shape[0]);
    const uint32_t hidden = static_cast<uint32_t>(embed_w.entry->shape[1]);
    require_slice_bounds(token_ids, uint64_t(M) * sizeof(int32_t), "encode_embed.token_ids");
    require_slice_bounds(out_h, uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t), "encode_embed.out_h");

    DoryEmbedArgs args{M, hidden, vocab_size, 0u};
    [enc setComputePipelineState:as_pso(pso_.embed_bf16)];
    [enc setBuffer:as_buf(token_ids.buf) offset:token_ids.offset atIndex:0];
    [enc setBuffer:as_buf(embed_w.mtl_buffer_raw) offset:embed_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(out_h.buf) offset:out_h.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ============================================================================
// 2. RMSNorm & RMSNorm + FiLM Conditioning
// ============================================================================
void DoryKernelDispatcher::encode_rmsnorm(
    void* mtl_encoder_raw,
    DoryBufferSlice x,
    const LoadedTensor& norm_w,
    DoryBufferSlice y_out,
    uint32_t M,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_rmsnorm");
    require_bf16_tensor(norm_w, "encode_rmsnorm.norm_w");
    const uint32_t hidden = static_cast<uint32_t>(norm_w.entry->numel());
    require_slice_bounds(x, uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t), "encode_rmsnorm.x");
    require_slice_bounds(y_out, uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t), "encode_rmsnorm.y_out");

    DoryNormArgs args{M, hidden, 0u, eps};
    [enc setComputePipelineState:as_pso(pso_.rmsnorm_bf16)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(y_out.buf) offset:y_out.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_rmsnorm_film(
    void* mtl_encoder_raw,
    DoryBufferSlice x,
    const LoadedTensor& norm_w,
    const LoadedTensor& cond_lut,
    uint32_t slot_idx,
    DoryBufferSlice y_out,
    uint32_t M,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_rmsnorm_film");
    require_bf16_tensor(norm_w, "encode_rmsnorm_film.norm_w");
    require_bf16_tensor(cond_lut, "encode_rmsnorm_film.cond_lut");
    const uint32_t hidden = static_cast<uint32_t>(norm_w.entry->numel());
    if (cond_lut.entry->shape.size() != 3u ||
        cond_lut.entry->shape[1] != 3 ||
        cond_lut.entry->shape[2] != int64_t(hidden) ||
        int64_t(slot_idx) >= cond_lut.entry->shape[0]) {
        throw std::invalid_argument("encode_rmsnorm_film: cond_lut shape/slot_idx mismatch");
    }
    require_slice_bounds(x, uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t), "encode_rmsnorm_film.x");
    require_slice_bounds(y_out, uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t), "encode_rmsnorm_film.y_out");

    DoryNormArgs args{M, hidden, slot_idx, eps};
    [enc setComputePipelineState:as_pso(pso_.rmsnorm_film_bf16)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(cond_lut.mtl_buffer_raw) offset:cond_lut.data_offset atIndex:2];
    [enc setBuffer:as_buf(y_out.buf) offset:y_out.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_rmsnorm_film_rht128(
    void* mtl_encoder_raw,
    DoryBufferSlice x,
    const LoadedTensor& norm_w,
    const LoadedTensor& cond_lut,
    uint32_t slot_idx,
    DoryBufferSlice y0_out,
    DoryBufferSlice y0_rot_out,
    uint32_t M,
    uint32_t rht_seed,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_rmsnorm_film_rht128");
    require_bf16_tensor(norm_w, "encode_rmsnorm_film_rht128.norm_w");
    require_bf16_tensor(cond_lut, "encode_rmsnorm_film_rht128.cond_lut");
    const uint32_t hidden = static_cast<uint32_t>(norm_w.entry->numel());
    if (hidden == 0u || (hidden % kRhtLm5GroupSize) != 0u) {
        throw std::invalid_argument("encode_rmsnorm_film_rht128: hidden must be a positive multiple of 128");
    }
    if (rht_seed == 0u) {
        throw std::invalid_argument("encode_rmsnorm_film_rht128: rht_seed must be non-zero");
    }
    if (cond_lut.entry->shape.size() != 3u ||
        cond_lut.entry->shape[1] != 3 ||
        cond_lut.entry->shape[2] != int64_t(hidden) ||
        int64_t(slot_idx) >= cond_lut.entry->shape[0]) {
        throw std::invalid_argument("encode_rmsnorm_film_rht128: cond_lut shape/slot_idx mismatch");
    }
    const uint64_t bytes = checked_mul_u64(
        checked_mul_u64(M, hidden, "encode_rmsnorm_film_rht128.bytes"), sizeof(uint16_t),
        "encode_rmsnorm_film_rht128.bytes");
    require_slice_bounds(x, bytes, "encode_rmsnorm_film_rht128.x");
    require_slice_bounds(y0_out, bytes, "encode_rmsnorm_film_rht128.y0_out");
    require_slice_bounds(y0_rot_out, bytes, "encode_rmsnorm_film_rht128.y0_rot_out");
    if (ranges_overlap_same_buf(y0_out, bytes, y0_rot_out, bytes, "encode_rmsnorm_film_rht128.overlap")) {
        throw std::invalid_argument("encode_rmsnorm_film_rht128: y0_out and y0_rot_out must not overlap");
    }

    DoryNormRhtArgs args{M, hidden, slot_idx, eps, rht_seed, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.rmsnorm_film_rht128_bf16)];
    [enc setBuffer:as_buf(x.buf) offset:x.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(cond_lut.mtl_buffer_raw) offset:cond_lut.data_offset atIndex:2];
    [enc setBuffer:as_buf(y0_out.buf) offset:y0_out.offset atIndex:3];
    [enc setBuffer:as_buf(y0_rot_out.buf) offset:y0_rot_out.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_rht128(
    void* mtl_encoder_raw,
    const DoryRht128Desc& desc
) const {
    encode_rht128_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_rht128_impl(
    void* mtl_encoder_raw,
    const DoryRht128Desc& desc,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_rht128");
    if (validate) {
        desc.validate();
    } else if (desc.seed == 0u || desc.K == 0u || (desc.K % kRhtLm5GroupSize) != 0u) {
        throw std::invalid_argument("encode_rht128: invalid K or zero seed");
    }

    const uint32_t num_blocks = desc.K >> 7u;
    const uint32_t tg_x = (num_blocks <= 2u) ? 32u : ((num_blocks <= 4u) ? 64u : 128u);
    const uint32_t blocks_per_tg = tg_x >> 4u;
    const uint32_t grid_x = (num_blocks + blocks_per_tg - 1u) / blocks_per_tg;

    DoryRht128Args args{desc.M, desc.K, desc.seed, 0u};
    [enc setComputePipelineState:as_pso(pso_.rht128_bf16)];
    [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, desc.M, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
}

// ============================================================================
// 3. Loop Seam Entry & State Update Exit
// ============================================================================
void DoryKernelDispatcher::encode_loop_seam_entry(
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
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_loop_seam_entry");
    require_bf16_tensor(entry_norm_w, "encode_loop_seam_entry.entry_norm_w");
    require_bf16_tensor(seam_lut, "encode_loop_seam_entry.seam_lut");
    const uint32_t hidden = static_cast<uint32_t>(entry_norm_w.entry->numel());
    if (seam_lut.entry->shape.size() != 3u ||
        seam_lut.entry->shape[1] != 4 ||
        seam_lut.entry->shape[2] != int64_t(hidden) ||
        int64_t(rec_slot) >= seam_lut.entry->shape[0]) {
        throw std::invalid_argument("encode_loop_seam_entry: seam_lut shape/rec_slot mismatch");
    }
    const uint64_t bytes = uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t);
    require_slice_bounds(state, bytes, "encode_loop_seam_entry.state");
    require_slice_bounds(h_in, bytes, "encode_loop_seam_entry.h_in");
    require_slice_bounds(u_loop_out, bytes, "encode_loop_seam_entry.u_loop_out");
    require_slice_bounds(x_out, bytes, "encode_loop_seam_entry.x_out");

    DoryLoopSeamArgs args{M, hidden, loop_idx, rec_slot, eps, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.loop_seam_entry)];
    [enc setBuffer:as_buf(state.buf) offset:state.offset atIndex:0];
    [enc setBuffer:as_buf(h_in.buf) offset:h_in.offset atIndex:1];
    [enc setBuffer:as_buf(entry_norm_w.mtl_buffer_raw) offset:entry_norm_w.data_offset atIndex:2];
    [enc setBuffer:as_buf(seam_lut.mtl_buffer_raw) offset:seam_lut.data_offset atIndex:3];
    [enc setBuffer:as_buf(u_loop_out.buf) offset:u_loop_out.offset atIndex:4];
    [enc setBuffer:as_buf(x_out.buf) offset:x_out.offset atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_state_update_exit(
    void* mtl_encoder_raw,
    DoryBufferSlice proj_out,
    const LoadedTensor& base_alpha_raw,
    DoryBufferSlice state_in,
    DoryBufferSlice x_layer_out,
    const LoadedTensor& seam_lut,
    DoryBufferSlice state_out,
    uint32_t M,
    uint32_t rec_slot
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_state_update_exit");
    require_bf16_tensor(base_alpha_raw, "encode_state_update_exit.base_alpha_raw");
    require_bf16_tensor(seam_lut, "encode_state_update_exit.seam_lut");
    const uint32_t hidden = static_cast<uint32_t>(base_alpha_raw.entry->numel());
    if (seam_lut.entry->shape.size() != 3u ||
        seam_lut.entry->shape[1] != 4 ||
        seam_lut.entry->shape[2] != int64_t(hidden) ||
        int64_t(rec_slot) >= seam_lut.entry->shape[0]) {
        throw std::invalid_argument("encode_state_update_exit: seam_lut shape/rec_slot mismatch");
    }
    const uint64_t bytes = uint64_t(M) * uint64_t(hidden) * sizeof(uint16_t);
    require_slice_bounds(proj_out, bytes, "encode_state_update_exit.proj_out");
    require_slice_bounds(state_in, bytes, "encode_state_update_exit.state_in");
    require_slice_bounds(x_layer_out, bytes, "encode_state_update_exit.x_layer_out");
    require_slice_bounds(state_out, bytes, "encode_state_update_exit.state_out");

    DoryStateUpdateArgs args{M, hidden, rec_slot, 0u};
    [enc setComputePipelineState:as_pso(pso_.state_update_exit)];
    [enc setBuffer:as_buf(proj_out.buf) offset:proj_out.offset atIndex:0];
    [enc setBuffer:as_buf(base_alpha_raw.mtl_buffer_raw) offset:base_alpha_raw.data_offset atIndex:1];
    [enc setBuffer:as_buf(state_in.buf) offset:state_in.offset atIndex:2];
    [enc setBuffer:as_buf(x_layer_out.buf) offset:x_layer_out.offset atIndex:3];
    [enc setBuffer:as_buf(seam_lut.mtl_buffer_raw) offset:seam_lut.data_offset atIndex:4];
    [enc setBuffer:as_buf(state_out.buf) offset:state_out.offset atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((hidden + 255u) / 256u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// 4. Elementwise / Adapter / Residual Helpers
// ============================================================================
void DoryKernelDispatcher::encode_adapter_gate_mul(
    void* mtl_encoder_raw,
    DoryBufferSlice src,
    const LoadedTensor& agate_lut,
    uint32_t slot_idx,
    DoryBufferSlice dst,
    uint32_t M
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_adapter_gate_mul");
    require_bf16_tensor(agate_lut, "encode_adapter_gate_mul.agate_lut");
    if (agate_lut.entry->shape.size() != 2u || int64_t(slot_idx) >= agate_lut.entry->shape[0]) {
        throw std::invalid_argument("encode_adapter_gate_mul: agate_lut shape/slot_idx mismatch");
    }
    const uint32_t dim = static_cast<uint32_t>(agate_lut.entry->shape[1]);
    const uint64_t bytes = uint64_t(M) * uint64_t(dim) * sizeof(uint16_t);
    require_slice_bounds(src, bytes, "encode_adapter_gate_mul.src");
    require_slice_bounds(dst, bytes, "encode_adapter_gate_mul.dst");

    DoryElemArgs args{M, dim, slot_idx, 0u};
    [enc setComputePipelineState:as_pso(pso_.adapter_gate_mul)];
    [enc setBuffer:as_buf(src.buf) offset:src.offset atIndex:0];
    [enc setBuffer:as_buf(agate_lut.mtl_buffer_raw) offset:agate_lut.data_offset atIndex:1];
    [enc setBuffer:as_buf(dst.buf) offset:dst.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 127u) / 128u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_add_bf16(
    void* mtl_encoder_raw,
    DoryBufferSlice in_a,
    DoryBufferSlice in_b,
    DoryBufferSlice dst,
    uint32_t M,
    uint32_t dim
) const {
    if (M == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_add_bf16");
    const uint64_t total = uint64_t(M) * uint64_t(dim);
    const uint64_t bytes = total * sizeof(uint16_t);
    require_slice_bounds(in_a, bytes, "encode_add_bf16.in_a");
    require_slice_bounds(in_b, bytes, "encode_add_bf16.in_b");
    require_slice_bounds(dst, bytes, "encode_add_bf16.dst");

    DoryElemArgs args{M, dim, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.add_bf16)];
    [enc setBuffer:as_buf(in_a.buf) offset:in_a.offset atIndex:0];
    [enc setBuffer:as_buf(in_b.buf) offset:in_b.offset atIndex:1];
    [enc setBuffer:as_buf(dst.buf) offset:dst.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    const uint64_t work = ((total & 7ULL) == 0ULL) ? (total >> 3u) : total;
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DoryKernelDispatcher::encode_residual_gate_add(
    void* mtl_encoder_raw,
    DoryBufferSlice residual,
    DoryBufferSlice mixer_out,
    const LoadedTensor* cond_lut,
    uint32_t slot_idx,
    DoryBufferSlice dst,
    uint32_t M,
    uint32_t dim
) const {
    if (M == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_residual_gate_add");
    const bool has_gate = (cond_lut != nullptr);
    if (has_gate) {
        require_bf16_tensor(*cond_lut, "encode_residual_gate_add.cond_lut");
        if (cond_lut->entry->shape.size() != 3u ||
            cond_lut->entry->shape[1] != 3 ||
            cond_lut->entry->shape[2] != int64_t(dim) ||
            int64_t(slot_idx) >= cond_lut->entry->shape[0]) {
            throw std::invalid_argument("encode_residual_gate_add: cond_lut shape/slot_idx mismatch");
        }
    }
    const uint64_t bytes = uint64_t(M) * uint64_t(dim) * sizeof(uint16_t);
    require_slice_bounds(residual, bytes, "encode_residual_gate_add.residual");
    require_slice_bounds(mixer_out, bytes, "encode_residual_gate_add.mixer_out");
    require_slice_bounds(dst, bytes, "encode_residual_gate_add.dst");

    DoryElemArgs args{M, dim, slot_idx, has_gate ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.residual_gate_add)];
    [enc setBuffer:as_buf(residual.buf) offset:residual.offset atIndex:0];
    [enc setBuffer:as_buf(mixer_out.buf) offset:mixer_out.offset atIndex:1];
    [enc setBuffer:as_buf(has_gate ? cond_lut->mtl_buffer_raw : residual.buf)
            offset:(has_gate ? cond_lut->data_offset : residual.offset)
           atIndex:2];
    [enc setBuffer:as_buf(dst.buf) offset:dst.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DoryKernelDispatcher::encode_relu2_bf16(
    void* mtl_encoder_raw,
    DoryBufferSlice src,
    DoryBufferSlice dst,
    uint32_t M,
    uint32_t dim
) const {
    if (M == 0u || dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_relu2_bf16");
    const uint64_t total = uint64_t(M) * uint64_t(dim);
    const uint64_t bytes = total * sizeof(uint16_t);
    require_slice_bounds(src, bytes, "encode_relu2_bf16.src");
    require_slice_bounds(dst, bytes, "encode_relu2_bf16.dst");

    DoryElemArgs args{M, dim, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.relu2_bf16)];
    [enc setBuffer:as_buf(src.buf) offset:src.offset atIndex:0];
    [enc setBuffer:as_buf(dst.buf) offset:dst.offset atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    const uint64_t work = ((total & 7ULL) == 0ULL) ? (total >> 3u) : total;
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((work + 255ULL) / 256ULL), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// 5. High-Performance Linear Engine (BF16 / AFFINE8_G64 / AFFINE6_G64 / AFFINE4_G64)
// ============================================================================
void DoryKernelDispatcher::encode_linear(
    void* mtl_encoder_raw,
    const DoryLinearDesc& desc
) const {
    encode_linear_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_linear_impl(
    void* mtl_encoder_raw,
    const DoryLinearDesc& desc,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_linear");
    if (validate) desc.validate();

    const auto& w = *desc.weight;
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const DType dt = w.entry->dtype;

    const DoryLinearArgs args{
        desc.M,
        N,
        K,
        desc.out_stride,
        desc.col_offset,
        desc.out_is_f32 ? 1u : 0u,
        static_cast<uint32_t>(desc.epilogue),
        0u
    };

    // Always bind valid non-null dummy buffers for unused slots
    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.x.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.x.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;
    id<MTLBuffer> y_buf = as_buf(desc.y.buf);
    uint64_t y_off = desc.y.offset;

    if (dt == DType::BF16) {
        if (desc.M == 1u) {
            const bool use_k256 = (K == 256u && N >= 64u);
            const bool use_sk = !use_k256 && (N <= 512u && K >= 1024u);
            void* pso = use_k256 ? pso_.linear_bf16_gemv_k256_m1
                      : use_sk   ? pso_.linear_bf16_gemv_sk_m1
                                 : pso_.linear_bf16_gemv_m1;
            const NSUInteger gx = use_k256 ? ((N + 31u) / 32u) : (use_sk ? N : ((N + 7u) / 8u));
            const NSUInteger tg = use_sk ? 64u : 128u;
            [enc setComputePipelineState:as_pso(pso)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:epi_buf offset:epi_off atIndex:2];
            [enc setBuffer:aux_buf offset:aux_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else if (desc.M <= 4u) {
            [enc setComputePipelineState:as_pso(pso_.linear_bf16_gemv_m4)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:epi_buf offset:epi_off atIndex:2];
            [enc setBuffer:aux_buf offset:aux_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (desc.M >= 64u) {
            [enc setComputePipelineState:as_pso(pso_.linear_bf16_nax_dynamic)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:epi_buf offset:epi_off atIndex:2];
            [enc setBuffer:aux_buf offset:aux_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:as_pso(pso_.linear_bf16_nax)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:epi_buf offset:epi_off atIndex:2];
            [enc setBuffer:aux_buf offset:aux_off atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // Quantized / Inline-Transposed explicit dispatch (P0.4: ZERO silent fallthroughs!)
    if (dt == DType::AFFINE6_G64_T_INLINE) {
        void* pso = nullptr;
        MTLSize grid = MTLSizeMake(1, 1, 1);
        if (desc.M == 1u) {
            pso = pso_.linear_a6_inline_gemv_m1;
            grid = MTLSizeMake(N / 64u, 1, 1);
        } else if (desc.M <= 4u) {
            pso = pso_.linear_a6_inline_gemv_m4;
            grid = MTLSizeMake(N / 64u, 1, 1);
        } else {
            pso = pso_.linear_a6_inline_nax;
            grid = MTLSizeMake(N / 64u, (desc.M + 31u) / 32u, 1);
        }
        [enc setComputePipelineState:as_pso(pso)];
        [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
        [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
        [enc setBuffer:epi_buf offset:epi_off atIndex:2];
        [enc setBuffer:aux_buf offset:aux_off atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    void* pso = nullptr;
    MTLSize grid = MTLSizeMake(1, 1, 1);
    NSUInteger tg_x = 128u;

    switch (dt) {
        case DType::AFFINE8_G64:
            if (desc.M == 1u) {
                const bool use_k256 = (K == 256u && N >= 64u);
                const bool use_sk = !use_k256 && (N <= 512u && K >= 1024u);
                pso = use_k256 ? pso_.linear_a8_gemv_k256_m1
                    : use_sk   ? pso_.linear_a8_gemv_sk_m1
                               : pso_.linear_a8_gemv_m1;
                grid = MTLSizeMake(use_k256 ? ((N + 31u) / 32u) : (use_sk ? N : ((N + 7u) / 8u)), 1, 1);
                tg_x = use_sk ? 64u : 128u;
            } else if (desc.M <= 4u) {
                pso = pso_.linear_a8_gemv_m4;
                grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
            } else {
                pso = pso_.linear_a8_nax;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1);
            }
            break;
        case DType::AFFINE6_G64:
            if (desc.M == 1u) {
                const bool use_k256 = (K == 256u && N >= 64u);
                const bool use_sk   = !use_k256 && (N <= 512u && K >= 1024u);
                pso = use_k256 ? pso_.linear_a6_gemv_k256_m1
                    : use_sk   ? pso_.linear_a6_gemv_sk_m1
                               : pso_.linear_a6_gemv_m1;
                grid = MTLSizeMake(use_k256 ? ((N + 31u) / 32u) : (use_sk ? N : ((N + 3u) / 4u)), 1, 1);
                tg_x = use_sk ? 96u : 128u;
            } else if (desc.M <= 4u) {
                pso = pso_.linear_a6_gemv_m4;
                grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
            } else if (desc.M >= 33u && N >= 3072u) {
                pso = pso_.linear_a6_nax_m64;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, 1);
            } else {
                pso = pso_.linear_a6_nax;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1);
            }
            break;
        case DType::AFFINE4_G64:
            if (desc.M == 1u) {
                pso = pso_.linear_a4_gemv_m1;
                grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
            } else if (desc.M <= 4u) {
                pso = pso_.linear_a4_gemv_m4;
                grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
            } else {
                pso = pso_.linear_a4_nax;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1);
            }
            break;
        case DType::RHT128_LM5_G128:
            if (w.entry->rht_seed == 0u) {
                throw std::invalid_argument(
                    "encode_linear: RHT128_LM5_G128 weight requires non-zero rht_seed (" + w.entry->name + ")");
            }
            if (desc.M == 1u) {
                const bool use_k256 = (K == 256u && N >= 64u);
                const bool use_sk   = !use_k256 && (N <= 512u && K >= 1024u);
                // High-occupancy NR=1 (4 rows/TG) hits 533-544 GB/s cold DRAM across ALL large LM5 shapes!
                pso = use_k256 ? pso_.linear_lm5_gemv_k256_m1
                    : use_sk   ? pso_.linear_lm5_gemv_sk_m1
                               : pso_.linear_lm5_gemv_nr1_m1;
                grid = MTLSizeMake(use_k256 ? ((N + 31u) / 32u)
                                 : use_sk   ? N
                                            : ((N + 3u) / 4u), 1, 1);
                tg_x = use_sk ? 96u : 128u;
            } else if (desc.M <= 4u) {
                pso = pso_.linear_lm5_gemv_m4;
                grid = MTLSizeMake((N + 3u) / 4u, 1, 1);
            } else if (desc.M >= 33u && N >= 3072u) {
                pso = pso_.linear_lm5_nax_m64;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, 1);
            } else {
                pso = pso_.linear_lm5_nax;
                grid = MTLSizeMake((N + 63u) / 64u, (desc.M + 31u) / 32u, 1);
            }
            break;
        default:
            throw std::invalid_argument(
                "encode_linear: unsupported weight dtype " + std::string(dtype_name(dt)) +
                " on " + w.entry->name);
    }

    [enc setComputePipelineState:as_pso(pso)];
    [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
    [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
    [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.sb_offset atIndex:2];
    [enc setBuffer:epi_buf offset:epi_off atIndex:3];
    [enc setBuffer:aux_buf offset:aux_off atIndex:4];
    [enc setBuffer:y_buf offset:y_off atIndex:5];
    [enc setBuffer:y_buf offset:y_off atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
}

void DoryKernelDispatcher::encode_adapter_up_resadd_rht128_lm5_m1(
    void* mtl_encoder_raw,
    DoryBufferSlice ad_mid,
    const LoadedTensor& adapter_up_w,
    DoryBufferSlice y0_in,
    DoryBufferSlice y_unrot_out,
    DoryBufferSlice y_rot_out,
    uint32_t mixer_in_rht_seed
) const {
    encode_adapter_up_resadd_rht128_lm5_m1_impl(
        mtl_encoder_raw, ad_mid, adapter_up_w, y0_in, y_unrot_out, y_rot_out, mixer_in_rht_seed, /*validate=*/true);
}

void DoryKernelDispatcher::encode_adapter_up_resadd_rht128_lm5_m1_impl(
    void* mtl_encoder_raw,
    DoryBufferSlice ad_mid,
    const LoadedTensor& adapter_up_w,
    DoryBufferSlice y0_in,
    DoryBufferSlice y_unrot_out,
    DoryBufferSlice y_rot_out,
    uint32_t mixer_in_rht_seed,
    bool validate
) const {
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_adapter_up_resadd_rht128_lm5_m1");
    if (adapter_up_w.entry == nullptr || adapter_up_w.mtl_buffer_raw == nullptr ||
        adapter_up_w.entry->dtype != DType::RHT128_LM5_G128 ||
        adapter_up_w.entry->shape.size() != 2u ||
        adapter_up_w.entry->rht_seed == 0u ||
        mixer_in_rht_seed == 0u) {
        throw std::invalid_argument(
            "encode_adapter_up_resadd_rht128_lm5_m1: requires RHT128_LM5_G128 weight & non-zero seeds");
    }
    const uint32_t N = static_cast<uint32_t>(adapter_up_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(adapter_up_w.entry->shape[1]);
    if (N == 0u || (N % kRhtLm5GroupSize) != 0u || K != kDoryAdapterRank) {
        throw std::invalid_argument(
            "encode_adapter_up_resadd_rht128_lm5_m1: requires N > 0 (multiple of 128) and K == 256");
    }
    if (validate) {
        const uint64_t n_bytes = uint64_t(N) * sizeof(uint16_t);
        const uint64_t k_bytes = uint64_t(K) * sizeof(uint16_t);
        require_slice_bounds(ad_mid, k_bytes, "adapter_up_rht.ad_mid");
        require_slice_bounds(y0_in, n_bytes, "adapter_up_rht.y0_in");
        require_slice_bounds(y_unrot_out, n_bytes, "adapter_up_rht.y_unrot_out");
        require_slice_bounds(y_rot_out, n_bytes, "adapter_up_rht.y_rot_out");
        if (ranges_overlap_same_buf(y_unrot_out, n_bytes, y_rot_out, n_bytes, "adapter_up_rht.out_overlap")) {
            throw std::invalid_argument(
                "encode_adapter_up_resadd_rht128_lm5_m1: y_unrot_out and y_rot_out must not overlap");
        }
        if (ranges_overlap_same_buf(ad_mid, k_bytes, y_unrot_out, n_bytes, "adapter_up_rht.ad_unrot_overlap") ||
            ranges_overlap_same_buf(ad_mid, k_bytes, y_rot_out, n_bytes, "adapter_up_rht.ad_rot_overlap")) {
            throw std::invalid_argument(
                "encode_adapter_up_resadd_rht128_lm5_m1: ad_mid must not overlap output buffers");
        }
        const uint64_t exp_q  = uint64_t(N) * 2ULL * kRhtLm5GroupBytes;
        const uint64_t exp_sb = uint64_t(N) * 2ULL * sizeof(uint16_t);
        if (adapter_up_w.entry->data_bytes != exp_q || adapter_up_w.entry->sb_bytes != exp_sb) {
            throw std::invalid_argument("encode_adapter_up_resadd_rht128_lm5_m1: weight byte-size mismatch");
        }
        require_slice_bounds(
            DoryBufferSlice{adapter_up_w.mtl_buffer_raw, adapter_up_w.data_offset},
            exp_q, "adapter_up_rht.weight.data");
        require_slice_bounds(
            DoryBufferSlice{adapter_up_w.mtl_buffer_raw, adapter_up_w.sb_offset},
            exp_sb, "adapter_up_rht.weight.sb");
    }

    DoryAdapterUpRhtArgs args{N, K, adapter_up_w.entry->rht_seed, mixer_in_rht_seed};
    [enc setComputePipelineState:as_pso(pso_.adapter_up_resadd_rht128_lm5_m1)];
    [enc setBuffer:as_buf(ad_mid.buf) offset:ad_mid.offset atIndex:0];
    [enc setBuffer:as_buf(adapter_up_w.mtl_buffer_raw) offset:adapter_up_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(adapter_up_w.mtl_buffer_raw) offset:adapter_up_w.sb_offset atIndex:2];
    [enc setBuffer:as_buf(y0_in.buf) offset:y0_in.offset atIndex:3];
    [enc setBuffer:as_buf(y_unrot_out.buf) offset:y_unrot_out.offset atIndex:4];
    [enc setBuffer:as_buf(y_rot_out.buf) offset:y_rot_out.offset atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(N / kRhtLm5GroupSize, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// 6. Gated DeltaProduct (GDP) Householder-3 Pipeline & Standalone Stages
// ============================================================================
void DoryKernelDispatcher::encode_gdp_conv1d_silu_prefill(
    void* mtl_encoder_raw,
    DoryBufferSlice vkqz,
    const LoadedTensor& conv_w,
    DoryBufferSlice conv_in,
    DoryBufferSlice conv_out,
    DoryBufferSlice conv_act,
    uint32_t M,
    uint32_t vkqz_stride
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp_conv1d_silu_prefill");
    require_bf16_tensor(conv_w, "encode_gdp_conv1d_silu_prefill.conv_w");
    if (vkqz_stride < kDoryGdpConvDim) {
        throw std::invalid_argument("encode_gdp_conv1d_silu_prefill: vkqz_stride < 11264");
    }
    if (ranges_overlap_same_buf(conv_in, kDoryGdpConvStateBytes, conv_out, kDoryGdpConvStateBytes,
                                "encode_gdp_conv1d_silu_prefill.conv_overlap")) {
        throw std::invalid_argument("encode_gdp_conv1d_silu_prefill: conv_in and conv_out byte ranges overlap");
    }
    require_slice_bounds(DoryBufferSlice::from_tensor(conv_w),
                         uint64_t(kDoryGdpConvDim) * uint64_t(kDoryGdpConvK) * sizeof(uint16_t),
                         "gdp_conv1d.conv_w");
    require_slice_bounds(vkqz, checked_mul_u64(checked_mul_u64(M, vkqz_stride, "gdp_conv1d.vkqz"),
                                               sizeof(uint16_t), "gdp_conv1d.vkqz"), "gdp_conv1d.vkqz");
    require_slice_bounds(conv_in, kDoryGdpConvStateBytes, "gdp_conv1d.conv_in");
    require_slice_bounds(conv_out, kDoryGdpConvStateBytes, "gdp_conv1d.conv_out");
    require_slice_bounds(conv_act, checked_mul_u64(M, uint64_t(kDoryGdpConvDim) * sizeof(uint16_t), "gdp_conv1d.conv_act"),
                         "gdp_conv1d.conv_act");

    const uint32_t num_chunks = (M + 15u) / 16u;
    DoryGdpPrefillArgs args{M, num_chunks, vkqz_stride, kDoryGdpAbDim, kDoryGdpL2Eps, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.gdp_conv1d_silu_prefill)];
    [enc setBuffer:as_buf(vkqz.buf) offset:vkqz.offset atIndex:0];
    [enc setBuffer:as_buf(conv_w.mtl_buffer_raw) offset:conv_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(conv_in.buf) offset:conv_in.offset atIndex:2];
    [enc setBuffer:as_buf(conv_out.buf) offset:conv_out.offset atIndex:3];
    [enc setBuffer:as_buf(conv_act.buf) offset:conv_act.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((kDoryGdpConvDim + 127u) / 128u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_gdp_h3_prefill_seq(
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
    uint32_t vkqz_stride,
    uint32_t ab_stride,
    float l2_eps,
    bool capture_ungated_o
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp_h3_prefill_seq");
    require_bf16_tensor(a_log, "encode_gdp_h3_prefill_seq.a_log");
    require_bf16_tensor(dt_bias, "encode_gdp_h3_prefill_seq.dt_bias");
    require_slice_bounds(conv_act, checked_mul_u64(M, uint64_t(kDoryGdpConvDim) * sizeof(uint16_t), "gdp_seq.conv_act"),
                         "gdp_seq.conv_act");
    require_slice_bounds(vkqz, checked_mul_u64(checked_mul_u64(M, vkqz_stride, "gdp_seq.vkqz"),
                                               sizeof(uint16_t), "gdp_seq.vkqz"), "gdp_seq.vkqz");
    require_slice_bounds(ab, checked_mul_u64(checked_mul_u64(M, ab_stride, "gdp_seq.ab"),
                                             sizeof(uint16_t), "gdp_seq.ab"), "gdp_seq.ab");
    require_slice_bounds(s_in, kDoryGdpStateBytes, "gdp_seq.s_in");
    require_slice_bounds(s_out, kDoryGdpStateBytes, "gdp_seq.s_out");
    if (s_in.buf == s_out.buf && s_in.offset != s_out.offset &&
        ranges_overlap_same_buf(s_in, kDoryGdpStateBytes, s_out, kDoryGdpStateBytes, "gdp_seq.s_overlap")) {
        throw std::invalid_argument("encode_gdp_h3_prefill_seq: s_in and s_out partially overlap on the same MTLBuffer");
    }
    const uint64_t m_mult = capture_ungated_o ? 2ULL : 1ULL;
    require_slice_bounds(m_out_f32,
                         checked_mul_u64(checked_mul_u64(M, m_mult, "gdp_seq.m_out_f32"),
                                         uint64_t(kDoryHiddenSize) * sizeof(float), "gdp_seq.m_out_f32"),
                         "gdp_seq.m_out_f32");

    DoryGdpPrefillArgs args{M, (M + 15u) / 16u, vkqz_stride, ab_stride, l2_eps,
                            capture_ungated_o ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.gdp_h3_prefill_seq)];
    [enc setBuffer:as_buf(conv_act.buf) offset:conv_act.offset atIndex:0];
    [enc setBuffer:as_buf(vkqz.buf) offset:vkqz.offset atIndex:1];
    [enc setBuffer:as_buf(ab.buf) offset:ab.offset atIndex:2];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:3];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:4];
    [enc setBuffer:as_buf(s_in.buf) offset:s_in.offset atIndex:5];
    [enc setBuffer:as_buf(s_out.buf) offset:s_out.offset atIndex:6];
    [enc setBuffer:as_buf(m_out_f32.buf) offset:m_out_f32.offset atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(kDoryGdpNumVHeads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_gdp_h3_prefill_wy_nax(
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
    uint32_t vkqz_stride,
    uint32_t ab_stride,
    float l2_eps,
    bool capture_ungated_o
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp_h3_prefill_wy_nax");
    require_bf16_tensor(a_log, "encode_gdp_h3_prefill_wy_nax.a_log");
    require_bf16_tensor(dt_bias, "encode_gdp_h3_prefill_wy_nax.dt_bias");
    require_slice_bounds(conv_act, checked_mul_u64(M, uint64_t(kDoryGdpConvDim) * sizeof(uint16_t), "gdp_wy.conv_act"),
                         "gdp_wy.conv_act");
    require_slice_bounds(vkqz, checked_mul_u64(checked_mul_u64(M, vkqz_stride, "gdp_wy.vkqz"),
                                               sizeof(uint16_t), "gdp_wy.vkqz"), "gdp_wy.vkqz");
    require_slice_bounds(ab, checked_mul_u64(checked_mul_u64(M, ab_stride, "gdp_wy.ab"),
                                             sizeof(uint16_t), "gdp_wy.ab"), "gdp_wy.ab");
    require_slice_bounds(wy_scratch, dory_gdp_wy_scratch_bytes(M), "gdp_wy.wy_scratch");
    require_slice_bounds(s_in, kDoryGdpStateBytes, "gdp_wy.s_in");
    require_slice_bounds(s_out, kDoryGdpStateBytes, "gdp_wy.s_out");
    if (s_in.buf == s_out.buf && s_in.offset != s_out.offset &&
        ranges_overlap_same_buf(s_in, kDoryGdpStateBytes, s_out, kDoryGdpStateBytes, "gdp_wy.s_overlap")) {
        throw std::invalid_argument("encode_gdp_h3_prefill_wy_nax: s_in and s_out partially overlap on the same MTLBuffer");
    }
    const uint64_t m_mult = capture_ungated_o ? 2ULL : 1ULL;
    require_slice_bounds(m_out_f32,
                         checked_mul_u64(checked_mul_u64(M, m_mult, "gdp_wy.m_out_f32"),
                                         uint64_t(kDoryHiddenSize) * sizeof(float), "gdp_wy.m_out_f32"),
                         "gdp_wy.m_out_f32");

    const uint32_t num_chunks = (M + 15u) / 16u;
    const uint64_t nc = uint64_t(num_chunks);
    const uint64_t q_b  = align_up(nc * 8ULL * 16ULL * 64ULL * 2ULL, 256ULL);
    const uint64_t k_b  = align_up(nc * 8ULL * 48ULL * 64ULL * 2ULL, 256ULL);
    const uint64_t kk_b = align_up(nc * 8ULL * 48ULL * 48ULL * 4ULL, 256ULL);

    const uint64_t q_off  = wy_scratch.offset;
    const uint64_t k_off  = q_off + q_b;
    const uint64_t kk_off = k_off + k_b;
    const uint64_t qk_off = kk_off + kk_b;

    DoryGdpPrefillArgs args{M, num_chunks, vkqz_stride, ab_stride, l2_eps,
                            capture_ungated_o ? 1u : 0u, 0u, 0u};

    // Stage 1: L2-norm Q/K + 12x K-head Gram matrices (G_kk, G_qk) via NAX
    [enc setComputePipelineState:as_pso(pso_.gdp_wy_prep_gram)];
    [enc setBuffer:as_buf(conv_act.buf) offset:conv_act.offset atIndex:0];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:q_off atIndex:1];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:k_off atIndex:2];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:kk_off atIndex:3];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:qk_off atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(num_chunks, kDoryGdpNumKHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage 2: Chunked WY-NAX state propagation + gated FP32 output
    [enc setComputePipelineState:as_pso(pso_.gdp_h3_prefill_wy_nax)];
    [enc setBuffer:as_buf(conv_act.buf) offset:conv_act.offset atIndex:0];
    [enc setBuffer:as_buf(vkqz.buf) offset:vkqz.offset atIndex:1];
    [enc setBuffer:as_buf(ab.buf) offset:ab.offset atIndex:2];
    [enc setBuffer:as_buf(a_log.mtl_buffer_raw) offset:a_log.data_offset atIndex:3];
    [enc setBuffer:as_buf(dt_bias.mtl_buffer_raw) offset:dt_bias.data_offset atIndex:4];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:q_off atIndex:5];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:k_off atIndex:6];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:kk_off atIndex:7];
    [enc setBuffer:as_buf(wy_scratch.buf) offset:qk_off atIndex:8];
    [enc setBuffer:as_buf(s_in.buf) offset:s_in.offset atIndex:9];
    [enc setBuffer:as_buf(s_out.buf) offset:s_out.offset atIndex:10];
    [enc setBuffer:as_buf(m_out_f32.buf) offset:m_out_f32.offset atIndex:11];
    [enc setBytes:&args length:sizeof(args) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(kDoryGdpNumVHeads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_gdp_group_rmsnorm(
    void* mtl_encoder_raw,
    DoryBufferSlice m_out,
    const LoadedTensor& norm_w,
    DoryBufferSlice gnorm_out,
    uint32_t M,
    float eps,
    bool input_is_bf16
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp_group_rmsnorm");
    require_bf16_tensor(norm_w, "encode_gdp_group_rmsnorm.norm_w");
    const uint64_t in_elem = input_is_bf16 ? sizeof(uint16_t) : sizeof(float);
    require_slice_bounds(m_out, uint64_t(M) * uint64_t(kDoryHiddenSize) * in_elem, "gdp_group_rmsnorm.m_out");
    require_slice_bounds(gnorm_out, uint64_t(M) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t), "gdp_group_rmsnorm.gnorm_out");

    DoryGdpGroupNormArgs args{M, kDoryGdpNumGroups, kDoryGdpGroupNormSize, eps};
    [enc setComputePipelineState:as_pso(input_is_bf16 ? pso_.gdp_group_rmsnorm_bf16 : pso_.gdp_group_rmsnorm)];
    [enc setBuffer:as_buf(m_out.buf) offset:m_out.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(gnorm_out.buf) offset:gnorm_out.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(kDoryGdpNumGroups, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_gdp_group_rmsnorm_rht128(
    void* mtl_encoder_raw,
    DoryBufferSlice m_out_f32,
    const LoadedTensor& norm_w,
    DoryBufferSlice gnorm_rot_out,
    uint32_t M,
    uint32_t rht_seed,
    float eps
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp_group_rmsnorm_rht128");
    require_bf16_tensor(norm_w, "encode_gdp_group_rmsnorm_rht128.norm_w");
    if (norm_w.entry->numel() != int64_t(kDoryHiddenSize)) {
        throw std::invalid_argument("encode_gdp_group_rmsnorm_rht128: norm_w must have 3072 elements");
    }
    if (rht_seed == 0u) {
        throw std::invalid_argument("encode_gdp_group_rmsnorm_rht128: rht_seed must be non-zero");
    }
    require_slice_bounds(m_out_f32, uint64_t(M) * uint64_t(kDoryHiddenSize) * sizeof(float),
                         "gdp_group_rmsnorm_rht128.m_out_f32");
    require_slice_bounds(gnorm_rot_out, uint64_t(M) * uint64_t(kDoryHiddenSize) * sizeof(uint16_t),
                         "gdp_group_rmsnorm_rht128.gnorm_rot_out");

    DoryGdpGroupNormRhtArgs args{M, kDoryGdpNumGroups, kDoryGdpGroupNormSize, eps, rht_seed, 0u, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.gdp_group_rmsnorm_rht128_bf16)];
    [enc setBuffer:as_buf(m_out_f32.buf) offset:m_out_f32.offset atIndex:0];
    [enc setBuffer:as_buf(norm_w.mtl_buffer_raw) offset:norm_w.data_offset atIndex:1];
    [enc setBuffer:as_buf(gnorm_rot_out.buf) offset:gnorm_rot_out.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(kDoryGdpNumGroups, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_gdp(
    void* mtl_encoder_raw,
    const DoryGdpDesc& desc
) const {
    encode_gdp_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_gdp_impl(
    void* mtl_encoder_raw,
    const DoryGdpDesc& desc,
    bool validate
) const {
    if (desc.M_per_slot == 0u || desc.num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gdp");
    if (validate) desc.validate();

    const uint32_t M_total = desc.num_slots * desc.M_per_slot;
    const bool use_prefill = (desc.ring_size == 0u) &&
                             (desc.force_prefill_path || desc.capture_ungated_o || (desc.M_per_slot > 4u));

    if (!use_prefill) {
        // Decode / Verify path (M_per_slot = 1..4, single or multi-slot, optional ring snapshots)
        DoryGdpDecodeArgs args{
            desc.num_slots,
            desc.M_per_slot,
            desc.ring_size,
            desc.slot_ids.valid() ? 1u : 0u,
            desc.slot_s_stride_elems,
            desc.slot_conv_stride_elems,
            desc.l2_eps,
            desc.vkqz_stride,
            desc.ab_stride,
            0u
        };

        id<MTLBuffer> sids_buf = as_buf(desc.slot_ids.valid() ? desc.slot_ids.buf : desc.vkqz.buf);
        uint64_t sids_off = desc.slot_ids.valid() ? desc.slot_ids.offset : desc.vkqz.offset;
        id<MTLBuffer> rng_buf = as_buf(desc.cur_rings.valid() ? desc.cur_rings.buf : desc.vkqz.buf);
        uint64_t rng_off = desc.cur_rings.valid() ? desc.cur_rings.offset : desc.vkqz.offset;

        [enc setComputePipelineState:as_pso(pso_.gdp_h3_decode)];
        [enc setBuffer:as_buf(desc.vkqz.buf) offset:desc.vkqz.offset atIndex:0];
        [enc setBuffer:as_buf(desc.ab.buf) offset:desc.ab.offset atIndex:1];
        [enc setBuffer:as_buf(desc.conv_w->mtl_buffer_raw) offset:desc.conv_w->data_offset atIndex:2];
        [enc setBuffer:as_buf(desc.a_log->mtl_buffer_raw) offset:desc.a_log->data_offset atIndex:3];
        [enc setBuffer:as_buf(desc.dt_bias->mtl_buffer_raw) offset:desc.dt_bias->data_offset atIndex:4];
        [enc setBuffer:as_buf(desc.conv_in.buf) offset:desc.conv_in.offset atIndex:5];
        [enc setBuffer:as_buf(desc.conv_out.buf) offset:desc.conv_out.offset atIndex:6];
        [enc setBuffer:as_buf(desc.s_in.buf) offset:desc.s_in.offset atIndex:7];
        [enc setBuffer:as_buf(desc.s_out.buf) offset:desc.s_out.offset atIndex:8];
        [enc setBuffer:sids_buf offset:sids_off atIndex:9];
        [enc setBuffer:rng_buf offset:rng_off atIndex:10];
        [enc setBuffer:as_buf(desc.m_out_f32.buf) offset:desc.m_out_f32.offset atIndex:11];
        [enc setBytes:&args length:sizeof(args) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(kDoryGdpNumVHeads, desc.num_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Prefill path: Conv1d+SiLU -> barrier -> (WY-NAX if enabled & M>=16, else FP32 Seq Oracle)
        encode_gdp_conv1d_silu_prefill(
            mtl_encoder_raw, desc.vkqz, *desc.conv_w,
            desc.conv_in, desc.conv_out, desc.conv_act_scratch,
            desc.M_per_slot, desc.vkqz_stride
        );
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (desc.use_wy_prefill && desc.M_per_slot >= 16u) {
            encode_gdp_h3_prefill_wy_nax(
                mtl_encoder_raw, desc.conv_act_scratch, desc.vkqz, desc.ab,
                *desc.a_log, *desc.dt_bias, desc.wy_scratch,
                desc.s_in, desc.s_out, desc.m_out_f32,
                desc.M_per_slot, desc.vkqz_stride, desc.ab_stride, desc.l2_eps,
                desc.capture_ungated_o
            );
        } else {
            encode_gdp_h3_prefill_seq(
                mtl_encoder_raw, desc.conv_act_scratch, desc.vkqz, desc.ab,
                *desc.a_log, *desc.dt_bias,
                desc.s_in, desc.s_out, desc.m_out_f32,
                desc.M_per_slot, desc.vkqz_stride, desc.ab_stride, desc.l2_eps,
                desc.capture_ungated_o
            );
        }
    }

    // Explicit buffer barrier before standalone exact grouped RMSNorm (8 groups x 384)
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (desc.out_rht_seed != 0u) {
        encode_gdp_group_rmsnorm_rht128(
            mtl_encoder_raw, desc.m_out_f32, *desc.norm_w, desc.gnorm_out,
            M_total, desc.out_rht_seed, desc.rms_eps
        );
    } else {
        encode_gdp_group_rmsnorm(
            mtl_encoder_raw, desc.m_out_f32, *desc.norm_w, desc.gnorm_out,
            M_total, desc.rms_eps, false
        );
    }
}

// ============================================================================
// 7. Full Attention NoPE GQA (KV Write + Split-KV + Direct-Paged FlashAttn-2)
// ============================================================================
void DoryKernelDispatcher::encode_kv_write(
    void* mtl_encoder_raw,
    const DoryKvPoolDesc& kv,
    DoryBufferSlice k_in,
    DoryBufferSlice v_in,
    uint32_t in_stride,
    DoryBufferSlice pos_table,
    DoryBufferSlice slot_table,
    uint32_t M,
    uint32_t fixed_slot_id
) const {
    encode_kv_write_impl(mtl_encoder_raw, kv, k_in, v_in, in_stride, pos_table, slot_table, M, fixed_slot_id, /*validate=*/true);
}

void DoryKernelDispatcher::encode_kv_write_impl(
    void* mtl_encoder_raw,
    const DoryKvPoolDesc& kv,
    DoryBufferSlice k_in,
    DoryBufferSlice v_in,
    uint32_t in_stride,
    DoryBufferSlice pos_table,
    DoryBufferSlice slot_table,
    uint32_t M,
    uint32_t fixed_slot_id,
    bool validate
) const {
    if (M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_kv_write");
    if (validate) {
        kv.validate();
        if (in_stride < kDoryGqaNumKvHeads * kDoryGqaHeadDim) {
            throw std::invalid_argument("encode_kv_write: in_stride must be >= 1024");
        }
        const uint64_t kv_in_bytes = checked_add_u64(
            checked_mul_u64(checked_mul_u64(M - 1u, in_stride, "encode_kv_write.kv_in"), 2ULL, "encode_kv_write.kv_in"),
            1024ULL * 2ULL, "encode_kv_write.kv_in");
        require_slice_bounds(k_in, kv_in_bytes, "encode_kv_write.k_in");
        require_slice_bounds(v_in, kv_in_bytes, "encode_kv_write.v_in");
        require_slice_bounds(pos_table, checked_mul_u64(M, sizeof(int32_t), "encode_kv_write.pos_table"),
                             "encode_kv_write.pos_table");
        if (slot_table.valid()) {
            require_slice_bounds(slot_table, checked_mul_u64(M, sizeof(int32_t), "encode_kv_write.slot_table"),
                                 "encode_kv_write.slot_table");
        }
        const uint64_t phys_pages = kv_pool_physical_pages(kv);
        const uint8_t* pos_raw = require_host_metadata_ptr(pos_table, "encode_kv_write.pos_table");
        const uint8_t* slot_raw = slot_table.valid()
            ? require_host_metadata_ptr(slot_table, "encode_kv_write.slot_table")
            : nullptr;
        const uint8_t* pt_raw = require_host_metadata_ptr(kv.page_table, "encode_kv_write.page_table");
        uint64_t max_slot = slot_table.valid() ? 0ULL : uint64_t(fixed_slot_id);
        if (slot_raw != nullptr) {
            for (uint32_t i = 0; i < M; ++i) {
                int32_t sid = 0;
                std::memcpy(&sid, slot_raw + size_t(i) * sizeof(int32_t), sizeof(int32_t));
                if (sid < 0) {
                    throw std::invalid_argument("encode_kv_write.slot_table: negative slot_id");
                }
                max_slot = std::max(max_slot, uint64_t(sid));
            }
        }
        require_slice_bounds(
            kv.page_table,
            checked_mul_u64(checked_add_u64(max_slot, 1ULL, "encode_kv_write.page_table"),
                            checked_mul_u64(kv.max_pages, sizeof(int32_t), "encode_kv_write.page_table"),
                            "encode_kv_write.page_table"),
            "encode_kv_write.page_table");
        for (uint32_t i = 0; i < M; ++i) {
            int32_t pos = 0;
            std::memcpy(&pos, pos_raw + size_t(i) * sizeof(int32_t), sizeof(int32_t));
            if (pos < 0 || (uint32_t(pos) >> 6u) >= kv.max_pages) {
                throw std::invalid_argument("encode_kv_write.pos_table: negative or out-of-range position");
            }
            uint32_t sid = fixed_slot_id;
            if (slot_raw != nullptr) {
                int32_t s_i32 = 0;
                std::memcpy(&s_i32, slot_raw + size_t(i) * sizeof(int32_t), sizeof(int32_t));
                sid = static_cast<uint32_t>(s_i32);
            }
            int32_t pid = 0;
            const size_t pt_idx = size_t(sid) * size_t(kv.max_pages) + size_t(uint32_t(pos) >> 6u);
            std::memcpy(&pid, pt_raw + pt_idx * sizeof(int32_t), sizeof(int32_t));
            if (pid < 0 || uint64_t(pid) >= phys_pages) {
                throw std::invalid_argument("encode_kv_write: page_table entry out of physical KV pool bounds");
            }
        }
    }

    DoryKvWriteArgs args{
        M,
        in_stride,
        kv.kv_plane_idx,
        kv.num_kv_planes,
        kv.max_pages,
        fixed_slot_id,
        slot_table.valid() ? 1u : 0u,
        0u
    };

    id<MTLBuffer> st_buf = as_buf(slot_table.valid() ? slot_table.buf : pos_table.buf);
    uint64_t st_off = slot_table.valid() ? slot_table.offset : pos_table.offset;

    const bool is_q8 = (kv.kv_quant == DoryKvQuant::Q8_0_G64);
    [enc setComputePipelineState:as_pso(is_q8 ? pso_.kv_write_q8_g64 : pso_.kv_write_bf16)];
    [enc setBuffer:as_buf(k_in.buf) offset:k_in.offset atIndex:0];
    [enc setBuffer:as_buf(v_in.buf) offset:v_in.offset atIndex:1];
    [enc setBuffer:as_buf(pos_table.buf) offset:pos_table.offset atIndex:2];
    [enc setBuffer:st_buf offset:st_off atIndex:3];
    [enc setBuffer:as_buf(kv.page_table.buf) offset:kv.page_table.offset atIndex:4];
    [enc setBuffer:as_buf(kv.kv_pool.buf) offset:kv.kv_pool.offset atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];

    if (is_q8) {
        [enc dispatchThreadgroups:MTLSizeMake(kDoryGqaNumKvHeads, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void DoryKernelDispatcher::encode_gqa(
    void* mtl_encoder_raw,
    const DoryGqaDesc& desc
) const {
    encode_gqa_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_gqa_impl(
    void* mtl_encoder_raw,
    const DoryGqaDesc& desc,
    bool validate
) const {
    if (desc.M_per_slot == 0u || desc.num_slots == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_gqa");
    if (validate) desc.validate();

    const bool is_q8 = (desc.kv.kv_quant == DoryKvQuant::Q8_0_G64);
    const bool use_splitkv = desc.force_splitkv || (desc.num_slots > 1u) || (desc.M_per_slot <= 15u);

    if (use_splitkv) {
        const uint32_t total_tokens = desc.num_slots * desc.M_per_slot;
        const uint32_t n_qgroups = (desc.M_per_slot + 3u) >> 2u;
        const uint32_t max_len = std::max(desc.max_seq_len, desc.past_len + desc.M_per_slot);
        const uint32_t cap = std::clamp(desc.max_splits_cap, 1u, 64u);

        uint32_t num_splits = 1u;
        if (max_len > 128u && cap > 1u && desc.partial_o.valid() && desc.partial_ml.valid()) {
            const uint32_t num_pages = (max_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
            // Target >= 40 TGs across M5 Max's 40 cores (8 KV heads * num_slots * n_qgroups * num_splits)
            const uint32_t base_tgs = kDoryGqaNumKvHeads * desc.num_slots * n_qgroups;
            const uint32_t min_splits = std::max(1u, (40u + base_tgs - 1u) / base_tgs);
            num_splits = std::clamp(std::max(min_splits, num_pages), 1u, cap);
            // Check offset <= length BEFORE unsigned subtraction (Critical Review #3 P0.4)
            const uint64_t po_len = [as_buf(desc.partial_o.buf) length];
            const uint64_t ml_len = [as_buf(desc.partial_ml.buf) length];
            const uint64_t po_avail = (desc.partial_o.offset <= po_len) ? (po_len - desc.partial_o.offset) : 0ULL;
            const uint64_t ml_avail = (desc.partial_ml.offset <= ml_len) ? (ml_len - desc.partial_ml.offset) : 0ULL;
            while (num_splits > 1u &&
                   (dory_gqa_splitkv_partial_o_bytes(total_tokens, num_splits) > po_avail ||
                    dory_gqa_splitkv_partial_ml_bytes(total_tokens, num_splits) > ml_avail)) {
                --num_splits;
            }
        }

        DoryGqaSplitKvArgs args{
            desc.num_slots,
            desc.M_per_slot,
            desc.qkv_stride,
            desc.kv.kv_plane_idx,
            desc.kv.num_kv_planes,
            desc.kv.max_pages,
            num_splits,
            desc.fixed_slot_id,
            desc.slot_table.valid() ? 1u : 0u,
            desc.attn_scale,
            (num_splits <= 1u) ? desc.out_rht_seed : 0u,
            0u
        };

        id<MTLBuffer> st_buf = as_buf(desc.slot_table.valid() ? desc.slot_table.buf : desc.pos_table.buf);
        uint64_t st_off = desc.slot_table.valid() ? desc.slot_table.offset : desc.pos_table.offset;
        id<MTLBuffer> po_buf = as_buf(desc.partial_o.valid() ? desc.partial_o.buf : desc.attn_out.buf);
        uint64_t po_off = desc.partial_o.valid() ? desc.partial_o.offset : desc.attn_out.offset;
        id<MTLBuffer> ml_buf = as_buf(desc.partial_ml.valid() ? desc.partial_ml.buf : desc.attn_out.buf);
        uint64_t ml_off = desc.partial_ml.valid() ? desc.partial_ml.offset : desc.attn_out.offset;

        [enc setComputePipelineState:as_pso(is_q8 ? pso_.gqa_splitkv_q8 : pso_.gqa_splitkv_bf16)];
        [enc setBuffer:as_buf(desc.qkv.buf) offset:desc.qkv.offset atIndex:0];
        [enc setBuffer:as_buf(desc.kv.kv_pool.buf) offset:desc.kv.kv_pool.offset atIndex:1];
        [enc setBuffer:as_buf(desc.pos_table.buf) offset:desc.pos_table.offset atIndex:2];
        [enc setBuffer:st_buf offset:st_off atIndex:3];
        [enc setBuffer:as_buf(desc.kv.page_table.buf) offset:desc.kv.page_table.offset atIndex:4];
        [enc setBuffer:po_buf offset:po_off atIndex:5];
        [enc setBuffer:ml_buf offset:ml_off atIndex:6];
        [enc setBuffer:as_buf(desc.attn_out.buf) offset:desc.attn_out.offset atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        // TG = (96, 1, 1) = 3 exact SGs (1 SG per Q-head in 3:1 GQA group -> 0 idle SGs!)
        [enc dispatchThreadgroups:MTLSizeMake(num_splits, kDoryGqaNumKvHeads, desc.num_slots * n_qgroups)
            threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];

        if (num_splits > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            DoryGqaReduceArgs rargs{total_tokens, num_splits, desc.out_rht_seed, 0u};
            [enc setComputePipelineState:as_pso(pso_.gqa_splitkv_reduce)];
            [enc setBuffer:po_buf offset:po_off atIndex:0];
            [enc setBuffer:ml_buf offset:ml_off atIndex:1];
            [enc setBuffer:as_buf(desc.attn_out.buf) offset:desc.attn_out.offset atIndex:2];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kDoryGqaNumQHeads, total_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // Direct-Paged FlashAttention-2 Prefill (M >= 16, single slot, past_len >= 0)
    DoryGqaFlashArgs fargs{
        desc.M_per_slot,
        desc.past_len,
        desc.qkv_stride,
        desc.kv.kv_plane_idx,
        desc.kv.num_kv_planes,
        desc.kv.max_pages,
        desc.fixed_slot_id,
        desc.attn_scale
    };

    [enc setComputePipelineState:as_pso(is_q8 ? pso_.gqa_flash_prefill_q8 : pso_.gqa_flash_prefill_bf16)];
    [enc setBuffer:as_buf(desc.qkv.buf) offset:desc.qkv.offset atIndex:0];
    [enc setBuffer:as_buf(desc.kv.kv_pool.buf) offset:desc.kv.kv_pool.offset atIndex:1];
    [enc setBuffer:as_buf(desc.kv.page_table.buf) offset:desc.kv.page_table.offset atIndex:2];
    [enc setBuffer:as_buf(desc.attn_out.buf) offset:desc.attn_out.offset atIndex:3];
    [enc setBytes:&fargs length:sizeof(fargs) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((desc.M_per_slot + 31u) / 32u, kDoryGqaNumQHeads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (desc.out_rht_seed != 0u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        DoryRht128Desc rd{desc.attn_out, desc.attn_out, desc.M_per_slot, kDoryHiddenSize, desc.out_rht_seed};
        encode_rht128_impl(mtl_encoder_raw, rd, /*validate=*/false);
    }
}

// ============================================================================
// 8. Deterministic Two-Stage & Single-Pass GPU Argmax
// ============================================================================
void DoryKernelDispatcher::encode_argmax_f32(
    void* mtl_encoder_raw,
    DoryBufferSlice logits_f32,
    DoryBufferSlice out_ids,
    DoryBufferSlice out_vals,
    DoryBufferSlice partials_scratch,
    uint32_t M,
    uint32_t vocab_size
) const {
    if (M == 0u || vocab_size == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_argmax_f32");
    require_slice_bounds(logits_f32, uint64_t(M) * uint64_t(vocab_size) * sizeof(float), "encode_argmax_f32.logits");
    require_slice_bounds(out_ids, uint64_t(M) * sizeof(int32_t), "encode_argmax_f32.out_ids");
    if (out_vals.valid()) {
        require_slice_bounds(out_vals, uint64_t(M) * sizeof(float), "encode_argmax_f32.out_vals");
    }

    id<MTLBuffer> vals_buf = as_buf(out_vals.valid() ? out_vals.buf : out_ids.buf);
    uint64_t vals_off = out_vals.valid() ? out_vals.offset : out_ids.offset;

    // Vectorized float4 path covers 1024 logits per 256-thread TG -> 128 TGs for V=131072 (0 empty TGs!)
    const uint32_t elems_per_tg = ((vocab_size & 3u) == 0u) ? 1024u : 256u;
    const uint32_t num_tgs_x = std::min(128u, std::max(1u, (vocab_size + elems_per_tg - 1u) / elems_per_tg));
    const bool use_two_stage = partials_scratch.valid() && (M <= 8u) && (num_tgs_x > 1u);

    if (use_two_stage) {
        require_slice_bounds(partials_scratch, dory_argmax_partials_bytes(M, num_tgs_x), "encode_argmax_f32.partials");
        DoryArgmaxArgs args{M, vocab_size, num_tgs_x, out_vals.valid() ? 1u : 0u};

        [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage1)];
        [enc setBuffer:as_buf(logits_f32.buf) offset:logits_f32.offset atIndex:0];
        [enc setBuffer:as_buf(partials_scratch.buf) offset:partials_scratch.offset atIndex:1];
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs_x, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:as_pso(pso_.argmax_f32_stage2)];
        [enc setBuffer:as_buf(partials_scratch.buf) offset:partials_scratch.offset atIndex:0];
        [enc setBuffer:as_buf(out_ids.buf) offset:out_ids.offset atIndex:1];
        [enc setBuffer:vals_buf offset:vals_off atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    DoryArgmaxArgs args{M, vocab_size, 1u, out_vals.valid() ? 1u : 0u};
    [enc setComputePipelineState:as_pso(pso_.argmax_f32)];
    [enc setBuffer:as_buf(logits_f32.buf) offset:logits_f32.offset atIndex:0];
    [enc setBuffer:as_buf(out_ids.buf) offset:out_ids.offset atIndex:1];
    [enc setBuffer:vals_buf offset:vals_off atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

// ============================================================================
// 9. Lossless Transposed BF16 Zero-Atomic Coalesced ReLU^2-Sparse MLP down_proj
// ============================================================================
void DorySparseDownDesc::validate() const {
    if (M == 0u || M > 4u) {
        throw std::invalid_argument("DorySparseDownDesc: M must be in [1, 4]");
    }
    if (N == 0u || (N % 64u) != 0u || K == 0u || (K % 64u) != 0u) {
        throw std::invalid_argument("DorySparseDownDesc: N and K must be positive multiples of 64");
    }
    const uint32_t stride = (out_stride == 0u) ? (col_offset + N) : out_stride;
    if (stride < col_offset + N) {
        throw std::invalid_argument("DorySparseDownDesc: out_stride < col_offset + N");
    }
    require_slice_bounds(active_idx, checked_mul_u64(K, sizeof(uint32_t), "DorySparseDownDesc.active_idx"),
                         "DorySparseDownDesc.active_idx");
    const uint64_t val_elem = (M == 1u) ? sizeof(float) : (4ULL * sizeof(float));
    require_slice_bounds(active_val, checked_mul_u64(K, val_elem, "DorySparseDownDesc.active_val"),
                         "DorySparseDownDesc.active_val");
    require_slice_bounds(nnz_buf, sizeof(uint32_t), "DorySparseDownDesc.nnz_buf");
    require_slice_bounds(w_t_bf16,
                         checked_mul_u64(checked_mul_u64(K, N, "DorySparseDownDesc.w_t_bf16"),
                                         sizeof(uint16_t), "DorySparseDownDesc.w_t_bf16"),
                         "DorySparseDownDesc.w_t_bf16");
    const uint64_t y_elem = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t y_need = checked_mul_u64(
        checked_add_u64(checked_mul_u64(M - 1u, stride, "DorySparseDownDesc.y"),
                        checked_add_u64(col_offset, N, "DorySparseDownDesc.y"), "DorySparseDownDesc.y"),
        y_elem, "DorySparseDownDesc.y");
    require_slice_bounds(y, y_need, "DorySparseDownDesc.y");
    if (epilogue == DoryLinearEpilogue::BiasAdd ||
        epilogue == DoryLinearEpilogue::GateResAdd ||
        epilogue == DoryLinearEpilogue::AdapterGateMul) {
        require_slice_bounds(epi_vec, checked_mul_u64(N, sizeof(uint16_t), "DorySparseDownDesc.epi_vec"),
                             "DorySparseDownDesc.epi_vec");
    }
    if (epilogue == DoryLinearEpilogue::ResAdd || epilogue == DoryLinearEpilogue::GateResAdd) {
        const uint64_t aux_need = checked_mul_u64(
            checked_add_u64(checked_mul_u64(M - 1u, stride, "DorySparseDownDesc.aux_in"),
                            checked_add_u64(col_offset, N, "DorySparseDownDesc.aux_in"), "DorySparseDownDesc.aux_in"),
            sizeof(uint16_t), "DorySparseDownDesc.aux_in");
        require_slice_bounds(aux_in, aux_need, "DorySparseDownDesc.aux_in");
    }
}

void DoryKernelDispatcher::encode_build_down_t_bf16(
    void* mtl_encoder_raw,
    const LoadedTensor& down_w,
    DoryBufferSlice w_t_bf16
) const {
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_build_down_t_bf16");
    if (down_w.entry == nullptr || down_w.mtl_buffer_raw == nullptr) {
        throw std::invalid_argument("encode_build_down_t_bf16: null down_w tensor");
    }
    if (down_w.entry->shape.size() != 2u) {
        throw std::invalid_argument("encode_build_down_t_bf16: down_w must be 2D [N, K]");
    }
    const uint32_t N = static_cast<uint32_t>(down_w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(down_w.entry->shape[1]);
    if (N == 0u || (N % 64u) != 0u || K == 0u || (K % 64u) != 0u) {
        throw std::invalid_argument("encode_build_down_t_bf16: N and K must be positive multiples of 64");
    }
    require_slice_bounds(w_t_bf16,
                         checked_mul_u64(checked_mul_u64(K, N, "encode_build_down_t_bf16.w_t_bf16"),
                                         sizeof(uint16_t), "encode_build_down_t_bf16.w_t_bf16"),
                         "encode_build_down_t_bf16.w_t_bf16");

    const DType dt = down_w.entry->dtype;
    void* pso = nullptr;
    uint64_t sb_off = down_w.data_offset;
    if (dt == DType::BF16) {
        pso = pso_.build_down_t_bf16_from_bf16;
    } else if (dt == DType::AFFINE8_G64) {
        pso = pso_.build_down_t_bf16_from_a8;
        sb_off = down_w.sb_offset;
    } else if (dt == DType::AFFINE6_G64) {
        pso = pso_.build_down_t_bf16_from_a6;
        sb_off = down_w.sb_offset;
    } else if (dt == DType::AFFINE4_G64) {
        pso = pso_.build_down_t_bf16_from_a4;
        sb_off = down_w.sb_offset;
    } else {
        throw std::invalid_argument("encode_build_down_t_bf16: unsupported dtype " + std::string(dtype_name(dt)));
    }

    DoryBuildDownTArgs args{N, K, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso)];
    [enc setBuffer:as_buf(down_w.mtl_buffer_raw) offset:down_w.data_offset atIndex:0];
    [enc setBuffer:as_buf(down_w.mtl_buffer_raw) offset:sb_off atIndex:1];
    [enc setBuffer:as_buf(w_t_bf16.buf) offset:w_t_bf16.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, K / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_compact_relu2_nonzero(
    void* mtl_encoder_raw,
    DoryBufferSlice h_bf16,
    DoryBufferSlice active_idx,
    DoryBufferSlice active_val,
    DoryBufferSlice nnz_out,
    uint32_t M,
    uint32_t K
) const {
    encode_compact_relu2_nonzero_impl(mtl_encoder_raw, h_bf16, active_idx, active_val, nnz_out, M, K, /*validate=*/true);
}

void DoryKernelDispatcher::encode_compact_relu2_nonzero_impl(
    void* mtl_encoder_raw,
    DoryBufferSlice h_bf16,
    DoryBufferSlice active_idx,
    DoryBufferSlice active_val,
    DoryBufferSlice nnz_out,
    uint32_t M,
    uint32_t K,
    bool validate
) const {
    if (M == 0u || K == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_compact_relu2_nonzero");
    if (validate) {
        if (M > 4u || (K % 8u) != 0u) {
            throw std::invalid_argument("encode_compact_relu2_nonzero: requires 1 <= M <= 4 and K % 8 == 0");
        }
        require_slice_bounds(h_bf16, checked_mul_u64(checked_mul_u64(M, K, "compact.h"), sizeof(uint16_t), "compact.h"),
                             "compact.h");
        require_slice_bounds(active_idx, checked_mul_u64(K, sizeof(uint32_t), "compact.active_idx"), "compact.active_idx");
        const uint64_t ve = (M == 1u) ? sizeof(float) : (4ULL * sizeof(float));
        require_slice_bounds(active_val, checked_mul_u64(K, ve, "compact.active_val"), "compact.active_val");
        require_slice_bounds(nnz_out, sizeof(uint32_t), "compact.nnz_out");
    }

    if (M == 1u && K == kDoryMlpIntermediate) {
        id<MTLComputePipelineState> fast_pso = as_pso(pso_.compact_relu2_nonzero_m1_k12288);
        if ([fast_pso maxTotalThreadsPerThreadgroup] >= 768u) {
            [enc setComputePipelineState:fast_pso];
            [enc setBuffer:as_buf(h_bf16.buf) offset:h_bf16.offset atIndex:0];
            [enc setBuffer:as_buf(active_idx.buf) offset:active_idx.offset atIndex:1];
            [enc setBuffer:as_buf(active_val.buf) offset:active_val.offset atIndex:2];
            [enc setBuffer:as_buf(nnz_out.buf) offset:nnz_out.offset atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
            return;
        }
    }

    DoryCompactArgs args{M, K, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.compact_relu2_nonzero)];
    [enc setBuffer:as_buf(h_bf16.buf) offset:h_bf16.offset atIndex:0];
    [enc setBuffer:as_buf(active_idx.buf) offset:active_idx.offset atIndex:1];
    [enc setBuffer:as_buf(active_val.buf) offset:active_val.offset atIndex:2];
    [enc setBuffer:as_buf(active_val.buf) offset:active_val.offset atIndex:3];
    [enc setBuffer:as_buf(nnz_out.buf) offset:nnz_out.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void DoryKernelDispatcher::encode_mlp_down_sparse_bf16(
    void* mtl_encoder_raw,
    const DorySparseDownDesc& desc
) const {
    encode_mlp_down_sparse_bf16_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_mlp_down_sparse_bf16_impl(
    void* mtl_encoder_raw,
    const DorySparseDownDesc& desc,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_mlp_down_sparse_bf16");
    if (validate) desc.validate();

    const DoryLinearArgs args{
        desc.M,
        desc.N,
        desc.K,
        desc.out_stride,
        desc.col_offset,
        desc.out_is_f32 ? 1u : 0u,
        static_cast<uint32_t>(desc.epilogue),
        0u
    };

    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.y.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.y.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    void* pso = (desc.M == 1u) ? pso_.mlp_down_sparse_bf16_m1 : pso_.mlp_down_sparse_bf16_m4;
    [enc setComputePipelineState:as_pso(pso)];
    [enc setBuffer:as_buf(desc.active_idx.buf) offset:desc.active_idx.offset atIndex:0];
    [enc setBuffer:as_buf(desc.active_val.buf) offset:desc.active_val.offset atIndex:1];
    [enc setBuffer:as_buf(desc.nnz_buf.buf) offset:desc.nnz_buf.offset atIndex:2];
    [enc setBuffer:as_buf(desc.w_t_bf16.buf) offset:desc.w_t_bf16.offset atIndex:3];
    [enc setBuffer:epi_buf offset:epi_off atIndex:4];
    [enc setBuffer:aux_buf offset:aux_off atIndex:5];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((desc.N + 31u) / 32u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ============================================================================
// 9b. Dory ABI v2 Single-Buffer Inline-Scale Transposed 6-bit ReLU^2-Sparse MLP down_proj
// ============================================================================
void DorySparseDownInlineDesc::validate() const {
    if (M == 0u || M > 4u) {
        throw std::invalid_argument("DorySparseDownInlineDesc: M must be in [1, 4]");
    }
    if (weight == nullptr || weight->entry == nullptr || weight->mtl_buffer_raw == nullptr) {
        throw std::invalid_argument("DorySparseDownInlineDesc: null weight tensor");
    }
    const auto& e = *weight->entry;
    if (e.dtype != DType::AFFINE6_G64_T_INLINE) {
        throw std::invalid_argument(
            "DorySparseDownInlineDesc: expected AFFINE6_G64_T_INLINE weight, got " +
            std::string(dtype_name(e.dtype)));
    }
    if (e.sb_bytes != 0u || e.sb_offset != 0u || weight->sb_offset != 0u) {
        throw std::invalid_argument(
            "DorySparseDownInlineDesc: AFFINE6_G64_T_INLINE must have sb_bytes == 0 and sb_offset == 0");
    }
    if (e.shape.size() != 2u || e.shape[0] <= 0 || e.shape[1] <= 0) {
        throw std::invalid_argument("DorySparseDownInlineDesc: weight must be 2D [N, K]");
    }
    const uint64_t N64 = static_cast<uint64_t>(e.shape[0]);
    const uint64_t K64 = static_cast<uint64_t>(e.shape[1]);
    if (N64 > UINT32_MAX || K64 > UINT32_MAX ||
        (N64 % kAffine6TInlineTileRows) != 0ULL || (K64 % kGroupSize) != 0ULL) {
        throw std::invalid_argument("DorySparseDownInlineDesc: requires N % 256 == 0 and K % 64 == 0");
    }
    const uint32_t N = static_cast<uint32_t>(N64);
    const uint32_t K = static_cast<uint32_t>(K64);

    const uint64_t end_col = checked_add_u64(col_offset, N64, "DorySparseDownInlineDesc.col_offset+N");
    const uint64_t stride = (out_stride == 0u) ? end_col : uint64_t(out_stride);
    if (stride > UINT32_MAX || stride < end_col) {
        throw std::invalid_argument("DorySparseDownInlineDesc: out_stride < col_offset + N");
    }
    if (out_is_f32 && epilogue != DoryLinearEpilogue::None && epilogue != DoryLinearEpilogue::BiasAdd) {
        throw std::invalid_argument("DorySparseDownInlineDesc: out_is_f32 only valid with None or BiasAdd epilogue");
    }

    const uint64_t w_bytes = checked_mul_u64(
        checked_mul_u64(K64, N64 / kAffine6TInlineTileRows, "DorySparseDownInlineDesc.weight"),
        kAffine6TInlineTileBytes, "DorySparseDownInlineDesc.weight");
    require_slice_bounds(DoryBufferSlice{weight->mtl_buffer_raw, weight->data_offset},
                         w_bytes, "DorySparseDownInlineDesc.weight");
    require_slice_bounds(active_idx, checked_mul_u64(K, sizeof(uint32_t), "DorySparseDownInlineDesc.active_idx"),
                         "DorySparseDownInlineDesc.active_idx");
    const uint64_t val_elem = (M == 1u) ? sizeof(float) : (4ULL * sizeof(float));
    require_slice_bounds(active_val, checked_mul_u64(K, val_elem, "DorySparseDownInlineDesc.active_val"),
                         "DorySparseDownInlineDesc.active_val");
    require_slice_bounds(nnz_buf, sizeof(uint32_t), "DorySparseDownInlineDesc.nnz_buf");

    if (M > 1u) {
        if (num_splits == 0u || num_splits > 32u) {
            throw std::invalid_argument("DorySparseDownInlineDesc: num_splits must be in [1, 32] for M > 1");
        }
        require_slice_bounds(partials_f32, dory_sparse_inline_partials_bytes(N, num_splits),
                             "DorySparseDownInlineDesc.partials_f32");
    }

    const uint64_t y_elem = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t y_need = checked_mul_u64(
        checked_add_u64(checked_mul_u64(M - 1u, stride, "DorySparseDownInlineDesc.y"),
                        end_col, "DorySparseDownInlineDesc.y"),
        y_elem, "DorySparseDownInlineDesc.y");
    require_slice_bounds(y, y_need, "DorySparseDownInlineDesc.y");

    if (epilogue == DoryLinearEpilogue::BiasAdd ||
        epilogue == DoryLinearEpilogue::GateResAdd ||
        epilogue == DoryLinearEpilogue::AdapterGateMul) {
        require_slice_bounds(epi_vec, checked_mul_u64(N, sizeof(uint16_t), "DorySparseDownInlineDesc.epi_vec"),
                             "DorySparseDownInlineDesc.epi_vec");
    }
    if (epilogue == DoryLinearEpilogue::ResAdd || epilogue == DoryLinearEpilogue::GateResAdd) {
        const uint64_t aux_need = checked_mul_u64(
            checked_add_u64(checked_mul_u64(M - 1u, stride, "DorySparseDownInlineDesc.aux_in"),
                            end_col, "DorySparseDownInlineDesc.aux_in"),
            sizeof(uint16_t), "DorySparseDownInlineDesc.aux_in");
        require_slice_bounds(aux_in, aux_need, "DorySparseDownInlineDesc.aux_in");
    }
}

void DoryKernelDispatcher::encode_mlp_down_sparse_a6_inline(
    void* mtl_encoder_raw,
    const DorySparseDownInlineDesc& desc
) const {
    encode_mlp_down_sparse_a6_inline_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_mlp_down_sparse_a6_inline_impl(
    void* mtl_encoder_raw,
    const DorySparseDownInlineDesc& desc,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_mlp_down_sparse_a6_inline");
    if (validate) {
        desc.validate();
    } else if (desc.weight == nullptr || desc.weight->entry == nullptr ||
               desc.weight->entry->dtype != DType::AFFINE6_G64_T_INLINE ||
               desc.M > 4u) {
        throw std::invalid_argument("encode_mlp_down_sparse_a6_inline: invalid weight dtype or M > 4");
    }

    const auto& w = *desc.weight;
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const uint32_t splits = (desc.M == 1u) ? 1u : desc.num_splits;

    const DorySparseInlineArgs args{
        desc.M,
        N,
        K,
        desc.out_stride,
        desc.col_offset,
        desc.out_is_f32 ? 1u : 0u,
        static_cast<uint32_t>(desc.epilogue),
        splits
    };

    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.y.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.y.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    if (desc.M == 1u) {
        [enc setComputePipelineState:as_pso(pso_.mlp_down_sparse_a6_inline_m1)];
        [enc setBuffer:as_buf(desc.active_idx.buf) offset:desc.active_idx.offset atIndex:0];
        [enc setBuffer:as_buf(desc.active_val.buf) offset:desc.active_val.offset atIndex:1];
        [enc setBuffer:as_buf(desc.nnz_buf.buf) offset:desc.nnz_buf.offset atIndex:2];
        [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:3];
        [enc setBuffer:epi_buf offset:epi_off atIndex:4];
        [enc setBuffer:aux_buf offset:aux_off atIndex:5];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
        [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        return;
    }

    // M = 2..4: Split-NNZ producer (TG=256, stride 4) -> barrier -> reducer (stride 4 + single epilogue!)
    [enc setComputePipelineState:as_pso(pso_.mlp_down_sparse_a6_inline_m4_part)];
    [enc setBuffer:as_buf(desc.active_idx.buf) offset:desc.active_idx.offset atIndex:0];
    [enc setBuffer:as_buf(desc.active_val.buf) offset:desc.active_val.offset atIndex:1];
    [enc setBuffer:as_buf(desc.nnz_buf.buf) offset:desc.nnz_buf.offset atIndex:2];
    [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:3];
    [enc setBuffer:as_buf(desc.partials_f32.buf) offset:desc.partials_f32.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, splits, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:as_pso(pso_.mlp_down_sparse_a6_inline_m4_reduce)];
    [enc setBuffer:as_buf(desc.partials_f32.buf) offset:desc.partials_f32.offset atIndex:0];
    [enc setBuffer:epi_buf offset:epi_off atIndex:1];
    [enc setBuffer:aux_buf offset:aux_off atIndex:2];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:3];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, desc.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void DoryKernelDispatcher::encode_linear_a6_inline_nax_sk(
    void* mtl_encoder_raw,
    const DoryLinearDesc& desc,
    DoryBufferSlice partials_f32,
    uint32_t num_splits
) const {
    encode_linear_a6_inline_nax_sk_impl(mtl_encoder_raw, desc, partials_f32, num_splits, /*validate=*/true);
}

void DoryKernelDispatcher::encode_linear_a6_inline_nax_sk_impl(
    void* mtl_encoder_raw,
    const DoryLinearDesc& desc,
    DoryBufferSlice partials_f32,
    uint32_t num_splits,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_linear_a6_inline_nax_sk");
    if (desc.weight == nullptr || desc.weight->entry == nullptr) {
        throw std::invalid_argument("encode_linear_a6_inline_nax_sk: null weight tensor");
    }
    const DType dt = desc.weight->entry->dtype;
    switch (dt) {
        case DType::AFFINE6_G64_T_INLINE:
        case DType::RHT128_LM5_G128:
        case DType::BF16:
            break;
        default:
            throw std::invalid_argument(
                "encode_linear_a6_inline_nax_sk: unsupported weight dtype " +
                std::string(dtype_name(dt)) + " (expected AFFINE6_G64_T_INLINE, RHT128_LM5_G128, or BF16)");
    }
    if (validate) {
        desc.validate();
        if (num_splits == 0u || num_splits > 16u) {
            throw std::invalid_argument(
                "encode_linear_a6_inline_nax_sk: num_splits must be in [1, 16]");
        }
        if ((dt == DType::BF16) && ((desc.weight->entry->shape[1] & 63) != 0)) {
            throw std::invalid_argument("encode_linear_a6_inline_nax_sk: BF16 requires K % 64 == 0");
        }
    }
    if (num_splits <= 1u) {
        encode_linear_impl(mtl_encoder_raw, desc, /*validate=*/false);
        return;
    }

    const auto& w = *desc.weight;
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    if (validate) {
        const uint64_t req = checked_mul_u64(
            checked_mul_u64(num_splits, desc.M, "encode_linear_a6_inline_nax_sk.partials"),
            checked_mul_u64(N, sizeof(float), "encode_linear_a6_inline_nax_sk.partials"),
            "encode_linear_a6_inline_nax_sk.partials");
        require_slice_bounds(partials_f32, req, "encode_linear_a6_inline_nax_sk.partials_f32");
    }

    const DoryLinearArgs args{
        desc.M,
        N,
        K,
        desc.out_stride,
        desc.col_offset,
        desc.out_is_f32 ? 1u : 0u,
        static_cast<uint32_t>(desc.epilogue),
        num_splits
    };

    switch (dt) {
        case DType::AFFINE6_G64_T_INLINE: {
            const bool use_m64 = (desc.M >= 33u);
            const uint32_t bm = use_m64 ? 64u : 32u;
            void* part_pso = use_m64 ? pso_.linear_a6_inline_nax_sk_part_m64
                                     : pso_.linear_a6_inline_nax_sk_part_m32;
            [enc setComputePipelineState:as_pso(part_pso)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64u, (desc.M + bm - 1u) / bm, num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        }
        case DType::RHT128_LM5_G128: {
            [enc setComputePipelineState:as_pso(pso_.linear_lm5_nax_sk_part_m64)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.sb_offset atIndex:2];
            [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        }
        case DType::BF16: {
            [enc setComputePipelineState:as_pso(pso_.linear_bf16_nax_sk_part_m64)];
            [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
            [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:1];
            [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            break;
        }
        default:
            throw std::invalid_argument(
                "encode_linear_a6_inline_nax_sk: unsupported weight dtype " +
                std::string(dtype_name(dt)));
    }

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.y.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.y.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    [enc setComputePipelineState:as_pso(pso_.linear_a6_inline_nax_sk_reduce)];
    [enc setBuffer:as_buf(partials_f32.buf) offset:partials_f32.offset atIndex:0];
    [enc setBuffer:epi_buf offset:epi_off atIndex:1];
    [enc setBuffer:aux_buf offset:aux_off atIndex:2];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:3];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, desc.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ============================================================================
// 10. Dynamic Per-Group-64 INT8 x INT8 -> INT32 NAX Prefill (Wave 4 Opt 3)
// ============================================================================
void DoryLinearI8Desc::validate() const {
    if (M == 0u) return;
    if (weight == nullptr || weight->entry == nullptr || weight->mtl_buffer_raw == nullptr) {
        throw std::invalid_argument("DoryLinearI8Desc: null weight tensor");
    }
    if (weight->entry->shape.size() != 2u) {
        throw std::invalid_argument("DoryLinearI8Desc: weight must be 2D [N, K]");
    }
    const DType dt = weight->entry->dtype;
    if (dt != DType::AFFINE8_G64 && dt != DType::AFFINE6_G64) {
        throw std::invalid_argument("DoryLinearI8Desc: only AFFINE8_G64 and AFFINE6_G64 supported");
    }
    const uint64_t N = static_cast<uint64_t>(weight->entry->shape[0]);
    const uint64_t K = static_cast<uint64_t>(weight->entry->shape[1]);
    if (N == 0ULL || K == 0ULL || (K % 64ULL) != 0ULL) {
        throw std::invalid_argument("DoryLinearI8Desc: N > 0 and K must be a positive multiple of 64");
    }
    const uint64_t stride = (out_stride == 0u) ? checked_add_u64(col_offset, N, "DoryLinearI8Desc.stride")
                                               : uint64_t(out_stride);
    if (stride < checked_add_u64(col_offset, N, "DoryLinearI8Desc.stride")) {
        throw std::invalid_argument("DoryLinearI8Desc: out_stride < col_offset + N");
    }
    require_slice_bounds(x_i8, checked_mul_u64(M, K, "DoryLinearI8Desc.x_i8"), "DoryLinearI8Desc.x_i8");
    const uint64_t n_grp = K >> 6u;
    require_slice_bounds(s_a, checked_mul_u64(checked_mul_u64(M, n_grp, "DoryLinearI8Desc.s_a"), sizeof(float), "DoryLinearI8Desc.s_a"),
                         "DoryLinearI8Desc.s_a");
    require_slice_bounds(sum_a, checked_mul_u64(checked_mul_u64(M, n_grp, "DoryLinearI8Desc.sum_a"), sizeof(int32_t), "DoryLinearI8Desc.sum_a"),
                         "DoryLinearI8Desc.sum_a");
    const uint64_t y_elem = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t y_need = checked_mul_u64(
        checked_add_u64(checked_mul_u64(M - 1u, stride, "DoryLinearI8Desc.y"),
                        checked_add_u64(col_offset, N, "DoryLinearI8Desc.y"), "DoryLinearI8Desc.y"),
        y_elem, "DoryLinearI8Desc.y");
    require_slice_bounds(y, y_need, "DoryLinearI8Desc.y");
    if (epilogue == DoryLinearEpilogue::BiasAdd ||
        epilogue == DoryLinearEpilogue::GateResAdd ||
        epilogue == DoryLinearEpilogue::AdapterGateMul) {
        require_slice_bounds(epi_vec, checked_mul_u64(N, sizeof(uint16_t), "DoryLinearI8Desc.epi_vec"),
                             "DoryLinearI8Desc.epi_vec");
    }
    if (epilogue == DoryLinearEpilogue::ResAdd || epilogue == DoryLinearEpilogue::GateResAdd) {
        const uint64_t aux_need = checked_mul_u64(
            checked_add_u64(checked_mul_u64(M - 1u, stride, "DoryLinearI8Desc.aux_in"),
                            checked_add_u64(col_offset, N, "DoryLinearI8Desc.aux_in"), "DoryLinearI8Desc.aux_in"),
            sizeof(uint16_t), "DoryLinearI8Desc.aux_in");
        require_slice_bounds(aux_in, aux_need, "DoryLinearI8Desc.aux_in");
    }
}

void DoryKernelDispatcher::encode_quantize_act_i8_g64(
    void* mtl_encoder_raw,
    DoryBufferSlice x_bf16,
    DoryBufferSlice x_i8,
    DoryBufferSlice s_a,
    DoryBufferSlice sum_a,
    uint32_t M,
    uint32_t K
) const {
    encode_quantize_act_i8_g64_impl(mtl_encoder_raw, x_bf16, x_i8, s_a, sum_a, M, K, /*validate=*/true);
}

void DoryKernelDispatcher::encode_quantize_act_i8_g64_impl(
    void* mtl_encoder_raw,
    DoryBufferSlice x_bf16,
    DoryBufferSlice x_i8,
    DoryBufferSlice s_a,
    DoryBufferSlice sum_a,
    uint32_t M,
    uint32_t K,
    bool validate
) const {
    if (M == 0u || K == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_quantize_act_i8_g64");
    if (validate) {
        if ((K % 64u) != 0u) {
            throw std::invalid_argument("encode_quantize_act_i8_g64: K must be a multiple of 64");
        }
        const uint64_t n_grp = uint64_t(K >> 6u);
        require_slice_bounds(x_bf16, checked_mul_u64(checked_mul_u64(M, K, "quant_act.x"), sizeof(uint16_t), "quant_act.x"),
                             "quant_act.x");
        require_slice_bounds(x_i8, checked_mul_u64(M, K, "quant_act.x_i8"), "quant_act.x_i8");
        require_slice_bounds(s_a, checked_mul_u64(checked_mul_u64(M, n_grp, "quant_act.s_a"), sizeof(float), "quant_act.s_a"),
                             "quant_act.s_a");
        require_slice_bounds(sum_a, checked_mul_u64(checked_mul_u64(M, n_grp, "quant_act.sum_a"), sizeof(int32_t), "quant_act.sum_a"),
                             "quant_act.sum_a");
    }

    const uint32_t n_grp = K >> 6u;
    DoryQuantActArgs args{M, K, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.quantize_act_i8_g64)];
    [enc setBuffer:as_buf(x_bf16.buf) offset:x_bf16.offset atIndex:0];
    [enc setBuffer:as_buf(x_i8.buf) offset:x_i8.offset atIndex:1];
    [enc setBuffer:as_buf(s_a.buf) offset:s_a.offset atIndex:2];
    [enc setBuffer:as_buf(sum_a.buf) offset:sum_a.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_grp + 3u) / 4u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_linear_i8(
    void* mtl_encoder_raw,
    const DoryLinearI8Desc& desc
) const {
    encode_linear_i8_impl(mtl_encoder_raw, desc, /*validate=*/true);
}

void DoryKernelDispatcher::encode_linear_i8_impl(
    void* mtl_encoder_raw,
    const DoryLinearI8Desc& desc,
    bool validate
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_linear_i8");
    if (validate) desc.validate();

    const auto& w = *desc.weight;
    const uint32_t N = static_cast<uint32_t>(w.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(w.entry->shape[1]);
    const DType dt = w.entry->dtype;
    const bool use_m64 = (desc.M > 64u);
    const uint32_t bm = use_m64 ? 64u : 32u;

    void* pso = nullptr;
    if (dt == DType::AFFINE8_G64) {
        pso = use_m64 ? pso_.linear_a8_nax_i8_m64 : pso_.linear_a8_nax_i8_m32;
    } else if (dt == DType::AFFINE6_G64) {
        pso = use_m64 ? pso_.linear_a6_nax_i8_m64 : pso_.linear_a6_nax_i8_m32;
    } else {
        throw std::invalid_argument(
            "encode_linear_i8: unsupported weight dtype " + std::string(dtype_name(dt)) +
            " on " + w.entry->name);
    }

    const DoryLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u,
        static_cast<uint32_t>(desc.epilogue),
        0u
    };

    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.y.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.y.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    [enc setComputePipelineState:as_pso(pso)];
    [enc setBuffer:as_buf(desc.x_i8.buf) offset:desc.x_i8.offset atIndex:0];
    [enc setBuffer:as_buf(desc.s_a.buf) offset:desc.s_a.offset atIndex:1];
    [enc setBuffer:as_buf(desc.sum_a.buf) offset:desc.sum_a.offset atIndex:2];
    [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.data_offset atIndex:3];
    [enc setBuffer:as_buf(w.mtl_buffer_raw) offset:w.sb_offset atIndex:4];
    [enc setBuffer:epi_buf offset:epi_off atIndex:5];
    [enc setBuffer:aux_buf offset:aux_off atIndex:6];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:7];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:8];
    [enc setBytes:&args length:sizeof(args) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + bm - 1u) / bm, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_dequant_to_bf16(
    void* mtl_encoder_raw,
    const LoadedTensor& weight,
    DoryBufferSlice w_bf16_out
) const {
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_dequant_to_bf16");
    if (weight.entry == nullptr || weight.mtl_buffer_raw == nullptr ||
        weight.entry->shape.size() != 2u || weight.entry->shape[0] <= 0 || weight.entry->shape[1] <= 0) {
        throw std::invalid_argument("encode_dequant_to_bf16: invalid 2D weight tensor");
    }
    const uint64_t N64 = static_cast<uint64_t>(weight.entry->shape[0]);
    const uint64_t K64 = static_cast<uint64_t>(weight.entry->shape[1]);
    if (N64 > UINT32_MAX || K64 > UINT32_MAX) {
        throw std::invalid_argument("encode_dequant_to_bf16: weight shape exceeds uint32");
    }
    const uint32_t N = static_cast<uint32_t>(N64);
    const uint32_t K = static_cast<uint32_t>(K64);
    const uint64_t numel = checked_mul_u64(N64, K64, "encode_dequant_to_bf16.numel");
    require_slice_bounds(w_bf16_out, checked_mul_u64(numel, sizeof(uint16_t), "encode_dequant_to_bf16.out"),
                         "encode_dequant_to_bf16.out");

    const DType dt = weight.entry->dtype;
    DoryBuildDownTArgs args{N, K, 0u, 0u};

    switch (dt) {
        case DType::AFFINE8_G64:
        case DType::AFFINE6_G64: {
            if ((K & 63u) != 0u || weight.entry->sb_bytes == 0u) {
                throw std::invalid_argument("encode_dequant_to_bf16: AFFINE8/6_G64 requires K % 64 == 0 and sb_bytes > 0");
            }
            const uint64_t total_groups = numel / kGroupSize;
            const uint64_t grp_b = (dt == DType::AFFINE8_G64) ? kAffine8GroupBytes : kAffine6GroupBytes;
            require_slice_bounds(DoryBufferSlice{weight.mtl_buffer_raw, weight.data_offset},
                                 checked_mul_u64(total_groups, grp_b, "encode_dequant_to_bf16.data"),
                                 "encode_dequant_to_bf16.data");
            require_slice_bounds(DoryBufferSlice{weight.mtl_buffer_raw, weight.sb_offset},
                                 checked_mul_u64(total_groups, sizeof(AffineScaleBias), "encode_dequant_to_bf16.sb"),
                                 "encode_dequant_to_bf16.sb");
            [enc setComputePipelineState:as_pso(dt == DType::AFFINE8_G64 ? pso_.dequant_a8_to_bf16 : pso_.dequant_a6_to_bf16)];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:1];
            [enc setBuffer:as_buf(w_bf16_out.buf) offset:w_bf16_out.offset atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            const uint64_t tgs = (dt == DType::AFFINE8_G64) ? ((total_groups + 31ULL) / 32ULL) : ((total_groups + 63ULL) / 64ULL);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tgs), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        case DType::RHT128_LM5_G128: {
            if ((K % kRhtLm5GroupSize) != 0u || weight.entry->rht_seed == 0u) {
                throw std::invalid_argument(
                    "encode_dequant_to_bf16: RHT128_LM5_G128 requires K % 128 == 0 and non-zero rht_seed");
            }
            const uint64_t total_groups = numel / kRhtLm5GroupSize;
            const uint64_t exp_sb = checked_mul_u64(total_groups, sizeof(uint16_t), "encode_dequant_to_bf16.lm5_sb");
            if (weight.entry->sb_bytes != exp_sb) {
                throw std::invalid_argument("encode_dequant_to_bf16: RHT128_LM5_G128 sb_bytes mismatch");
            }
            require_slice_bounds(DoryBufferSlice{weight.mtl_buffer_raw, weight.data_offset},
                                 checked_mul_u64(total_groups, kRhtLm5GroupBytes, "encode_dequant_to_bf16.lm5_data"),
                                 "encode_dequant_to_bf16.lm5_data");
            require_slice_bounds(DoryBufferSlice{weight.mtl_buffer_raw, weight.sb_offset},
                                 exp_sb, "encode_dequant_to_bf16.lm5_sb");
            [enc setComputePipelineState:as_pso(pso_.dequant_lm5_to_bf16)];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:0];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:1];
            [enc setBuffer:as_buf(w_bf16_out.buf) offset:w_bf16_out.offset atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            const uint64_t tgs = (total_groups + 31ULL) / 32ULL;
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tgs), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        case DType::AFFINE6_G64_T_INLINE: {
            if ((N % kAffine6TInlineTileRows) != 0u || (K & 63u) != 0u || weight.entry->sb_bytes != 0u) {
                throw std::invalid_argument(
                    "encode_dequant_to_bf16: AFFINE6_G64_T_INLINE requires N % 256 == 0, K % 64 == 0, sb_bytes == 0");
            }
            const uint64_t w_bytes = checked_mul_u64(
                checked_mul_u64(K64, N64 / kAffine6TInlineTileRows, "encode_dequant_to_bf16.inline_tiles"),
                kAffine6TInlineTileBytes, "encode_dequant_to_bf16.inline_data");
            require_slice_bounds(DoryBufferSlice{weight.mtl_buffer_raw, weight.data_offset},
                                 w_bytes, "encode_dequant_to_bf16.inline_data");
            [enc setComputePipelineState:as_pso(pso_.dequant_a6_inline_transpose_64x64)];
            [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:0];
            [enc setBuffer:as_buf(w_bf16_out.buf) offset:w_bf16_out.offset atIndex:1];
            [enc setBytes:&args length:sizeof(args) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64u, K / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        default:
            throw std::invalid_argument(
                "encode_dequant_to_bf16: unsupported weight dtype " + std::string(dtype_name(dt)));
    }
}

void DoryKernelDispatcher::encode_linear_bf16_dynamic(
    void* mtl_encoder_raw,
    DoryBufferSlice w_bf16,
    const DoryLinearDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_linear_bf16_dynamic");
    if (!w_bf16.valid() || desc.weight == nullptr || desc.weight->entry == nullptr ||
        desc.weight->entry->shape.size() != 2u || !desc.x.valid() || !desc.y.valid()) {
        throw std::invalid_argument("encode_linear_bf16_dynamic: null buffer or invalid weight");
    }
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const DoryLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), 0u
    };
    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.x.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.x.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    const bool use_m64 = (desc.M >= 64u);
    const uint32_t bm = use_m64 ? 64u : 32u;
    [enc setComputePipelineState:as_pso(use_m64 ? pso_.linear_bf16_nax_dynamic : pso_.linear_bf16_nax)];
    [enc setBuffer:as_buf(desc.x.buf) offset:desc.x.offset atIndex:0];
    [enc setBuffer:as_buf(w_bf16.buf) offset:w_bf16.offset atIndex:1];
    [enc setBuffer:epi_buf offset:epi_off atIndex:2];
    [enc setBuffer:aux_buf offset:aux_off atIndex:3];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:4];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:5];
    [enc setBytes:&args length:sizeof(args) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + bm - 1u) / bm, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_quantize_rows_sym_i8(
    void* mtl_encoder_raw,
    DoryBufferSlice x_bf16,
    DoryBufferSlice x_i8,
    DoryBufferSlice s_a,
    uint32_t M,
    uint32_t K
) const {
    if (M == 0u || K == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_quantize_rows_sym_i8");
    DoryQuantActArgs args{M, K, 0u, 0u};
    [enc setComputePipelineState:as_pso(pso_.quantize_rows_sym_i8)];
    [enc setBuffer:as_buf(x_bf16.buf) offset:x_bf16.offset atIndex:0];
    [enc setBuffer:as_buf(x_i8.buf) offset:x_i8.offset atIndex:1];
    [enc setBuffer:as_buf(s_a.buf) offset:s_a.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(K >> 10u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_dequant_to_row_i8(
    void* mtl_encoder_raw,
    const LoadedTensor& weight,
    DoryBufferSlice w_i8_out,
    DoryBufferSlice s_w_out
) const {
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_dequant_to_row_i8");
    const uint32_t N = static_cast<uint32_t>(weight.entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(weight.entry->shape[1]);
    const DType dt = weight.entry->dtype;
    if (dt != DType::AFFINE8_G64 && dt != DType::AFFINE6_G64) {
        throw std::invalid_argument("encode_dequant_to_row_i8: requires AFFINE8_G64 or AFFINE6_G64");
    }
    const uint32_t n_chk = K >> 10u;
    DoryBuildDownTArgs args{N, K, 0u, 0u};
    [enc setComputePipelineState:as_pso(dt == DType::AFFINE8_G64 ? pso_.dequant_a8_to_row_i8 : pso_.dequant_a6_to_row_i8)];
    [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.data_offset atIndex:0];
    [enc setBuffer:as_buf(weight.mtl_buffer_raw) offset:weight.sb_offset atIndex:1];
    [enc setBuffer:as_buf(w_i8_out.buf) offset:w_i8_out.offset atIndex:2];
    [enc setBuffer:as_buf(s_w_out.buf) offset:s_w_out.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_chk + 3u) / 4u, N, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void DoryKernelDispatcher::encode_linear_i8_dynamic(
    void* mtl_encoder_raw,
    DoryBufferSlice x_i8,
    DoryBufferSlice w_i8,
    DoryBufferSlice s_a,
    DoryBufferSlice s_w,
    const DoryLinearDesc& desc
) const {
    if (desc.M == 0u) return;
    id<MTLComputeCommandEncoder> enc = require_enc(mtl_encoder_raw, "encode_linear_i8_dynamic");
    const uint32_t N = static_cast<uint32_t>(desc.weight->entry->shape[0]);
    const uint32_t K = static_cast<uint32_t>(desc.weight->entry->shape[1]);
    const DoryLinearArgs args{
        desc.M, N, K, desc.out_stride, desc.col_offset,
        desc.out_is_f32 ? 1u : 0u, static_cast<uint32_t>(desc.epilogue), 0u
    };
    id<MTLBuffer> epi_buf = as_buf(desc.epi_vec.valid() ? desc.epi_vec.buf : desc.y.buf);
    uint64_t epi_off = desc.epi_vec.valid() ? desc.epi_vec.offset : desc.y.offset;
    id<MTLBuffer> aux_buf = as_buf(desc.aux_in.valid() ? desc.aux_in.buf : desc.y.buf);
    uint64_t aux_off = desc.aux_in.valid() ? desc.aux_in.offset : desc.y.offset;

    [enc setComputePipelineState:as_pso(pso_.linear_i8_nax_dynamic)];
    [enc setBuffer:as_buf(x_i8.buf) offset:x_i8.offset atIndex:0];
    [enc setBuffer:as_buf(w_i8.buf) offset:w_i8.offset atIndex:1];
    [enc setBuffer:as_buf(s_a.buf) offset:s_a.offset atIndex:2];
    [enc setBuffer:as_buf(s_w.buf) offset:s_w.offset atIndex:3];
    [enc setBuffer:epi_buf offset:epi_off atIndex:4];
    [enc setBuffer:aux_buf offset:aux_off atIndex:5];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:6];
    [enc setBuffer:as_buf(desc.y.buf) offset:desc.y.offset atIndex:7];
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (desc.M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace hm
