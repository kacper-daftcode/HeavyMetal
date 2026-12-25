#pragma once

#include "hm/bailing_tokenizer.hpp"
#include "hm/dory_kernels.hpp"
#include "hm/engine.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/mtp3.hpp"
#include "hm/sampler.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm {

// ============================================================================
// HeavyMetal Engine 7 — NVIDIA Dory 2.0 4B (`Dory2ForCausalLM`) Runtime
// ============================================================================

enum class Dory2KvMode : uint8_t {
    PerLoop  = 0, // Independent KV planes per recurrent loop (3 + 3 * max_loops planes)
    LastLoop = 1, // Shared recurrent KV planes overwritten each loop (always 6 planes)
};

inline std::string_view dory2_kv_mode_name(Dory2KvMode m) noexcept {
    return (m == Dory2KvMode::LastLoop) ? "last_loop" : "per_loop";
}

inline bool parse_dory2_kv_mode(std::string_view s, Dory2KvMode& out) noexcept {
    if (s == "per_loop" || s == "per-loop") {
        out = Dory2KvMode::PerLoop;
        return true;
    }
    if (s == "last_loop" || s == "last-loop") {
        out = Dory2KvMode::LastLoop;
        return true;
    }
    return false;
}

inline std::string_view dory_kv_quant_name(DoryKvQuant q) noexcept {
    return (q == DoryKvQuant::Q8_0_G64) ? "q8_0_g64" : "bf16";
}

inline bool parse_dory_kv_quant(std::string_view s, DoryKvQuant& out) noexcept {
    if (s == "bf16" || s == "BF16") {
        out = DoryKvQuant::BF16;
        return true;
    }
    if (s == "q8_0" || s == "q8_0_g64" || s == "Q8_0" || s == "Q8_0_G64") {
        out = DoryKvQuant::Q8_0_G64;
        return true;
    }
    return false;
}

// Runtime configuration for Dory2Engine.
struct Dory2EngineConfig {
    std::filesystem::path model_dir;
    std::filesystem::path metallib_path; // empty -> default build / embedded metallib

    uint32_t max_loops = 4;              // 1..4 allocated recurrent loop capacity
    uint32_t default_num_loops = 2;      // 1..max_loops (NVIDIA default = 2)
    Dory2KvMode kv_mode = Dory2KvMode::PerLoop;
    DoryKvQuant kv_quant = DoryKvQuant::BF16;

    uint32_t max_seq = 32768;            // up to 262144 -> ceil(max_seq / 64) pages per slot
    uint32_t max_slots = 1;              // 1..16 concurrent sequence slots
    uint32_t kv_pool_pages = 0;          // 0 -> auto max_slots * ceil(max_seq / 64)
    uint32_t prefill_chunk = 2048;       // max tokens per single-CB prefill chunk
    bool use_wy_prefill = true;          // true = WY-NAX for M>=16; false = FP32 sequential oracle
    bool load_tokenizer = true;

    // Wave 4 performance features (backward-compatible appended fields with defaults)
    bool enable_sparse_mlp_down = true;  // Lossless transposed BF16 zero-atomic ReLU^2-sparse MLP down_proj (M<=4)
    bool enable_int8_prefill = false;    // Default false = Lossless Dynamic BF16 NAX; true = Per-Group-64 INT8 NAX prefill
    bool enable_loop_draft = false;      // Exact independent-cache K_draft=1 -> K_target self-speculation (per_loop only)
    uint32_t loop_draft_k = 3;           // Speculative draft length gamma in [1..4]
    uint32_t draft_kv_pool_pages = 0;    // 0 -> standalone kv_pool_pages; >0 -> strict private draft KV pool (target fallback forbidden)
};

// Exact binary header for serialized per-slot GDP recurrent state anchors (v2 with full provenance).
struct Dory2GdpAnchorHeader {
    uint32_t magic;             // 'D2GA' = 0x41473244u
    uint32_t version;           // 2
    uint8_t num_loops;          // 0 (empty slot) or 1..4
    uint8_t kv_mode;            // 0 = PerLoop, 1 = LastLoop
    uint16_t num_gdp_slots;     // 0 (if num_loops==0) or 12 + 11 * num_loops
    uint32_t seq_len;
    uint64_t payload_bytes;     // exact payload bytes following this header
    uint8_t kv_quant;           // 0 = BF16, 1 = Q8_0_G64
    uint8_t reserved0;          // 0
    uint16_t page_size;         // kDoryKvPageTokens (64)
    uint32_t reserved1;         // 0
    uint8_t content_blake3[32]; // raw 32-byte BLAKE3 provenance digest (64 hex chars in manifest)
};
static_assert(sizeof(Dory2GdpAnchorHeader) == 64);
inline constexpr uint32_t kDory2GdpAnchorMagic = 0x41473244u;
inline constexpr uint32_t kDory2GdpAnchorVersion = 2u;

// Transactional snapshot of one slot's full recurrent & logical KV state.
struct Dory2SlotSnapshot {
    uint32_t slot_id = 0;
    uint32_t seq_len = 0;
    uint32_t active_num_loops = 0;
    Dory2KvMode kv_mode = Dory2KvMode::PerLoop;
    std::vector<uint32_t> page_table;
    std::vector<uint8_t> gdp_anchor;
    uint64_t pool_generation = 0;
    DoryKvQuant kv_quant = DoryKvQuant::BF16;
    uint64_t engine_instance_id = 0;
    uint64_t slot_epoch = 0;
    uint64_t snapshot_write_seq = 0;
    std::vector<uint64_t> page_epochs;
    // Active standalone loop_draft state preserved transactionally across rollback (P0.3)
    bool has_draft_state = false;
    uint32_t draft_seq_len = 0;
    bool draft_catchup_pending = false;
    int32_t draft_catchup_tok = 0;
    std::vector<uint8_t> draft_gdp_state;
    uint64_t draft_epoch = 0;
    bool has_private_draft_page_table = false;
    std::vector<uint32_t> draft_page_table;
    std::vector<uint64_t> draft_page_epochs;
};

// Optional debug / parity inspection hooks invoked with FP32 host copies after GPU sync.
struct Dory2ParityHooks {
    bool enabled = false;
    bool capture_layer_internals = false; // also capture post_film, post_adapter, post_vkqz, post_ab, post_gdp_gnorm, post_mlp_up_relu2
    std::vector<uint32_t> layer_filter;   // empty -> capture all layers
    std::function<void(const std::string& tag, const float* data_f32, uint32_t rows, uint32_t cols)> on_tensor;
};

// Per-slot token input for multi-slot homogeneous M=1 decode batching.
struct Dory2BatchSlotInput {
    uint32_t slot_id = 0;
    int32_t token_id = 0;
};

// Result of one independent-cache self-speculative loop_draft cycle (K_draft=1 -> K_target>=2).
struct Dory2SpeculateStepResult {
    std::vector<int32_t> tokens; // 1 .. (draft_k + 1) committed tokens (excluding EOS if stop_on_eos)
    uint32_t num_drafted = 0;    // gamma proposed draft tokens
    uint32_t num_accepted = 0;   // accepted draft tokens in [0..gamma]
    bool hit_eos = false;        // true if EOS/stop token encountered during this cycle
};

// Per-slot commit descriptor for single-CB batched GPU-DMA speculative state commit.
struct Dory2SpecCommitItem {
    uint32_t slot_id = 0;
    uint32_t target_num_loops = 0;
    uint32_t accepted = 0;
    uint32_t gamma = 0;
    int32_t last_draft_tok = 0;
    uint32_t base_seq = 0;
};

// ============================================================================
// Dory2Engine — Native Apple M5 Max Metal 4.1 Engine 7 Runtime
//   - Loads any validated `dory2` HMQ checkpoint (`bf16`, `8b`, `6b8b`, `6b8b_v6`, `4b`)
//   - Supports BOTH fused `vkqz_proj` AND split `v_proj` + `kqz_proj` (`6b8b_v6`)
//   - Direct zero-copy binding of precomputed packed BF16 loop LUTs from `weights.hmq`
//   - Exact 52-physical <-> virtual mapping (23..56 GDP slots, 6..15 GQA KV planes)
//   - Strictly race-free ping-pong GDP conv buffers (conv[0] <-> conv[1])
//   - Single concurrent Metal command buffer per forward pass (zero per-layer CPU sync!)
//   - Single-slot GPU-resident greedy decode burst (`decode_burst_greedy`)
//   - Multi-slot state, transactional snapshot/rollback & exact GDP anchor serialization
// ============================================================================
class Dory2Engine {
public:
    Dory2Engine();
    ~Dory2Engine();

    Dory2Engine(const Dory2Engine&) = delete;
    Dory2Engine& operator=(const Dory2Engine&) = delete;

    // Load HMQ checkpoint, bind weights & precomputed BF16 LUTs, allocate KV & GDP state pools.
    void load(const Dory2EngineConfig& cfg);
    void init(const Dory2EngineConfig& cfg) { load(cfg); }

    // One-time 1-token warmup to wire GPU page tables & warm PSOs; resets slot 0 cleanly afterward.
    void warmup(uint32_t num_loops = 0);

    // Runtime configuration & geometry accessors
    const Dory2EngineConfig& config() const noexcept;
    uint32_t num_gdp_slots() const noexcept;     // 12 + 11 * max_loops
    uint32_t num_kv_planes() const noexcept;     // PerLoop ? (3 + 3 * max_loops) : 6
    uint32_t kv_pages_per_slot() const noexcept; // ceil(max_seq / 64)
    uint32_t kv_pool_pages() const noexcept;
    uint32_t draft_kv_pool_pages() const noexcept;
    uint64_t kv_page_bytes() const noexcept;
    uint64_t pool_generation() const noexcept;
    uint64_t engine_instance_id() const noexcept;

    // KV-page storage & ownership interface for prefix cache / L2 storage
    size_t kv_page_byte_size() const;
    bool read_kv_page_bytes(uint32_t page_id, void* dst, size_t dst_bytes) const;
    bool write_kv_page_bytes(uint32_t page_id, const void* src, size_t src_bytes);
    void clear_slot_page_table(uint32_t slot_id);
    void replace_slot_page(uint32_t slot_id, size_t logical_page_idx, uint32_t new_page_id);
    void zero_inactive_kv_planes(uint32_t page_id, uint32_t active_num_loops);

    // Private per-slot Draft KV page table & isolated Draft reset
    void set_slot_draft_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages);
    void clear_slot_draft_page_table(uint32_t slot_id);
    void reset_slot_draft(uint32_t slot_id);

    // Switch KV mode (cleanly invalidates & resets all slots if mode changes).
    void set_kv_mode(Dory2KvMode mode);
    void set_use_wy_prefill(bool enable) noexcept;
    void set_sparse_mlp_down(bool enable);
    void set_int8_prefill(bool enable) noexcept;
    void set_loop_draft(bool enable, uint32_t draft_k = 3);

    // Per-slot state & page table management
    void reset_slot(uint32_t slot_id = 0);
    void reset_all_slots();
    uint32_t slot_seq_len(uint32_t slot_id = 0) const;
    uint32_t slot_draft_seq_len(uint32_t slot_id = 0) const;
    uint32_t slot_active_num_loops(uint32_t slot_id = 0) const;

    // Set slot's active loop budget (1..max_loops).
    // Changing num_loops on a slot with seq_len > 0 cleanly resets/invalidates state!
    void set_slot_num_loops(uint32_t slot_id, uint32_t num_loops);

    void set_slot_page_table(uint32_t slot_id, const std::vector<uint32_t>& pages);
    const std::vector<uint32_t>& slot_page_table(uint32_t slot_id = 0) const;

    // Exact GDP anchor serialization & transactional slot snapshot/rollback
    std::vector<uint8_t> capture_gdp_anchor(uint32_t slot_id = 0) const;
    void restore_gdp_anchor(uint32_t slot_id, std::span<const uint8_t> blob);
    // Atomic transactional restore: validates BOTH anchor provenance AND candidate page table
    // (including cross-slot writable non-aliasing against hdr.seq_len) BEFORE mutating any state!
    void restore_gdp_anchor_with_page_table(
        uint32_t slot_id,
        std::span<const uint8_t> blob,
        const std::vector<uint32_t>& pages
    );

    Dory2SlotSnapshot snapshot_slot_state(uint32_t slot_id = 0) const;
    void rollback_slot_state(uint32_t slot_id, const Dory2SlotSnapshot& snap);

    // Run single-slot forward pass on `token_ids` [M] in a single concurrent command buffer
    // per chunk (zero per-layer CPU sync), advancing slot seq_len by M after completion.
    //   num_loops == 0 -> uses slot's active_num_loops (or default_num_loops if unset).
    //   Changing num_loops on a populated slot automatically invalidates/resets slot state.
    void forward(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last = nullptr,
        float* out_logits_all = nullptr,
        int32_t* out_argmax_last = nullptr,
        uint32_t num_loops = 0,
        uint32_t slot_id = 0,
        const Dory2ParityHooks* parity_hooks = nullptr
    );

    // Homogeneous multi-slot M=1 decode step in a single concurrent command buffer.
    void decode_batch_m1(
        std::span<const Dory2BatchSlotInput> inputs,
        uint32_t num_loops,
        int32_t* out_argmax_ids,
        float* out_logits_all = nullptr
    );

    // Single-slot GPU-resident greedy decode burst:
    //   Encodes `burst_len` consecutive M=1 decode steps in ONE Metal command buffer
    //   (feeding each step's GPU argmax_id directly into the next step's dory_embed_bf16
    //   with zero CPU round-trips between tokens).
    //   If `stop_on_eos == true`, checks Dory2 EOS {2, 11} + `extra_stop_ids` after burst
    //   completion and returns the number of non-EOS tokens written to `out_tokens`.
    //   If `stop_on_eos == false`, writes all `burst_len` argmax tokens and returns `burst_len`.
    uint32_t decode_burst_greedy(
        int32_t first_token,
        uint32_t burst_len,
        int32_t* out_tokens,
        uint32_t num_loops = 0,
        uint32_t slot_id = 0,
        bool stop_on_eos = false,
        std::span<const int32_t> extra_stop_ids = {}
    );

    // Exact independent-cache self-speculative loop_draft (per_loop mode ONLY, K_draft=1 -> K_target>=2):
    // Prefills BOTH target (target_num_loops) and independent K_draft=1 draft caches identically.
    void prefill_for_speculation(
        const int32_t* token_ids,
        uint32_t M,
        uint32_t target_num_loops,
        float* out_logits_last = nullptr,
        int32_t* out_argmax_last = nullptr,
        uint32_t slot_id = 0
    );

    // Greedy self-speculative cycle: drafts `draft_k` tokens at K_draft=1, verifies [pending, d_1..d_k]
    // in ONE batched K_target pass, commits exact target & draft states, returns 1..draft_k+1 tokens.
    Dory2SpeculateStepResult speculate_step_greedy(
        int32_t pending_token,
        uint32_t target_num_loops,
        uint32_t draft_k = 3,
        uint32_t slot_id = 0,
        bool stop_on_eos = false,
        std::span<const int32_t> extra_stop_ids = {}
    );

    // Exact distribution-preserving sampled self-speculative cycle (rejection + residual sampling).
    Dory2SpeculateStepResult speculate_step_sampled(
        int32_t pending_token,
        uint32_t target_num_loops,
        const SamplingParams& params,
        std::mt19937_64& rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr,
        uint32_t draft_k = 3,
        uint32_t slot_id = 0,
        bool stop_on_eos = false
    );

    // Multi-slot server speculative primitives (per-slot GPU ring buffers, single-CB batch commit).
    void prefill_draft_headless(const int32_t* token_ids, uint32_t M, uint32_t slot_id);
    void draft_rollout_greedy(
        uint32_t slot_id,
        int32_t committed_token,
        uint32_t gamma,
        int32_t* out_draft_tokens
    );
    void draft_rollout_sampled(
        uint32_t slot_id,
        int32_t committed_token,
        uint32_t gamma,
        const SamplingParams& params,
        std::mt19937_64& rng,
        const std::unordered_map<int32_t, int32_t>* seen_counts,
        std::vector<int32_t>& out_draft_tokens,
        std::vector<detail::FilteredDistribution>& out_draft_dists
    );
    void verify_draft_target(
        uint32_t slot_id,
        const int32_t* seq_tokens,
        uint32_t M_verify,
        uint32_t target_num_loops,
        float* out_logits_all,
        int32_t* out_argmax_all
    );
    void commit_spec_verify_batch(std::span<const Dory2SpecCommitItem> items);

    // High-level generation (greedy uses decode_burst_greedy with `burst_len`; sampled uses Sampler).
    GenerateStats generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_generated_ids,
        uint32_t num_loops = 0,
        uint32_t burst_len = 8,
        uint32_t slot_id = 0,
        const std::function<void(int32_t, std::string_view)>& on_token = nullptr
    );

    // Parity inspection dump: runs exact `tokens` in prefill (seq_decode=false, prefill_len=0),
    // token-by-token sequential decode (seq_decode=true), or mixed prefill(prefill_len) +
    // sequential decode(T - prefill_len) when `prefill_len > 0`, writing raw FP32 `.bin`
    // tensors + `manifest.json` to `dump_dir` for comparison against `dory2_pytorch_ref.py`.
    void dump_intermediates(
        const std::vector<int32_t>& tokens,
        uint32_t num_loops,
        const std::filesystem::path& dump_dir,
        bool seq_decode = false,
        bool capture_layer_internals = false,
        uint32_t slot_id = 0,
        uint32_t prefill_len = 0
    );

    // Subsystem accessors
    const Dory2Tokenizer& tokenizer() const noexcept;
    bool has_tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const Dory2Config& dory2_config() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    const DoryKernelDispatcher& kernel_dispatcher() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
