#pragma once

#include "hm/mtp3.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/sampler.hpp"
#include "hm/types.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hm {

// ============================================================================
// 1. Request, Priority, Slot State, and Metrics Types
// ============================================================================

inline constexpr uint32_t kMaxBatchSlots = 32;
inline constexpr uint32_t kDefaultMaxBatchTokens = 32; // C=8 x (1 + K_mtp=3) = 32 (or C=32 for Edge0!)

enum class RequestPriority : uint8_t {
    Background = 0,  // Multi-agent / subagent / offline batch request
    Normal = 1,      // Standard API request
    Interactive = 2, // Live user streaming slot (keeps prefill chunks small so streaming never stutters)
};

enum class FinishReason : uint8_t {
    None = 0,
    Stop = 1,      // Hit stop_token_id
    Length = 2,    // Hit max_tokens or max_seq_len
    Cancelled = 3, // Cancelled via cancel_request()
    Error = 4,     // Invalid prompt or backend failure
};

enum class SlotPhase : uint8_t {
    Empty = 0,
    Prefilling = 1,
    Decoding = 2,
    Finished = 3,
};

struct RequestCompletionStats {
    uint64_t mtp_accepted = 0;
    uint64_t mtp_drafted = 0;
    double decode_tok_s = 0.0;
    uint32_t thinking_tokens_used = 0;
    bool thinking_capped = false;
};

using TokenDeltaCallback = std::function<void(int32_t token_id, bool finished, FinishReason reason)>;
using PrefixMatchCallback = std::function<void(uint32_t prefix_matched_tokens, bool hit_l1, bool hit_l2)>;
using CompletionStatsCallback = std::function<void(const RequestCompletionStats&)>;
using DecisionLogitsCallback = std::function<void(std::vector<float> candidate_logits, uint32_t cached_tokens, float label_mass)>;
using LogitMaskCallback = std::function<void(float* logits, size_t row_vocab, const int32_t* id_map)>;
using TokenAcceptedCallback = std::function<void(int32_t token_id)>;

struct InferenceRequest {
    uint64_t request_id = 0; // Auto-assigned monotonically if 0
    RequestPriority priority = RequestPriority::Normal;
    ModelProfile profile = ModelProfile::Full;
    Hash256 prefix_root_hash{}; // Optional explicit PrefixCache root hash (zero -> compute_profile_root_hash(profile))
    uint8_t exec_variant = 0;   // Execution variant (0 = default; Dory2 encodes num_loops in 1..4)
    std::vector<int32_t> prompt_ids;
    std::vector<VisionSpan> vision_spans;
    SamplingParams sampling_params{};
    // Optional thinking token budget: when > 0 and think_close_token_id >= 0:
    //   - If think_open_token_id < 0 (Qwen4/Dory2 where prompt ends with <think>),
    //     the slot starts inside thinking and forces think_close_token_id once
    //     max_thinking_tokens thinking tokens have been emitted without closing.
    //   - If think_open_token_id >= 0 (Mistral 5 where prompt ends at [/INST] and
    //     [THINK] is optional), the slot starts armed and enters thinking ONLY if
    //     generated token 0 == think_open_token_id (not counting [THINK] itself).
    uint32_t max_thinking_tokens = 0; // 0 = unlimited
    int32_t think_open_token_id = -1;
    int32_t think_close_token_id = -1;
    bool mtp_enabled = true;
    uint32_t mtp_draft_k = 3;
    bool is_turn_boundary = true;      // Anchor GDN state at end of prompt prefill / completion
    bool pin_prefix_on_commit = false; // Pin prompt prefix in L1/L2 cache (e.g. Anthropic cache_control)
    bool persist_l2 = true;            // false: keep this request's KV pages & anchors in L1 only
    // Extra prompt positions (multiples of 64) to anchor in L1, e.g. the end of a prefix shared by
    // several upcoming requests. Prefill chunks are split to land on them; invalid hints are ignored.
    std::vector<uint32_t> anchor_hints;
    // Optional Jev single-pass decision mode: runs prefill only, extracts exact FP32 logits for
    // `decision_candidate_tokens` at the final prompt token, invokes `on_decision_logits`, and stops!
    std::vector<int32_t> decision_candidate_tokens;
    DecisionLogitsCallback on_decision_logits;
    // Optional per-step logit constraint mask (Structured Outputs / tool_choice="none")
    LogitMaskCallback apply_logit_mask;
    TokenAcceptedCallback on_token_accepted;
    TokenDeltaCallback on_delta;
    PrefixMatchCallback on_admitted;
    CompletionStatsCallback on_complete;
};

// Public read-only snapshot of an active (or recently inspected) batch slot.
struct SlotSnapshot {
    uint32_t slot_id = 0;
    uint64_t request_id = 0;
    RequestPriority priority = RequestPriority::Normal;
    ModelProfile profile = ModelProfile::Full;
    uint8_t exec_variant = 0;
    SlotPhase phase = SlotPhase::Empty;

    uint32_t prompt_len = 0;
    uint32_t prefill_pos = 0;
    uint32_t seq_len = 0;
    uint32_t generated_tokens = 0;
    uint32_t prefix_matched_tokens = 0;
    bool prefix_hit_l1 = false;
    bool prefix_hit_l2 = false;
    bool mtp_enabled = true;

    std::vector<uint32_t> kv_pages;
    std::vector<int32_t> generated_ids;

    double ttft_ms = 0.0;
    double decode_tok_s = 0.0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_drafted = 0;
    FinishReason finish_reason = FinishReason::None;
};

struct SchedulerConfig {
    uint32_t max_slots = 8;                        // C in [1, 32] (default 8; Edge0 supports up to 32)
    uint32_t max_batch_tokens = kDefaultMaxBatchTokens; // M = sum(1 + K_mtp) <= 32
    uint32_t prefill_chunk = 4096;                 // Full NAX prefill chunk when no interactive decoder active
    uint32_t adaptive_tail_chunk = 1024;           // Adaptive tail / balanced prefill budget
    uint32_t interactive_prefill_chunk = 512;      // Small chunk when another slot is decoding interactively
    uint32_t decode_steps_per_prefill = 1;         // Interleave decode steps before background prefill chunk
    uint32_t max_seq_len = 1048576;                // Context window limit (up to 1M with Trellis-KV)
    bool commit_generated_pages = true;            // Commit newly completed 64-tok pages during/after decode
    uint32_t mtp_max_active_slots = 8;             // Concurrency threshold above which MTP3 drafting is disabled
    bool mtp_adaptive_k = false;                   // Adaptive MTP3 draft depth by active decoders (C<=2: K<=3, C<=4: K<=1, C>=5: K=0)
    bool mtp_same_variant_only = false;            // When true, count only Decoding peers sharing the same (profile, exec_variant)
};

struct SchedulerMetrics {
    uint32_t active_slots = 0;
    uint32_t decoding_slots = 0;
    uint32_t prefilling_slots = 0;
    uint32_t queued_requests = 0;

    uint64_t total_requests_submitted = 0;
    uint64_t total_requests_completed = 0;
    uint64_t total_requests_cancelled = 0;

    uint64_t total_prompt_tokens = 0;
    uint64_t total_gen_tokens = 0;

    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_tokens_saved = 0;

    uint64_t total_mtp_drafted = 0;
    uint64_t total_mtp_accepted = 0;
    double mtp_accept_rate = 0.0;

    double avg_decode_tok_s = 0.0;
    double avg_ttft_ms = 0.0;
};

struct StepSummary {
    bool did_work = false;
    bool ran_prefill = false;
    bool ran_decode_batch = false;
    uint32_t prefill_slot_id = 0;
    uint32_t prefill_tokens = 0;
    uint32_t decode_batch_slots = 0;
    uint32_t decode_batch_input_tokens = 0; // M = sum(1 + K_i) passed to backend
    uint32_t tokens_emitted = 0;
    uint32_t requests_completed = 0;
};

// ============================================================================
// 2. Abstract GPU/Engine Backend Interface (Pure C++20 — Decoupled from Metal)
// ============================================================================

struct PrefillChunkRequest {
    uint32_t slot_id = 0;
    uint64_t request_id = 0;
    ModelProfile profile = ModelProfile::Full;
    uint8_t exec_variant = 0;
    uint32_t past_len = 0;
    std::span<const int32_t> tokens;
    std::span<const int32_t> prompt_tokens; // Optional full prompt for dynamic shortlist tracking across PrefixCache hits
    std::span<const uint32_t> kv_page_ids;
    bool need_last_logits = false;
    bool need_last_hidden = false;
    int32_t gpu_top_k = 0;                  // When in [1, 64], extract sorted top-K (ids, raw_logits) on GPU
    float gpu_inv_temp = 0.0f;              // When > 0 and !has_penalties, extract sorted top-64 + exact exp_sum on GPU
    bool allow_compact_shortlist = false;   // True when caller supports compact Lite shortlist view + id_map (skips 248K scatter!)
    bool prepare_mtp = true;                // Maintain draft KV on every chunk, including non-final ones.
};

struct PrefillChunkOutput {
    std::vector<float> last_logits;          // [vocab_size] FP32 when need_last_logits == true
    std::vector<bf16_t> last_hidden_4s;      // Optional [8192] BF16 when need_last_hidden == true
    const float* last_logits_view = nullptr; // Optional zero-copy view into backend shared logits buffer
    const int32_t* last_id_map = nullptr;    // Optional shortlist vocab map when last_logits_view is compact Lite shortlist
    size_t last_logits_vocab = 0;            // Row vocab size of last_logits_view (0 => backend->vocab_size())
    int32_t last_argmax = -1;                // Optional GPU-computed argmax token ID (>= 0 if valid)
    std::vector<int32_t> last_topk_ids;      // Optional GPU-extracted sorted top-K orig vocab IDs
    std::vector<float> last_topk_vals;       // Optional GPU-extracted sorted top-K raw logits
    float last_exp_sum = 0.0f;               // Optional GPU-computed exact sum_i exp((x_i - max)*inv_temp)
};

struct DecodeVerifySlotInput {
    uint32_t slot_id = 0;
    ModelProfile profile = ModelProfile::Full;
    uint8_t exec_variant = 0;
    uint32_t past_len = 0;
    int32_t committed_token = 0;
    std::span<const int32_t> draft_tokens; // Length K in [0, 3]
    std::span<const uint32_t> kv_page_ids;
    int32_t gpu_top_k = 0;                  // When in [1, 64], extract sorted top-K (ids, raw_logits) on GPU
    float gpu_inv_temp = 0.0f;              // When > 0 and !has_penalties, extract sorted top-64 + exact exp_sum on GPU
    bool allow_compact_shortlist = false;   // True when caller supports compact Lite shortlist view + id_map (skips 248K scatter!)
};

struct DecodeVerifySlotOutput {
    uint32_t slot_id = 0;
    // [(1 + K) * vocab_size] FP32 target logits for [committed_token, draft_0, ..., draft_{K-1}]
    std::vector<float> target_logits;
    // Optional zero-copy view into backend shared logits buffer (preferred over target_logits if non-null)
    const float* target_logits_view = nullptr;
    size_t target_logits_count = 0;
    const int32_t* target_id_map = nullptr;   // Optional shortlist vocab map when target_logits_view is compact Lite shortlist
    size_t target_row_vocab = 0;              // Row vocab size of target_logits_view (0 => backend->vocab_size())
    // Optional GPU-computed argmax token IDs [1 + K] (used directly for unpenalized greedy verify!)
    std::vector<int32_t> target_argmax;
    // Optional GPU-extracted sorted top-K (orig vocab IDs & raw logits) for zero-CPU-scan stochastic verify!
    std::vector<int32_t> target_topk_ids;     // [(1 + K) * target_topk_stride]
    std::vector<float> target_topk_vals;      // [(1 + K) * target_topk_stride]
    std::vector<uint32_t> target_topk_counts; // [1 + K] (0 => overflow/fallback to target_logits_view)
    std::vector<float> target_exp_sums;       // Optional [1 + K] exact GPU sum_i exp((x_i - max)*inv_temp)
    uint32_t target_topk_stride = 0;
};

struct CommitVerifySlotInput {
    uint32_t slot_id = 0;
    uint32_t new_seq_len = 0;
    uint32_t num_drafted = 0;
    uint32_t num_accepted = 0;
};

struct DraftMtp3Request {
    uint32_t slot_id = 0;
    ModelProfile profile = ModelProfile::Full;
    uint8_t exec_variant = 0;
    uint32_t pos = 0;               // MTP KV position (seq_len - 1)
    int32_t committed_token = 0;
    uint32_t k = 3;
    bool need_logits = false;       // True when raw [K * vocab_size] FP32 draft logits are required
    bool return_dists = false;      // True when precomputed FilteredDistributions suffice (zero memcpy)
    const SamplingParams* sampling = nullptr;
    std::mt19937_64* rng = nullptr;
    const std::unordered_map<int32_t, int32_t>* seen_counts = nullptr;
    // Prompt & generated token IDs for dynamic shortlist / zero-cost N-gram drafting (optional, zero-copy spans)
    std::span<const int32_t> prompt_tokens;
    std::span<const int32_t> generated_tokens;
};

struct DecodeBurstInput {
    uint32_t slot_id = 0;
    ModelProfile profile = ModelProfile::Full;
    uint8_t exec_variant = 0;
    uint32_t past_len = 0;
    int32_t committed_token = 0;
    uint32_t burst_k = 4;               // Sequential M=1 steps fused into ONE Metal CB
    std::span<const uint32_t> kv_page_ids;
    SamplingParams sampling_params{};   // Penalties guaranteed inactive
    uint64_t rng_seed = 0;              // Per-burst PRNG seed drawn from slot.rng
};

struct DecodeBurstResult {
    std::vector<int32_t> emitted_tokens; // Length == burst_k (empty => fallback to decode_verify_batch)
};

class BatchStepBackend {
public:
    virtual ~BatchStepBackend() = default;

    virtual size_t vocab_size() const noexcept = 0;

    // Backends with fixed per-slot KV partitions can bound uncached requests
    // before prefill. Other backends keep the scheduler's configured limit.
    virtual uint32_t uncached_context_limit() const noexcept { return UINT32_MAX; }

    // Initialize or clear a slot's KV/GDN/PLE/MTP state on admission.
    virtual void reset_slot(uint32_t slot_id) = 0;

    // Optional hook called when a slot completes or is cancelled.
    virtual void release_slot(uint32_t slot_id) { (void)slot_id; }

    // Prefill a chunk of prompt tokens for one slot.
    virtual PrefillChunkOutput prefill_slot(const PrefillChunkRequest& req) = 0;

    // Run unified batched decode + speculative verify across C <= 8 active slots
    // with total tokens M = sum(1 + K_i) <= 32 in ONE backend dispatch.
    virtual std::vector<DecodeVerifySlotOutput> decode_verify_batch(
        std::span<const DecodeVerifySlotInput> slots
    ) = 0;

    // Optional C=1 GPU-side multi-token burst decode (eliminates per-token CB submit/wait bubble).
    // Default returns 0 -> disabled (Qwen4 and mock backends completely untouched).
    virtual uint32_t max_single_slot_burst_k() const noexcept { return 0u; }
    virtual DecodeBurstResult decode_burst_single(const DecodeBurstInput& req) {
        (void)req;
        return {};
    }

    // Notify backend of verified sequence length for `slot_id` so it commits the
    // accepted prefix [past_len .. new_seq_len) and rolls back rejected draft tokens.
    virtual void commit_slot_verify(
        uint32_t slot_id,
        uint32_t new_seq_len,
        uint32_t num_drafted,
        uint32_t num_accepted
    ) {
        (void)slot_id;
        (void)new_seq_len;
        (void)num_drafted;
        (void)num_accepted;
    }

    // Batched commit across all verified slots in a decode step (default calls commit_slot_verify in a loop).
    virtual void commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) {
        for (const auto& c : commits) {
            commit_slot_verify(c.slot_id, c.new_seq_len, c.num_drafted, c.num_accepted);
        }
    }

    // Draft up to K=3 tokens via MTP3 for `slot_id`.
    virtual MtpDraftResult draft_mtp3(const DraftMtp3Request& req) = 0;

    // Batched MTP3 drafting across multiple continuing slots in ONE call (default calls draft_mtp3 in a loop).
    virtual std::vector<MtpDraftResult> draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) {
        std::vector<MtpDraftResult> results;
        results.reserve(reqs.size());
        for (const auto& req : reqs) {
            results.push_back(draft_mtp3(req));
        }
        return results;
    }

    // Restore a PrefixCache GDN recurrent state anchor (+ KV page bindings) into `slot_id`.
    virtual bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob
    ) = 0;

    // Execution-variant-aware anchor restore (e.g. Dory2 verifies header.num_loops == exec_variant
    // BEFORE mutating live slot state). Default forwards to 4-arg restore_gdn_anchor.
    virtual bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob,
        uint8_t exec_variant
    ) {
        (void)exec_variant;
        return restore_gdn_anchor(slot_id, seq_len, kv_page_ids, anchor_blob);
    }

    // Capture a GDN recurrent state anchor blob for `slot_id` at `seq_len` (multiple of 64).
    virtual std::vector<uint8_t> capture_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len
    ) = 0;
};

// ============================================================================
// 3. Continuous Batching Scheduler (C = 1..8, MTP3, Chunked Prefill, PrefixCache)
// ============================================================================

class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(
        BatchStepBackend* backend,
        PrefixCache* prefix_cache = nullptr,
        SchedulerConfig config = {}
    );
    ~ContinuousBatchScheduler();

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    // Thread-safe request submission. Returns assigned request_id.
    uint64_t submit(InferenceRequest request);

    // Thread-safe cancellation (works for queued, prefilling, and decoding requests).
    // Returns true if the request was found and cancelled.
    bool cancel_request(uint64_t request_id);

    // Synchronously swap or detach the PrefixCache pointer (must be called only when idle).
    // Serialized under step_mu_ so in-flight steps never observe a dangling pointer.
    void set_prefix_cache(PrefixCache* prefix_cache);

    // Synchronously apply all pending cancellations and finalize every cancelled active slot
    // and queued request, releasing backend slots & KV pages cleanly before invoking terminal
    // callbacks outside all mutexes (used during shutdown after stopping the worker thread).
    void drain_cancellations();

    // Execute one scheduling tick (admission + either 1 chunked prefill or 1 unified decode+MTP3 batch).
    StepSummary step();

    // Convenience loop: run step() until all queued and active requests finish.
    uint64_t run_until_idle();

    bool has_work() const;
    SchedulerMetrics metrics() const;
    std::vector<SlotSnapshot> active_slot_snapshots() const;
    std::optional<SlotSnapshot> get_slot_snapshot(uint64_t request_id) const;
    const SchedulerConfig& config() const noexcept { return config_; }

private:
    struct PendingItem {
        uint64_t submit_seq = 0;
        InferenceRequest req;
    };

    struct Slot {
        uint32_t slot_id = 0;
        uint64_t request_id = 0;
        RequestPriority priority = RequestPriority::Normal;
        ModelProfile profile = ModelProfile::Full;
        Hash256 prefix_root_hash{};
        uint8_t exec_variant = 0;
        SlotPhase phase = SlotPhase::Empty;
        bool cancel_requested = false;
        bool delta_finished_sent = false;
        bool complete_sent = false;

        std::vector<int32_t> prompt_ids;
        std::vector<VisionSpan> vision_spans;
        std::vector<int32_t> generated_ids;
        uint32_t prefill_pos = 0;
        uint32_t seq_len = 0;

        // PrefixCache ownership:
        //   - kv_pages: committed L1 page IDs with +1 ref_count owned by this slot
        //   - uncommitted_pages: newly allocated L1 page IDs not yet committed to Radix tree
        std::vector<uint32_t> kv_pages;
        std::vector<uint32_t> uncommitted_pages;
        uint32_t committed_prefix_tokens = 0;
        bool private_kv_suffix = false;
        Hash256 last_committed_page_hash{};
        uint32_t last_anchor_seq_len = 0;

        SamplingParams sampling_params{};
        uint32_t max_thinking_tokens = 0;
        int32_t think_open_token_id = -1;
        int32_t think_close_token_id = -1;
        bool in_thinking = false;
        bool think_open_armed = false;
        uint32_t thinking_tokens_used = 0;
        bool thinking_capped = false;
        bool mtp_enabled = true;
        uint32_t mtp_draft_k = 3;
        bool is_turn_boundary = true;

        uint32_t prefix_matched_tokens = 0;
        bool prefix_hit_l1 = false;
        bool prefix_hit_l2 = false;
        TokenDeltaCallback on_delta;
        PrefixMatchCallback on_admitted;
        CompletionStatsCallback on_complete;
        bool pin_prefix_on_commit = false;
        bool persist_l2 = true;
        std::vector<uint32_t> anchor_hints;
        std::vector<int32_t> decision_candidate_tokens;
        DecisionLogitsCallback on_decision_logits;
        LogitMaskCallback apply_logit_mask;
        TokenAcceptedCallback on_token_accepted;

        // Decode / MTP3 speculative state
        int32_t pending_committed_token = -1;
        std::vector<int32_t> pending_draft_tokens;
        std::vector<float> pending_draft_logits;
        std::vector<detail::FilteredDistribution> pending_draft_dists;
        std::unordered_map<int32_t, int32_t> seen_counts;
        std::mt19937_64 rng{42};

        // Per-slot latency & acceptance telemetry
        std::chrono::steady_clock::time_point submitted_at{};
        std::chrono::steady_clock::time_point admitted_at{};
        std::chrono::steady_clock::time_point first_token_at{};
        bool has_first_token = false;
        double ttft_ms = 0.0;
        double decode_tok_s = 0.0;
        uint64_t mtp_accepted = 0;
        uint64_t mtp_drafted = 0;
        FinishReason finish_reason = FinishReason::None;

        void clear_for_reuse(uint32_t id);
        std::vector<uint32_t> all_page_ids() const;
        int32_t token_at(uint32_t idx) const;
        Hash256 effective_prefix_root() const noexcept {
            return !prefix_root_hash.is_zero()
                       ? prefix_root_hash
                       : compute_profile_root_hash(profile);
        }
    };

    struct DeferredCallback {
        TokenDeltaCallback cb;
        int32_t token_id = -1;
        bool finished = false;
        FinishReason reason = FinishReason::None;
    };

    struct DeferredAdmitCallback {
        PrefixMatchCallback cb;
        uint32_t prefix_matched_tokens = 0;
        bool hit_l1 = false;
        bool hit_l2 = false;
    };

    struct DeferredCompleteCallback {
        CompletionStatsCallback cb;
        RequestCompletionStats stats{};
    };

    struct DeferredDecisionCallback {
        DecisionLogitsCallback cb;
        std::vector<float> logits;
        uint32_t cached_tokens = 0;
        float label_mass = -1.0f;
    };

    static bool is_stop_token(const SamplingParams& p, int32_t tok) noexcept;
    static void update_snapshot_incremental(SlotSnapshot& dst, const Slot& s);
    uint32_t effective_mtp_draft_k(uint32_t slot_draft_k, uint32_t active_decoders) const noexcept;

    void apply_pending_cancels_locked();
    void publish_state_locked();
    void admit_pending_locked(StepSummary& summary,
                              std::vector<DeferredCallback>& callbacks,
                              std::vector<DeferredAdmitCallback>& admit_callbacks,
                              std::vector<DeferredCompleteCallback>& complete_callbacks);
    bool ensure_slot_pages(Slot& slot, uint32_t target_seq_len);
    void commit_completed_pages_and_anchors(Slot& slot, bool at_turn_boundary);
    uint32_t compute_prefill_chunk_len(const Slot& slot, bool has_interactive_decoder, bool has_any_decoder) const;
    void finalize_slot_locked(Slot& slot, FinishReason reason, bool emit_terminal_callback,
                              std::vector<DeferredCallback>& callbacks,
                              std::vector<DeferredCompleteCallback>& complete_callbacks);
    void run_prefill_step(uint32_t slot_id, bool has_interactive_decoder, bool has_any_decoder,
                          StepSummary& summary, std::vector<DeferredCallback>& callbacks,
                          std::vector<DeferredCompleteCallback>& complete_callbacks,
                          std::vector<DeferredDecisionCallback>& decision_callbacks);
    void run_decode_batch_step(const std::vector<uint32_t>& batch_slot_ids,
                               bool allow_burst,
                               StepSummary& summary, std::vector<DeferredCallback>& callbacks,
                               std::vector<DeferredCompleteCallback>& complete_callbacks);

    BatchStepBackend* backend_ = nullptr;
    PrefixCache* prefix_cache_ = nullptr;
    SchedulerConfig config_{};

    // Strict lock ordering: step_mu_ -> ctrl_mu_.
    // step_mu_ serializes GPU step() execution and idle synchronous teardown.
    // ctrl_mu_ is held ONLY for microseconds (never during backend GPU work!),
    // preventing HTTP/metrics/submit/cancel threads from ever starving behind GPU steps.
    mutable std::mutex step_mu_;
    mutable std::mutex ctrl_mu_;
    uint64_t next_request_id_ = 1;
    uint64_t next_submit_seq_ = 1;
    uint32_t decode_rr_cursor_ = 0;
    uint32_t prefill_rr_cursor_ = 0;
    uint32_t consecutive_decode_steps_ = 0;

    std::vector<PendingItem> pending_queue_;
    std::unordered_set<uint64_t> active_request_ids_;
    std::unordered_set<uint64_t> pending_cancels_;
    std::vector<Slot> slots_;

    // Lock-free-friendly published control-plane snapshots (protected by ctrl_mu_)
    SchedulerMetrics published_metrics_{};
    std::vector<SlotSnapshot> published_slots_;
    bool published_has_work_ = false;

    // Cumulative scheduler metrics (owned by step_mu_, mirrored to published_metrics_)
    uint64_t total_requests_submitted_ = 0; // protected by ctrl_mu_
    uint64_t total_queued_cancelled_ = 0;   // protected by ctrl_mu_
    uint64_t total_requests_completed_ = 0;
    std::atomic<uint64_t> total_requests_cancelled_{0};
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_gen_tokens_ = 0;
    uint64_t prefix_cache_hits_ = 0;
    uint64_t prefix_cache_tokens_saved_ = 0;
    uint64_t total_mtp_drafted_ = 0;
    uint64_t total_mtp_accepted_ = 0;
    double sum_completed_decode_tok_s_ = 0.0;
    uint64_t count_completed_decode_rates_ = 0;
    double sum_ttft_ms_ = 0.0;
    uint64_t count_ttft_samples_ = 0;
};

} // namespace hm
