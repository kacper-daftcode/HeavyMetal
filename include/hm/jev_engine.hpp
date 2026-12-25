#pragma once

#include "hm/blake3.hpp"
#include "hm/json.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hm {

// ============================================================================
// Constants & Limits
// ============================================================================

inline constexpr size_t kJevMinOptions = 2;
inline constexpr size_t kJevMaxOptions = 16;
inline constexpr size_t kJevMaxDecisions = 32;
inline constexpr size_t kJevMaxImages = 32;
inline constexpr size_t kJevDefaultPriorCacheCapacity = 1024;

// ============================================================================
// Request Schema (POST /v1/decide)
// ============================================================================

enum class JevDecisionType : uint8_t {
    Noul = 0,   // Boolean true/false decision
    Choice = 1, // Discrete 2..16-way categorical choice
    Rating = 2, // Integer scale (min..max, 2..16 levels) with continuous expected value
};

enum class JevCalibrationMode : uint8_t {
    None = 0,    // Raw temperature-scaled softmax over candidate option logits
    Prior = 1,   // PMI contextual prior debiasing: z - alpha * z_prior (with LRU prior cache)
    Permute = 2, // 2-way forward + reversed option-order averaging to cancel positional bias
};

std::string_view jev_decision_type_name(JevDecisionType type) noexcept;
std::string_view jev_calibration_mode_name(JevCalibrationMode mode) noexcept;

// Generate a unique Jev decision request ID ("dec-<16 hex chars>").
std::string generate_jev_request_id();

// Single-token ASCII option label for Choice option index in [0, 15]:
// "A".."P" for indices 0..15 (avoids markdown numbered-list "1." bias).
// Guaranteed to encode as a single token in both Qwen4 tiktoken and Edge0/Bailing BPE.
// Throws std::out_of_range if index >= kJevMaxOptions.
std::string jev_option_label(size_t index);

struct JevDecisionSpec {
    std::string id;
    JevDecisionType type = JevDecisionType::Choice;
    std::string question;
    std::vector<std::string> options; // Choice: 2..16; Noul: {"true","false"}; Rating: min..max
    int rating_min = 1;
    int rating_max = 5;
};

struct JevScoreOptions {
    std::string priority = "interactive"; // "interactive" | "normal" | "background"
    bool persist_cache = false;           // Ephemeral /v1/decide defaults to false (no 61.6MB GDN L2 churn)
    bool no_wake = false;                 // Never wake unloaded model (returns HTTP 503 model_sleeping)
    bool no_touch_idle = false;           // Do not reset idle unload timer (background piggyback)
    std::function<bool()> poll_disconnected; // Optional non-blocking socket liveness & deadline probe
    std::optional<uint32_t> num_loops;    // Optional Dory2 recurrent loop count override [1..4]
};

struct JevDecisionRequest {
    std::string request_id; // "dec-<hex>"
    std::string model = "auto";
    std::string policy;                // Optional shared decision rubric/instructions (100% prefix-cached)
    std::string context;               // Shared text state / message / tool-call / notification
    std::vector<std::string> images;   // Optional data URIs / image URLs (Multimodal Vision Jev)
    JevCalibrationMode calibrate = JevCalibrationMode::Permute;
    float temperature = 1.0f;
    float prior_alpha = 0.5f;          // Weight for PMI prior subtraction: z - alpha * z_prior
    float escalate_below = 0.0f;       // In (0, 1): decisions with confidence < escalate_below escalate S1 -> S2
    std::string escalate_model;        // Optional explicit S2 model override; empty = auto escalate
    std::vector<JevDecisionSpec> decisions; // 1..32 decisions sharing `context` + `images`
    bool allow_local_file_images = false;
    std::string priority = "interactive";   // "interactive" | "normal" | "background"
    bool persist_cache = false;             // Default false: avoid committing ephemeral GDN anchors to L2 NVMe
    bool no_wake = false;                   // If true, fail fast with HTTP 503 when target model is unloaded
    bool no_touch_idle = false;             // If true, do not extend model idle timer
    std::optional<uint32_t> num_loops;      // Optional Dory2 recurrent loop count override [1..4]
};

// Parse and strictly validate a POST /v1/decide JSON request body.
// Throws std::invalid_argument with a clear HTTP 400 message on any invalid input.
JevDecisionRequest parse_jev_decision_request(
    const JsonValue& body,
    const std::string& default_model = "auto",
    bool allow_local_files = false
);

// ============================================================================
// Shared-Prefix Prompt & Option-Token Builder
// ============================================================================

// Split prompt representation enabling 100% L1 PrefixCache + GDN/KDA anchor reuse
// across all decisions in a batch (and across forward/reversed permutations):
//   - `context_prefix` is byte-identical for every decision in the same request.
//   - `question_suffix` is compact (~20-60 tokens) and ends on a clean newline boundary
//     so the very next predicted token is one of `option_labels`.
//   - `perm_to_orig[i]` maps presented slot `i` (labeled `option_labels[i]`) back to
//     original option index in `dec.options`.
struct JevPromptParts {
    std::string context_prefix;
    std::string question_suffix;
    std::vector<std::string> option_labels;
    std::vector<size_t> perm_to_orig;
};

// Build the shared context prefix (ends on a clean "\n\n" boundary to prevent cross-boundary BPE merges).
// Empty `context` renders an explicit "(none)" placeholder. Optional `policy` is prepended inside the
// shared prefix so custom decision rubrics reuse L1/L2 PrefixCache across all decisions.
std::string build_jev_context_prefix(std::string_view context, std::string_view policy = {});

// Build shared context prefix + compact per-decision suffix + single-token option labels.
// When `reversed_order == true`, options are presented in reversed order and `perm_to_orig`
// maps each presented slot back to the original option index.
JevPromptParts build_jev_prompt_parts(
    const JevDecisionRequest& req,
    const JevDecisionSpec& dec,
    bool reversed_order = false
);

// Build the content-free prior prompt (`context_prefix` with empty context placeholder)
// used for PMI contextual calibration (`JevCalibrationMode::Prior`).
JevPromptParts build_jev_prior_prompt_parts(
    const JevDecisionSpec& dec,
    bool reversed_order = false,
    std::string_view policy = {}
);

// Compute a deterministic, collision-resistant BLAKE3-256 cache key for a decision's prior logits.
// Depends on `(model_id, policy, dec.type, dec.question, dec.options, rating_min, rating_max, reversed_order, num_loops)`
// and intentionally omits `dec.id` so identical questions share cached priors across requests.
Hash256 compute_prior_cache_key(
    std::string_view model_id,
    const JevDecisionSpec& dec,
    bool reversed_order = false,
    std::string_view policy = {},
    std::optional<uint32_t> num_loops = std::nullopt
);

// ============================================================================
// Response Schema & Serialization
// ============================================================================

struct JevDecisionResult {
    std::string id;
    JevDecisionType type = JevDecisionType::Choice;
    JsonValue value;                                   // bool (Noul), string (Choice), int64_t (Rating)
    double confidence = 0.0;                           // max probability in [0, 1]
    double entropy = 0.0;                              // normalized Shannon entropy H(p)/log(K) in [0, 1]
    std::optional<double> expected;                    // Rating only: sum_k rating_k * p_k
    std::optional<double> label_mass;                  // Fraction of full-vocab softmax mass on valid option tokens
    std::vector<std::pair<std::string, double>> probs; // Calibrated probability per option in original order
    bool escalated = false;
};

struct JevDecisionResponse {
    std::string request_id;
    std::string model_used;
    std::string escalated_model; // Populated only when `any_escalated == true`
    bool any_escalated = false;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    double elapsed_ms = 0.0;
    std::vector<JevDecisionResult> results;
};

// Serialize a JevDecisionResponse to clean JSON following OpenAI/Jev conventions.
JsonValue serialize_jev_response(const JevDecisionResponse& resp);

// ============================================================================
// Mathematical Calibration, Probability & Entropy Engine
// ============================================================================

// Numerically stable log-sum-exp softmax with optional PMI prior subtraction:
//   adj_i = (logits_i - alpha * prior_logits_i) / temperature
// Throws std::invalid_argument on mismatched sizes, non-finite inputs, or temperature <= 0.
std::vector<double> calibrated_softmax(
    const std::vector<float>& logits,
    const std::vector<float>* prior_logits = nullptr,
    float alpha = 1.0f,
    float temperature = 1.0f
);

// Normalized Shannon entropy H(p) / log(K) clamped to [0, 1].
// Returns 0.0 for K <= 1 or degenerate one-hot distributions; 1.0 for uniform distributions.
double normalized_entropy(const std::vector<double>& probs) noexcept;

// Stateless mathematical evaluator grouping calibration, entropy, and typed decision projection.
class JevLogitEvaluator {
public:
    static std::vector<double> calibrated_softmax(
        const std::vector<float>& logits,
        const std::vector<float>* prior_logits = nullptr,
        float alpha = 1.0f,
        float temperature = 1.0f
    );

    static double normalized_entropy(const std::vector<double>& probs) noexcept;

    // Project calibrated probabilities onto a typed JevDecisionResult (value, confidence,
    // normalized entropy, and continuous Rating expectation).
    static JevDecisionResult build_decision_result(
        const JevDecisionSpec& spec,
        const std::vector<double>& probs,
        bool escalated = false
    );
};

// ============================================================================
// Thread-Safe Bounded LRU Prior Cache
// ============================================================================

class JevPriorCache {
public:
    struct Stats {
        size_t size = 0;
        size_t capacity = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
    };

    explicit JevPriorCache(size_t max_entries = kJevDefaultPriorCacheCapacity);

    std::optional<std::vector<float>> get(const Hash256& key);
    void put(const Hash256& key, std::vector<float> prior_logits);
    void clear(bool reset_stats = false);

    size_t size() const;
    size_t capacity() const noexcept { return max_entries_; }
    uint64_t hits() const;
    uint64_t misses() const;
    Stats stats() const;

private:
    using Entry = std::pair<Hash256, std::vector<float>>;
    using LruList = std::list<Entry>;

    size_t max_entries_;
    mutable std::mutex mu_;
    LruList lru_;
    std::unordered_map<Hash256, LruList::iterator> index_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// ============================================================================
// Backend Scoring Abstraction & System-1 -> System-2 Cascade Runner
// ============================================================================

struct JevScoreOutput {
    std::vector<float> candidate_logits; // Logits aligned 1:1 with `candidate_labels`
    uint32_t cached_tokens = 0;          // KV/prefix-cache tokens reused on this forward pass
    float label_mass = -1.0f;            // Optional fraction of full-vocab softmax mass on candidate tokens (<0 = N/A)
    uint32_t prompt_tokens = 0;          // Prompt tokens processed on this forward pass
};

using JevScoreFn = std::function<JevScoreOutput(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels
)>;

// Live usage counters, updated after every completed scoring pass. They stay valid when
// evaluation throws, so callers can report partial usage on errors, disconnects and timeouts.
struct JevProgressStats {
    std::atomic<uint64_t> prompt_tokens{0};
    std::atomic<uint64_t> cached_tokens{0};
    std::atomic<uint64_t> completed_passes{0};
};

// Helper for HTTP layer: resolve primary (System 1) and escalation (System 2) model IDs
// from request fields and the server's registered model IDs.
struct JevModelPair {
    std::string primary;
    std::string escalate;
};

JevModelPair resolve_jev_models(
    const JevDecisionRequest& req,
    const std::vector<std::string>& available_models,
    const std::string& default_model
);

// Execute a batch of decisions with Zero Weight Duplication and Single-Pass Logit Extraction:
//   - Applies chosen calibration mode (`None`, `Prior` with automatic `JevPriorCache`
//     lookup/populate, or `Permute` averaging forward + reversed order).
//   - Preserves shared-prefix locality by resolving missing priors before back-to-back
//     contextual passes on `primary_model`.
//   - When `req.escalate_below > 0` and `!escalate_model.empty() && escalate_model != primary_model`,
//     re-evaluates ONLY decisions whose primary `confidence < req.escalate_below` on
//     `escalate_model` and marks them `escalated = true`.
//   - With `parallel_scoring`, up to 2 passes run concurrently after the first one. If any pass
//     fails, the others stop before their next pass and the original error is rethrown.
JevDecisionResponse evaluate_jev_request(
    const JevDecisionRequest& req,
    const std::string& primary_model,
    const std::string& escalate_model,
    JevPriorCache& prior_cache,
    const JevScoreFn& score_fn,
    bool parallel_scoring = false,
    const std::function<bool()>& is_cancelled = {},
    JevProgressStats* progress = nullptr
);

// Stateful runner owning a persistent thread-safe JevPriorCache across requests.
class JevRunner {
public:
    explicit JevRunner(size_t prior_cache_entries = kJevDefaultPriorCacheCapacity);

    JevDecisionResponse run(
        const JevDecisionRequest& req,
        const std::string& primary_model,
        const std::string& escalate_model,
        const JevScoreFn& score_fn,
        bool parallel_scoring = false,
        const std::function<bool()>& is_cancelled = {},
        JevProgressStats* progress = nullptr
    );

    JevPriorCache& prior_cache() noexcept { return prior_cache_; }
    const JevPriorCache& prior_cache() const noexcept { return prior_cache_; }

private:
    JevPriorCache prior_cache_;
};

} // namespace hm
