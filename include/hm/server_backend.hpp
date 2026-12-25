#pragma once

#include "hm/http_server.hpp"
#include "hm/logging.hpp"
#include "hm/mtp3.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/scheduler.hpp"
#include "hm/trellis_kv.hpp"
#include "hm/vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hm {

// Thread-safe local wall-clock timestamp formatted as "HH:MM:SS.mmm" for server logs.
inline const char* format_log_timestamp(char (&buf)[16]) noexcept {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms_since_epoch = duration_cast<milliseconds>(now.time_since_epoch()).count();
    int ms = static_cast<int>(ms_since_epoch % 1000);
    if (ms < 0) ms += 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_local{};
    ::localtime_r(&tt, &tm_local);
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d",
                  tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec, ms);
    return buf;
}

namespace detail {

// snprintf into a std::string of the required size, for hm::Logger messages.
__attribute__((format(printf, 1, 2)))
inline std::string format_log_message(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list measure;
    va_copy(measure, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, measure);
    va_end(measure);
    std::string out;
    if (n > 0) {
        out.resize(static_cast<size_t>(n));
        std::vsnprintf(out.data(), out.size() + 1, fmt, args);
    }
    va_end(args);
    return out;
}

// Logs an error that can recur on every scheduler step at most once per interval while its text
// stays the same, and reports how many copies were dropped. Not thread-safe.
class RepeatedErrorLog {
public:
    explicit RepeatedErrorLog(std::string component) : component_(std::move(component)) {}

    void report(const std::string& message) {
        const auto now = std::chrono::steady_clock::now();
        if (logged_any_ && message == last_message_) {
            if (now - last_logged_ < kInterval) {
                ++suppressed_;
                return;
            }
            log_error(component_, message + " (repeated " + std::to_string(suppressed_ + 1) + " times)");
        } else {
            if (suppressed_ > 0) {
                log_error(component_, "Previous error repeated " + std::to_string(suppressed_) + " more times");
            }
            log_error(component_, message);
            last_message_ = message;
        }
        logged_any_ = true;
        last_logged_ = now;
        suppressed_ = 0;
    }

private:
    static constexpr std::chrono::seconds kInterval{5};
    std::string component_;
    std::string last_message_;
    std::chrono::steady_clock::time_point last_logged_{};
    uint64_t suppressed_ = 0;
    bool logged_any_ = false;
};

inline size_t common_token_prefix(std::span<const int32_t> a, std::span<const int32_t> b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    return static_cast<size_t>(std::mismatch(a.begin(), a.begin() + static_cast<ptrdiff_t>(n), b.begin()).first -
                               a.begin());
}

// L1 anchor positions for a /v1/decide prompt: the end of the policy block, shared by requests with
// the same policy, and the end of the whole context prefix, shared by every decision of a request.
// `shared_tokens(text)` returns how many leading prompt tokens are the same when the user message
// text is only `text`. Positions are page-aligned, sorted and unique.
template <typename SharedTokensFn>
std::vector<uint32_t> decision_anchor_hints(
    const std::string& prefix,
    size_t prompt_tokens,
    SharedTokensFn&& shared_tokens
) {
    std::vector<uint32_t> hints;
    auto add = [&](const std::string& text) {
        const size_t hint = (shared_tokens(text) / kKvPageTokens) * kKvPageTokens;
        if (hint >= kKvPageTokens && hint < prompt_tokens) {
            hints.push_back(static_cast<uint32_t>(hint));
        }
    };
    // Prefix layout: "<instruction>\n\n[Policy:\n<policy>\n\n]Context:\n<context>\n\n"
    const size_t ctx_pos = prefix.find("\n\nContext:\n");
    if (ctx_pos != std::string::npos && prefix.find("Policy:\n") < ctx_pos) {
        add(prefix.substr(0, ctx_pos + 2));
    }
    add(prefix);
    std::sort(hints.begin(), hints.end());
    hints.erase(std::unique(hints.begin(), hints.end()), hints.end());
    return hints;
}

} // namespace detail

struct ServerEngineConfig {
    std::filesystem::path model_dir;     // Path to HMQ model directory (required)
    std::filesystem::path metallib_path; // empty = embedded metallib (or auto-detect)
    std::string model_id = "qwen4-35b-a3b";
    std::string lite_model_id;           // empty = model_id + "-lite" (when enable_lite_endpoint == true)
    bool enable_lite_endpoint = true;    // Expose dual Full + Lite endpoint sharing +0 B weight RAM
    uint32_t lite_vocab_shortlist = 98304; // Core 96K (shared +0 B with Full MTP3!) + prompt-unique dynamic shortlist for Lite (0 = full 248K)
    uint32_t lite_moe_topk = 8;          // Active MoE experts per token in Lite profile (1..8; CLI --lite-topk)

    // Continuous Batching & MTP3
    uint32_t max_slots = 8;           // C in [1, 8]
    uint32_t max_seq_len = 32768;     // Max tokens per sequence (up to 1M with Trellis-KV)
    uint32_t kv_pool_pages = 2048;    // Physical 64-tok Trellis-KV pages in unified RAM (2048 = 128K tok = ~726 MiB)
    uint32_t prefill_chunk = 2048;    // Engine GPU chunk cap (matches scheduler dedicated prefill; interactive uses 512)
    bool mtp3_enabled = true;            // Enable Qwen4 native MTP3 (K=3) speculative decoding
    bool fast_i8_prefill = false;        // false = lossless BF16 NAX; true = per-group-64 INT8 NAX (~122 TOPS)
    bool load_ple = true;                // Pure CPU mmap PLE (0 GPU IOMMU wire-in)
    bool warmup = true;                  // 1-token startup warmup to pre-wire weights.hmq
    bool quantize_hc_affine8 = false;    // Optional 8-bit HC weights for trunk M<=8 decode (off by default: preserves 0 KL!)
    bool mtp3_quantize_hc_affine8 = true;// 8-bit HC weights inside MTP3 drafter (~13.4 MiB RAM, 0 target KL loss!)
    bool mtp3_affine4_draft_head = true; // On-the-fly 4-bit draft-only lm_head for MTP3 (0 target KL loss!)
    uint32_t mtp3_draft_vocab_shortlist = 98304; // Core 96K (all primary ASCII + PL + specials + raw bytes) + prompt-unique extra rows (0 = full 248K; 0 target KL!)

    // 2-Tier Persistent Prefix Cache (L1 Unified RAM Radix + L2 NVMe F_NOCACHE)
    bool enable_prefix_cache = true;
    std::filesystem::path cache_dir;  // Empty -> ~/.cache/heavymetal/kv_l2
    uint64_t max_l2_bytes = 64ULL * 1024 * 1024 * 1024; // 64 GiB L2 NVMe budget
    uint32_t gdn_snapshot_budget = 64;
    uint32_t anchor_interval = 4096;

    // Lifecycle & idle RAM release
    uint32_t idle_timeout_sec = 300;   // Auto-unload GPU + model RAM after N idle seconds (0 = stay loaded)
    bool start_idle = false;           // If true, listen immediately with ~0 GPU RAM and load on first request

    // Vision Tower
    bool load_vision_on_start = false; // false = lazy-load on first image request
    std::filesystem::path vision_cache_dir;

    // Engines normalize kv_pool_pages to the physical pool size at init.
    // Only requests without explicit page IDs use these disjoint ranges.
    uint32_t uncached_context_limit() const noexcept {
        const uint64_t pages = max_slots ? kv_pool_pages / max_slots : 0u;
        return static_cast<uint32_t>(std::min<uint64_t>(max_seq_len, pages * kKvPageTokens));
    }

    uint32_t uncached_page_base(uint32_t slot_id, uint64_t needed_tokens) const {
        if (slot_id >= max_slots || needed_tokens > uncached_context_limit()) {
            throw std::out_of_range("Request exceeds disjoint KV slot partition");
        }
        return slot_id * (kv_pool_pages / max_slots);
    }
};

// Full multi-slot (C=1..8) GPU implementation of BatchStepBackend for ContinuousBatchScheduler:
//   - Unified 40-layer Qwen4-35B-A3B forward across C=1..8 slots in ONE Metal 4.1 command buffer
//   - Real 4-bit L=12 Trellis-KV paged pool (11 layers) + paged QSA compressed indexer keys
//   - Zero-copy 4-ring bit-exact GDN + PLE + QSA speculative rollback (0 GPU copies) for MTP3 (K=3)
//   - Native 27-layer BF16 Qwen4MoeVision + 3D MRoPE + rope_delta continuation
//   - 2-Tier PrefixCache (L1 RAM Radix + L2 persistent NVMe) with exact GDN state anchors
class HeavyMetalBatchEngine final : public BatchStepBackend {
public:
    HeavyMetalBatchEngine();
    ~HeavyMetalBatchEngine() override;

    HeavyMetalBatchEngine(const HeavyMetalBatchEngine&) = delete;
    HeavyMetalBatchEngine& operator=(const HeavyMetalBatchEngine&) = delete;

    void init(const ServerEngineConfig& cfg);
    void warmup();

    // Attach multimodal Vision embeddings + 3D MRoPE for a slot BEFORE prefill starts
    struct SlotMultimodalInput {
        std::vector<int32_t> expanded_token_ids;
        MropePositions mrope;
        std::vector<bf16_t> vision_embeds; // [num_img_toks, 2048]
        std::vector<VisionSpan> vision_spans;
        double vision_ms = 0.0;
    };
    SlotMultimodalInput prepare_multimodal(
        const std::vector<int32_t>& prompt_ids,
        const std::vector<ExtractedImage>& images
    );
    void attach_slot_multimodal(uint64_t request_id, SlotMultimodalInput mm);
    void erase_pending_multimodal(uint64_t request_id);
    void bind_request_to_slot(uint32_t slot_id, uint64_t request_id);

    // BatchStepBackend interface
    size_t vocab_size() const noexcept override;
    uint32_t uncached_context_limit() const noexcept override { return config().uncached_context_limit(); }
    void reset_slot(uint32_t slot_id) override;
    void release_slot(uint32_t slot_id) override;
    PrefillChunkOutput prefill_slot(const PrefillChunkRequest& req) override;
    std::vector<DecodeVerifySlotOutput> decode_verify_batch(
        std::span<const DecodeVerifySlotInput> slots
    ) override;
    void commit_slot_verify(
        uint32_t slot_id,
        uint32_t new_seq_len,
        uint32_t num_drafted,
        uint32_t num_accepted
    ) override;
    void commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) override;
    MtpDraftResult draft_mtp3(const DraftMtp3Request& req) override;
    std::vector<MtpDraftResult> draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) override;
    bool restore_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob
    ) override;
    std::vector<uint8_t> capture_gdn_anchor(
        uint32_t slot_id,
        uint32_t seq_len
    ) override;

    // Accessors
    const ServerEngineConfig& config() const noexcept;
    const Qwen4Tokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    PrefixCache* prefix_cache() noexcept;
    const PrefixCache* prefix_cache() const noexcept;
    TrellisKvPool* trellis_pool() noexcept;
    Mtp3Drafter* mtp_drafter() noexcept;
    VisionEncoder& vision_encoder();

    // Flush L2 NVMe prefix cache safely on shutdown
    void flush_cache();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-level OpenAI InferenceBackend bridging HttpServer <-> ContinuousBatchScheduler <-> HeavyMetalBatchEngine.
// Runs a dedicated GPU scheduler thread serving C=1..8 concurrent HTTP/SSE requests with priority preemption,
// chunked prefill, MTP3 speculative decoding, 2-tier L1/L2 prefix caching, and multimodal Vision!
class HeavyMetalHttpBackend final : public InferenceBackend {
public:
    explicit HeavyMetalHttpBackend(const ServerEngineConfig& cfg);
    ~HeavyMetalHttpBackend() override;

    HeavyMetalHttpBackend(const HeavyMetalHttpBackend&) = delete;
    HeavyMetalHttpBackend& operator=(const HeavyMetalHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    MetricsSnapshot get_metrics() override;
    void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;
    void run_completion(
        const CompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;
    JevScoreOutput score_decision_candidates(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected
    ) override;
    JevScoreOutput score_decision_candidates_ex(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected,
        const JevScoreOptions& opts
    ) override;

    void shutdown();

    HeavyMetalBatchEngine& engine() noexcept;
    ContinuousBatchScheduler& scheduler() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Auto-unloading wrapper around HeavyMetalHttpBackend:
//   - Keeps HTTP server listening on port 8080 while releasing 100% of GPU/KV/model RAM
//     after `cfg.idle_timeout_sec` seconds of inactivity (flushing L2 NVMe PrefixCache first).
//   - Transparently reloads on the next POST /v1/chat/completions in ~1-2s and restores
//     active conversations from persistent L2 NVMe PrefixCache.
//   - /health, /v1/models, and /metrics respond instantaneously without waking the GPU.
class LazyHeavyMetalHttpBackend final : public InferenceBackend {
public:
    explicit LazyHeavyMetalHttpBackend(const ServerEngineConfig& cfg);
    ~LazyHeavyMetalHttpBackend() override;

    LazyHeavyMetalHttpBackend(const LazyHeavyMetalHttpBackend&) = delete;
    LazyHeavyMetalHttpBackend& operator=(const LazyHeavyMetalHttpBackend&) = delete;

    std::string model_id() override;
    std::vector<std::string> model_ids() override;
    MetricsSnapshot get_metrics() override;
    void run_chat_completion(
        const ChatCompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;
    void run_completion(
        const CompletionRequest& req,
        const StreamCallback& on_chunk,
        std::atomic<bool>& client_disconnected
    ) override;
    JevScoreOutput score_decision_candidates(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected
    ) override;
    JevScoreOutput score_decision_candidates_ex(
        const std::string& model,
        const std::string& prefix,
        const std::string& suffix,
        const std::vector<std::string>& images,
        const std::vector<std::string>& candidate_labels,
        bool allow_local_file_images,
        std::atomic<bool>& client_disconnected,
        const JevScoreOptions& opts
    ) override;

    WakeResult wake() override;
    IdleStatus idle_status() const noexcept override;
    void set_idle_timeout_sec(uint32_t timeout_sec);
    bool unload_if_idle() override;
    // Unload when nothing is running and the backend has been idle for `required_idle_ms`.
    // Returns true if the engine is unloaded afterwards; `reason` is written to the log.
    bool unload_if_idle(const char* reason, int64_t required_idle_ms = 0);
    bool is_loaded() const noexcept override;
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
