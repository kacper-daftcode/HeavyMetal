#include "hm/scheduler.hpp"
#include "hm/logging.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace hm {
namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0,
                         std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Call only from inside a catch block.
void log_current_exception(const std::string& what) noexcept {
    try {
        try {
            throw;
        } catch (const std::exception& e) {
            log_error("scheduler", what + ": " + e.what());
        } catch (...) {
            log_error("scheduler", what + ": unknown exception");
        }
    } catch (...) {
        // Logging itself failed; error handling must still continue.
    }
}

// Run one user callback. A throwing callback must not prevent the remaining ones from firing.
template <typename Fn>
void fire_callback(Fn&& fn) noexcept {
    try {
        fn();
    } catch (...) {
        log_current_exception("request callback threw");
    }
}

} // namespace

// ============================================================================
// ContinuousBatchScheduler::Slot helpers
// ============================================================================

void ContinuousBatchScheduler::Slot::clear_for_reuse(uint32_t id) {
    slot_id = id;
    request_id = 0;
    priority = RequestPriority::Normal;
    profile = ModelProfile::Full;
    prefix_root_hash = Hash256{};
    exec_variant = 0;
    phase = SlotPhase::Empty;
    cancel_requested = false;
    delta_finished_sent = false;
    complete_sent = false;
    prompt_ids.clear();
    vision_spans.clear();
    generated_ids.clear();
    prefill_pos = 0;
    seq_len = 0;
    kv_pages.clear();
    uncommitted_pages.clear();
    committed_prefix_tokens = 0;
    private_kv_suffix = false;
    last_committed_page_hash = Hash256{};
    last_anchor_seq_len = 0;
    sampling_params = SamplingParams{};
    max_thinking_tokens = 0;
    think_open_token_id = -1;
    think_close_token_id = -1;
    in_thinking = false;
    think_open_armed = false;
    thinking_tokens_used = 0;
    thinking_capped = false;
    mtp_enabled = true;
    mtp_draft_k = 3;
    is_turn_boundary = true;
    prefix_matched_tokens = 0;
    prefix_hit_l1 = false;
    prefix_hit_l2 = false;
    on_delta = nullptr;
    on_admitted = nullptr;
    on_complete = nullptr;
    pin_prefix_on_commit = false;
    persist_l2 = true;
    anchor_hints.clear();
    decision_candidate_tokens.clear();
    on_decision_logits = nullptr;
    apply_logit_mask = nullptr;
    on_token_accepted = nullptr;
    pending_committed_token = -1;
    pending_draft_tokens.clear();
    pending_draft_logits.clear();
    pending_draft_dists.clear();
    seen_counts.clear();
    has_first_token = false;
    ttft_ms = 0.0;
    decode_tok_s = 0.0;
    mtp_accepted = 0;
    mtp_drafted = 0;
    finish_reason = FinishReason::None;
}

std::vector<uint32_t> ContinuousBatchScheduler::Slot::all_page_ids() const {
    std::vector<uint32_t> out;
    out.reserve(kv_pages.size() + uncommitted_pages.size());
    out.insert(out.end(), kv_pages.begin(), kv_pages.end());
    out.insert(out.end(), uncommitted_pages.begin(), uncommitted_pages.end());
    return out;
}

int32_t ContinuousBatchScheduler::Slot::token_at(uint32_t idx) const {
    if (idx < prompt_ids.size()) return prompt_ids[idx];
    const size_t gen_idx = idx - prompt_ids.size();
    if (gen_idx < generated_ids.size()) return generated_ids[gen_idx];
    throw std::out_of_range("Slot::token_at index out of bounds");
}

// ============================================================================
// ContinuousBatchScheduler Lifecycle
// ============================================================================

ContinuousBatchScheduler::ContinuousBatchScheduler(
    BatchStepBackend* backend,
    PrefixCache* prefix_cache,
    SchedulerConfig config
)
    : backend_(backend),
      prefix_cache_(prefix_cache),
      config_(config) {
    if (!backend_) {
        throw std::invalid_argument("ContinuousBatchScheduler requires a non-null BatchStepBackend");
    }
    if (!prefix_cache_) {
        config_.max_seq_len = std::min(config_.max_seq_len, backend_->uncached_context_limit());
    }
    config_.max_slots = std::clamp<uint32_t>(config_.max_slots, 1u, kMaxBatchSlots);
    config_.max_batch_tokens = std::max<uint32_t>(1u, config_.max_batch_tokens);
    config_.prefill_chunk = std::max<uint32_t>(1u, config_.prefill_chunk);
    config_.adaptive_tail_chunk = std::max<uint32_t>(1u, config_.adaptive_tail_chunk);
    config_.interactive_prefill_chunk = std::max<uint32_t>(1u, config_.interactive_prefill_chunk);
    config_.decode_steps_per_prefill = std::max<uint32_t>(1u, config_.decode_steps_per_prefill);

    slots_.resize(config_.max_slots);
    published_slots_.resize(config_.max_slots);
    for (uint32_t i = 0; i < config_.max_slots; ++i) {
        slots_[i].clear_for_reuse(i);
        published_slots_[i].slot_id = i;
        published_slots_[i].phase = SlotPhase::Empty;
    }
}

ContinuousBatchScheduler::~ContinuousBatchScheduler() {
    // Guarantee zero leaked PrefixCache refcounts or uncommitted pages on teardown.
    std::lock_guard<std::mutex> step_lk(step_mu_);
    for (auto& sl : slots_) {
        if (sl.phase != SlotPhase::Empty) {
            if (prefix_cache_) {
                if (!sl.uncommitted_pages.empty()) {
                    prefix_cache_->free_uncommitted_pages(sl.uncommitted_pages);
                    sl.uncommitted_pages.clear();
                }
                if (!sl.kv_pages.empty()) {
                    prefix_cache_->release_pages(sl.kv_pages);
                    sl.kv_pages.clear();
                }
            }
            if (backend_) {
                backend_->release_slot(sl.slot_id);
            }
            sl.clear_for_reuse(sl.slot_id);
        }
    }
    std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
    pending_queue_.clear();
    active_request_ids_.clear();
    pending_cancels_.clear();
    published_slots_.clear();
    published_has_work_ = false;
}

void ContinuousBatchScheduler::set_prefix_cache(PrefixCache* prefix_cache) {
    std::lock_guard<std::mutex> step_lk(step_mu_);
    for (const auto& sl : slots_) {
        if (sl.phase != SlotPhase::Empty) {
            throw std::runtime_error(
                "ContinuousBatchScheduler::set_prefix_cache requires all slots to be idle");
        }
    }
    prefix_cache_ = prefix_cache;
}

bool ContinuousBatchScheduler::is_stop_token(const SamplingParams& p, int32_t tok) noexcept {
    return std::find(p.stop_token_ids.begin(), p.stop_token_ids.end(), tok) != p.stop_token_ids.end();
}

uint32_t ContinuousBatchScheduler::effective_mtp_draft_k(
    uint32_t slot_draft_k,
    uint32_t active_decoders
) const noexcept {
    if (slot_draft_k == 0u || active_decoders > config_.mtp_max_active_slots) {
        return 0u;
    }
    if (!config_.mtp_adaptive_k) {
        return slot_draft_k;
    }
    uint32_t k_cap = 0u;
    if (active_decoders <= 2u) {
        k_cap = 3u;
    } else if (active_decoders <= 4u) {
        k_cap = 1u;
    } else {
        k_cap = 0u;
    }
    return std::min(slot_draft_k, k_cap);
}

void ContinuousBatchScheduler::update_snapshot_incremental(SlotSnapshot& dst, const Slot& s) {
    if (s.phase == SlotPhase::Empty) {
        if (dst.phase != SlotPhase::Empty) {
            dst.phase = SlotPhase::Empty;
            dst.request_id = 0;
            dst.exec_variant = 0;
            dst.prompt_len = 0;
            dst.prefill_pos = 0;
            dst.seq_len = 0;
            dst.generated_tokens = 0;
            dst.prefix_matched_tokens = 0;
            dst.prefix_hit_l1 = false;
            dst.prefix_hit_l2 = false;
            dst.kv_pages.clear();
            dst.generated_ids.clear();
            dst.ttft_ms = 0.0;
            dst.decode_tok_s = 0.0;
            dst.mtp_accepted = 0;
            dst.mtp_drafted = 0;
            dst.finish_reason = FinishReason::None;
        }
        return;
    }

    const bool new_request = (dst.phase == SlotPhase::Empty || dst.request_id != s.request_id);
    dst.slot_id = s.slot_id;
    dst.request_id = s.request_id;
    dst.priority = s.priority;
    dst.profile = s.profile;
    dst.exec_variant = s.exec_variant;
    dst.phase = s.phase;
    dst.prompt_len = static_cast<uint32_t>(s.prompt_ids.size());
    dst.prefill_pos = s.prefill_pos;
    dst.seq_len = s.seq_len;
    dst.generated_tokens = static_cast<uint32_t>(s.generated_ids.size());
    dst.prefix_matched_tokens = s.prefix_matched_tokens;
    dst.prefix_hit_l1 = s.prefix_hit_l1;
    dst.prefix_hit_l2 = s.prefix_hit_l2;
    dst.mtp_enabled = s.mtp_enabled;
    dst.ttft_ms = s.ttft_ms;
    dst.decode_tok_s = s.decode_tok_s;
    dst.mtp_accepted = s.mtp_accepted;
    dst.mtp_drafted = s.mtp_drafted;
    dst.finish_reason = s.finish_reason;

    if (new_request) {
        dst.kv_pages.assign(s.kv_pages.begin(), s.kv_pages.end());
        dst.generated_ids.assign(s.generated_ids.begin(), s.generated_ids.end());
    } else {
        // Incremental O(delta) append — avoids O(N) deep-copy & reallocation on every decode step!
        if (s.kv_pages.size() > dst.kv_pages.size()) {
            dst.kv_pages.insert(dst.kv_pages.end(),
                                s.kv_pages.begin() + static_cast<ptrdiff_t>(dst.kv_pages.size()),
                                s.kv_pages.end());
        } else if (s.kv_pages.size() < dst.kv_pages.size()) {
            dst.kv_pages.assign(s.kv_pages.begin(), s.kv_pages.end());
        }
        if (s.generated_ids.size() > dst.generated_ids.size()) {
            dst.generated_ids.insert(dst.generated_ids.end(),
                                     s.generated_ids.begin() + static_cast<ptrdiff_t>(dst.generated_ids.size()),
                                     s.generated_ids.end());
        } else if (s.generated_ids.size() < dst.generated_ids.size()) {
            dst.generated_ids.assign(s.generated_ids.begin(), s.generated_ids.end());
        }
    }
}

// ============================================================================
// Public Request Management & Inspection (Non-Blocking Control Plane!)
// ============================================================================

void ContinuousBatchScheduler::apply_pending_cancels_locked() {
    std::vector<uint64_t> to_cancel;
    {
        std::lock_guard<std::mutex> lk(ctrl_mu_);
        if (pending_cancels_.empty()) return;
        to_cancel.assign(pending_cancels_.begin(), pending_cancels_.end());
        pending_cancels_.clear();
    }
    for (uint64_t rid : to_cancel) {
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.request_id == rid) {
                sl.cancel_requested = true;
                break;
            }
        }
    }
}

void ContinuousBatchScheduler::publish_state_locked() {
    SchedulerMetrics m{};
    m.total_requests_completed = total_requests_completed_;
    m.total_prompt_tokens = total_prompt_tokens_;
    m.total_gen_tokens = total_gen_tokens_;
    m.prefix_cache_hits = prefix_cache_hits_;
    m.prefix_cache_tokens_saved = prefix_cache_tokens_saved_;
    m.total_mtp_drafted = total_mtp_drafted_;
    m.total_mtp_accepted = total_mtp_accepted_;
    m.mtp_accept_rate = (total_mtp_drafted_ > 0)
                            ? (static_cast<double>(total_mtp_accepted_) / static_cast<double>(total_mtp_drafted_))
                            : 0.0;

    double rate_sum = sum_completed_decode_tok_s_;
    uint64_t rate_cnt = count_completed_decode_rates_;
    for (const auto& sl : slots_) {
        if (sl.phase == SlotPhase::Empty) continue;
        ++m.active_slots;
        if (sl.phase == SlotPhase::Decoding) {
            ++m.decoding_slots;
            if (sl.decode_tok_s > 0.0) {
                rate_sum += sl.decode_tok_s;
                ++rate_cnt;
            }
        } else if (sl.phase == SlotPhase::Prefilling) {
            ++m.prefilling_slots;
        }
    }
    m.avg_decode_tok_s = (rate_cnt > 0) ? (rate_sum / static_cast<double>(rate_cnt)) : 0.0;
    m.avg_ttft_ms = (count_ttft_samples_ > 0) ? (sum_ttft_ms_ / static_cast<double>(count_ttft_samples_)) : 0.0;

    std::lock_guard<std::mutex> lk(ctrl_mu_);
    m.queued_requests = static_cast<uint32_t>(pending_queue_.size());
    m.total_requests_submitted = total_requests_submitted_;
    m.total_requests_cancelled =
        total_requests_cancelled_.load(std::memory_order_relaxed) + total_queued_cancelled_;
    published_metrics_ = m;
    for (size_t i = 0; i < slots_.size() && i < published_slots_.size(); ++i) {
        update_snapshot_incremental(published_slots_[i], slots_[i]);
    }
    published_has_work_ = !pending_queue_.empty() || (m.active_slots > 0);
}

uint64_t ContinuousBatchScheduler::submit(InferenceRequest request) {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (request.request_id == 0) {
        request.request_id = next_request_id_++;
    } else if (request.request_id >= next_request_id_) {
        next_request_id_ = request.request_id + 1;
    }
    const uint64_t rid = request.request_id;
    PendingItem item{next_submit_seq_++, std::move(request)};

    // Keep pending_queue_ ordered by descending priority, ascending submit_seq (FIFO within priority).
    auto pos = std::find_if(pending_queue_.begin(), pending_queue_.end(), [&](const PendingItem& cur) {
        if (static_cast<uint8_t>(item.req.priority) != static_cast<uint8_t>(cur.req.priority)) {
            return static_cast<uint8_t>(item.req.priority) > static_cast<uint8_t>(cur.req.priority);
        }
        return item.submit_seq < cur.submit_seq;
    });
    pending_queue_.insert(pos, std::move(item));
    ++total_requests_submitted_;
    published_metrics_.queued_requests = static_cast<uint32_t>(pending_queue_.size());
    published_metrics_.total_requests_submitted = total_requests_submitted_;
    published_has_work_ = true;
    return rid;
}

bool ContinuousBatchScheduler::cancel_request(uint64_t request_id) {
    std::vector<DeferredCallback> callbacks;
    std::vector<DeferredCompleteCallback> complete_callbacks;
    bool found = false;

    // Non-blocking try_lock on step_mu_:
    //   - If scheduler is idle between ticks, tear down active slots & release PrefixCache pages synchronously.
    //   - If GPU step() is running on worker thread, NEVER block on step_mu_ — cancel queued items
    //     or record pending_cancels_ under microsecond ctrl_mu_ so HTTP threads never stall!
    std::unique_lock<std::mutex> step_lk(step_mu_, std::try_to_lock);
    if (step_lk.owns_lock()) {
        // 1. Check waiting queue first (under ctrl_mu_)
        {
            std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
            for (auto it = pending_queue_.begin(); it != pending_queue_.end(); ++it) {
                if (it->req.request_id == request_id) {
                    if (it->req.on_complete) {
                        complete_callbacks.push_back({std::move(it->req.on_complete), RequestCompletionStats{}});
                    }
                    if (it->req.on_delta) {
                        callbacks.push_back({std::move(it->req.on_delta), -1, true, FinishReason::Cancelled});
                    }
                    pending_queue_.erase(it);
                    ++total_queued_cancelled_;
                    found = true;
                    break;
                }
            }
        }

        // 2. Check active slots (exclusive ownership via step_mu_)
        if (!found) {
            for (auto& sl : slots_) {
                if (sl.phase != SlotPhase::Empty && sl.request_id == request_id) {
                    found = true;
                    finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                                         callbacks, complete_callbacks);
                    break;
                }
            }
        }

        if (found) {
            publish_state_locked();
        }
        step_lk.unlock();
    } else {
        // GPU step() in flight: fast microsecond control-plane path!
        std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
        for (auto it = pending_queue_.begin(); it != pending_queue_.end(); ++it) {
            if (it->req.request_id == request_id) {
                if (it->req.on_complete) {
                    complete_callbacks.push_back({std::move(it->req.on_complete), RequestCompletionStats{}});
                }
                if (it->req.on_delta) {
                    callbacks.push_back({std::move(it->req.on_delta), -1, true, FinishReason::Cancelled});
                }
                pending_queue_.erase(it);
                ++total_queued_cancelled_;
                published_metrics_.queued_requests = static_cast<uint32_t>(pending_queue_.size());
                published_metrics_.total_requests_cancelled =
                    total_requests_cancelled_.load(std::memory_order_relaxed) + total_queued_cancelled_;
                published_has_work_ = !pending_queue_.empty() || (published_metrics_.active_slots > 0);
                found = true;
                break;
            }
        }
        if (!found && active_request_ids_.find(request_id) != active_request_ids_.end()) {
            pending_cancels_.insert(request_id);
            found = true;
        }
    }

    // Fire completion stats strictly BEFORE on_delta(finished=true) outside all mutexes!
    for (auto& ccb : complete_callbacks) {
        if (ccb.cb) ccb.cb(ccb.stats);
    }
    for (auto& cb : callbacks) {
        if (cb.cb) cb.cb(cb.token_id, cb.finished, cb.reason);
    }
    return found;
}

void ContinuousBatchScheduler::drain_cancellations() {
    std::vector<DeferredCallback> callbacks;
    std::vector<DeferredCompleteCallback> complete_callbacks;

    {
        std::lock_guard<std::mutex> step_lk(step_mu_);

        // 1. Drain any queued requests that were marked in pending_cancels_
        {
            std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
            if (!pending_cancels_.empty()) {
                for (auto it = pending_queue_.begin(); it != pending_queue_.end(); ) {
                    if (pending_cancels_.erase(it->req.request_id) > 0) {
                        if (it->req.on_complete) {
                            complete_callbacks.push_back(
                                {std::move(it->req.on_complete), RequestCompletionStats{}});
                        }
                        if (it->req.on_delta) {
                            callbacks.push_back(
                                {std::move(it->req.on_delta), -1, true, FinishReason::Cancelled});
                        }
                        ++total_queued_cancelled_;
                        it = pending_queue_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        }

        // 2. Apply pending cancellations to active slots and finalize every cancelled slot,
        //    releasing PrefixCache pages and backend slot resources cleanly.
        apply_pending_cancels_locked();
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.cancel_requested) {
                finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
            }
        }

        publish_state_locked();
    }

    // Fire completion stats strictly BEFORE on_delta(finished=true) outside all mutexes!
    for (auto& ccb : complete_callbacks) {
        if (ccb.cb) fire_callback([&] { ccb.cb(ccb.stats); });
    }
    for (auto& cb : callbacks) {
        if (cb.cb) fire_callback([&] { cb.cb(cb.token_id, cb.finished, cb.reason); });
    }
}

bool ContinuousBatchScheduler::has_work() const {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    return published_has_work_ || !pending_queue_.empty();
}

SchedulerMetrics ContinuousBatchScheduler::metrics() const {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    return published_metrics_;
}

std::vector<SlotSnapshot> ContinuousBatchScheduler::active_slot_snapshots() const {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    std::vector<SlotSnapshot> out;
    out.reserve(published_slots_.size());
    for (const auto& snap : published_slots_) {
        if (snap.phase != SlotPhase::Empty) {
            out.push_back(snap);
        }
    }
    return out;
}

std::optional<SlotSnapshot> ContinuousBatchScheduler::get_slot_snapshot(uint64_t request_id) const {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    for (const auto& snap : published_slots_) {
        if (snap.phase != SlotPhase::Empty && snap.request_id == request_id) {
            return snap;
        }
    }
    return std::nullopt;
}

// ============================================================================
// Internal Helpers: Admission, PrefixCache Page & Anchor Management, Teardown
// ============================================================================

void ContinuousBatchScheduler::finalize_slot_locked(
    Slot& slot,
    FinishReason reason,
    bool emit_terminal_callback,
    std::vector<DeferredCallback>& callbacks,
    std::vector<DeferredCompleteCallback>& complete_callbacks
) {
    slot.finish_reason = reason;

    // Release ALL PrefixCache resources (uncommitted first, then ref-counted L1 pages) -> ZERO LEAKS!
    if (prefix_cache_) {
        if (!slot.uncommitted_pages.empty()) {
            prefix_cache_->free_uncommitted_pages(slot.uncommitted_pages);
            slot.uncommitted_pages.clear();
        }
        if (!slot.kv_pages.empty()) {
            prefix_cache_->release_pages(slot.kv_pages);
            slot.kv_pages.clear();
        }
    }

    try {
        backend_->release_slot(slot.slot_id);
    } catch (...) {
        log_current_exception("release_slot failed");
    }

    if (reason == FinishReason::Cancelled) {
        total_requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    } else {
        ++total_requests_completed_;
    }

    if (slot.decode_tok_s > 0.0) {
        sum_completed_decode_tok_s_ += slot.decode_tok_s;
        ++count_completed_decode_rates_;
    }

    if (slot.on_complete && !slot.complete_sent) {
        RequestCompletionStats stats{};
        stats.mtp_accepted = slot.mtp_accepted;
        stats.mtp_drafted = slot.mtp_drafted;
        stats.decode_tok_s = slot.decode_tok_s;
        stats.thinking_tokens_used = slot.thinking_tokens_used;
        stats.thinking_capped = slot.thinking_capped;
        complete_callbacks.push_back({std::move(slot.on_complete), stats});
        slot.complete_sent = true;
    }

    if (emit_terminal_callback && slot.on_delta && !slot.delta_finished_sent) {
        callbacks.push_back({slot.on_delta, -1, true, reason});
        slot.delta_finished_sent = true;
    }

    const uint64_t finished_rid = slot.request_id;
    slot.clear_for_reuse(slot.slot_id);
    if (finished_rid != 0) {
        std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
        active_request_ids_.erase(finished_rid);
        pending_cancels_.erase(finished_rid);
    }
}

bool ContinuousBatchScheduler::ensure_slot_pages(Slot& slot, uint32_t target_seq_len) {
    if (!prefix_cache_ || target_seq_len == 0) return true;
    const uint32_t needed_pages = (target_seq_len + kKvPageTokens - 1u) / kKvPageTokens;
    const uint32_t owned_pages = static_cast<uint32_t>(slot.kv_pages.size() + slot.uncommitted_pages.size());
    if (needed_pages <= owned_pages) return true;

    const uint32_t delta = needed_pages - owned_pages;
    auto fresh = prefix_cache_->allocate_pages(delta);
    if (fresh.size() < delta) {
        if (!fresh.empty()) prefix_cache_->free_uncommitted_pages(fresh);
        return false;
    }
    slot.uncommitted_pages.insert(slot.uncommitted_pages.end(), fresh.begin(), fresh.end());
    return true;
}

void ContinuousBatchScheduler::commit_completed_pages_and_anchors(Slot& slot, bool at_turn_boundary) try {
    if (!prefix_cache_ || slot.private_kv_suffix) return;

    const uint32_t completed_pages = slot.seq_len / kKvPageTokens;
    const uint32_t committed_pages = slot.committed_prefix_tokens / kKvPageTokens;

    if (completed_pages > committed_pages && !slot.uncommitted_pages.empty()) {
        const uint32_t n_new = std::min<uint32_t>(
            completed_pages - committed_pages,
            static_cast<uint32_t>(slot.uncommitted_pages.size())
        );

        std::vector<int32_t> tok_buf(size_t(n_new) * kKvPageTokens);
        for (uint32_t i = 0; i < n_new * kKvPageTokens; ++i) {
            tok_buf[i] = slot.token_at(slot.committed_prefix_tokens + i);
        }

        std::vector<uint32_t> pages_to_commit(
            slot.uncommitted_pages.begin(),
            slot.uncommitted_pages.begin() + static_cast<ptrdiff_t>(n_new)
        );

        // keep_ref=true keeps +1 ref_count owned by this active slot;
        // deduplicated duplicate page IDs are automatically recycled by PrefixCache!
        CommitPagesResult res = prefix_cache_->commit_pages(
            slot.last_committed_page_hash,
            slot.committed_prefix_tokens,
            tok_buf,
            pages_to_commit,
            slot.vision_spans,
            /*keep_ref=*/true,
            /*pin=*/false,
            /*verify_duplicates=*/true,
            /*write_l2=*/slot.persist_l2
        );
        if (res.payload_conflict) {
            // These allocations stay in uncommitted_pages for decode. Normal
            // completion/cancellation releases them without publishing an anchor.
            slot.private_kv_suffix = true;
            return;
        }

        slot.kv_pages.insert(slot.kv_pages.end(), res.page_ids.begin(), res.page_ids.end());
        slot.uncommitted_pages.erase(
            slot.uncommitted_pages.begin(),
            slot.uncommitted_pages.begin() + static_cast<ptrdiff_t>(n_new)
        );
        slot.last_committed_page_hash = res.last_page_hash;
        slot.committed_prefix_tokens += n_new * kKvPageTokens;
    }

    // Save GDN recurrent anchor ONLY when backend's exact GDN state matches a committed 64-token page boundary!
    if (slot.seq_len > 0 &&
        slot.seq_len == slot.committed_prefix_tokens &&
        slot.seq_len > slot.last_anchor_seq_len &&
        !slot.last_committed_page_hash.is_zero() &&
        prefix_cache_->should_anchor_l1(slot.seq_len, at_turn_boundary)) {
        auto blob = backend_->capture_gdn_anchor(slot.slot_id, slot.seq_len);
        if (!blob.empty()) {
            const bool anchor_l2 = slot.persist_l2 && prefix_cache_->should_anchor(slot.seq_len, at_turn_boundary);
            prefix_cache_->save_anchor(slot.last_committed_page_hash, slot.seq_len, std::move(blob),
                                       /*pin=*/false, /*write_l2=*/anchor_l2);
            slot.last_anchor_seq_len = slot.seq_len;
        }
    }
} catch (...) {
    // Caching is best effort. The request itself is fine, so keep generating with a private suffix.
    log_current_exception("prefix cache commit failed for request " + std::to_string(slot.request_id));
    slot.private_kv_suffix = true;
}

void ContinuousBatchScheduler::admit_pending_locked(
    StepSummary& summary,
    std::vector<DeferredCallback>& callbacks,
    std::vector<DeferredAdmitCallback>& admit_callbacks,
    std::vector<DeferredCompleteCallback>& complete_callbacks
) {
    // Count free & active slots and estimate L1 KV page headroom before touching ctrl_mu_
    uint32_t free_slots = 0;
    uint32_t active_slots = 0;
    uint32_t reserved_pages = 0;

    for (const auto& sl : slots_) {
        if (sl.phase == SlotPhase::Empty) {
            ++free_slots;
        } else {
            ++active_slots;
            if (prefix_cache_) {
                const uint32_t owned = static_cast<uint32_t>(sl.kv_pages.size() + sl.uncommitted_pages.size());
                if (sl.phase == SlotPhase::Prefilling) {
                    const uint32_t prompt_pages =
                        (static_cast<uint32_t>(sl.prompt_ids.size()) + kKvPageTokens - 1u) / kKvPageTokens;
                    const uint32_t need = prompt_pages + 1u;
                    if (need > owned) reserved_pages += (need - owned);
                } else if (sl.phase == SlotPhase::Decoding) {
                    // Reserve 1 page of headroom per active decoder so decode steps never deadlock
                    reserved_pages += 1u;
                }
            }
        }
    }
    if (free_slots == 0) return;

    // Pop up to free_slots items atomically from pending_queue_ -> active_request_ids_,
    // avoiding over-committing L1 KV pages into deadlock when active_slots >= 1.
    std::vector<PendingItem> to_admit;
    {
        std::unique_lock<std::mutex> ctrl_lk(ctrl_mu_);
        if (pending_queue_.empty()) return;

        // stats() walks every cached page and anchor. Only competing requests
        // need the headroom estimate. Keep submit/cancel responsive during it.
        uint32_t avail_pages = UINT32_MAX;
        if (prefix_cache_ && (active_slots > 0 || pending_queue_.size() > 1)) {
            ctrl_lk.unlock();
            const PrefixCacheStats ps = prefix_cache_->stats();
            const uint32_t non_evictable = std::min(ps.l1_pages_cached, ps.l1_pages_in_use + ps.l1_pages_pinned);
            avail_pages = ps.l1_pages_free + (ps.l1_pages_cached - non_evictable);
            ctrl_lk.lock();
        }
        while (free_slots > 0 && !pending_queue_.empty()) {
            const auto& front_req = pending_queue_.front().req;
            const bool valid_prompt =
                !front_req.prompt_ids.empty() && front_req.prompt_ids.size() <= config_.max_seq_len;
            if (prefix_cache_ && valid_prompt) {
                const uint32_t cand_pages =
                    (static_cast<uint32_t>(front_req.prompt_ids.size()) + kKvPageTokens - 1u) / kKvPageTokens + 1u;
                if (active_slots >= 1u && reserved_pages + cand_pages > avail_pages) {
                    break; // Defer admission until active slots finish and free L1 KV pages
                }
                reserved_pages += cand_pages;
            }
            PendingItem item = std::move(pending_queue_.front());
            pending_queue_.erase(pending_queue_.begin());
            active_request_ids_.insert(item.req.request_id);
            to_admit.push_back(std::move(item));
            if (valid_prompt) {
                --free_slots;
                ++active_slots;
            }
        }
        published_metrics_.queued_requests = static_cast<uint32_t>(pending_queue_.size());
    }

    for (auto& item : to_admit) {
        auto& req = item.req;
        const auto now = std::chrono::steady_clock::now();

        if (req.prompt_ids.empty() || req.prompt_ids.size() > config_.max_seq_len) {
            if (req.on_complete) {
                complete_callbacks.push_back({std::move(req.on_complete), RequestCompletionStats{}});
            }
            if (req.on_delta) {
                callbacks.push_back({std::move(req.on_delta), -1, true, FinishReason::Error});
            }
            ++total_requests_completed_;
            ++summary.requests_completed;
            summary.did_work = true;
            std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
            active_request_ids_.erase(req.request_id);
            pending_cancels_.erase(req.request_id);
            continue;
        }

        // Find a free slot
        Slot* free_slot = nullptr;
        for (auto& sl : slots_) {
            if (sl.phase == SlotPhase::Empty) {
                free_slot = &sl;
                break;
            }
        }
        if (!free_slot) break;

        const uint32_t sid = free_slot->slot_id;
        free_slot->clear_for_reuse(sid);
        free_slot->request_id = req.request_id;
        free_slot->priority = req.priority;
        free_slot->profile = req.profile;
        free_slot->prefix_root_hash = req.prefix_root_hash;
        free_slot->exec_variant = req.exec_variant;
        free_slot->last_committed_page_hash = free_slot->effective_prefix_root();
        free_slot->phase = SlotPhase::Prefilling;
        free_slot->prompt_ids = std::move(req.prompt_ids);
        free_slot->vision_spans = std::move(req.vision_spans);
        free_slot->sampling_params = std::move(req.sampling_params);
        free_slot->max_thinking_tokens = req.max_thinking_tokens;
        free_slot->think_open_token_id = req.think_open_token_id;
        free_slot->think_close_token_id = req.think_close_token_id;
        const bool think_budget_active = (req.max_thinking_tokens > 0u && req.think_close_token_id >= 0);
        if (think_budget_active && req.think_open_token_id >= 0) {
            free_slot->in_thinking = false;
            free_slot->think_open_armed = true;
        } else {
            free_slot->in_thinking = think_budget_active;
            free_slot->think_open_armed = false;
        }
        free_slot->thinking_tokens_used = 0;
        free_slot->thinking_capped = false;
        const bool is_decision = !req.decision_candidate_tokens.empty();
        const bool has_mask = static_cast<bool>(req.apply_logit_mask);
        free_slot->mtp_enabled = !is_decision && !has_mask && req.mtp_enabled && (req.mtp_draft_k > 0);
        free_slot->mtp_draft_k = free_slot->mtp_enabled ? std::min<uint32_t>(req.mtp_draft_k, 3u) : 0u;
        free_slot->is_turn_boundary = req.is_turn_boundary;
        free_slot->pin_prefix_on_commit = req.pin_prefix_on_commit;
        free_slot->persist_l2 = req.persist_l2;
        free_slot->anchor_hints = std::move(req.anchor_hints);
        free_slot->decision_candidate_tokens = std::move(req.decision_candidate_tokens);
        free_slot->on_decision_logits = std::move(req.on_decision_logits);
        free_slot->apply_logit_mask = std::move(req.apply_logit_mask);
        free_slot->on_token_accepted = std::move(req.on_token_accepted);
        free_slot->on_delta = std::move(req.on_delta);
        free_slot->on_admitted = std::move(req.on_admitted);
        free_slot->on_complete = std::move(req.on_complete);
        free_slot->rng.seed(free_slot->sampling_params.seed);
        free_slot->submitted_at = now;
        free_slot->admitted_at = now;

        total_prompt_tokens_ += free_slot->prompt_ids.size();

        // The request already left the queue, so a throwing backend must fail it explicitly.
        auto reset_backend_slot = [&]() {
            try {
                backend_->reset_slot(sid);
                return true;
            } catch (...) {
                log_current_exception("reset_slot failed for request " + std::to_string(free_slot->request_id));
                finalize_slot_locked(*free_slot, FinishReason::Error, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
                ++summary.requests_completed;
                summary.did_work = true;
                return false;
            }
        };
        if (!reset_backend_slot()) continue;

        // PrefixCache lookup on admission: leave at least 1 prompt token un-matched so the
        // final prefill step computes exact target logits for sampling generated token 0!
        if (prefix_cache_ != nullptr && free_slot->prompt_ids.size() > 1) {
            auto prefix_span = std::span<const int32_t>(free_slot->prompt_ids).first(free_slot->prompt_ids.size() - 1);
            const Hash256 profile_root = free_slot->effective_prefix_root();
            PrefixMatchResult match;
            try {
                match = prefix_cache_->match_prefix(prefix_span, free_slot->vision_spans, profile_root);
            } catch (...) {
                log_current_exception("prefix cache lookup failed; prefilling from scratch");
            }
            if (match.matched_tokens > 0 && match.anchor_state != nullptr) {
                bool restored = false;
                bool restore_threw = false;
                try {
                    restored = backend_->restore_gdn_anchor(
                        sid, match.matched_tokens, match.kv_page_ids, *match.anchor_state,
                        free_slot->exec_variant
                    );
                } catch (...) {
                    restore_threw = true;
                    log_current_exception("GDN anchor restore failed; prefilling from scratch");
                }
                if (restored) {
                    if (free_slot->persist_l2 && match.hit_l1 && !match.hit_l2 &&
                        prefix_cache_->should_anchor(match.matched_tokens, true)) {
                        // An L1-only prefix is now used by a persistent request: write it to L2.
                        try {
                            prefix_cache_->promote_prefix_to_l2(match.matched_page_hash, match.matched_tokens);
                        } catch (...) {
                            log_current_exception("prefix promotion to L2 failed");
                        }
                    }
                    free_slot->kv_pages = std::move(match.kv_page_ids);
                    free_slot->prefill_pos = match.matched_tokens;
                    free_slot->seq_len = match.matched_tokens;
                    free_slot->committed_prefix_tokens = match.matched_tokens;
                    free_slot->last_committed_page_hash = match.matched_page_hash;
                    free_slot->last_anchor_seq_len = match.matched_tokens;
                    free_slot->prefix_matched_tokens = match.matched_tokens;
                    free_slot->prefix_hit_l1 = match.hit_l1;
                    free_slot->prefix_hit_l2 = match.hit_l2;
                    ++prefix_cache_hits_;
                    prefix_cache_tokens_saved_ += match.matched_tokens;
                } else {
                    // Never leak refcounts if backend declined anchor restore
                    prefix_cache_->release_pages(match.kv_page_ids);
                    // An interrupted restore may have left partial recurrent state behind
                    if (restore_threw && !reset_backend_slot()) continue;
                }
            } else if (!match.kv_page_ids.empty()) {
                prefix_cache_->release_pages(match.kv_page_ids);
            }
        }

        if (free_slot->on_admitted) {
            admit_callbacks.push_back({
                std::move(free_slot->on_admitted),
                free_slot->prefix_matched_tokens,
                free_slot->prefix_hit_l1,
                free_slot->prefix_hit_l2
            });
            free_slot->on_admitted = nullptr;
        }
    }
}

uint32_t ContinuousBatchScheduler::compute_prefill_chunk_len(
    const Slot& slot,
    bool has_interactive_decoder,
    bool has_any_decoder
) const {
    const uint32_t prompt_len = static_cast<uint32_t>(slot.prompt_ids.size());
    const uint32_t remaining = prompt_len - slot.prefill_pos;
    if (remaining == 0) return 0;

    uint32_t chunk = remaining;
    if (has_interactive_decoder) {
        // Protect interactive streaming latency: strictly small 512-token chunks!
        chunk = std::min(remaining, config_.interactive_prefill_chunk);
    } else if (has_any_decoder) {
        // Balanced chunking while background/normal slots decode (adaptive tail <= 1024)
        chunk = std::min(remaining, std::min(config_.prefill_chunk, config_.adaptive_tail_chunk));
    } else {
        // Dedicated prefill mode: full 4096 chunks (adaptive tail <= 1024 handled cleanly on final chunk)
        chunk = std::min(remaining, config_.prefill_chunk);
    }

    if (prefix_cache_ != nullptr) {
        // Align chunk end to GDN anchor_interval (e.g. 4096) so anchors are captured at exact intervals
        const uint32_t interval = prefix_cache_->config().anchor_interval;
        if (interval > 0) {
            const uint32_t next_anchor = ((slot.prefill_pos / interval) + 1u) * interval;
            if (next_anchor < prompt_len && slot.prefill_pos + chunk > next_anchor) {
                chunk = next_anchor - slot.prefill_pos;
            }
        }

        // At turn boundaries, if prompt_len is not a multiple of 64, land cleanly at the last
        // complete 64-token page before the final <64 suffix so the shared prefix GDN anchor is saved!
        if (slot.is_turn_boundary && (prompt_len % kKvPageTokens) != 0u) {
            const uint32_t last_full_page = (prompt_len / kKvPageTokens) * kKvPageTokens;
            if (last_full_page > slot.prefill_pos &&
                last_full_page > slot.last_anchor_seq_len &&
                slot.prefill_pos + chunk > last_full_page) {
                chunk = last_full_page - slot.prefill_pos;
            }
        }

        // Stop at the first caller-supplied shared-prefix boundary inside this chunk
        for (const uint32_t h : slot.anchor_hints) {
            if (h > 0 && (h % kKvPageTokens) == 0u && h < prompt_len &&
                h > slot.prefill_pos && h > slot.last_anchor_seq_len &&
                slot.prefill_pos + chunk > h) {
                chunk = h - slot.prefill_pos;
            }
        }
    }

    return std::max<uint32_t>(1u, chunk);
}

// ============================================================================
// Prefill Execution Step
// ============================================================================

void ContinuousBatchScheduler::run_prefill_step(
    uint32_t slot_id,
    bool has_interactive_decoder,
    bool has_any_decoder,
    StepSummary& summary,
    std::vector<DeferredCallback>& callbacks,
    std::vector<DeferredCompleteCallback>& complete_callbacks,
    std::vector<DeferredDecisionCallback>& decision_callbacks
) {
    Slot& slot = slots_[slot_id];
    const uint32_t prompt_len = static_cast<uint32_t>(slot.prompt_ids.size());
    const uint32_t chunk_len = compute_prefill_chunk_len(slot, has_interactive_decoder, has_any_decoder);
    if (chunk_len == 0) return;

    const uint32_t target_seq = slot.prefill_pos + chunk_len;
    if (!ensure_slot_pages(slot, target_seq)) {
        // L1 page pool temporarily exhausted by other active slots; retry on next tick
        return;
    }

    const bool is_final_chunk = (target_seq == prompt_len);
    const std::vector<uint32_t> pages = slot.all_page_ids();

    const bool is_decision_slot = !slot.decision_candidate_tokens.empty();
    const bool has_mask_pf = static_cast<bool>(slot.apply_logit_mask);
    const bool has_penalties_pf = (slot.sampling_params.presence_penalty != 0.0f ||
                                   slot.sampling_params.repetition_penalty != 1.0f ||
                                   is_decision_slot || has_mask_pf);
    const bool can_gpu_topk_pf = (is_final_chunk &&
                                  slot.sampling_params.temperature > 0.0f &&
                                  !has_penalties_pf &&
                                  slot.sampling_params.top_k > 0 &&
                                  slot.sampling_params.top_k <= 64);

    PrefillChunkRequest req{};
    req.slot_id = slot.slot_id;
    req.request_id = slot.request_id;
    req.profile = slot.profile;
    req.exec_variant = slot.exec_variant;
    req.past_len = slot.prefill_pos;
    req.tokens = std::span<const int32_t>(slot.prompt_ids).subspan(slot.prefill_pos, chunk_len);
    req.prompt_tokens = slot.prompt_ids;
    req.kv_page_ids = pages;
    req.need_last_logits = is_final_chunk;
    req.need_last_hidden = is_final_chunk && slot.mtp_enabled && !is_decision_slot;
    req.prepare_mtp = slot.mtp_enabled;
    req.gpu_top_k = can_gpu_topk_pf ? slot.sampling_params.top_k : 0;
    req.gpu_inv_temp = (is_final_chunk && slot.sampling_params.temperature > 0.0f && !has_penalties_pf)
                           ? (1.0f / slot.sampling_params.temperature)
                           : 0.0f;
    bool compact_ok = true;
    if (is_decision_slot) {
        for (int32_t tid : slot.decision_candidate_tokens) {
            if (tid < 0 || tid >= 48000) {
                compact_ok = false;
                break;
            }
        }
    }
    req.allow_compact_shortlist = compact_ok;

    PrefillChunkOutput out = backend_->prefill_slot(req);

    slot.prefill_pos = target_seq;
    slot.seq_len = target_seq;

    summary.did_work = true;
    summary.ran_prefill = true;
    summary.prefill_slot_id = slot.slot_id;
    summary.prefill_tokens = chunk_len;

    // Commit any completed 64-token pages and save GDN anchors (at 4096 intervals or turn boundary)
    const uint32_t last_prompt_page = (prompt_len / kKvPageTokens) * kKvPageTokens;
    const bool at_turn_boundary_page = slot.is_turn_boundary &&
                                       (slot.seq_len == last_prompt_page) &&
                                       (last_prompt_page > 0);
    const bool at_anchor_hint = std::find(slot.anchor_hints.begin(), slot.anchor_hints.end(),
                                          slot.seq_len) != slot.anchor_hints.end();
    commit_completed_pages_and_anchors(slot, at_turn_boundary_page || at_anchor_hint);

    if (is_final_chunk && slot.pin_prefix_on_commit && !slot.private_kv_suffix &&
        prefix_cache_ != nullptr && last_prompt_page > 0) {
        const Hash256 profile_root = slot.effective_prefix_root();
        (void)prefix_cache_->pin_prefix(
            std::span<const int32_t>(slot.prompt_ids).first(last_prompt_page),
            slot.vision_spans,
            profile_root);
    }

    apply_pending_cancels_locked();
    if (slot.cancel_requested) {
        finalize_slot_locked(slot, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                             callbacks, complete_callbacks);
        ++summary.requests_completed;
        return;
    }

    if (!is_final_chunk) {
        return; // More prefill chunks remain
    }

    // Jev single-pass decision mode: extract exact FP32 logits for candidate tokens and finish with 0 decode steps!
    if (is_decision_slot) {
        const size_t vocab = backend_->vocab_size();
        const size_t row_vocab = (out.last_logits_vocab > 0) ? out.last_logits_vocab : vocab;
        const float* logits_ptr = out.last_logits_view
                                      ? out.last_logits_view
                                      : (out.last_logits.size() >= row_vocab ? out.last_logits.data() : nullptr);
        std::vector<float> cand_logits(slot.decision_candidate_tokens.size(), -1e9f);
        float label_mass = -1.0f;
        if (logits_ptr && row_vocab > 0) {
            if (out.last_id_map != nullptr) {
                for (size_t c = 0; c < slot.decision_candidate_tokens.size(); ++c) {
                    const int32_t tid = slot.decision_candidate_tokens[c];
                    // Fast path: identity index in Core shortlist
                    if (tid >= 0 && static_cast<size_t>(tid) < row_vocab && out.last_id_map[tid] == tid) {
                        cand_logits[c] = logits_ptr[tid];
                    } else {
                        for (size_t j = 0; j < row_vocab; ++j) {
                            if (out.last_id_map[j] == tid) {
                                cand_logits[c] = logits_ptr[j];
                                break;
                            }
                        }
                    }
                }
            } else {
                for (size_t c = 0; c < slot.decision_candidate_tokens.size(); ++c) {
                    const int32_t tid = slot.decision_candidate_tokens[c];
                    if (tid >= 0 && static_cast<size_t>(tid) < row_vocab) {
                        cand_logits[c] = logits_ptr[tid];
                    }
                }
            }
            // Compute exact fraction of full-vocabulary softmax mass landing on the candidate tokens
            float max_v = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < row_vocab; ++j) {
                if (logits_ptr[j] > max_v) max_v = logits_ptr[j];
            }
            if (std::isfinite(max_v)) {
                double z_all = 0.0;
                for (size_t j = 0; j < row_vocab; ++j) {
                    const float d = logits_ptr[j] - max_v;
                    if (d > -30.0f) z_all += std::exp(static_cast<double>(d));
                }
                double z_cand = 0.0;
                for (size_t c = 0; c < slot.decision_candidate_tokens.size(); ++c) {
                    bool dup = false;
                    for (size_t p = 0; p < c; ++p) {
                        if (slot.decision_candidate_tokens[p] == slot.decision_candidate_tokens[c]) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        const float d = cand_logits[c] - max_v;
                        if (d > -30.0f) z_cand += std::exp(static_cast<double>(d));
                    }
                }
                if (z_all > 0.0) {
                    label_mass = static_cast<float>(std::clamp(z_cand / z_all, 0.0, 1.0));
                }
            }
        }
        if (slot.on_decision_logits) {
            decision_callbacks.push_back({slot.on_decision_logits, std::move(cand_logits),
                                          slot.prefix_matched_tokens, label_mass});
        }
        finalize_slot_locked(slot, FinishReason::Stop, /*emit_terminal_callback=*/true,
                             callbacks, complete_callbacks);
        ++summary.requests_completed;
        return;
    }

    // Final prompt chunk done! Sample first generated token and transition to Decoding (or finish).
    if (slot.sampling_params.max_tokens == 0) {
        finalize_slot_locked(slot, FinishReason::Length, /*emit_terminal_callback=*/true,
                             callbacks, complete_callbacks);
        ++summary.requests_completed;
        return;
    }

    const size_t vocab = backend_->vocab_size();
    const bool has_penalties = (slot.sampling_params.presence_penalty != 0.0f ||
                                slot.sampling_params.repetition_penalty != 1.0f ||
                                has_mask_pf);
    const bool use_gpu_argmax = (slot.sampling_params.temperature <= 0.0f && !has_penalties &&
                                 out.last_argmax >= 0 && static_cast<size_t>(out.last_argmax) < vocab);
    const bool use_gpu_topk = (slot.sampling_params.temperature > 0.0f && !has_penalties &&
                               slot.sampling_params.top_k > 0 && slot.sampling_params.top_k <= 64 &&
                               !out.last_topk_ids.empty() &&
                               out.last_topk_ids.size() == out.last_topk_vals.size());
    const bool use_gpu_topk_z = (slot.sampling_params.temperature > 0.0f && !has_penalties &&
                                 slot.sampling_params.top_k == 0 &&
                                 slot.sampling_params.min_p <= 0.0f &&
                                 out.last_exp_sum > 0.0f &&
                                 !out.last_topk_ids.empty() &&
                                 out.last_topk_ids.size() == out.last_topk_vals.size());

    int32_t tok0 = 0;
    bool sampled_fast = false;
    if (use_gpu_argmax) {
        tok0 = out.last_argmax;
        sampled_fast = true;
    } else if (use_gpu_topk) {
        const auto p0 = detail::build_filtered_distribution_from_topk(
            out.last_topk_ids.data(), out.last_topk_vals.data(),
            out.last_topk_ids.size(), slot.sampling_params);
        tok0 = p0.sample(slot.rng);
        sampled_fast = true;
    } else if (use_gpu_topk_z) {
        const bool use_topp = (slot.sampling_params.top_p > 0.0f && slot.sampling_params.top_p < 1.0f);
        if (use_topp) {
            const auto p0 = detail::build_filtered_distribution_from_topk_with_z(
                out.last_topk_ids.data(), out.last_topk_vals.data(),
                out.last_topk_ids.size(), out.last_exp_sum, slot.sampling_params);
            if (!p0.ids.empty()) {
                tok0 = p0.sample(slot.rng);
                sampled_fast = true;
            }
        } else {
            const size_t row_vocab = (out.last_logits_vocab > 0) ? out.last_logits_vocab : vocab;
            const float* logits_ptr = out.last_logits_view
                                          ? out.last_logits_view
                                          : (out.last_logits.size() >= row_vocab ? out.last_logits.data() : nullptr);
            tok0 = detail::sample_full_softmax_from_topk_with_z(
                out.last_topk_ids.data(), out.last_topk_vals.data(),
                out.last_topk_ids.size(), out.last_exp_sum,
                logits_ptr, row_vocab, slot.sampling_params, slot.rng);
            sampled_fast = true;
        }
    }
    if (!sampled_fast) {
        const size_t row_vocab = (out.last_logits_vocab > 0) ? out.last_logits_vocab : vocab;
        const float* logits_ptr = out.last_logits_view
                                      ? out.last_logits_view
                                      : (out.last_logits.size() >= row_vocab ? out.last_logits.data() : nullptr);
        if (!logits_ptr) {
            finalize_slot_locked(slot, FinishReason::Error, /*emit_terminal_callback=*/true,
                                 callbacks, complete_callbacks);
            ++summary.requests_completed;
            return;
        }
        std::vector<float> masked_pf_logits;
        const float* sample_ptr = logits_ptr;
        if (slot.apply_logit_mask) {
            masked_pf_logits.assign(logits_ptr, logits_ptr + row_vocab);
            slot.apply_logit_mask(masked_pf_logits.data(), row_vocab, out.last_id_map);
            sample_ptr = masked_pf_logits.data();
        }
        // Reuse exact verify_speculative with K=0 so sampling matches speculative verification 100%!
        const SpeculativeVerifyResult first_res = verify_speculative(
            std::span<const int32_t>{},
            sample_ptr,
            nullptr,
            row_vocab,
            slot.sampling_params,
            slot.rng,
            &slot.seen_counts,
            {},
            {},
            {},
            out.last_id_map
        );
        tok0 = first_res.emitted_tokens[0];
    }
    if (slot.on_token_accepted) {
        slot.on_token_accepted(tok0);
    }

    const auto now = std::chrono::steady_clock::now();
    slot.first_token_at = now;
    slot.has_first_token = true;
    slot.ttft_ms = elapsed_ms(slot.admitted_at, now);
    sum_ttft_ms_ += slot.ttft_ms;
    ++count_ttft_samples_;

    if (is_stop_token(slot.sampling_params, tok0)) {
        if (slot.on_delta) {
            callbacks.push_back({slot.on_delta, tok0, true, FinishReason::Stop});
            slot.delta_finished_sent = true;
        }
        finalize_slot_locked(slot, FinishReason::Stop, /*emit_terminal_callback=*/false,
                             callbacks, complete_callbacks);
        ++summary.requests_completed;
        return;
    }

    if (slot.think_open_armed) {
        slot.think_open_armed = false;
        if (tok0 == slot.think_open_token_id) {
            slot.in_thinking = true;
        } else {
            slot.in_thinking = false;
        }
    } else if (slot.in_thinking) {
        if (tok0 == slot.think_close_token_id) {
            slot.in_thinking = false;
        } else {
            ++slot.thinking_tokens_used;
        }
    }

    slot.generated_ids.push_back(tok0);
    ++slot.seen_counts[tok0];
    ++total_gen_tokens_;
    ++summary.tokens_emitted;

    if (slot.generated_ids.size() >= slot.sampling_params.max_tokens ||
        slot.seq_len + 1u >= config_.max_seq_len) {
        if (slot.on_delta) {
            callbacks.push_back({slot.on_delta, tok0, true, FinishReason::Length});
            slot.delta_finished_sent = true;
        }
        finalize_slot_locked(slot, FinishReason::Length, /*emit_terminal_callback=*/false,
                             callbacks, complete_callbacks);
        ++summary.requests_completed;
        return;
    }

    if (slot.on_delta) {
        callbacks.push_back({slot.on_delta, tok0, false, FinishReason::None});
    }

    // Prepare for Decoding phase + initial MTP3 draft!
    slot.pending_committed_token = tok0;
    slot.pending_draft_tokens.clear();
    slot.pending_draft_logits.clear();
    slot.pending_draft_dists.clear();
    slot.phase = SlotPhase::Decoding;

    uint32_t active_decoders = 1u;
    for (const auto& other : slots_) {
        if (other.slot_id != slot.slot_id && other.phase == SlotPhase::Decoding) {
            if (!config_.mtp_same_variant_only ||
                (other.profile == slot.profile && other.exec_variant == slot.exec_variant)) {
                ++active_decoders;
            }
        }
    }
    const uint32_t eff_k = slot.mtp_enabled ? effective_mtp_draft_k(slot.mtp_draft_k, active_decoders) : 0u;
    if (eff_k > 0u) {
        const uint32_t rem_gen = slot.sampling_params.max_tokens - static_cast<uint32_t>(slot.generated_ids.size());
        const uint32_t rem_ctx = (config_.max_seq_len > slot.seq_len + 1u)
                                     ? (config_.max_seq_len - slot.seq_len - 1u)
                                     : 0u;
        uint32_t k = std::min<uint32_t>({eff_k, rem_gen, rem_ctx});
        if (slot.in_thinking && slot.max_thinking_tokens > 0u) {
            const uint32_t rem_think = (slot.max_thinking_tokens > slot.thinking_tokens_used)
                                           ? (slot.max_thinking_tokens - slot.thinking_tokens_used)
                                           : 0u;
            k = std::min(k, rem_think);
        }
        if (k > 0) {
            DraftMtp3Request dreq{};
            dreq.slot_id = slot.slot_id;
            dreq.profile = slot.profile;
            dreq.exec_variant = slot.exec_variant;
            dreq.pos = slot.seq_len - 1u;
            dreq.committed_token = tok0;
            dreq.k = k;
            dreq.need_logits = false;
            dreq.return_dists = (slot.sampling_params.temperature > 0.0f);
            dreq.sampling = &slot.sampling_params;
            dreq.rng = &slot.rng;
            dreq.seen_counts = &slot.seen_counts;
            dreq.prompt_tokens = slot.prompt_ids;
            dreq.generated_tokens = slot.generated_ids;

            MtpDraftResult dres = backend_->draft_mtp3(dreq);
            slot.pending_draft_tokens = std::move(dres.draft_tokens);
            if (!dres.draft_dists.empty()) {
                slot.pending_draft_dists = std::move(dres.draft_dists);
                slot.pending_draft_logits.clear();
            } else {
                slot.pending_draft_logits = std::move(dres.draft_logits);
                slot.pending_draft_dists.clear();
            }
        }
    }
}

// ============================================================================
// Unified Batched Decode + MTP3 Verification Step (C <= 8, M <= 32)
// ============================================================================

void ContinuousBatchScheduler::run_decode_batch_step(
    const std::vector<uint32_t>& batch_slot_ids,
    bool allow_burst,
    StepSummary& summary,
    std::vector<DeferredCallback>& callbacks,
    std::vector<DeferredCompleteCallback>& complete_callbacks
) {
    if (batch_slot_ids.empty()) return;

    // Wave 5 Track 5D: C=1 GPU-side multi-token burst decode (eliminates per-token CB submit/wait bubble!)
    if (allow_burst && batch_slot_ids.size() == 1u && backend_->max_single_slot_burst_k() >= 2u) {
        Slot& sl = slots_[batch_slot_ids[0]];
        const bool has_pen = (sl.sampling_params.presence_penalty != 0.0f ||
                              sl.sampling_params.repetition_penalty != 1.0f ||
                              sl.sampling_params.min_p > 0.0f);
        const bool ok_sampling = !has_pen &&
                                 (sl.sampling_params.temperature <= 0.0f ||
                                  (sl.sampling_params.top_k >= 0 && sl.sampling_params.top_k <= 64));
        if (sl.pending_draft_tokens.empty() && ok_sampling && !sl.cancel_requested && !sl.apply_logit_mask) {
            const uint32_t max_k = backend_->max_single_slot_burst_k();
            const uint32_t rem_gen = (sl.sampling_params.max_tokens > sl.generated_ids.size())
                                         ? static_cast<uint32_t>(sl.sampling_params.max_tokens - sl.generated_ids.size())
                                         : 0u;
            const uint32_t rem_ctx = (config_.max_seq_len > sl.seq_len + 1u)
                                         ? (config_.max_seq_len - sl.seq_len - 1u)
                                         : 0u;
            // Never cross a 64-tok page boundary inside a burst so KDA anchors stay exact!
            const uint32_t to_page_end = kKvPageTokens - (sl.seq_len % kKvPageTokens);
            uint32_t burst_k = std::min<uint32_t>({max_k, rem_gen, rem_ctx, to_page_end});
            if (sl.in_thinking && sl.max_thinking_tokens > 0u) {
                const uint32_t rem_think = (sl.max_thinking_tokens > sl.thinking_tokens_used)
                                               ? (sl.max_thinking_tokens - sl.thinking_tokens_used)
                                               : 0u;
                burst_k = std::min(burst_k, rem_think);
            }
            if (burst_k >= 2u && ensure_slot_pages(sl, sl.seq_len + burst_k)) {
                const std::vector<uint32_t> pages = sl.all_page_ids();
                DecodeBurstInput bin{};
                bin.slot_id = sl.slot_id;
                bin.profile = sl.profile;
                bin.exec_variant = sl.exec_variant;
                bin.past_len = sl.seq_len;
                bin.committed_token = sl.pending_committed_token;
                bin.burst_k = burst_k;
                bin.kv_page_ids = pages;
                bin.sampling_params = sl.sampling_params;
                bin.rng_seed = sl.rng();

                DecodeBurstResult bres = backend_->decode_burst_single(bin);
                if (!bres.emitted_tokens.empty()) {
                    summary.did_work = true;
                    summary.ran_decode_batch = true;
                    summary.decode_batch_slots = 1u;
                    summary.decode_batch_input_tokens = static_cast<uint32_t>(bres.emitted_tokens.size());

                    const auto now = std::chrono::steady_clock::now();
                    apply_pending_cancels_locked();
                    if (sl.cancel_requested) {
                        finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                                             callbacks, complete_callbacks);
                        ++summary.requests_completed;
                        return;
                    }

                    const uint32_t old_seq_len = sl.seq_len;
                    bool finished = false;
                    FinishReason finish_reason = FinishReason::None;
                    int32_t last_emitted = -1;
                    uint32_t steps_consumed = 0u;

                    for (size_t j = 0; j < bres.emitted_tokens.size(); ++j) {
                        const int32_t tok = bres.emitted_tokens[j];
                        steps_consumed = static_cast<uint32_t>(j + 1u);

                        if (is_stop_token(sl.sampling_params, tok)) {
                            finished = true;
                            finish_reason = FinishReason::Stop;
                            if (sl.on_delta) {
                                callbacks.push_back({sl.on_delta, tok, true, FinishReason::Stop});
                                sl.delta_finished_sent = true;
                            }
                            break;
                        }

                        if (sl.in_thinking) {
                            if (tok == sl.think_close_token_id) {
                                sl.in_thinking = false;
                            } else {
                                ++sl.thinking_tokens_used;
                            }
                        }

                        if (sl.on_token_accepted) {
                sl.on_token_accepted(tok);
            }
            sl.generated_ids.push_back(tok);
                        ++sl.seen_counts[tok];
                        ++total_gen_tokens_;
                        ++summary.tokens_emitted;
                        last_emitted = tok;

                        const uint32_t next_seq = old_seq_len + steps_consumed;
                        const bool hit_max_tok = (sl.generated_ids.size() >= sl.sampling_params.max_tokens);
                        const bool hit_max_ctx = (next_seq + 1u >= config_.max_seq_len);
                        if (hit_max_tok || hit_max_ctx) {
                            finished = true;
                            finish_reason = FinishReason::Length;
                            if (sl.on_delta) {
                                callbacks.push_back({sl.on_delta, tok, true, FinishReason::Length});
                                sl.delta_finished_sent = true;
                            }
                            break;
                        }

                        if (sl.on_delta) {
                            callbacks.push_back({sl.on_delta, tok, false, FinishReason::None});
                        }
                    }

                    const double dec_ms = elapsed_ms(sl.first_token_at, now);
                    if (dec_ms > 0.0 && sl.generated_ids.size() > 1) {
                        sl.decode_tok_s = 1000.0 * static_cast<double>(sl.generated_ids.size() - 1) / dec_ms;
                    }

                    sl.seq_len = old_seq_len + steps_consumed;
                    if (config_.commit_generated_pages) {
                        // Only commit pages/anchors when GPU state matches sl.seq_len cleanly
                        if (steps_consumed == static_cast<uint32_t>(bres.emitted_tokens.size()) || !finished) {
                            commit_completed_pages_and_anchors(sl, finished && sl.is_turn_boundary);
                        }
                    }

                    if (finished) {
                        finalize_slot_locked(sl, finish_reason, /*emit_terminal_callback=*/false,
                                             callbacks, complete_callbacks);
                        ++summary.requests_completed;
                        return;
                    }

                    // Prepare next step and immediately probe N-gram drafter so code edits seamlessly
                    // switch back into 900-1100 tok/s speculative verify on the very next tick!
                    sl.pending_committed_token = last_emitted;
                    sl.pending_draft_tokens.clear();
                    sl.pending_draft_logits.clear();
                    sl.pending_draft_dists.clear();

                    uint32_t burst_active_decoders = 1u;
                    for (const auto& other : slots_) {
                        if (other.slot_id != sl.slot_id && other.phase == SlotPhase::Decoding) {
                            if (!config_.mtp_same_variant_only ||
                                (other.profile == sl.profile && other.exec_variant == sl.exec_variant)) {
                                ++burst_active_decoders;
                            }
                        }
                    }
                    const uint32_t eff_k =
                        sl.mtp_enabled ? effective_mtp_draft_k(sl.mtp_draft_k, burst_active_decoders) : 0u;
                    if (eff_k > 0u) {
                        const uint32_t rem_g2 = sl.sampling_params.max_tokens - static_cast<uint32_t>(sl.generated_ids.size());
                        const uint32_t rem_c2 = (config_.max_seq_len > sl.seq_len + 1u)
                                                    ? (config_.max_seq_len - sl.seq_len - 1u)
                                                    : 0u;
                        uint32_t k = std::min<uint32_t>({eff_k, rem_g2, rem_c2});
                        if (sl.in_thinking && sl.max_thinking_tokens > 0u) {
                            const uint32_t rem_t2 = (sl.max_thinking_tokens > sl.thinking_tokens_used)
                                                        ? (sl.max_thinking_tokens - sl.thinking_tokens_used)
                                                        : 0u;
                            k = std::min(k, rem_t2);
                        }
                        if (k > 0u) {
                            DraftMtp3Request dreq{};
                            dreq.slot_id = sl.slot_id;
                            dreq.profile = sl.profile;
                            dreq.exec_variant = sl.exec_variant;
                            dreq.pos = sl.seq_len - 1u;
                            dreq.committed_token = sl.pending_committed_token;
                            dreq.k = k;
                            dreq.need_logits = false;
                            dreq.return_dists = (sl.sampling_params.temperature > 0.0f);
                            dreq.sampling = &sl.sampling_params;
                            dreq.rng = &sl.rng;
                            dreq.seen_counts = &sl.seen_counts;
                            dreq.prompt_tokens = sl.prompt_ids;
                            dreq.generated_tokens = sl.generated_ids;
                            auto dres = backend_->draft_mtp3(dreq);
                            sl.pending_draft_tokens = std::move(dres.draft_tokens);
                            if (!dres.draft_dists.empty()) {
                                sl.pending_draft_dists = std::move(dres.draft_dists);
                            } else {
                                sl.pending_draft_logits = std::move(dres.draft_logits);
                            }
                        }
                    }
                    return;
                }
            }
        }
    }

    const size_t vocab = backend_->vocab_size();

    // Ensure physical KV pages exist for all slots in this unified decode+verify batch
    std::vector<uint32_t> active_ids;
    active_ids.reserve(batch_slot_ids.size());
    std::vector<std::vector<uint32_t>> page_lists;
    page_lists.reserve(batch_slot_ids.size());
    std::vector<DecodeVerifySlotInput> inputs;
    inputs.reserve(batch_slot_ids.size());

    uint32_t total_m = 0;
    for (uint32_t sid : batch_slot_ids) {
        Slot& sl = slots_[sid];
        uint32_t k_steps = 1u + static_cast<uint32_t>(sl.pending_draft_tokens.size());
        if (!ensure_slot_pages(sl, sl.seq_len + k_steps)) {
            if (k_steps > 1u && ensure_slot_pages(sl, sl.seq_len + 1u)) {
                // Under extreme KV pressure, drop speculative drafts so this decoder can finish and free pages
                sl.pending_draft_tokens.clear();
                sl.pending_draft_logits.clear();
                sl.pending_draft_dists.clear();
                k_steps = 1u;
            } else {
                continue;
            }
        }
        active_ids.push_back(sid);
        page_lists.push_back(sl.all_page_ids());
        total_m += k_steps;
    }

    if (active_ids.empty()) return;

    for (size_t i = 0; i < active_ids.size(); ++i) {
        const Slot& sl = slots_[active_ids[i]];
        // A CPU mask must run before top-k selection and softmax normalization.
        const bool gpu_sampling = (sl.sampling_params.temperature > 0.0f &&
                                   sl.sampling_params.presence_penalty == 0.0f &&
                                   sl.sampling_params.repetition_penalty == 1.0f &&
                                   !sl.apply_logit_mask);
        const bool can_gpu_topk = (gpu_sampling &&
                                   sl.sampling_params.top_k > 0 &&
                                   sl.sampling_params.top_k <= 64);
        DecodeVerifySlotInput in{};
        in.slot_id = sl.slot_id;
        in.profile = sl.profile;
        in.exec_variant = sl.exec_variant;
        in.past_len = sl.seq_len;
        in.committed_token = sl.pending_committed_token;
        in.draft_tokens = sl.pending_draft_tokens;
        in.kv_page_ids = page_lists[i];
        in.gpu_top_k = can_gpu_topk ? sl.sampling_params.top_k : 0;
        in.gpu_inv_temp = gpu_sampling ? (1.0f / sl.sampling_params.temperature) : 0.0f;
        in.allow_compact_shortlist = true;
        inputs.push_back(in);
    }

    std::vector<DecodeVerifySlotOutput> outputs;
    try {
        outputs = backend_->decode_verify_batch(inputs);
    } catch (...) {
        log_current_exception("decode_verify_batch failed for " + std::to_string(active_ids.size()) + " slot(s)");
        for (uint32_t sid : active_ids) {
            Slot& sl = slots_[sid];
            if (sl.phase != SlotPhase::Empty) {
                finalize_slot_locked(sl, FinishReason::Error, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
                ++summary.requests_completed;
            }
        }
        summary.did_work = true;
        return;
    }

    summary.did_work = true;
    summary.ran_decode_batch = true;
    summary.decode_batch_slots = static_cast<uint32_t>(active_ids.size());
    summary.decode_batch_input_tokens = total_m;

    const auto now = std::chrono::steady_clock::now();
    apply_pending_cancels_locked();

    enum class VerifyOutcomeKind : uint8_t {
        Cancelled = 0,
        Error = 1,
        Finished = 2,
        Continuing = 3,
    };
    struct SlotVerifyOutcome {
        uint32_t slot_id = 0;
        VerifyOutcomeKind kind = VerifyOutcomeKind::Continuing;
        FinishReason finish_reason = FinishReason::None;
        int32_t last_emitted = -1;
        int32_t terminal_token = -1;
        bool has_terminal_delta = false;
    };

    std::vector<CommitVerifySlotInput> pending_commits;
    pending_commits.reserve(active_ids.size());
    std::vector<SlotVerifyOutcome> outcomes;
    outcomes.reserve(active_ids.size());
    std::vector<DeferredCallback> pending_deltas;
    pending_deltas.reserve(active_ids.size() * 4u);

    // Phase 1: Verify ALL slots while zero-copy target_logits_view pointers remain valid (zero backend calls!).
    for (size_t i = 0; i < active_ids.size(); ++i) {
        const uint32_t sid = active_ids[i];
        Slot& sl = slots_[sid];

        if (sl.cancel_requested) {
            outcomes.push_back({sid, VerifyOutcomeKind::Cancelled, FinishReason::Cancelled, -1, -1, false});
            continue;
        }

        // Locate matching output for this slot_id
        const DecodeVerifySlotOutput* out = nullptr;
        if (i < outputs.size() && outputs[i].slot_id == sid) {
            out = &outputs[i];
        } else {
            for (const auto& candidate : outputs) {
                if (candidate.slot_id == sid) {
                    out = &candidate;
                    break;
                }
            }
        }

        const uint32_t K = static_cast<uint32_t>(sl.pending_draft_tokens.size());
        const bool has_mask = static_cast<bool>(sl.apply_logit_mask);
        const bool has_penalties = (sl.sampling_params.presence_penalty != 0.0f ||
                                    sl.sampling_params.repetition_penalty != 1.0f ||
                                    has_mask);
        const bool use_argmax = (out != nullptr && sl.sampling_params.temperature <= 0.0f && !has_penalties &&
                                 out->target_argmax.size() >= size_t(K + 1u));
        const size_t row_vocab = (out != nullptr && out->target_row_vocab > 0) ? out->target_row_vocab : vocab;
        const int32_t* target_id_map = (out != nullptr) ? out->target_id_map : nullptr;

        // Fast Path B0: Build exact double-precision p_dist from GPU-extracted sorted top-K (ZERO 157K/248K CPU scans!)
        //   - B0a: top_k in [1, 64] -> exact Top-K (+ optional top_p)
        //   - B0b: top_k == 0, top_p < 1.0, target_exp_sums present -> exact nucleus if covered by top-64
        //   - B0c: top_k == 0, top_p >= 1.0, target_exp_sums present & (K==0 or 1-hot drafts) -> exact O(64) softmax!
        std::vector<detail::FilteredDistribution> pre_p_storage;
        bool all_pre_p = false;
        const bool has_gpu_topk_bufs = (out != nullptr && sl.sampling_params.temperature > 0.0f && !has_penalties &&
                                        out->target_topk_stride > 0u &&
                                        out->target_topk_counts.size() >= size_t(K + 1u) &&
                                        out->target_topk_ids.size() >= size_t(K + 1u) * size_t(out->target_topk_stride) &&
                                        out->target_topk_vals.size() >= size_t(K + 1u) * size_t(out->target_topk_stride));
        if (has_gpu_topk_bufs && sl.sampling_params.top_k > 0 && sl.sampling_params.top_k <= 64) {
            pre_p_storage.resize(size_t(K + 1u));
            all_pre_p = true;
            for (uint32_t r = 0; r <= K; ++r) {
                const uint32_t cnt = out->target_topk_counts[r];
                if (cnt == 0u || cnt > out->target_topk_stride) {
                    all_pre_p = false;
                } else {
                    const size_t off_r = size_t(r) * size_t(out->target_topk_stride);
                    pre_p_storage[r] = detail::build_filtered_distribution_from_topk(
                        out->target_topk_ids.data() + off_r,
                        out->target_topk_vals.data() + off_r,
                        cnt,
                        sl.sampling_params
                    );
                    if (pre_p_storage[r].ids.empty()) all_pre_p = false;
                }
            }
        } else if (has_gpu_topk_bufs && sl.sampling_params.top_k == 0 &&
                   sl.sampling_params.min_p <= 0.0f &&
                   sl.sampling_params.top_p > 0.0f && sl.sampling_params.top_p < 1.0f &&
                   out->target_exp_sums.size() >= size_t(K + 1u)) {
            pre_p_storage.resize(size_t(K + 1u));
            all_pre_p = true;
            for (uint32_t r = 0; r <= K; ++r) {
                const uint32_t cnt = out->target_topk_counts[r];
                if (cnt == 0u || cnt > out->target_topk_stride) {
                    all_pre_p = false;
                } else {
                    const size_t off_r = size_t(r) * size_t(out->target_topk_stride);
                    pre_p_storage[r] = detail::build_filtered_distribution_from_topk_with_z(
                        out->target_topk_ids.data() + off_r,
                        out->target_topk_vals.data() + off_r,
                        cnt,
                        out->target_exp_sums[r],
                        sl.sampling_params
                    );
                    if (pre_p_storage[r].ids.empty()) all_pre_p = false;
                }
            }
        }

        const float* target_logits_ptr = nullptr;
        if (out != nullptr) {
            const bool has_view = (out->target_logits_view != nullptr) &&
                                  (out->target_logits_count == 0 ||
                                   out->target_logits_count >= size_t(K + 1u) * row_vocab);
            if (has_view) {
                target_logits_ptr = out->target_logits_view;
            } else if (out->target_logits.size() >= size_t(K + 1u) * row_vocab) {
                target_logits_ptr = out->target_logits.data();
            }
        }

        // Check if B0c (exact O(64) full-softmax with GPU Z) applies: K == 0 or deterministic 1-hot N-gram drafts!
        bool can_b0c = (has_gpu_topk_bufs && target_id_map == nullptr &&
                        sl.sampling_params.top_k == 0 &&
                        sl.sampling_params.min_p <= 0.0f &&
                        !(sl.sampling_params.top_p > 0.0f && sl.sampling_params.top_p < 1.0f) &&
                        out->target_exp_sums.size() >= size_t(K + 1u));
        if (can_b0c && K > 0u) {
            if (sl.pending_draft_dists.size() < size_t(K)) {
                can_b0c = false;
            } else {
                for (uint32_t r = 0; r < K; ++r) {
                    const auto& qd = sl.pending_draft_dists[r];
                    if (qd.dense || qd.ids.size() != 1u || qd.ids[0] != sl.pending_draft_tokens[r] ||
                        qd.probs.size() != 1u || qd.probs[0] < 0.999999) {
                        can_b0c = false;
                        break;
                    }
                }
            }
        }

        if (!out || (!use_argmax && !all_pre_p && !can_b0c && !target_logits_ptr)) {
            outcomes.push_back({sid, VerifyOutcomeKind::Error, FinishReason::Error, -1, -1, false});
            continue;
        }

        SpeculativeVerifyResult vres{};
        bool did_b0c = false;
        if (can_b0c) {
            did_b0c = try_verify_speculative_onehot_topk_z(
                sl.pending_draft_tokens,
                target_logits_ptr,
                row_vocab,
                out->target_topk_ids.data(),
                out->target_topk_vals.data(),
                out->target_topk_counts.data(),
                out->target_topk_stride,
                out->target_exp_sums.data(),
                sl.sampling_params,
                sl.rng,
                vres);
        }
        if (!did_b0c) {
            const float* draft_logits_ptr = sl.pending_draft_logits.empty() ? nullptr : sl.pending_draft_logits.data();
            const std::span<const detail::FilteredDistribution> pre_q = sl.pending_draft_dists;
            const std::span<const int32_t> pre_argmax =
                use_argmax ? std::span<const int32_t>(out->target_argmax) : std::span<const int32_t>{};
            const std::span<const detail::FilteredDistribution> pre_p =
                pre_p_storage.empty() ? std::span<const detail::FilteredDistribution>{}
                                      : std::span<const detail::FilteredDistribution>(pre_p_storage);

            std::vector<float> masked_dec_logits;
            const float* sample_target_ptr = target_logits_ptr;
            if (sl.apply_logit_mask && target_logits_ptr != nullptr && K == 0u) {
                masked_dec_logits.assign(target_logits_ptr, target_logits_ptr + row_vocab);
                sl.apply_logit_mask(masked_dec_logits.data(), row_vocab, target_id_map);
                sample_target_ptr = masked_dec_logits.data();
            }

            vres = verify_speculative(
                sl.pending_draft_tokens,
                sample_target_ptr,
                draft_logits_ptr,
                row_vocab,
                sl.sampling_params,
                sl.rng,
                &sl.seen_counts,
                pre_q,
                pre_argmax,
                pre_p,
                target_id_map
            );
        }

        sl.mtp_drafted += vres.num_drafted;
        sl.mtp_accepted += vres.num_accepted;
        total_mtp_drafted_ += vres.num_drafted;
        total_mtp_accepted_ += vres.num_accepted;

        const uint32_t old_seq_len = sl.seq_len;
        bool finished = false;
        bool forced_think_close = false;
        FinishReason finish_reason = FinishReason::None;
        uint32_t effective_accepted = 0;
        int32_t last_emitted = -1;
        int32_t terminal_token = -1;
        bool has_terminal_delta = false;

        for (size_t j = 0; j < vres.emitted_tokens.size(); ++j) {
            int32_t tok = vres.emitted_tokens[j];
            bool forced_close_this_tok = false;
            if (sl.in_thinking && sl.max_thinking_tokens > 0u &&
                sl.thinking_tokens_used >= sl.max_thinking_tokens) {
                if (tok != sl.think_close_token_id) {
                    tok = sl.think_close_token_id;
                    forced_close_this_tok = true;
                    forced_think_close = true;
                    sl.thinking_capped = true;
                }
                sl.in_thinking = false;
            }

            if (is_stop_token(sl.sampling_params, tok)) {
                finished = true;
                finish_reason = FinishReason::Stop;
                if (sl.on_delta) {
                    terminal_token = tok;
                    has_terminal_delta = true;
                }
                break;
            }

            if (sl.in_thinking) {
                if (tok == sl.think_close_token_id) {
                    sl.in_thinking = false;
                } else {
                    ++sl.thinking_tokens_used;
                }
            }

            if (sl.on_token_accepted) {
                sl.on_token_accepted(tok);
            }
            sl.generated_ids.push_back(tok);
            ++sl.seen_counts[tok];
            ++total_gen_tokens_;
            ++summary.tokens_emitted;
            last_emitted = tok;

            if (!forced_close_this_tok && j < vres.num_accepted) {
                effective_accepted = static_cast<uint32_t>(j + 1u);
            }

            const uint32_t next_committed_seq = forced_close_this_tok
                ? (old_seq_len + 1u + effective_accepted)
                : (old_seq_len + 1u + static_cast<uint32_t>(j));
            const bool hit_max_tok = (sl.generated_ids.size() >= sl.sampling_params.max_tokens);
            const bool hit_max_ctx = (next_committed_seq + 1u >= config_.max_seq_len);
            if (hit_max_tok || hit_max_ctx) {
                finished = true;
                finish_reason = FinishReason::Length;
                if (sl.on_delta) {
                    terminal_token = tok;
                    has_terminal_delta = true;
                }
                break;
            }

            if (sl.on_delta) {
                pending_deltas.push_back({sl.on_delta, tok, false, FinishReason::None});
            }
            if (forced_close_this_tok) {
                break;
            }
        }

        // Update live per-slot decode throughput
        const double dec_ms = elapsed_ms(sl.first_token_at, now);
        if (dec_ms > 0.0 && sl.generated_ids.size() > 1) {
            sl.decode_tok_s = 1000.0 * static_cast<double>(sl.generated_ids.size() - 1) / dec_ms;
        }

        const uint32_t eff_accepted = (finished || forced_think_close) ? effective_accepted : vres.num_accepted;
        const uint32_t committed_seq = old_seq_len + 1u + eff_accepted;
        sl.seq_len = committed_seq;

        pending_commits.push_back(CommitVerifySlotInput{
            sid, committed_seq, vres.num_drafted, eff_accepted
        });
        outcomes.push_back({
            sid,
            finished ? VerifyOutcomeKind::Finished : VerifyOutcomeKind::Continuing,
            finish_reason,
            last_emitted,
            terminal_token,
            has_terminal_delta
        });
    }

    // Phase 2: Commit ALL verified slots in ONE batched backend call, then emit deltas & finalize!
    if (!pending_commits.empty()) {
        try {
            backend_->commit_slots_verify_batch(pending_commits);
        } catch (...) {
            log_current_exception("commit_slots_verify_batch failed for " +
                                  std::to_string(pending_commits.size()) + " slot(s)");
            for (const auto& oc : outcomes) {
                Slot& sl = slots_[oc.slot_id];
                if (sl.phase == SlotPhase::Empty) continue;
                const FinishReason r = (oc.kind == VerifyOutcomeKind::Cancelled)
                                           ? FinishReason::Cancelled
                                           : FinishReason::Error;
                finalize_slot_locked(sl, r, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
                ++summary.requests_completed;
            }
            return;
        }
    }

    // Backend commit succeeded: publish non-terminal deltas and record terminal deltas now.
    for (auto& d : pending_deltas) {
        callbacks.push_back(std::move(d));
    }
    for (const auto& oc : outcomes) {
        if (oc.kind == VerifyOutcomeKind::Finished && oc.has_terminal_delta) {
            Slot& sl = slots_[oc.slot_id];
            if (sl.on_delta) {
                callbacks.push_back({sl.on_delta, oc.terminal_token, true, oc.finish_reason});
                sl.delta_finished_sent = true;
            }
        }
    }

    // Count continuing decoders across the whole scheduler for adaptive MTP3 draft depth on the next step
    uint32_t next_active_decoders = 0u;
    for (const auto& oc : outcomes) {
        if (oc.kind == VerifyOutcomeKind::Continuing) ++next_active_decoders;
    }
    for (const auto& s : slots_) {
        if (s.phase == SlotPhase::Decoding &&
            std::find(active_ids.begin(), active_ids.end(), s.slot_id) == active_ids.end()) {
            ++next_active_decoders;
        }
    }
    auto next_active_decoders_for = [&](ModelProfile prof, uint8_t variant) -> uint32_t {
        if (!config_.mtp_same_variant_only) {
            return next_active_decoders;
        }
        uint32_t cnt = 0u;
        for (const auto& oc : outcomes) {
            if (oc.kind == VerifyOutcomeKind::Continuing) {
                const Slot& s = slots_[oc.slot_id];
                if (s.profile == prof && s.exec_variant == variant) ++cnt;
            }
        }
        for (const auto& s : slots_) {
            if (s.phase == SlotPhase::Decoding &&
                s.profile == prof && s.exec_variant == variant &&
                std::find(active_ids.begin(), active_ids.end(), s.slot_id) == active_ids.end()) {
                ++cnt;
            }
        }
        return cnt;
    };

    std::vector<DraftMtp3Request> draft_reqs;
    draft_reqs.reserve(active_ids.size());

    for (const auto& oc : outcomes) {
        Slot& sl = slots_[oc.slot_id];

        if (oc.kind == VerifyOutcomeKind::Cancelled || oc.kind == VerifyOutcomeKind::Error) {
            finalize_slot_locked(sl, oc.finish_reason, /*emit_terminal_callback=*/true,
                                 callbacks, complete_callbacks);
            ++summary.requests_completed;
            continue;
        }

        const bool finished = (oc.kind == VerifyOutcomeKind::Finished);
        if (config_.commit_generated_pages) {
            commit_completed_pages_and_anchors(sl, finished && sl.is_turn_boundary);
        }

        if (finished) {
            finalize_slot_locked(sl, oc.finish_reason, /*emit_terminal_callback=*/false,
                                 callbacks, complete_callbacks);
            ++summary.requests_completed;
            continue;
        }

        // Prepare next step and enqueue MTP3 draft request for batched execution
        sl.pending_committed_token = oc.last_emitted;
        sl.pending_draft_tokens.clear();
        sl.pending_draft_logits.clear();
        sl.pending_draft_dists.clear();

        const uint32_t slot_active_decoders = next_active_decoders_for(sl.profile, sl.exec_variant);
        const uint32_t eff_k = sl.mtp_enabled ? effective_mtp_draft_k(sl.mtp_draft_k, slot_active_decoders) : 0u;
        if (eff_k > 0u) {
            const uint32_t rem_gen = sl.sampling_params.max_tokens - static_cast<uint32_t>(sl.generated_ids.size());
            const uint32_t rem_ctx = (config_.max_seq_len > sl.seq_len + 1u)
                                         ? (config_.max_seq_len - sl.seq_len - 1u)
                                         : 0u;
            uint32_t k = std::min<uint32_t>({eff_k, rem_gen, rem_ctx});
            if (sl.in_thinking && sl.max_thinking_tokens > 0u) {
                const uint32_t rem_think = (sl.max_thinking_tokens > sl.thinking_tokens_used)
                                               ? (sl.max_thinking_tokens - sl.thinking_tokens_used)
                                               : 0u;
                k = std::min(k, rem_think);
            }
            if (k > 0) {
                DraftMtp3Request dreq{};
                dreq.slot_id = oc.slot_id;
                dreq.profile = sl.profile;
                dreq.exec_variant = sl.exec_variant;
                dreq.pos = sl.seq_len - 1u;
                dreq.committed_token = sl.pending_committed_token;
                dreq.k = k;
                dreq.need_logits = false;
                dreq.return_dists = (sl.sampling_params.temperature > 0.0f);
                dreq.sampling = &sl.sampling_params;
                dreq.rng = &sl.rng;
                dreq.seen_counts = &sl.seen_counts;
                dreq.prompt_tokens = sl.prompt_ids;
                dreq.generated_tokens = sl.generated_ids;
                draft_reqs.push_back(dreq);
            }
        }
    }

    // Phase 3: Draft next K tokens across ALL continuing slots in ONE batched backend dispatch!
    if (!draft_reqs.empty()) {
        try {
            std::vector<MtpDraftResult> draft_results = backend_->draft_mtp3_batch(draft_reqs);
            for (size_t di = 0; di < draft_reqs.size() && di < draft_results.size(); ++di) {
                Slot& sl = slots_[draft_reqs[di].slot_id];
                auto& dres = draft_results[di];
                sl.pending_draft_tokens = std::move(dres.draft_tokens);
                if (!dres.draft_dists.empty()) {
                    sl.pending_draft_dists = std::move(dres.draft_dists);
                    sl.pending_draft_logits.clear();
                } else {
                    sl.pending_draft_logits = std::move(dres.draft_logits);
                    sl.pending_draft_dists.clear();
                }
            }
        } catch (...) {
            log_current_exception("draft_mtp3_batch failed for " +
                                  std::to_string(draft_reqs.size()) + " slot(s)");
            for (const auto& dr : draft_reqs) {
                Slot& sl = slots_[dr.slot_id];
                if (sl.phase != SlotPhase::Empty) {
                    finalize_slot_locked(sl, FinishReason::Error, /*emit_terminal_callback=*/true,
                                         callbacks, complete_callbacks);
                    ++summary.requests_completed;
                }
            }
        }
    }
}

// ============================================================================
// Main Scheduling Tick
// ============================================================================

StepSummary ContinuousBatchScheduler::step() {
    StepSummary summary{};
    std::vector<DeferredCallback> callbacks;
    std::vector<DeferredAdmitCallback> admit_callbacks;
    std::vector<DeferredCompleteCallback> complete_callbacks;
    std::vector<DeferredDecisionCallback> decision_callbacks;

    // A throwing backend fails only the slots it was working on. Everything after it still runs, so
    // no HTTP thread is left waiting for a terminal callback.
    auto fail_slots = [&](const std::vector<uint32_t>& slot_ids, const std::vector<uint64_t>& request_ids) {
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            Slot& sl = slots_[slot_ids[i]];
            if (sl.phase == SlotPhase::Empty || sl.request_id != request_ids[i]) continue; // Already finalized
            finalize_slot_locked(sl, FinishReason::Error, /*emit_terminal_callback=*/true,
                                 callbacks, complete_callbacks);
            ++summary.requests_completed;
        }
        summary.did_work = true;
    };
    auto prefill_guarded = [&](uint32_t slot_id, bool has_interactive_decoder, bool has_any_decoder) {
        const uint64_t request_id = slots_[slot_id].request_id;
        try {
            run_prefill_step(slot_id, has_interactive_decoder, has_any_decoder,
                             summary, callbacks, complete_callbacks, decision_callbacks);
        } catch (...) {
            log_current_exception("prefill failed for request " + std::to_string(request_id));
            fail_slots({slot_id}, {request_id});
        }
    };
    auto decode_guarded = [&](const std::vector<uint32_t>& slot_ids, bool allow_burst) {
        std::vector<uint64_t> request_ids;
        request_ids.reserve(slot_ids.size());
        for (uint32_t sid : slot_ids) request_ids.push_back(slots_[sid].request_id);
        try {
            run_decode_batch_step(slot_ids, allow_burst, summary, callbacks, complete_callbacks);
        } catch (...) {
            log_current_exception("decode batch of " + std::to_string(slot_ids.size()) + " slot(s) failed");
            fail_slots(slot_ids, request_ids);
        }
    };
    auto admit_guarded = [&]() {
        try {
            admit_pending_locked(summary, callbacks, admit_callbacks, complete_callbacks);
        } catch (...) {
            log_current_exception("request admission failed");
        }
    };

    {
        std::lock_guard<std::mutex> step_lk(step_mu_);

        // 1. Honor any asynchronous cancellations cleanly before scheduling work
        apply_pending_cancels_locked();
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.cancel_requested) {
                finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
                ++summary.requests_completed;
            }
        }

        // 2. Admit waiting requests into free slots (priority-ordered, PrefixCache match + GDN restore)
        admit_guarded();

        // Honor any cancellation that arrived concurrently during admission before running GPU work
        apply_pending_cancels_locked();
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.cancel_requested) {
                finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true,
                                     callbacks, complete_callbacks);
                ++summary.requests_completed;
            }
        }

        // Publish freshly admitted slots immediately so metrics/snapshots see them even during long prefills
        if (!admit_callbacks.empty() || summary.requests_completed > 0) {
            publish_state_locked();
        }

        // 3. Classify active slots into Prefilling vs Decoding
        std::vector<uint32_t> prefilling;
        std::vector<uint32_t> decoding;
        bool has_interactive_decoder = false;
        bool has_interactive_prefill = false;

        for (const auto& sl : slots_) {
            if (sl.phase == SlotPhase::Prefilling) {
                prefilling.push_back(sl.slot_id);
                if (sl.priority == RequestPriority::Interactive) has_interactive_prefill = true;
            } else if (sl.phase == SlotPhase::Decoding) {
                decoding.push_back(sl.slot_id);
                if (sl.priority == RequestPriority::Interactive) has_interactive_decoder = true;
            }
        }

        if (prefilling.empty() && decoding.empty()) {
            // No active work
        } else {
            // Interleaving policy:
            //   - If no decoding slots exist: run prefill (4096 chunks).
            //   - If no prefilling slots exist: run unified batched decode+MTP3 (up to C=8, M<=32).
            //   - If BOTH exist:
            //       * Interactive prefill takes immediate turn for low TTFT unless we just prefilled
            //         while an interactive decoder is also streaming (then alternate 1:1).
            //       * Background/normal prefill interleaves 1 small chunk (512 tok when interactive
            //         decoder active) after `decode_steps_per_prefill` decode batches so streaming
            //         never stutters AND waiting prefill slots never starve!
            bool run_prefill = false;
            if (decoding.empty()) {
                run_prefill = true;
            } else if (prefilling.empty()) {
                run_prefill = false;
            } else if (has_interactive_prefill && (!has_interactive_decoder || consecutive_decode_steps_ >= 1u)) {
                run_prefill = true;
            } else if (consecutive_decode_steps_ >= config_.decode_steps_per_prefill) {
                run_prefill = true;
            }

            bool want_decode = !run_prefill;
            if (run_prefill) {
                // Pick highest-priority prefilling slot (round-robin among equal priorities)
                uint32_t chosen = prefilling[0];
                uint8_t best_prio = static_cast<uint8_t>(slots_[chosen].priority);
                uint32_t best_dist = (chosen + config_.max_slots - prefill_rr_cursor_) % config_.max_slots;
                for (uint32_t sid : prefilling) {
                    const uint8_t pr = static_cast<uint8_t>(slots_[sid].priority);
                    const uint32_t dist = (sid + config_.max_slots - prefill_rr_cursor_) % config_.max_slots;
                    if (pr > best_prio || (pr == best_prio && dist < best_dist)) {
                        chosen = sid;
                        best_prio = pr;
                        best_dist = dist;
                    }
                }
                prefill_rr_cursor_ = (chosen + 1u) % config_.max_slots;

                prefill_guarded(chosen, has_interactive_decoder, !decoding.empty());
                if (summary.did_work) {
                    consecutive_decode_steps_ = 0;
                } else if (!decoding.empty()) {
                    // Prefill could not allocate L1 KV pages; immediately run decode batch in the SAME tick
                    // so active decoders finish and free KV pages (prevents Interactive prefill starvation livelock!).
                    want_decode = true;
                }
            }

            if (want_decode && !decoding.empty()) {
                // Pack up to C=8 profile-homogeneous decoding slots into ONE unified batch
                // with M = sum(1 + K_i) <= max_batch_tokens (32).
                // Keeping Full and Lite micro-batches homogeneous avoids reading W_delta for Lite slots!
                std::sort(decoding.begin(), decoding.end(), [&](uint32_t a, uint32_t b) {
                    const uint8_t pa = static_cast<uint8_t>(slots_[a].priority);
                    const uint8_t pb = static_cast<uint8_t>(slots_[b].priority);
                    if (pa != pb) return pa > pb;
                    const uint32_t da = (a + config_.max_slots - decode_rr_cursor_) % config_.max_slots;
                    const uint32_t db = (b + config_.max_slots - decode_rr_cursor_) % config_.max_slots;
                    return da < db;
                });

                const ModelProfile batch_profile = slots_[decoding[0]].profile;
                const uint8_t batch_variant = slots_[decoding[0]].exec_variant;
                std::vector<uint32_t> packed;
                packed.reserve(decoding.size());
                uint32_t budget_used = 0;
                bool speculative = false;
                uint32_t first_other_profile_sid = UINT32_MAX;
                for (uint32_t sid : decoding) {
                    if (slots_[sid].profile != batch_profile ||
                        slots_[sid].exec_variant != batch_variant) {
                        if (first_other_profile_sid == UINT32_MAX) {
                            first_other_profile_sid = sid;
                        }
                        continue;
                    }
                    if (!packed.empty() && budget_used + 1u > config_.max_batch_tokens) {
                        break;
                    }
                    uint32_t need = 1u + static_cast<uint32_t>(slots_[sid].pending_draft_tokens.size());
                    // New decoders can join after drafts have been generated.
                    // Verify outstanding drafts within the backend's slot cap,
                    // then allow full-width batches again once they drain.
                    if (packed.size() >= config_.mtp_max_active_slots) {
                        if (speculative) break;
                        if (need > 1u) {
                            // Higher-priority non-speculative slots already reached the
                            // speculative slot cap; drop stale drafts so lower-priority
                            // decoders neither starve nor block trailing slots.
                            slots_[sid].pending_draft_tokens.clear();
                            slots_[sid].pending_draft_logits.clear();
                            slots_[sid].pending_draft_dists.clear();
                            need = 1u;
                        }
                    }
                    if (!packed.empty() && budget_used + need > config_.max_batch_tokens) {
                        continue;
                    }
                    packed.push_back(sid);
                    budget_used += need;
                    speculative |= need > 1u;
                }
                if (first_other_profile_sid != UINT32_MAX) {
                    // Alternate fairly between Full and Lite profiles on the next decode tick!
                    decode_rr_cursor_ = first_other_profile_sid;
                } else if (!packed.empty()) {
                    decode_rr_cursor_ = (packed.back() + 1u) % config_.max_slots;
                }
                ++consecutive_decode_steps_;

                const bool allow_burst = prefilling.empty() && decoding.size() == 1u && !slots_[packed[0]].apply_logit_mask;
                decode_guarded(packed, allow_burst);
            }

            // A full KV pool can block every slot indefinitely. Count only pages
            // held by this scheduler, pinned pages, and cached Radix ancestors
            // blocking their eviction. External users and L2 writers may release
            // their references, so their pages remain retryable.
            if (!summary.did_work && prefix_cache_) {
                const uint32_t total_pages = prefix_cache_->config().max_l1_pages;
                std::vector<uint32_t> slot_ref_count(total_pages, 0u);
                std::vector<uint32_t> held_ids;
                Slot* victim_releasing = nullptr;
                Slot* fallback_victim = nullptr;
                Slot* cheapest = nullptr;
                size_t min_extra = SIZE_MAX;

                auto better_victim = [](const Slot* cur, const Slot& cand) {
                    return !cur || cand.priority < cur->priority ||
                           (cand.priority == cur->priority && cand.admitted_at > cur->admitted_at);
                };

                for (auto& sl : slots_) {
                    if (sl.phase == SlotPhase::Empty) continue;
                    for (uint32_t id : sl.uncommitted_pages) {
                        if (id < total_pages && slot_ref_count[id]++ == 0u) held_ids.push_back(id);
                    }
                    for (uint32_t id : sl.kv_pages) {
                        if (id < total_pages && slot_ref_count[id]++ == 0u) held_ids.push_back(id);
                    }

                    // A decoder can drop speculative tokens and run one step.
                    const size_t tokens = sl.phase == SlotPhase::Prefilling
                        ? compute_prefill_chunk_len(sl, has_interactive_decoder, !decoding.empty()) : 1u;
                    const size_t needed = (sl.seq_len + tokens + kKvPageTokens - 1u) / kKvPageTokens;
                    const size_t owned = sl.kv_pages.size() + sl.uncommitted_pages.size();
                    const size_t extra = needed > owned ? needed - owned : 0;
                    if (extra < min_extra) {
                        cheapest = &sl;
                        min_extra = extra;
                    }
                    if (better_victim(fallback_victim, sl)) {
                        fallback_victim = &sl;
                    }
                }

                for (auto& sl : slots_) {
                    if (sl.phase == SlotPhase::Empty) continue;
                    bool releases_unique = !sl.uncommitted_pages.empty();
                    if (!releases_unique) {
                        for (uint32_t id : sl.kv_pages) {
                            if (id < total_pages && slot_ref_count[id] == 1u) {
                                releases_unique = true;
                                break;
                            }
                        }
                    }
                    if (releases_unique && better_victim(victim_releasing, sl)) {
                        victim_releasing = &sl;
                    }
                }

                Slot* victim = victim_releasing ? victim_releasing : fallback_victim;
                const size_t occupied = prefix_cache_->count_permanently_occupied_pages(held_ids);

                if (victim && (min_extra > total_pages || occupied > total_pages - min_extra)) {
                    // No slot can advance even after all transient refs drain.
                    finalize_slot_locked(*victim, FinishReason::Error, true, callbacks, complete_callbacks);
                    ++summary.requests_completed;
                    summary.did_work = true;
                } else if (cheapest && prefilling.size() + decoding.size() > 1) {
                    // A lower-priority slot or a different profile may still fit.
                    if (cheapest->phase == SlotPhase::Prefilling) {
                        prefill_guarded(cheapest->slot_id, has_interactive_decoder, !decoding.empty());
                        if (summary.did_work) consecutive_decode_steps_ = 0;
                    } else {
                        decode_guarded({cheapest->slot_id}, false);
                    }
                }
            }

            // Try admitting newly queued requests immediately if any slot finished on this step
            if (summary.requests_completed > 0) {
                admit_guarded();
            }
        }

        // Publish fresh lock-free-readable metrics & slot snapshots under microsecond ctrl_mu_
        try {
            publish_state_locked();
        } catch (...) {
            log_current_exception("publishing scheduler state failed");
        }
    }

    // Fire callbacks outside ALL mutexes so user callbacks may inspect/cancel/submit safely!
    // Fire complete_callbacks strictly BEFORE callbacks (on_delta(..., finished=true)) so any
    // consumer waking up on finished=true is guaranteed to observe released completion stats.
    for (auto& acb : admit_callbacks) {
        if (acb.cb) fire_callback([&] { acb.cb(acb.prefix_matched_tokens, acb.hit_l1, acb.hit_l2); });
    }
    for (auto& dcb : decision_callbacks) {
        if (dcb.cb) fire_callback([&] { dcb.cb(std::move(dcb.logits), dcb.cached_tokens, dcb.label_mass); });
    }
    for (auto& ccb : complete_callbacks) {
        if (ccb.cb) fire_callback([&] { ccb.cb(ccb.stats); });
    }
    for (auto& cb : callbacks) {
        if (cb.cb) fire_callback([&] { cb.cb(cb.token_id, cb.finished, cb.reason); });
    }

    return summary;
}

uint64_t ContinuousBatchScheduler::run_until_idle() {
    uint64_t steps = 0;
    while (has_work()) {
        StepSummary s = step();
        if (!s.did_work && !has_work()) break;
        ++steps;
        if (!s.did_work) {
            // Avoid spinning forever if L1 pages are permanently deadlocked
            break;
        }
    }
    return steps;
}

} // namespace hm
