#include "hm/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace hm {
namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0,
                         std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

// ============================================================================
// ContinuousBatchScheduler::Slot helpers
// ============================================================================

void ContinuousBatchScheduler::Slot::clear_for_reuse(uint32_t id) {
    slot_id = id;
    request_id = 0;
    priority = RequestPriority::Normal;
    phase = SlotPhase::Empty;
    cancel_requested = false;
    delta_finished_sent = false;
    prompt_ids.clear();
    vision_spans.clear();
    generated_ids.clear();
    prefill_pos = 0;
    seq_len = 0;
    kv_pages.clear();
    uncommitted_pages.clear();
    committed_prefix_tokens = 0;
    last_committed_page_hash = Hash256{};
    last_anchor_seq_len = 0;
    sampling_params = SamplingParams{};
    mtp_enabled = true;
    mtp_draft_k = 3;
    is_turn_boundary = true;
    prefix_matched_tokens = 0;
    prefix_hit_l1 = false;
    prefix_hit_l2 = false;
    on_delta = nullptr;
    on_admitted = nullptr;
    pending_committed_token = -1;
    pending_draft_tokens.clear();
    pending_draft_logits.clear();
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
    config_.max_slots = std::clamp<uint32_t>(config_.max_slots, 1u, kMaxBatchSlots);
    config_.max_batch_tokens = std::max<uint32_t>(1u, config_.max_batch_tokens);
    config_.prefill_chunk = std::max<uint32_t>(1u, config_.prefill_chunk);
    config_.adaptive_tail_chunk = std::max<uint32_t>(1u, config_.adaptive_tail_chunk);
    config_.interactive_prefill_chunk = std::max<uint32_t>(1u, config_.interactive_prefill_chunk);
    config_.decode_steps_per_prefill = std::max<uint32_t>(1u, config_.decode_steps_per_prefill);

    slots_.resize(config_.max_slots);
    for (uint32_t i = 0; i < config_.max_slots; ++i) {
        slots_[i].clear_for_reuse(i);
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
    published_snapshots_.clear();
    published_has_work_ = false;
}

bool ContinuousBatchScheduler::is_stop_token(const SamplingParams& p, int32_t tok) noexcept {
    return std::find(p.stop_token_ids.begin(), p.stop_token_ids.end(), tok) != p.stop_token_ids.end();
}

SlotSnapshot ContinuousBatchScheduler::make_snapshot(const Slot& s) {
    SlotSnapshot snap{};
    snap.slot_id = s.slot_id;
    snap.request_id = s.request_id;
    snap.priority = s.priority;
    snap.phase = s.phase;
    snap.prompt_len = static_cast<uint32_t>(s.prompt_ids.size());
    snap.prefill_pos = s.prefill_pos;
    snap.seq_len = s.seq_len;
    snap.generated_tokens = static_cast<uint32_t>(s.generated_ids.size());
    snap.prefix_matched_tokens = s.prefix_matched_tokens;
    snap.prefix_hit_l1 = s.prefix_hit_l1;
    snap.prefix_hit_l2 = s.prefix_hit_l2;
    snap.mtp_enabled = s.mtp_enabled;
    snap.kv_pages = s.kv_pages;
    snap.generated_ids = s.generated_ids;
    snap.ttft_ms = s.ttft_ms;
    snap.decode_tok_s = s.decode_tok_s;
    snap.mtp_accepted = s.mtp_accepted;
    snap.mtp_drafted = s.mtp_drafted;
    snap.finish_reason = s.finish_reason;
    return snap;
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

    std::vector<SlotSnapshot> snaps;
    snaps.reserve(slots_.size());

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
        snaps.push_back(make_snapshot(sl));
    }
    m.avg_decode_tok_s = (rate_cnt > 0) ? (rate_sum / static_cast<double>(rate_cnt)) : 0.0;
    m.avg_ttft_ms = (count_ttft_samples_ > 0) ? (sum_ttft_ms_ / static_cast<double>(count_ttft_samples_)) : 0.0;

    std::lock_guard<std::mutex> lk(ctrl_mu_);
    m.queued_requests = static_cast<uint32_t>(pending_queue_.size());
    m.total_requests_submitted = total_requests_submitted_;
    m.total_requests_cancelled = total_requests_cancelled_ + total_queued_cancelled_;
    published_metrics_ = m;
    published_snapshots_ = std::move(snaps);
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
                    finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true, callbacks);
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
                if (it->req.on_delta) {
                    callbacks.push_back({std::move(it->req.on_delta), -1, true, FinishReason::Cancelled});
                }
                pending_queue_.erase(it);
                ++total_queued_cancelled_;
                published_metrics_.queued_requests = static_cast<uint32_t>(pending_queue_.size());
                published_metrics_.total_requests_cancelled = total_requests_cancelled_ + total_queued_cancelled_;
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

    for (auto& cb : callbacks) {
        if (cb.cb) cb.cb(cb.token_id, cb.finished, cb.reason);
    }
    return found;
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
    return published_snapshots_;
}

std::optional<SlotSnapshot> ContinuousBatchScheduler::get_slot_snapshot(uint64_t request_id) const {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    for (const auto& snap : published_snapshots_) {
        if (snap.request_id == request_id) {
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
    std::vector<DeferredCallback>& callbacks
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

    backend_->release_slot(slot.slot_id);

    if (reason == FinishReason::Cancelled) {
        ++total_requests_cancelled_;
    } else {
        ++total_requests_completed_;
    }

    if (slot.decode_tok_s > 0.0) {
        sum_completed_decode_tok_s_ += slot.decode_tok_s;
        ++count_completed_decode_rates_;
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

void ContinuousBatchScheduler::commit_completed_pages_and_anchors(Slot& slot, bool at_turn_boundary) {
    if (!prefix_cache_) return;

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
            /*pin=*/false
        );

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
        prefix_cache_->should_anchor(slot.seq_len, at_turn_boundary)) {
        auto blob = backend_->capture_gdn_anchor(slot.slot_id, slot.seq_len);
        if (!blob.empty()) {
            prefix_cache_->save_anchor(slot.last_committed_page_hash, slot.seq_len, std::move(blob), /*pin=*/false);
            slot.last_anchor_seq_len = slot.seq_len;
        }
    }
}

void ContinuousBatchScheduler::admit_pending_locked(
    std::vector<DeferredCallback>& callbacks,
    std::vector<DeferredAdmitCallback>& admit_callbacks
) {
    // Count free slots first without touching ctrl_mu_ if full
    uint32_t free_slots = 0;
    for (const auto& sl : slots_) {
        if (sl.phase == SlotPhase::Empty) ++free_slots;
    }
    if (free_slots == 0) return;

    // Pop up to free_slots items atomically from pending_queue_ -> active_request_ids_
    std::vector<PendingItem> to_admit;
    {
        std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
        while (free_slots > 0 && !pending_queue_.empty()) {
            PendingItem item = std::move(pending_queue_.front());
            pending_queue_.erase(pending_queue_.begin());
            active_request_ids_.insert(item.req.request_id);
            to_admit.push_back(std::move(item));
            --free_slots;
        }
        published_metrics_.queued_requests = static_cast<uint32_t>(pending_queue_.size());
    }

    for (auto& item : to_admit) {
        // Find a free slot
        Slot* free_slot = nullptr;
        for (auto& sl : slots_) {
            if (sl.phase == SlotPhase::Empty) {
                free_slot = &sl;
                break;
            }
        }
        if (!free_slot) break;

        auto& req = item.req;
        const auto now = std::chrono::steady_clock::now();

        if (req.prompt_ids.empty() || req.prompt_ids.size() > config_.max_seq_len) {
            if (req.on_delta) {
                callbacks.push_back({std::move(req.on_delta), -1, true, FinishReason::Error});
            }
            ++total_requests_completed_;
            std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
            active_request_ids_.erase(req.request_id);
            pending_cancels_.erase(req.request_id);
            continue;
        }

        const uint32_t sid = free_slot->slot_id;
        free_slot->clear_for_reuse(sid);
        free_slot->request_id = req.request_id;
        free_slot->priority = req.priority;
        free_slot->phase = SlotPhase::Prefilling;
        free_slot->prompt_ids = std::move(req.prompt_ids);
        free_slot->vision_spans = std::move(req.vision_spans);
        free_slot->sampling_params = std::move(req.sampling_params);
        free_slot->mtp_enabled = req.mtp_enabled && (req.mtp_draft_k > 0);
        free_slot->mtp_draft_k = free_slot->mtp_enabled ? std::min<uint32_t>(req.mtp_draft_k, 3u) : 0u;
        free_slot->is_turn_boundary = req.is_turn_boundary;
        free_slot->on_delta = std::move(req.on_delta);
        free_slot->on_admitted = std::move(req.on_admitted);
        free_slot->rng.seed(free_slot->sampling_params.seed);
        free_slot->submitted_at = now;
        free_slot->admitted_at = now;

        total_prompt_tokens_ += free_slot->prompt_ids.size();

        backend_->reset_slot(sid);

        // PrefixCache lookup on admission: leave at least 1 prompt token un-matched so the
        // final prefill step computes exact target logits for sampling generated token 0!
        if (prefix_cache_ != nullptr && free_slot->prompt_ids.size() > 1) {
            auto prefix_span = std::span<const int32_t>(free_slot->prompt_ids).first(free_slot->prompt_ids.size() - 1);
            PrefixMatchResult match = prefix_cache_->match_prefix(prefix_span, free_slot->vision_spans);
            if (match.matched_tokens > 0 && match.anchor_state != nullptr) {
                const bool restored = backend_->restore_gdn_anchor(
                    sid, match.matched_tokens, match.kv_page_ids, *match.anchor_state
                );
                if (restored) {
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
    std::vector<DeferredCallback>& callbacks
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

    PrefillChunkRequest req{};
    req.slot_id = slot.slot_id;
    req.request_id = slot.request_id;
    req.past_len = slot.prefill_pos;
    req.tokens = std::span<const int32_t>(slot.prompt_ids).subspan(slot.prefill_pos, chunk_len);
    req.kv_page_ids = pages;
    req.need_last_logits = is_final_chunk;
    req.need_last_hidden = is_final_chunk && slot.mtp_enabled;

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
    commit_completed_pages_and_anchors(slot, at_turn_boundary_page);

    apply_pending_cancels_locked();
    if (slot.cancel_requested) {
        finalize_slot_locked(slot, FinishReason::Cancelled, /*emit_terminal_callback=*/true, callbacks);
        ++summary.requests_completed;
        return;
    }

    if (!is_final_chunk) {
        return; // More prefill chunks remain
    }

    // Final prompt chunk done! Sample first generated token and transition to Decoding (or finish).
    if (slot.sampling_params.max_tokens == 0) {
        finalize_slot_locked(slot, FinishReason::Length, /*emit_terminal_callback=*/true, callbacks);
        ++summary.requests_completed;
        return;
    }

    const size_t vocab = backend_->vocab_size();
    if (out.last_logits.size() < vocab) {
        finalize_slot_locked(slot, FinishReason::Error, /*emit_terminal_callback=*/true, callbacks);
        ++summary.requests_completed;
        return;
    }

    // Reuse exact verify_speculative with K=0 so sampling matches speculative verification 100%!
    const SpeculativeVerifyResult first_res = verify_speculative(
        std::span<const int32_t>{},
        out.last_logits.data(),
        nullptr,
        vocab,
        slot.sampling_params,
        slot.rng,
        &slot.seen_counts
    );
    const int32_t tok0 = first_res.emitted_tokens[0];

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
        finalize_slot_locked(slot, FinishReason::Stop, /*emit_terminal_callback=*/false, callbacks);
        ++summary.requests_completed;
        return;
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
        finalize_slot_locked(slot, FinishReason::Length, /*emit_terminal_callback=*/false, callbacks);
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
    slot.phase = SlotPhase::Decoding;

    uint32_t active_decoders = 1u;
    for (const auto& other : slots_) {
        if (other.slot_id != slot.slot_id && other.phase == SlotPhase::Decoding) ++active_decoders;
    }
    if (slot.mtp_enabled && slot.mtp_draft_k > 0 && active_decoders <= config_.mtp_max_active_slots) {
        const uint32_t rem_gen = slot.sampling_params.max_tokens - static_cast<uint32_t>(slot.generated_ids.size());
        const uint32_t rem_ctx = (config_.max_seq_len > slot.seq_len + 1u)
                                     ? (config_.max_seq_len - slot.seq_len - 1u)
                                     : 0u;
        const uint32_t k = std::min<uint32_t>({slot.mtp_draft_k, rem_gen, rem_ctx});
        if (k > 0) {
            DraftMtp3Request dreq{};
            dreq.slot_id = slot.slot_id;
            dreq.pos = slot.seq_len - 1u;
            dreq.committed_token = tok0;
            dreq.k = k;
            dreq.need_logits = (slot.sampling_params.temperature > 0.0f);
            dreq.sampling = &slot.sampling_params;
            dreq.rng = &slot.rng;
            dreq.seen_counts = &slot.seen_counts;

            MtpDraftResult dres = backend_->draft_mtp3(dreq);
            slot.pending_draft_tokens = std::move(dres.draft_tokens);
            slot.pending_draft_logits = std::move(dres.draft_logits);
        }
    }
}

// ============================================================================
// Unified Batched Decode + MTP3 Verification Step (C <= 8, M <= 32)
// ============================================================================

void ContinuousBatchScheduler::run_decode_batch_step(
    const std::vector<uint32_t>& batch_slot_ids,
    StepSummary& summary,
    std::vector<DeferredCallback>& callbacks
) {
    if (batch_slot_ids.empty()) return;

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
        const uint32_t k_steps = 1u + static_cast<uint32_t>(sl.pending_draft_tokens.size());
        if (!ensure_slot_pages(sl, sl.seq_len + k_steps)) {
            continue;
        }
        active_ids.push_back(sid);
        page_lists.push_back(sl.all_page_ids());
        total_m += k_steps;
    }

    if (active_ids.empty()) return;

    for (size_t i = 0; i < active_ids.size(); ++i) {
        const Slot& sl = slots_[active_ids[i]];
        DecodeVerifySlotInput in{};
        in.slot_id = sl.slot_id;
        in.past_len = sl.seq_len;
        in.committed_token = sl.pending_committed_token;
        in.draft_tokens = sl.pending_draft_tokens;
        in.kv_page_ids = page_lists[i];
        inputs.push_back(in);
    }

    std::vector<DecodeVerifySlotOutput> outputs = backend_->decode_verify_batch(inputs);

    summary.did_work = true;
    summary.ran_decode_batch = true;
    summary.decode_batch_slots = static_cast<uint32_t>(active_ids.size());
    summary.decode_batch_input_tokens = total_m;

    const auto now = std::chrono::steady_clock::now();
    apply_pending_cancels_locked();

    for (size_t i = 0; i < active_ids.size(); ++i) {
        const uint32_t sid = active_ids[i];
        Slot& sl = slots_[sid];

        if (sl.cancel_requested) {
            finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true, callbacks);
            ++summary.requests_completed;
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
        if (!out || out->target_logits.size() < size_t(K + 1u) * vocab) {
            finalize_slot_locked(sl, FinishReason::Error, /*emit_terminal_callback=*/true, callbacks);
            ++summary.requests_completed;
            continue;
        }

        const float* draft_logits_ptr = sl.pending_draft_logits.empty() ? nullptr : sl.pending_draft_logits.data();
        SpeculativeVerifyResult vres = verify_speculative(
            sl.pending_draft_tokens,
            out->target_logits.data(),
            draft_logits_ptr,
            vocab,
            sl.sampling_params,
            sl.rng,
            &sl.seen_counts
        );

        sl.mtp_drafted += vres.num_drafted;
        sl.mtp_accepted += vres.num_accepted;
        total_mtp_drafted_ += vres.num_drafted;
        total_mtp_accepted_ += vres.num_accepted;

        const uint32_t old_seq_len = sl.seq_len;
        bool finished = false;
        FinishReason finish_reason = FinishReason::None;
        uint32_t effective_accepted = 0;
        int32_t last_emitted = -1;

        for (size_t j = 0; j < vres.emitted_tokens.size(); ++j) {
            const int32_t tok = vres.emitted_tokens[j];
            if (is_stop_token(sl.sampling_params, tok)) {
                finished = true;
                finish_reason = FinishReason::Stop;
                if (sl.on_delta) {
                    callbacks.push_back({sl.on_delta, tok, true, FinishReason::Stop});
                    sl.delta_finished_sent = true;
                }
                break;
            }

            sl.generated_ids.push_back(tok);
            ++sl.seen_counts[tok];
            ++total_gen_tokens_;
            ++summary.tokens_emitted;
            last_emitted = tok;

            if (j < vres.num_accepted) {
                effective_accepted = static_cast<uint32_t>(j + 1u);
            }

            const uint32_t next_committed_seq = old_seq_len + 1u + static_cast<uint32_t>(j);
            const bool hit_max_tok = (sl.generated_ids.size() >= sl.sampling_params.max_tokens);
            const bool hit_max_ctx = (next_committed_seq + 1u >= config_.max_seq_len);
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

        // Update live per-slot decode throughput
        const double dec_ms = elapsed_ms(sl.first_token_at, now);
        if (dec_ms > 0.0 && sl.generated_ids.size() > 1) {
            sl.decode_tok_s = 1000.0 * static_cast<double>(sl.generated_ids.size() - 1) / dec_ms;
        }

        const uint32_t committed_seq = old_seq_len + 1u + (finished ? effective_accepted : vres.num_accepted);
        backend_->commit_slot_verify(sid, committed_seq, vres.num_drafted,
                                     finished ? effective_accepted : vres.num_accepted);
        sl.seq_len = committed_seq;

        if (config_.commit_generated_pages) {
            commit_completed_pages_and_anchors(sl, finished && sl.is_turn_boundary);
        }

        if (finished) {
            finalize_slot_locked(sl, finish_reason, /*emit_terminal_callback=*/false, callbacks);
            ++summary.requests_completed;
            continue;
        }

        // Set next pending committed token and draft up to K=3 tokens via MTP3
        sl.pending_committed_token = last_emitted;
        sl.pending_draft_tokens.clear();
        sl.pending_draft_logits.clear();

        if (sl.mtp_enabled && sl.mtp_draft_k > 0 && active_ids.size() <= config_.mtp_max_active_slots) {
            const uint32_t rem_gen = sl.sampling_params.max_tokens - static_cast<uint32_t>(sl.generated_ids.size());
            const uint32_t rem_ctx = (config_.max_seq_len > sl.seq_len + 1u)
                                         ? (config_.max_seq_len - sl.seq_len - 1u)
                                         : 0u;
            const uint32_t k = std::min<uint32_t>({sl.mtp_draft_k, rem_gen, rem_ctx});
            if (k > 0) {
                DraftMtp3Request dreq{};
                dreq.slot_id = sid;
                dreq.pos = sl.seq_len - 1u;
                dreq.committed_token = sl.pending_committed_token;
                dreq.k = k;
                dreq.need_logits = (sl.sampling_params.temperature > 0.0f);
                dreq.sampling = &sl.sampling_params;
                dreq.rng = &sl.rng;
                dreq.seen_counts = &sl.seen_counts;

                MtpDraftResult dres = backend_->draft_mtp3(dreq);
                sl.pending_draft_tokens = std::move(dres.draft_tokens);
                sl.pending_draft_logits = std::move(dres.draft_logits);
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

    {
        std::lock_guard<std::mutex> step_lk(step_mu_);

        // 1. Honor any asynchronous cancellations cleanly before scheduling work
        apply_pending_cancels_locked();
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.cancel_requested) {
                finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true, callbacks);
                ++summary.requests_completed;
            }
        }

        // 2. Admit waiting requests into free slots (priority-ordered, PrefixCache match + GDN restore)
        admit_pending_locked(callbacks, admit_callbacks);

        // Honor any cancellation that arrived concurrently during admission before running GPU work
        apply_pending_cancels_locked();
        for (auto& sl : slots_) {
            if (sl.phase != SlotPhase::Empty && sl.cancel_requested) {
                finalize_slot_locked(sl, FinishReason::Cancelled, /*emit_terminal_callback=*/true, callbacks);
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
                consecutive_decode_steps_ = 0;

                run_prefill_step(chosen, has_interactive_decoder, !decoding.empty(), summary, callbacks);
            } else {
                // Pack up to C=8 decoding slots into ONE unified batch with M = sum(1 + K_i) <= max_batch_tokens (32)
                std::sort(decoding.begin(), decoding.end(), [&](uint32_t a, uint32_t b) {
                    const uint8_t pa = static_cast<uint8_t>(slots_[a].priority);
                    const uint8_t pb = static_cast<uint8_t>(slots_[b].priority);
                    if (pa != pb) return pa > pb;
                    const uint32_t da = (a + config_.max_slots - decode_rr_cursor_) % config_.max_slots;
                    const uint32_t db = (b + config_.max_slots - decode_rr_cursor_) % config_.max_slots;
                    return da < db;
                });

                std::vector<uint32_t> packed;
                packed.reserve(decoding.size());
                uint32_t budget_used = 0;
                for (uint32_t sid : decoding) {
                    const uint32_t need = 1u + static_cast<uint32_t>(slots_[sid].pending_draft_tokens.size());
                    if (!packed.empty() && budget_used + need > config_.max_batch_tokens) {
                        continue;
                    }
                    packed.push_back(sid);
                    budget_used += need;
                }
                if (!packed.empty()) {
                    decode_rr_cursor_ = (packed.back() + 1u) % config_.max_slots;
                }
                ++consecutive_decode_steps_;

                run_decode_batch_step(packed, summary, callbacks);
            }

            // Try admitting newly queued requests immediately if any slot finished on this step
            if (summary.requests_completed > 0) {
                admit_pending_locked(callbacks, admit_callbacks);
            }
        }

        // Publish fresh lock-free-readable metrics & slot snapshots under microsecond ctrl_mu_
        publish_state_locked();
    }

    // Fire callbacks outside ALL mutexes so user callbacks may inspect/cancel/submit safely!
    for (auto& acb : admit_callbacks) {
        if (acb.cb) acb.cb(acb.prefix_matched_tokens, acb.hit_l1, acb.hit_l2);
    }
    for (auto& cb : callbacks) {
        if (cb.cb) cb.cb(cb.token_id, cb.finished, cb.reason);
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
