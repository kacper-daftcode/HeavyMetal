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
        total_requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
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
    // Count free & active slots and estimate L1 KV page headroom before touching ctrl_mu_
    uint32_t free_slots = 0;
    uint32_t active_slots = 0;
    uint32_t reserved_pages = 0;
    uint32_t avail_pages = UINT32_MAX;

    if (prefix_cache_) {
        const PrefixCacheStats ps = prefix_cache_->stats();
        const uint32_t non_evictable = std::min(ps.l1_pages_cached, ps.l1_pages_in_use + ps.l1_pages_pinned);
        avail_pages = ps.l1_pages_free + (ps.l1_pages_cached - non_evictable);
    }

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
        std::lock_guard<std::mutex> ctrl_lk(ctrl_mu_);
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
            if (req.on_delta) {
                callbacks.push_back({std::move(req.on_delta), -1, true, FinishReason::Error});
            }
            ++total_requests_completed_;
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
    const bool has_penalties = (slot.sampling_params.presence_penalty != 0.0f ||
                                slot.sampling_params.repetition_penalty != 1.0f);
    const bool use_gpu_argmax = (slot.sampling_params.temperature <= 0.0f && !has_penalties &&
                                 out.last_argmax >= 0 && static_cast<size_t>(out.last_argmax) < vocab);

    int32_t tok0 = 0;
    if (use_gpu_argmax) {
        tok0 = out.last_argmax;
    } else {
        const float* logits_ptr = out.last_logits_view
                                      ? out.last_logits_view
                                      : (out.last_logits.size() >= vocab ? out.last_logits.data() : nullptr);
        if (!logits_ptr) {
            finalize_slot_locked(slot, FinishReason::Error, /*emit_terminal_callback=*/true, callbacks);
            ++summary.requests_completed;
            return;
        }
        // Reuse exact verify_speculative with K=0 so sampling matches speculative verification 100%!
        const SpeculativeVerifyResult first_res = verify_speculative(
            std::span<const int32_t>{},
            logits_ptr,
            nullptr,
            vocab,
            slot.sampling_params,
            slot.rng,
            &slot.seen_counts
        );
        tok0 = first_res.emitted_tokens[0];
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
    slot.pending_draft_dists.clear();
    slot.phase = SlotPhase::Decoding;

    uint32_t active_decoders = 1u;
    for (const auto& other : slots_) {
        if (other.slot_id != slot.slot_id && other.phase == SlotPhase::Decoding) ++active_decoders;
    }
    const uint32_t eff_k = slot.mtp_enabled ? effective_mtp_draft_k(slot.mtp_draft_k, active_decoders) : 0u;
    if (eff_k > 0u) {
        const uint32_t rem_gen = slot.sampling_params.max_tokens - static_cast<uint32_t>(slot.generated_ids.size());
        const uint32_t rem_ctx = (config_.max_seq_len > slot.seq_len + 1u)
                                     ? (config_.max_seq_len - slot.seq_len - 1u)
                                     : 0u;
        const uint32_t k = std::min<uint32_t>({eff_k, rem_gen, rem_ctx});
        if (k > 0) {
            DraftMtp3Request dreq{};
            dreq.slot_id = slot.slot_id;
            dreq.pos = slot.seq_len - 1u;
            dreq.committed_token = tok0;
            dreq.k = k;
            dreq.need_logits = false;
            dreq.return_dists = (slot.sampling_params.temperature > 0.0f);
            dreq.sampling = &slot.sampling_params;
            dreq.rng = &slot.rng;
            dreq.seen_counts = &slot.seen_counts;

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
    };

    std::vector<CommitVerifySlotInput> pending_commits;
    pending_commits.reserve(active_ids.size());
    std::vector<SlotVerifyOutcome> outcomes;
    outcomes.reserve(active_ids.size());

    // Phase 1: Verify ALL slots while zero-copy target_logits_view pointers remain valid (zero backend calls!).
    for (size_t i = 0; i < active_ids.size(); ++i) {
        const uint32_t sid = active_ids[i];
        Slot& sl = slots_[sid];

        if (sl.cancel_requested) {
            outcomes.push_back({sid, VerifyOutcomeKind::Cancelled, FinishReason::Cancelled, -1});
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
        const bool has_penalties = (sl.sampling_params.presence_penalty != 0.0f ||
                                    sl.sampling_params.repetition_penalty != 1.0f);
        const bool use_argmax = (out != nullptr && sl.sampling_params.temperature <= 0.0f && !has_penalties &&
                                 out->target_argmax.size() >= size_t(K + 1u));
        const float* target_logits_ptr = nullptr;
        if (out != nullptr) {
            const bool has_view = (out->target_logits_view != nullptr) &&
                                  (out->target_logits_count == 0 ||
                                   out->target_logits_count >= size_t(K + 1u) * vocab);
            if (has_view) {
                target_logits_ptr = out->target_logits_view;
            } else if (out->target_logits.size() >= size_t(K + 1u) * vocab) {
                target_logits_ptr = out->target_logits.data();
            }
        }

        if (!out || (!use_argmax && !target_logits_ptr)) {
            outcomes.push_back({sid, VerifyOutcomeKind::Error, FinishReason::Error, -1});
            continue;
        }

        const float* draft_logits_ptr = sl.pending_draft_logits.empty() ? nullptr : sl.pending_draft_logits.data();
        const std::span<const detail::FilteredDistribution> pre_q = sl.pending_draft_dists;
        const std::span<const int32_t> pre_argmax =
            use_argmax ? std::span<const int32_t>(out->target_argmax) : std::span<const int32_t>{};

        SpeculativeVerifyResult vres = verify_speculative(
            sl.pending_draft_tokens,
            target_logits_ptr,
            draft_logits_ptr,
            vocab,
            sl.sampling_params,
            sl.rng,
            &sl.seen_counts,
            pre_q,
            pre_argmax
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

        const uint32_t eff_accepted = finished ? effective_accepted : vres.num_accepted;
        const uint32_t committed_seq = old_seq_len + 1u + eff_accepted;
        sl.seq_len = committed_seq;

        pending_commits.push_back(CommitVerifySlotInput{
            sid, committed_seq, vres.num_drafted, eff_accepted
        });
        outcomes.push_back({
            sid,
            finished ? VerifyOutcomeKind::Finished : VerifyOutcomeKind::Continuing,
            finish_reason,
            last_emitted
        });
    }

    // Phase 2: Commit ALL verified slots in ONE batched backend call, then commit pages/anchors & finalize!
    if (!pending_commits.empty()) {
        backend_->commit_slots_verify_batch(pending_commits);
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

    std::vector<DraftMtp3Request> draft_reqs;
    draft_reqs.reserve(active_ids.size());

    for (const auto& oc : outcomes) {
        Slot& sl = slots_[oc.slot_id];

        if (oc.kind == VerifyOutcomeKind::Cancelled || oc.kind == VerifyOutcomeKind::Error) {
            finalize_slot_locked(sl, oc.finish_reason, /*emit_terminal_callback=*/true, callbacks);
            ++summary.requests_completed;
            continue;
        }

        const bool finished = (oc.kind == VerifyOutcomeKind::Finished);
        if (config_.commit_generated_pages) {
            commit_completed_pages_and_anchors(sl, finished && sl.is_turn_boundary);
        }

        if (finished) {
            finalize_slot_locked(sl, oc.finish_reason, /*emit_terminal_callback=*/false, callbacks);
            ++summary.requests_completed;
            continue;
        }

        // Prepare next step and enqueue MTP3 draft request for batched execution
        sl.pending_committed_token = oc.last_emitted;
        sl.pending_draft_tokens.clear();
        sl.pending_draft_logits.clear();
        sl.pending_draft_dists.clear();

        const uint32_t eff_k = sl.mtp_enabled ? effective_mtp_draft_k(sl.mtp_draft_k, next_active_decoders) : 0u;
        if (eff_k > 0u) {
            const uint32_t rem_gen = sl.sampling_params.max_tokens - static_cast<uint32_t>(sl.generated_ids.size());
            const uint32_t rem_ctx = (config_.max_seq_len > sl.seq_len + 1u)
                                         ? (config_.max_seq_len - sl.seq_len - 1u)
                                         : 0u;
            const uint32_t k = std::min<uint32_t>({eff_k, rem_gen, rem_ctx});
            if (k > 0) {
                DraftMtp3Request dreq{};
                dreq.slot_id = oc.slot_id;
                dreq.pos = sl.seq_len - 1u;
                dreq.committed_token = sl.pending_committed_token;
                dreq.k = k;
                dreq.need_logits = false;
                dreq.return_dists = (sl.sampling_params.temperature > 0.0f);
                dreq.sampling = &sl.sampling_params;
                dreq.rng = &sl.rng;
                dreq.seen_counts = &sl.seen_counts;
                draft_reqs.push_back(dreq);
            }
        }
    }

    // Phase 3: Draft next K tokens across ALL continuing slots in ONE batched backend dispatch!
    if (!draft_reqs.empty()) {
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

                run_prefill_step(chosen, has_interactive_decoder, !decoding.empty(), summary, callbacks);
                if (summary.did_work) {
                    consecutive_decode_steps_ = 0;
                } else if (!decoding.empty()) {
                    // Prefill could not allocate L1 KV pages; immediately run decode batch in the SAME tick
                    // so active decoders finish and free KV pages (prevents Interactive prefill starvation livelock!).
                    want_decode = true;
                }
            }

            if (want_decode && !decoding.empty()) {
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
