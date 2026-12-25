#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <malloc/malloc.h>

#include "hm/blake3.hpp"
#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/dory_server_backend.hpp"
#include "hm/logging.hpp"
#include "hm/structured_output.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hm {
namespace {

inline constexpr uint32_t kDoryMaxServerSlots = 16u;
inline constexpr uint32_t kDoryMaxServerSeq   = 262144u;
inline constexpr uint32_t kDoryMaxBurstK      = 8u;
inline constexpr uint32_t kDoryServerMaxDraftK = 3u;

uint32_t resolve_min_spec_loops(const Dory2ServerConfig& cfg) noexcept {
    if (cfg.loop_draft_min_target_loops >= 2u) {
        return cfg.loop_draft_min_target_loops;
    }
    return (cfg.max_loops >= 3u) ? 3u : 2u;
}

uint32_t effective_draft_k_for_loops(const Dory2ServerConfig& cfg, uint32_t eff_loops) noexcept {
    const uint32_t capped = std::min<uint32_t>(cfg.loop_draft_k, kDoryServerMaxDraftK);
    if (eff_loops >= 4u) return capped;
    return std::min<uint32_t>(capped, 2u);
}

bool messages_contain_images(const std::vector<JsonValue>& messages) noexcept {
    for (const auto& msg : messages) {
        if (!msg.is_object()) continue;
        const auto* content = msg.find("content");
        if (!content || !content->is_array()) continue;
        for (const auto& part : content->as_array()) {
            if (!part.is_object()) continue;
            if (const auto* t = part.find("type"); t && t->is_string()) {
                const std::string& ty = t->as_string();
                if (ty == "image" || ty == "image_url" || ty == "input_image") {
                    return true;
                }
            }
            if (part.find("image_url") != nullptr || part.find("image") != nullptr) {
                return true;
            }
        }
    }
    return false;
}

std::vector<int32_t> dory2_stop_tokens(const Dory2Tokenizer& tok) {
    const auto& eids = tok.eos_ids();
    if (!eids.empty()) {
        return eids;
    }
    std::vector<int32_t> out;
    if (tok.eos_id() >= 0) out.push_back(tok.eos_id());
    if (tok.im_end_id() >= 0 &&
        std::find(out.begin(), out.end(), tok.im_end_id()) == out.end()) {
        out.push_back(tok.im_end_id());
    }
    if (out.empty()) {
        out = {2, 11};
    }
    return out;
}

std::filesystem::path default_dory2_cache_dir() {
    const char* home = std::getenv("HOME");
    std::filesystem::path base = (home && home[0] != '\0')
                                     ? std::filesystem::path(home)
                                     : std::filesystem::path("/tmp");
    return base / ".cache" / "heavymetal" / "kv_l2_dory2_4b";
}

// GPU-backed KvPageStorageAdapter bridging PrefixCache (L1 duplicate-payload verification &
// L2 NVMe persistence) directly to Dory2Engine's Private Metal KV pool via blit read/write.
class DoryKvPageStorageAdapter final : public KvPageStorageAdapter {
public:
    DoryKvPageStorageAdapter(Dory2Engine& engine, std::mutex& engine_mu)
        : engine_(engine),
          engine_mu_(engine_mu),
          page_bytes_(engine.kv_page_byte_size()) {}

    size_t page_bytes() const noexcept { return page_bytes_; }

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (dst == nullptr && byte_len > 0u) {
            throw std::invalid_argument("DoryKvPageStorageAdapter::read_page_bytes: null dst");
        }
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (!engine_.read_kv_page_bytes(page_id, dst, byte_len)) {
            throw std::runtime_error(
                "DoryKvPageStorageAdapter::read_page_bytes failed for page_id=" +
                std::to_string(page_id) + " (" + std::to_string(byte_len) + " bytes)");
        }
    }

    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        if (src == nullptr && byte_len > 0u) {
            throw std::invalid_argument("DoryKvPageStorageAdapter::write_page_bytes: null src");
        }
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (!engine_.write_kv_page_bytes(page_id, src, byte_len)) {
            throw std::runtime_error(
                "DoryKvPageStorageAdapter::write_page_bytes failed for page_id=" +
                std::to_string(page_id) + " (" + std::to_string(byte_len) + " bytes)");
        }
    }

private:
    Dory2Engine& engine_;
    std::mutex& engine_mu_;
    size_t page_bytes_ = 0;
};

void validate_dory2_server_config_raw(const Dory2ServerConfig& cfg) {
    if (cfg.max_loops < 1u || cfg.max_loops > 4u) {
        throw std::invalid_argument(
            "Dory2 server config: max_loops (" + std::to_string(cfg.max_loops) +
            ") must be in [1, 4]");
    }
    if (cfg.num_loops < 1u || cfg.num_loops > cfg.max_loops) {
        throw std::invalid_argument(
            "Dory2 server config: num_loops (" + std::to_string(cfg.num_loops) +
            ") must be in [1, max_loops=" + std::to_string(cfg.max_loops) + "]");
    }
    if (cfg.draft_loops < 1u || cfg.draft_loops > 3u) {
        throw std::invalid_argument(
            "Dory2 server config: draft_loops (" + std::to_string(cfg.draft_loops) +
            ") must be in [1, 3]");
    }
    if (cfg.loop_draft_k < 1u || cfg.loop_draft_k > 3u) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft_k (" + std::to_string(cfg.loop_draft_k) +
            ") must be in [1, 3]");
    }
    if (!cfg.loop_draft) return;

    if (cfg.kv_mode != Dory2KvMode::PerLoop) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft=true requires recurrent_kv_cache_mode='per_loop'");
    }
    if (cfg.draft_loops != 1u) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft=true requires draft_loops=1 (got " +
            std::to_string(cfg.draft_loops) + ")");
    }
    if (cfg.max_loops < 2u) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft=true requires max_loops >= 2 (got " +
            std::to_string(cfg.max_loops) + ")");
    }
    if (cfg.loop_draft_max_same_k_slots < 1u) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft=true requires loop_draft_max_same_k_slots >= 1");
    }
    if (cfg.loop_draft_min_target_loops != 0u &&
        (cfg.loop_draft_min_target_loops < 2u || cfg.loop_draft_min_target_loops > cfg.max_loops)) {
        throw std::invalid_argument(
            "Dory2 server config: loop_draft_min_target_loops (" +
            std::to_string(cfg.loop_draft_min_target_loops) +
            ") must be 0 (auto) or in [2, max_loops=" + std::to_string(cfg.max_loops) + "]");
    }
}

} // namespace

Dory2ServerConfig make_dory2_server_config(
    const ServerEngineConfig& sc,
    const ModelEntryConfig& entry
) {
    Dory2ServerConfig dcfg(sc);
    dcfg.base.mtp3_enabled = false;
    dcfg.base.enable_lite_endpoint = false;
    dcfg.max_loops = entry.max_loops;
    dcfg.num_loops = entry.num_loops;

    Dory2KvMode parsed_mode = Dory2KvMode::PerLoop;
    if (!entry.recurrent_kv_cache_mode.empty()) {
        if (!parse_dory2_kv_mode(entry.recurrent_kv_cache_mode, parsed_mode)) {
            throw std::invalid_argument(
                "Invalid Dory2 recurrent_kv_cache_mode: '" + entry.recurrent_kv_cache_mode + "'");
        }
    }
    dcfg.kv_mode = parsed_mode;

    DoryKvQuant parsed_quant = DoryKvQuant::BF16;
    if (!entry.kv_quant.empty()) {
        if (!parse_dory_kv_quant(entry.kv_quant, parsed_quant)) {
            throw std::invalid_argument("Invalid Dory2 kv_quant: '" + entry.kv_quant + "'");
        }
    }
    dcfg.kv_quant = parsed_quant;

    dcfg.loop_draft = entry.loop_draft;
    dcfg.draft_loops = entry.draft_loops;
    dcfg.loop_draft_k = entry.loop_draft_k;
    dcfg.effort_scales_loops = entry.effort_scales_loops;
    dcfg.sparse_mlp_down = entry.sparse_mlp_down;
    dcfg.int8_prefill = entry.int8_prefill || entry.fast_i8_prefill || sc.fast_i8_prefill;
    dcfg.base.fast_i8_prefill = dcfg.int8_prefill;
    validate_dory2_server_config_raw(dcfg);
    return dcfg;
}

// ============================================================================
// 1. Dory2BatchEngine (Continuous Batching C=1..16, Single Execution Owner)
// ============================================================================

struct Dory2BatchEngine::Impl {
    Dory2ServerConfig cfg;

    // Destruction order (reverse of declaration) is critical:
    //   1. prefix_cache (flushes & joins L2 writer thread + ParallelIoPool while kv_adapter & engine live!)
    //   2. kv_adapter
    //   3. engine
    //   4. engine_mu
    // Strict lock hierarchy: PrefixCache::mu_ -> engine_mu (NEVER acquire PrefixCache locks under engine_mu!).
    mutable std::mutex engine_mu;
    Dory2Engine engine;
    std::unique_ptr<DoryKvPageStorageAdapter> kv_adapter;
    std::unique_ptr<PrefixCache> prefix_cache;

    Hash256 prefix_ns_hash{};
    bool has_prefix_ns = false;

    uint32_t max_slots = 4;
    uint32_t max_seq_len = 65536;
    uint32_t max_pages = 1024;
    uint32_t kv_pool_pages = 2048;
    uint32_t draft_kv_pool_pages = 0;

    // Reusable host buffers backing zero-copy views returned to ContinuousBatchScheduler.
    std::vector<float> prefill_logits_buf;
    std::vector<float> batch_logits_buf;
    std::vector<int32_t> batch_argmax_buf;
    std::vector<float> verify_logits_buf;
    std::vector<int32_t> verify_argmax_buf;

    // Private DraftPageAllocator (100% decoupled from Target PrefixCache L1/L2 pages!)
    // Invariant under engine_mu:
    //   draft_free_pages.size() + sum(slot_draft_pages[s].size()) == draft_kv_pool_pages
    std::vector<uint32_t> draft_free_pages;
    std::vector<std::vector<uint32_t>> slot_draft_pages;
    std::vector<bool> slot_draft_active;
    std::vector<bool> slot_draft_suppressed;

    // Per-slot active loop tracking, exact PrefixCache page-hash tracker, and speculative state.
    std::vector<uint32_t> slot_num_loops;

    struct SlotPageTracker {
        bool valid = true;
        uint32_t num_loops = 0;
        std::vector<int32_t> tokens;
        std::vector<Hash256> page_hashes;
        std::vector<Hash256> zero_root_page_hashes;

        void clear() {
            valid = true;
            num_loops = 0;
            tokens.clear();
            page_hashes.clear();
            zero_root_page_hashes.clear();
        }
    };
    std::vector<SlotPageTracker> slot_trackers;

    struct PendingDraftState {
        uint32_t base_seq = 0;
        int32_t committed_token = 0;
        std::vector<int32_t> draft_tokens;
        uint32_t target_loops = 0;
        bool valid = false;

        void clear() {
            base_seq = 0;
            committed_token = 0;
            draft_tokens.clear();
            target_loops = 0;
            valid = false;
        }
    };
    std::vector<PendingDraftState> slot_draft_pending;

    enum class VerifyMode : uint8_t {
        None = 0,
        GpuRing = 1,
        SnapshotReplay = 2,
    };

    struct PendingVerifyMeta {
        VerifyMode mode = VerifyMode::None;
        uint32_t base_seq = 0;
        uint32_t gamma = 0;
        uint32_t eff_loops = 0;
        std::vector<int32_t> seq_toks;
        // SnapshotReplay fields (external synthetic drafts only):
        Dory2SlotSnapshot pre_snap;
        size_t pre_tracker_tokens = 0;
        size_t pre_tracker_pages = 0;

        void clear() {
            mode = VerifyMode::None;
            base_seq = 0;
            gamma = 0;
            eff_loops = 0;
            seq_toks.clear();
            pre_snap = Dory2SlotSnapshot{};
            pre_tracker_tokens = 0;
            pre_tracker_pages = 0;
        }
    };
    std::vector<PendingVerifyMeta> slot_verify_meta;

    // Diagnostic counters for multi-slot loop_draft telemetry
    std::atomic<uint64_t> spec_commits_total{0};
    std::atomic<uint64_t> spec_accepted_total{0};
    std::atomic<uint64_t> spec_drafted_total{0};
    std::atomic<uint64_t> spec_fallbacks_total{0};
    std::optional<uint32_t> debug_fail_next_draft_alloc_slot;

    bool ensure_draft_pages_locked(uint32_t slot_id, uint64_t needed_tokens) {
        if (!cfg.loop_draft || draft_kv_pool_pages == 0u || slot_id >= max_slots) {
            return false;
        }
        if (needed_tokens > uint64_t(max_seq_len)) {
            return false;
        }
        const uint64_t needed_pages_u64 =
            (needed_tokens + uint64_t(kDoryKvPageTokens) - 1ULL) / uint64_t(kDoryKvPageTokens);
        if (needed_pages_u64 > uint64_t(max_pages) || needed_pages_u64 > uint64_t(draft_kv_pool_pages)) {
            return false;
        }
        const size_t needed_pages = static_cast<size_t>(needed_pages_u64);
        auto& owned = slot_draft_pages[slot_id];
        if (needed_pages <= owned.size()) {
            return true;
        }
        const size_t delta = needed_pages - owned.size();
        if (draft_free_pages.size() < delta) {
            return false;
        }
        const size_t prev_size = owned.size();
        owned.reserve(needed_pages);
        for (size_t i = 0; i < delta; ++i) {
            owned.push_back(draft_free_pages.back());
            draft_free_pages.pop_back();
        }
        try {
            if (debug_fail_next_draft_alloc_slot.has_value() &&
                *debug_fail_next_draft_alloc_slot == slot_id) {
                debug_fail_next_draft_alloc_slot.reset();
                throw std::runtime_error("Injected draft page allocation/attachment failure for test");
            }
            engine.set_slot_draft_page_table(slot_id, owned);
        } catch (...) {
            while (owned.size() > prev_size) {
                draft_free_pages.push_back(owned.back());
                owned.pop_back();
            }
            throw;
        }
        return true;
    }

    void release_slot_draft_locked(uint32_t slot_id) {
        if (slot_id >= max_slots) return;
        if (cfg.loop_draft) {
            auto& owned = slot_draft_pages[slot_id];
            if (!owned.empty()) {
                draft_free_pages.insert(draft_free_pages.end(), owned.begin(), owned.end());
                owned.clear();
            }
            engine.reset_slot_draft(slot_id);
        }
        if (slot_id < slot_draft_active.size()) slot_draft_active[slot_id] = false;
        if (slot_id < slot_draft_suppressed.size()) slot_draft_suppressed[slot_id] = false;
        if (slot_id < slot_draft_pending.size()) slot_draft_pending[slot_id].clear();
        if (slot_id < slot_verify_meta.size()) slot_verify_meta[slot_id].clear();
    }

    // P0.5 canonicalization: whenever a full 64-token page completes with eff_loops < max_loops
    // in per_loop mode, zero all inactive loop KV planes BEFORE returning to scheduler so
    // PrefixCache duplicate-page verification & L2 persistence see canonical zeroed inactive planes!
    void zero_completed_pages_inactive_planes_locked(
        uint32_t slot_id,
        uint32_t old_seq,
        uint32_t new_seq,
        uint32_t eff_loops
    ) {
        if (cfg.kv_mode != Dory2KvMode::PerLoop || eff_loops >= cfg.max_loops) return;
        if (new_seq <= old_seq || slot_id >= max_slots) return;
        const uint32_t first_lp = old_seq / kDoryKvPageTokens;
        const uint32_t end_lp = new_seq / kDoryKvPageTokens;
        if (end_lp <= first_lp) return;
        const auto& pt = engine.slot_page_table(slot_id);
        for (uint32_t lp = first_lp; lp < end_lp && lp < pt.size(); ++lp) {
            engine.zero_inactive_kv_planes(pt[lp], eff_loops);
        }
    }

    struct IncomingPageCheck {
        uint32_t slot_id = 0;
        uint32_t past_len = 0;
        std::span<const uint32_t> pages;
    };

    struct PageReplacement {
        uint32_t slot_id = 0;
        size_t logical_page_idx = 0;
        uint32_t old_phys = 0;
        uint32_t new_phys = 0;
    };

    Hash256 apply_prefix_ns(const Hash256& root_hash) const noexcept {
        if (!has_prefix_ns) return root_hash;
        Blake3Hasher h;
        static constexpr std::string_view kDomain = "HM_KV_NS_ROOT_V1:";
        h.update(kDomain.data(), kDomain.size());
        h.update(prefix_ns_hash.bytes.data(), prefix_ns_hash.bytes.size());
        h.update(root_hash.bytes.data(), root_hash.bytes.size());
        return h.finalize();
    }

    Hash256 effective_dory_root(uint32_t num_loops) const noexcept {
        return apply_prefix_ns(compute_dory2_root_hash(
            static_cast<uint8_t>(num_loops),
            static_cast<uint8_t>(cfg.kv_mode),
            static_cast<uint8_t>(cfg.kv_quant)));
    }

    void tracker_record_tokens_locked(
        uint32_t slot_id,
        uint32_t past_len,
        const int32_t* toks,
        uint32_t count,
        uint32_t eff_loops
    ) {
        if (!prefix_cache || slot_id >= slot_trackers.size() || count == 0u) return;
        auto& tr = slot_trackers[slot_id];
        if (past_len == 0u) {
            tr.clear();
        }
        if (!tr.valid) return;
        tr.num_loops = eff_loops;
        if (tr.tokens.size() < size_t(past_len) + size_t(count)) {
            tr.tokens.resize(size_t(past_len) + size_t(count), 0);
        }
        for (uint32_t i = 0; i < count; ++i) {
            tr.tokens[size_t(past_len) + size_t(i)] = toks[i];
        }
        const size_t completed_pages = tr.tokens.size() / size_t(kDoryKvPageTokens);
        while (tr.page_hashes.size() < completed_pages) {
            const size_t lp = tr.page_hashes.size();
            const uint32_t tok_off = static_cast<uint32_t>(lp * size_t(kDoryKvPageTokens));
            const auto slice = std::span<const int32_t>(tr.tokens).subspan(tok_off, kDoryKvPageTokens);
            const Hash256 parent = (lp == 0u) ? effective_dory_root(eff_loops) : tr.page_hashes[lp - 1u];
            tr.page_hashes.push_back(compute_page_hash(parent, slice, tok_off));

            const Hash256 zparent = (lp == 0u)
                                        ? apply_prefix_ns(Hash256::zero())
                                        : ((lp - 1u < tr.zero_root_page_hashes.size())
                                               ? tr.zero_root_page_hashes[lp - 1u]
                                               : tr.page_hashes[lp - 1u]);
            tr.zero_root_page_hashes.push_back(compute_page_hash(zparent, slice, tok_off));
        }
    }

    // Query PrefixCache OUTSIDE engine_mu (respecting strict lock order PrefixCache::mu_ -> engine_mu)
    // to find any physical pages on active slots that PrefixCache deduplicated & recycled.
    std::vector<PageReplacement> find_recycled_slot_pages_unlocked(
        std::span<const IncomingPageCheck> incoming,
        uint32_t force_committed_slot = UINT32_MAX
    ) const {
        std::vector<PageReplacement> replacements;
        if (!prefix_cache) return replacements;

        struct SlotSnap {
            uint32_t slot_id = 0;
            uint32_t completed_pages = 0;
            std::vector<uint32_t> pt;
            std::vector<Hash256> hashes;
            std::vector<Hash256> zhashes;
        };
        std::vector<SlotSnap> snaps;
        {
            std::lock_guard<std::mutex> lk(engine_mu);
            snaps.reserve(max_slots);
            for (uint32_t s = 0; s < max_slots; ++s) {
                const uint32_t slen = engine.slot_seq_len(s);
                const uint32_t comp = slen / kDoryKvPageTokens;
                if (comp == 0u) continue;
                SlotSnap sn;
                sn.slot_id = s;
                sn.completed_pages = comp;
                sn.pt = engine.slot_page_table(s);
                sn.hashes = slot_trackers[s].page_hashes;
                sn.zhashes = slot_trackers[s].zero_root_page_hashes;
                snaps.push_back(std::move(sn));
            }
        }

        for (const auto& sn : snaps) {
            const size_t lim = std::min<size_t>({sn.completed_pages, sn.pt.size(), sn.hashes.size()});
            for (size_t lp = 0; lp < lim; ++lp) {
                const uint32_t cur_phys = sn.pt[lp];
                bool other_slot_writable = false;
                for (const auto& inc : incoming) {
                    if (inc.slot_id == sn.slot_id || inc.pages.empty()) continue;
                    const size_t first_w = size_t(inc.past_len / kDoryKvPageTokens);
                    for (size_t j = first_w; j < inc.pages.size(); ++j) {
                        if (inc.pages[j] == cur_phys) {
                            other_slot_writable = true;
                            break;
                        }
                    }
                    if (other_slot_writable) break;
                }

                const bool forced = (sn.slot_id == force_committed_slot);
                bool recommitted_other = false;
                if (!other_slot_writable && !forced) {
                    const auto cur_info = prefix_cache->inspect_page_by_id(cur_phys);
                    if (cur_info.has_value() &&
                        cur_info->page_hash != sn.hashes[lp] &&
                        (lp >= sn.zhashes.size() || cur_info->page_hash != sn.zhashes[lp])) {
                        recommitted_other = true;
                    }
                }

                if (!other_slot_writable && !forced && !recommitted_other) {
                    continue;
                }

                auto canon = prefix_cache->inspect_page(sn.hashes[lp]);
                if (!canon.has_value() && lp < sn.zhashes.size() && !sn.zhashes[lp].is_zero()) {
                    canon = prefix_cache->inspect_page(sn.zhashes[lp]);
                }
                if (canon.has_value() && canon->page_id != cur_phys) {
                    replacements.push_back(PageReplacement{sn.slot_id, lp, cur_phys, canon->page_id});
                }
            }
        }
        return replacements;
    }

    void apply_page_replacements_locked(std::span<const PageReplacement> replacements) {
        for (const auto& rep : replacements) {
            if (rep.slot_id >= max_slots) continue;
            const uint32_t slen = engine.slot_seq_len(rep.slot_id);
            const auto& pt = engine.slot_page_table(rep.slot_id);
            if ((rep.logical_page_idx + 1u) * size_t(kDoryKvPageTokens) <= size_t(slen) &&
                rep.logical_page_idx < pt.size() &&
                pt[rep.logical_page_idx] == rep.old_phys) {
                engine.replace_slot_page(rep.slot_id, rep.logical_page_idx, rep.new_phys);
            }
        }
    }

    uint32_t resolve_exec_loops(uint8_t exec_variant) const {
        const uint32_t k = (exec_variant == 0u) ? cfg.num_loops : static_cast<uint32_t>(exec_variant);
        if (k < 1u || k > cfg.max_loops) {
            throw std::invalid_argument(
                "Dory2BatchEngine: requested num_loops=" + std::to_string(k) +
                " out of range [1, " + std::to_string(cfg.max_loops) + "]");
        }
        return k;
    }

    // Install page table on Dory2Engine only when changed, syncing deduplicated prefix pages
    // via replace_slot_page() and validating all bounds first.
    void apply_slot_page_table_locked(
        uint32_t slot_id,
        uint64_t needed_tokens,
        std::span<const uint32_t> pages
    ) {
        if (slot_id >= max_slots || needed_tokens > max_seq_len) {
            throw std::out_of_range("Dory2BatchEngine: KV request exceeds slot capacity");
        }
        std::vector<uint32_t> target_pages;
        if (pages.empty()) {
            const uint32_t base = cfg.base.uncached_page_base(slot_id, needed_tokens);
            const uint32_t count = static_cast<uint32_t>(
                (needed_tokens + kDoryKvPageTokens - 1u) / kDoryKvPageTokens);
            const uint32_t min_count = std::max<uint32_t>(
                count, static_cast<uint32_t>(engine.slot_page_table(slot_id).size()));
            target_pages.resize(min_count);
            for (uint32_t i = 0; i < min_count; ++i) {
                target_pages[i] = base + i;
            }
        } else {
            if (needed_tokens > uint64_t(pages.size()) * uint64_t(kDoryKvPageTokens)) {
                throw std::out_of_range("Dory2BatchEngine: incomplete KV page table");
            }
            if (pages.size() > max_pages) {
                throw std::out_of_range("Dory2BatchEngine: KV page table exceeds max_pages");
            }
            target_pages.assign(pages.begin(), pages.end());
        }

        const uint32_t completed_lp = engine.slot_seq_len(slot_id) / kDoryKvPageTokens;
        const auto cur_copy = engine.slot_page_table(slot_id);
        const size_t common = std::min<size_t>({cur_copy.size(), target_pages.size(), completed_lp});
        for (size_t lp = 0; lp < common; ++lp) {
            const uint32_t want = target_pages[lp];
            const auto& live_pt = engine.slot_page_table(slot_id);
            if (lp < live_pt.size() && live_pt[lp] != want) {
                bool dup_elsewhere = false;
                for (size_t k = 0; k < live_pt.size(); ++k) {
                    if (k != lp && live_pt[k] == want) {
                        dup_elsewhere = true;
                        break;
                    }
                }
                if (!dup_elsewhere) {
                    engine.replace_slot_page(slot_id, lp, want);
                }
            }
        }

        if (engine.slot_page_table(slot_id) != target_pages) {
            engine.set_slot_page_table(slot_id, target_pages);
        }
    }

    bool restore_anchor_locked(
        uint32_t slot_id,
        uint32_t seq_len,
        std::span<const uint32_t> kv_page_ids,
        const std::vector<uint8_t>& anchor_blob,
        uint8_t exec_variant,
        const std::vector<Hash256>& restored_page_hashes
    ) {
        if (slot_id >= max_slots || seq_len == 0u || seq_len > max_seq_len) {
            return false;
        }
        if (anchor_blob.size() < sizeof(Dory2GdpAnchorHeader)) {
            return false;
        }

        const uint32_t expected_loops =
            (exec_variant == 0u) ? cfg.num_loops : static_cast<uint32_t>(exec_variant);
        if (expected_loops < 1u || expected_loops > cfg.max_loops) {
            return false;
        }

        // Verify v2 magic/version, expected_loops, and seq_len before delegating full provenance
        // validation (content_blake3, kv_mode, kv_quant, page_size, reserved, exact payload_bytes)
        // directly to Dory2Engine::restore_gdp_anchor().
        Dory2GdpAnchorHeader hdr{};
        std::memcpy(&hdr, anchor_blob.data(), sizeof(hdr));
        if (hdr.magic != kDory2GdpAnchorMagic ||
            hdr.version != kDory2GdpAnchorVersion ||
            hdr.num_loops != expected_loops ||
            hdr.seq_len != seq_len) {
            return false;
        }

        // Validate KV page IDs upfront (range, coverage, uniqueness) BEFORE mutating slot state!
        std::vector<uint32_t> pages_vec;
        if (kv_page_ids.empty()) {
            if (seq_len > cfg.base.uncached_context_limit()) {
                return false;
            }
            const uint32_t base = cfg.base.uncached_page_base(slot_id, seq_len);
            const uint32_t cnt = static_cast<uint32_t>(
                (uint64_t(seq_len) + kDoryKvPageTokens - 1u) / kDoryKvPageTokens);
            pages_vec.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) pages_vec[i] = base + i;
        } else {
            if (kv_page_ids.size() > max_pages ||
                uint64_t(seq_len) > uint64_t(kv_page_ids.size()) * uint64_t(kDoryKvPageTokens)) {
                return false;
            }
            std::unordered_set<uint32_t> seen;
            seen.reserve(kv_page_ids.size());
            pages_vec.reserve(kv_page_ids.size());
            for (uint32_t pid : kv_page_ids) {
                if (pid >= kv_pool_pages || !seen.insert(pid).second) {
                    return false;
                }
                pages_vec.push_back(pid);
            }
        }

        // Atomic transactional restore: validates BOTH v2 anchor provenance AND complete candidate
        // page table (including cross-slot writable non-aliasing against hdr.seq_len) BEFORE mutating
        // ANY live GDP state, page table, draft state, or slot_epoch (Critical Review #5 P0.1)!
        try {
            engine.restore_gdp_anchor_with_page_table(slot_id, anchor_blob, pages_vec);
        } catch (...) {
            return false;
        }

        // Release any prior draft state ONLY AFTER Target anchor restore succeeds!
        release_slot_draft_locked(slot_id);
        slot_num_loops[slot_id] = hdr.num_loops;
        auto& tr = slot_trackers[slot_id];
        tr.clear();
        tr.num_loops = hdr.num_loops;
        const size_t expected_pages = size_t(seq_len / kDoryKvPageTokens);
        if (restored_page_hashes.size() == expected_pages) {
            tr.valid = true;
            tr.tokens.assign(seq_len, 0);
            tr.page_hashes = restored_page_hashes;
            tr.zero_root_page_hashes = restored_page_hashes;
        } else {
            tr.valid = false;
        }
        return true;
    }
};

Dory2BatchEngine::Dory2BatchEngine() : impl_(std::make_unique<Impl>()) {}
Dory2BatchEngine::~Dory2BatchEngine() {
    if (impl_ && impl_->prefix_cache) {
        impl_->prefix_cache->flush();
    }
}

void Dory2BatchEngine::init(const Dory2ServerConfig& cfg) {
    // P1.3: Validate RAW config values BEFORE any clamping or detaching any live PrefixCache on re-init!
    validate_dory2_server_config_raw(cfg);

    // Critical Review #5 P0.2: Detach, flush, and destroy any previous PrefixCache + adapter
    // OUTSIDE engine_mu BEFORE replacing the engine so an in-flight L2 background writer can
    // acquire engine_mu via DoryKvPageStorageAdapter without deadlocking!
    std::unique_ptr<PrefixCache> old_cache;
    std::unique_ptr<DoryKvPageStorageAdapter> old_adapter;
    {
        std::lock_guard<std::mutex> lk(impl_->engine_mu);
        old_cache = std::move(impl_->prefix_cache);
        old_adapter = std::move(impl_->kv_adapter);
        impl_->has_prefix_ns = false;
        impl_->prefix_ns_hash = Hash256{};
    }
    if (old_cache) {
        old_cache->flush();
        old_cache.reset();
    }
    old_adapter.reset();

    std::lock_guard<std::mutex> lk(impl_->engine_mu);

    impl_->cfg = cfg;
    impl_->cfg.base.mtp3_enabled = false;
    impl_->cfg.base.enable_lite_endpoint = false;
    validate_dory2_server_config_raw(impl_->cfg);

    const bool effective_int8_prefill = impl_->cfg.int8_prefill || impl_->cfg.base.fast_i8_prefill;
    impl_->cfg.int8_prefill = effective_int8_prefill;
    impl_->cfg.base.fast_i8_prefill = effective_int8_prefill;

    if (impl_->cfg.kv_mode == Dory2KvMode::LastLoop && impl_->cfg.base.enable_prefix_cache) {
        log_warn("HeavyMetal/Dory2",
                 "PrefixCache disabled in last_loop mode (chunk-dependent recurrent KV)");
        impl_->cfg.base.enable_prefix_cache = false;
    }

    impl_->max_slots = std::clamp<uint32_t>(cfg.base.max_slots, 1u, kDoryMaxServerSlots);
    impl_->cfg.base.max_slots = impl_->max_slots;
    impl_->max_seq_len = std::clamp<uint32_t>(cfg.base.max_seq_len, 256u, kDoryMaxServerSeq);
    impl_->cfg.base.max_seq_len = impl_->max_seq_len;
    impl_->max_pages = (impl_->max_seq_len + kDoryKvPageTokens - 1u) / kDoryKvPageTokens;
    // Unconditionally enforce kv_pool_pages >= max_slots (matching Dory2Engine requirement).
    impl_->kv_pool_pages = std::max<uint32_t>(
        std::max<uint32_t>(cfg.base.kv_pool_pages, impl_->max_pages),
        impl_->max_slots);
    impl_->cfg.base.kv_pool_pages = impl_->kv_pool_pages;

    Dory2EngineConfig ecfg;
    ecfg.model_dir = impl_->cfg.base.model_dir;
    ecfg.metallib_path = impl_->cfg.base.metallib_path;
    ecfg.max_loops = impl_->cfg.max_loops;
    ecfg.default_num_loops = impl_->cfg.num_loops;
    ecfg.kv_mode = impl_->cfg.kv_mode;
    ecfg.kv_quant = impl_->cfg.kv_quant;
    ecfg.max_seq = impl_->max_seq_len;
    ecfg.max_slots = impl_->max_slots;
    ecfg.kv_pool_pages = impl_->kv_pool_pages;
    ecfg.draft_kv_pool_pages = impl_->cfg.loop_draft
        ? std::min<uint32_t>(impl_->kv_pool_pages, impl_->max_slots * 256u)
        : 0u;
    ecfg.prefill_chunk = std::clamp<uint32_t>(cfg.base.prefill_chunk, 64u, 4096u);
    ecfg.use_wy_prefill = impl_->cfg.use_wy_prefill;
    ecfg.enable_sparse_mlp_down = impl_->cfg.sparse_mlp_down;
    ecfg.enable_int8_prefill = effective_int8_prefill;
    ecfg.enable_loop_draft = impl_->cfg.loop_draft;
    ecfg.loop_draft_k = impl_->cfg.loop_draft_k;
    ecfg.load_tokenizer = true;

    impl_->engine.load(ecfg);
    if (!impl_->engine.has_tokenizer()) {
        throw std::runtime_error(
            "Dory2BatchEngine::init: missing tokenizer.json in " + ecfg.model_dir.string());
    }

    impl_->kv_pool_pages = impl_->engine.kv_pool_pages();
    impl_->cfg.base.kv_pool_pages = impl_->kv_pool_pages;
    impl_->draft_kv_pool_pages = impl_->cfg.loop_draft ? impl_->engine.draft_kv_pool_pages() : 0u;

    impl_->draft_free_pages.clear();
    impl_->draft_free_pages.reserve(impl_->draft_kv_pool_pages);
    for (uint32_t p = impl_->draft_kv_pool_pages; p > 0u; --p) {
        impl_->draft_free_pages.push_back(p - 1u);
    }
    impl_->slot_draft_pages.assign(impl_->max_slots, {});
    impl_->slot_draft_active.assign(impl_->max_slots, false);
    impl_->slot_draft_suppressed.assign(impl_->max_slots, false);
    impl_->slot_draft_pending.clear();
    impl_->slot_draft_pending.resize(impl_->max_slots);
    impl_->slot_verify_meta.clear();
    impl_->slot_verify_meta.resize(impl_->max_slots);
    impl_->spec_commits_total.store(0, std::memory_order_relaxed);
    impl_->spec_accepted_total.store(0, std::memory_order_relaxed);
    impl_->spec_drafted_total.store(0, std::memory_order_relaxed);
    impl_->spec_fallbacks_total.store(0, std::memory_order_relaxed);

    impl_->prefill_logits_buf.resize(kDoryVocabSize);
    impl_->batch_logits_buf.resize(size_t(impl_->max_slots) * size_t(kDoryVocabSize));
    impl_->batch_argmax_buf.resize(impl_->max_slots);
    impl_->slot_num_loops.assign(impl_->max_slots, impl_->cfg.num_loops);
    impl_->slot_trackers.clear();
    impl_->slot_trackers.resize(impl_->max_slots);

    if (impl_->cfg.base.enable_prefix_cache) {
        PrefixCacheConfig pcfg;
        pcfg.max_l1_pages = impl_->kv_pool_pages;
        pcfg.kv_page_bytes = impl_->engine.kv_page_byte_size();
        pcfg.gdn_snapshot_budget = impl_->cfg.base.gdn_snapshot_budget;
        pcfg.anchor_interval = impl_->cfg.base.anchor_interval;
        pcfg.min_turn_anchor_seq_len = 256;
        pcfg.enable_l2 = (impl_->cfg.base.max_l2_bytes > 0u);
        pcfg.cache_dir = impl_->cfg.base.cache_dir.empty()
                             ? default_dory2_cache_dir()
                             : impl_->cfg.base.cache_dir;
        pcfg.max_l2_bytes = impl_->cfg.base.max_l2_bytes;
        pcfg.max_l2_anchor_ratio = 0.50;
        pcfg.namespace_fingerprint = compute_model_cache_fingerprint(
            impl_->engine.manifest(),
            effective_int8_prefill,
            dory2_kv_mode_name(impl_->cfg.kv_mode),
            dory_kv_quant_name(impl_->cfg.kv_quant),
            impl_->cfg.max_loops,
            impl_->cfg.base.model_dir,
            impl_->cfg.sparse_mlp_down
        );
        if (!pcfg.namespace_fingerprint.empty()) {
            Blake3Hasher h;
            static constexpr std::string_view kDomain = "HM_KV_NS_V1:";
            h.update(kDomain.data(), kDomain.size());
            h.update(pcfg.namespace_fingerprint.data(), pcfg.namespace_fingerprint.size());
            impl_->prefix_ns_hash = h.finalize();
            impl_->has_prefix_ns = true;
        }
        impl_->kv_adapter = std::make_unique<DoryKvPageStorageAdapter>(impl_->engine, impl_->engine_mu);
        impl_->prefix_cache = std::make_unique<PrefixCache>(pcfg, impl_->kv_adapter.get());
    }

    if (impl_->cfg.base.warmup) {
        impl_->engine.warmup(impl_->cfg.num_loops);
    }

    // Clear idle slot page tables (and draft state) so PrefixCache & DraftPageAllocator own all pages cleanly.
    for (uint32_t s = 0; s < impl_->max_slots; ++s) {
        impl_->engine.clear_slot_page_table(s);
        if (impl_->cfg.loop_draft) {
            impl_->engine.reset_slot_draft(s);
        }
    }
}

void Dory2BatchEngine::warmup() {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->engine.warmup(impl_->cfg.num_loops);
    impl_->engine.clear_slot_page_table(0u);
    impl_->release_slot_draft_locked(0u);
}

size_t Dory2BatchEngine::vocab_size() const noexcept {
    return static_cast<size_t>(kDoryVocabSize);
}

void Dory2BatchEngine::reset_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    if (slot_id >= impl_->max_slots) return;
    impl_->release_slot_draft_locked(slot_id);
    impl_->slot_num_loops[slot_id] = impl_->cfg.num_loops;
    impl_->slot_trackers[slot_id].clear();
    impl_->engine.clear_slot_page_table(slot_id);
}

void Dory2BatchEngine::release_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    if (slot_id >= impl_->max_slots) return;
    impl_->release_slot_draft_locked(slot_id);
    impl_->slot_num_loops[slot_id] = impl_->cfg.num_loops;
    impl_->slot_trackers[slot_id].clear();
    impl_->engine.clear_slot_page_table(slot_id);
}

PrefillChunkOutput Dory2BatchEngine::prefill_slot(const PrefillChunkRequest& req) {
    PrefillChunkOutput out{};
    const uint32_t M = static_cast<uint32_t>(req.tokens.size());
    if (M == 0u) return out;

    const Impl::IncomingPageCheck inc[1] = {
        Impl::IncomingPageCheck{req.slot_id, req.past_len, req.kv_page_ids}
    };
    const auto replacements = impl_->find_recycled_slot_pages_unlocked(inc);

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->apply_page_replacements_locked(replacements);
    if (req.slot_id >= impl_->max_slots) {
        throw std::out_of_range("Dory2BatchEngine::prefill_slot: invalid slot_id");
    }

    const uint32_t eff_loops = impl_->resolve_exec_loops(req.exec_variant);
    if (impl_->engine.slot_seq_len(req.slot_id) != req.past_len) {
        throw std::runtime_error(
            "Dory2BatchEngine::prefill_slot: slot seq_len mismatch (engine=" +
            std::to_string(impl_->engine.slot_seq_len(req.slot_id)) +
            ", req.past_len=" + std::to_string(req.past_len) + ")");
    }

    impl_->apply_slot_page_table_locked(req.slot_id, uint64_t(req.past_len) + M, req.kv_page_ids);
    impl_->slot_num_loops[req.slot_id] = eff_loops;

    if (req.need_last_logits) {
        int32_t argmax_id = -1;
        impl_->engine.forward(
            req.tokens.data(),
            M,
            impl_->prefill_logits_buf.data(),
            /*out_logits_all=*/nullptr,
            &argmax_id,
            eff_loops,
            req.slot_id,
            /*parity_hooks=*/nullptr
        );
        out.last_logits_view = impl_->prefill_logits_buf.data();
        out.last_logits_vocab = kDoryVocabSize;
        out.last_argmax = argmax_id;
    } else {
        impl_->engine.forward(
            req.tokens.data(),
            M,
            /*out_logits_last=*/nullptr,
            /*out_logits_all=*/nullptr,
            /*out_argmax_last=*/nullptr,
            eff_loops,
            req.slot_id,
            /*parity_hooks=*/nullptr
        );
    }

    // P0.5: Canonicalize inactive loop KV planes on any newly completed 64-token page BEFORE returning!
    impl_->zero_completed_pages_inactive_planes_locked(
        req.slot_id, req.past_len, req.past_len + M, eff_loops);
    impl_->tracker_record_tokens_locked(req.slot_id, req.past_len, req.tokens.data(), M, eff_loops);

    // Decoupled private-KV Draft prefill / PrefixCache hit hydration
    if (impl_->cfg.loop_draft) {
        const uint32_t sid = req.slot_id;
        const uint32_t min_spec_loops = resolve_min_spec_loops(impl_->cfg);
        const bool draft_wanted = req.prepare_mtp && (eff_loops >= min_spec_loops);
        if (!draft_wanted) {
            if (impl_->slot_draft_active[sid] || !impl_->slot_draft_pages[sid].empty()) {
                impl_->release_slot_draft_locked(sid);
            }
        } else if (!impl_->slot_draft_suppressed[sid]) {
            const uint32_t target_end = req.past_len + M;
            const uint64_t full_prompt_len = std::max<uint64_t>(
                static_cast<uint64_t>(req.prompt_tokens.size()),
                static_cast<uint64_t>(target_end));
            const uint64_t max_draft_cap_tokens =
                uint64_t(impl_->draft_kv_pool_pages) * uint64_t(kDoryKvPageTokens);

            if (req.past_len == 0u) {
                if (impl_->slot_draft_active[sid] || !impl_->slot_draft_pages[sid].empty() ||
                    impl_->engine.slot_draft_seq_len(sid) != 0u) {
                    impl_->release_slot_draft_locked(sid);
                }
                // P1.5 upfront check: ensure full known prompt fits in private draft pool BEFORE chunk 0 GPU work!
                const uint64_t full_needed_pages =
                    (full_prompt_len + uint64_t(kDoryKvPageTokens) - 1ULL) / uint64_t(kDoryKvPageTokens);
                const uint64_t avail_pages =
                    uint64_t(impl_->draft_free_pages.size()) + uint64_t(impl_->slot_draft_pages[sid].size());
                if (full_prompt_len > uint64_t(impl_->max_seq_len) ||
                    full_prompt_len > max_draft_cap_tokens ||
                    full_needed_pages > uint64_t(impl_->max_pages) ||
                    avail_pages < full_needed_pages) {
                    impl_->release_slot_draft_locked(sid);
                    impl_->slot_draft_suppressed[sid] = true;
                    impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                } else {
                    try {
                        if (!impl_->ensure_draft_pages_locked(sid, target_end)) {
                            impl_->release_slot_draft_locked(sid);
                            impl_->slot_draft_suppressed[sid] = true;
                            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            impl_->engine.prefill_draft_headless(req.tokens.data(), M, sid);
                            impl_->slot_draft_active[sid] = true;
                        }
                    } catch (const std::exception& e) {
                        impl_->release_slot_draft_locked(sid);
                        impl_->slot_draft_suppressed[sid] = true;
                        impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        if (impl_->engine.slot_seq_len(sid) != target_end) {
                            throw;
                        }
                        log_warn("HeavyMetal/Dory2", detail::format_log_message(
                            "Draft prefill failed on slot %u (%s) — degrading slot to target-only",
                            sid, e.what()));
                    } catch (...) {
                        impl_->release_slot_draft_locked(sid);
                        impl_->slot_draft_suppressed[sid] = true;
                        impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        if (impl_->engine.slot_seq_len(sid) != target_end) {
                            throw;
                        }
                        log_warn("HeavyMetal/Dory2", detail::format_log_message(
                            "Draft prefill failed on slot %u (unknown error) — degrading slot to target-only",
                            sid));
                    }
                }
            } else {
                const uint32_t draft_len = impl_->engine.slot_draft_seq_len(sid);
                if (impl_->slot_draft_active[sid] && draft_len == req.past_len) {
                    // Continuing cold chunked prefill (fallback boundary includes page attach!)
                    try {
                        if (!impl_->ensure_draft_pages_locked(sid, target_end)) {
                            impl_->release_slot_draft_locked(sid);
                            impl_->slot_draft_suppressed[sid] = true;
                            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            impl_->engine.prefill_draft_headless(req.tokens.data(), M, sid);
                        }
                    } catch (const std::exception& e) {
                        impl_->release_slot_draft_locked(sid);
                        impl_->slot_draft_suppressed[sid] = true;
                        impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        if (impl_->engine.slot_seq_len(sid) != target_end) {
                            throw;
                        }
                        log_warn("HeavyMetal/Dory2", detail::format_log_message(
                            "Draft continuation prefill failed on slot %u (%s) — degrading slot to target-only",
                            sid, e.what()));
                    } catch (...) {
                        impl_->release_slot_draft_locked(sid);
                        impl_->slot_draft_suppressed[sid] = true;
                        impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                        if (impl_->engine.slot_seq_len(sid) != target_end) {
                            throw;
                        }
                        log_warn("HeavyMetal/Dory2", detail::format_log_message(
                            "Draft continuation prefill failed on slot %u (unknown error) — degrading slot to target-only",
                            sid));
                    }
                } else if (!impl_->slot_draft_active[sid] && draft_len == 0u) {
                    // PrefixCache hit hydration (bounded by loop_draft_hydrate_max_tokens)
                    bool suffix_matches = (req.prompt_tokens.size() >= size_t(target_end));
                    if (suffix_matches) {
                        for (uint32_t i = 0; i < M; ++i) {
                            if (req.prompt_tokens[size_t(req.past_len) + size_t(i)] != req.tokens[i]) {
                                suffix_matches = false;
                                break;
                            }
                        }
                    }
                    const uint64_t full_needed_pages =
                        (full_prompt_len + uint64_t(kDoryKvPageTokens) - 1ULL) / uint64_t(kDoryKvPageTokens);
                    const uint64_t avail_pages =
                        uint64_t(impl_->draft_free_pages.size()) + uint64_t(impl_->slot_draft_pages[sid].size());
                    if (req.past_len <= impl_->cfg.loop_draft_hydrate_max_tokens &&
                        suffix_matches &&
                        full_prompt_len <= uint64_t(impl_->max_seq_len) &&
                        full_prompt_len <= max_draft_cap_tokens &&
                        full_needed_pages <= uint64_t(impl_->max_pages) &&
                        avail_pages >= full_needed_pages) {
                        try {
                            if (!impl_->ensure_draft_pages_locked(sid, target_end)) {
                                impl_->release_slot_draft_locked(sid);
                                impl_->slot_draft_suppressed[sid] = true;
                                impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                impl_->engine.prefill_draft_headless(req.prompt_tokens.data(), target_end, sid);
                                impl_->slot_draft_active[sid] = true;
                            }
                        } catch (const std::exception& e) {
                            impl_->release_slot_draft_locked(sid);
                            impl_->slot_draft_suppressed[sid] = true;
                            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                            if (impl_->engine.slot_seq_len(sid) != target_end) {
                                throw;
                            }
                            log_warn("HeavyMetal/Dory2", detail::format_log_message(
                                "Draft PrefixCache hydration failed on slot %u (%s) — degrading slot to target-only",
                                sid, e.what()));
                        } catch (...) {
                            impl_->release_slot_draft_locked(sid);
                            impl_->slot_draft_suppressed[sid] = true;
                            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                            if (impl_->engine.slot_seq_len(sid) != target_end) {
                                throw;
                            }
                            log_warn("HeavyMetal/Dory2", detail::format_log_message(
                                "Draft PrefixCache hydration failed on slot %u (unknown error) — degrading slot to target-only",
                                sid));
                        }
                    } else {
                        impl_->release_slot_draft_locked(sid);
                        impl_->slot_draft_suppressed[sid] = true;
                        impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    impl_->release_slot_draft_locked(sid);
                    impl_->slot_draft_suppressed[sid] = true;
                    impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    return out;
}

std::vector<DecodeVerifySlotOutput> Dory2BatchEngine::decode_verify_batch(
    std::span<const DecodeVerifySlotInput> slots
) {
    std::vector<DecodeVerifySlotOutput> outputs;
    if (slots.empty()) return outputs;

    std::vector<Impl::IncomingPageCheck> incs;
    incs.reserve(slots.size());
    for (const auto& s : slots) {
        incs.push_back(Impl::IncomingPageCheck{s.slot_id, s.past_len, s.kv_page_ids});
    }
    const auto replacements = impl_->find_recycled_slot_pages_unlocked(incs);

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->apply_page_replacements_locked(replacements);
    if (slots.size() > impl_->max_slots) {
        throw std::invalid_argument("Dory2BatchEngine::decode_verify_batch: batch exceeds max_slots");
    }

    const uint32_t batch_loops = impl_->resolve_exec_loops(slots[0].exec_variant);
    bool any_drafts = false;
    std::unordered_set<uint32_t> seen_slots;
    seen_slots.reserve(slots.size());
    for (const auto& s : slots) {
        if (s.slot_id >= impl_->max_slots) {
            throw std::out_of_range("Dory2BatchEngine::decode_verify_batch: invalid slot_id");
        }
        if (!seen_slots.insert(s.slot_id).second) {
            throw std::invalid_argument("Dory2BatchEngine::decode_verify_batch: duplicate slot_id in batch");
        }
        if (impl_->resolve_exec_loops(s.exec_variant) != batch_loops) {
            throw std::invalid_argument(
                "Dory2BatchEngine::decode_verify_batch: mixed num_loops inside single decode batch");
        }
        if (!s.draft_tokens.empty()) {
            any_drafts = true;
        }
    }

    const size_t C = slots.size();
    outputs.resize(C);

    if (!any_drafts) {
        // Fast path: unified loop-homogeneous multi-slot M=1 decode in ONE concurrent Metal CB!
        std::vector<Dory2BatchSlotInput> batch_inputs;
        batch_inputs.reserve(C);
        for (size_t i = 0; i < C; ++i) {
            const auto& s = slots[i];
            if (impl_->engine.slot_seq_len(s.slot_id) != s.past_len) {
                throw std::runtime_error(
                    "Dory2BatchEngine::decode_verify_batch: slot seq_len mismatch");
            }
            impl_->apply_slot_page_table_locked(s.slot_id, uint64_t(s.past_len) + 1u, s.kv_page_ids);
            impl_->slot_num_loops[s.slot_id] = batch_loops;
            // Cleanly release any active draft state so Target never advances ahead of Draft!
            if (impl_->slot_draft_active[s.slot_id] ||
                !impl_->slot_draft_pages[s.slot_id].empty() ||
                impl_->slot_draft_pending[s.slot_id].valid) {
                impl_->release_slot_draft_locked(s.slot_id);
                impl_->slot_draft_suppressed[s.slot_id] = true;
            } else {
                impl_->slot_verify_meta[s.slot_id].clear();
                impl_->slot_draft_pending[s.slot_id].clear();
            }
            batch_inputs.push_back(Dory2BatchSlotInput{s.slot_id, s.committed_token});
        }

        if (impl_->batch_logits_buf.size() < C * size_t(kDoryVocabSize)) {
            impl_->batch_logits_buf.resize(C * size_t(kDoryVocabSize));
        }
        if (impl_->batch_argmax_buf.size() < C) {
            impl_->batch_argmax_buf.resize(C);
        }

        impl_->engine.decode_batch_m1(
            batch_inputs,
            batch_loops,
            impl_->batch_argmax_buf.data(),
            impl_->batch_logits_buf.data()
        );

        for (size_t i = 0; i < C; ++i) {
            const auto& s = slots[i];
            impl_->zero_completed_pages_inactive_planes_locked(
                s.slot_id, s.past_len, s.past_len + 1u, batch_loops);
            impl_->tracker_record_tokens_locked(s.slot_id, s.past_len, &s.committed_token, 1u, batch_loops);
            auto& o = outputs[i];
            o.slot_id = s.slot_id;
            o.target_logits_view = impl_->batch_logits_buf.data() + i * size_t(kDoryVocabSize);
            o.target_logits_count = kDoryVocabSize;
            o.target_row_vocab = kDoryVocabSize;
            o.target_argmax = {impl_->batch_argmax_buf[i]};
        }
        return outputs;
    }

    // P0.2 Speculative verification path: pre-validate ALL slots, verify pairwise exclusivity of
    // writable destination pages across the entire batch, and resize verify_logits_buf ONCE upfront!
    size_t total_verify_tokens = 0u;
    std::unordered_map<uint32_t, uint32_t> writable_page_owner; // phys_page -> slot_id
    std::vector<std::vector<uint32_t>> resolved_pages(C);
    for (size_t i = 0; i < C; ++i) {
        const auto& s = slots[i];
        const uint32_t M = 1u + static_cast<uint32_t>(s.draft_tokens.size());
        if (impl_->engine.slot_seq_len(s.slot_id) != s.past_len) {
            throw std::runtime_error(
                "Dory2BatchEngine::decode_verify_batch: slot seq_len mismatch in verify");
        }
        const uint64_t end_pos = uint64_t(s.past_len) + uint64_t(M);
        if (end_pos > uint64_t(impl_->max_seq_len)) {
            throw std::out_of_range("Dory2BatchEngine::decode_verify_batch: exceeds max_seq_len");
        }
        const uint32_t first_w_lp = s.past_len / kDoryKvPageTokens;
        const uint32_t last_w_lp = static_cast<uint32_t>((end_pos - 1ULL) / kDoryKvPageTokens);
        const uint32_t needed_lp = last_w_lp + 1u;
        if (s.kv_page_ids.empty()) {
            const uint32_t base = impl_->cfg.base.uncached_page_base(s.slot_id, end_pos);
            resolved_pages[i].resize(needed_lp);
            for (uint32_t lp = 0; lp < needed_lp; ++lp) resolved_pages[i][lp] = base + lp;
        } else {
            if (s.kv_page_ids.size() < needed_lp || s.kv_page_ids.size() > impl_->max_pages) {
                throw std::out_of_range(
                    "Dory2BatchEngine::decode_verify_batch: incomplete/oversized page table");
            }
            resolved_pages[i].assign(s.kv_page_ids.begin(), s.kv_page_ids.end());
        }
        for (uint32_t lp = first_w_lp; lp <= last_w_lp; ++lp) {
            const uint32_t pid = resolved_pages[i][lp];
            if (pid >= impl_->kv_pool_pages) {
                throw std::out_of_range("Dory2BatchEngine::decode_verify_batch: KV page ID out of bounds");
            }
            auto [it, inserted] = writable_page_owner.emplace(pid, s.slot_id);
            if (!inserted) {
                throw std::invalid_argument(
                    "Dory2BatchEngine::decode_verify_batch: writable KV page " +
                    std::to_string(pid) + " aliased across batch slots");
            }
        }
        total_verify_tokens += M;
    }
    for (size_t i = 0; i < C; ++i) {
        const uint32_t sid = slots[i].slot_id;
        for (uint32_t pid : resolved_pages[i]) {
            auto it = writable_page_owner.find(pid);
            if (it != writable_page_owner.end() && it->second != sid) {
                throw std::invalid_argument(
                    "Dory2BatchEngine::decode_verify_batch: KV page " +
                    std::to_string(pid) + " collides between read and write slots in batch");
            }
        }
    }

    // Resize ONCE upfront before slot 0 so every target_logits_view pointer is stable & disjoint!
    if (impl_->verify_logits_buf.size() < total_verify_tokens * size_t(kDoryVocabSize)) {
        impl_->verify_logits_buf.resize(total_verify_tokens * size_t(kDoryVocabSize));
    }
    if (impl_->verify_argmax_buf.size() < total_verify_tokens) {
        impl_->verify_argmax_buf.resize(total_verify_tokens);
    }

    size_t token_offset = 0u;
    for (size_t i = 0; i < C; ++i) {
        const auto& s = slots[i];
        const uint32_t sid = s.slot_id;
        const uint32_t M = 1u + static_cast<uint32_t>(s.draft_tokens.size());
        impl_->apply_slot_page_table_locked(sid, uint64_t(s.past_len) + M, s.kv_page_ids);
        impl_->slot_num_loops[sid] = batch_loops;

        float* logits_slice = impl_->verify_logits_buf.data() + token_offset * size_t(kDoryVocabSize);
        int32_t* argmax_slice = impl_->verify_argmax_buf.data() + token_offset;
        token_offset += M;

        // Explicit 3-way per-slot verification modes:
        if (s.draft_tokens.empty()) {
            // Mode 1: VerifyMode::None (M=1 non-speculative peer in a mixed batch)
            if (impl_->slot_draft_active[sid] ||
                !impl_->slot_draft_pages[sid].empty() ||
                impl_->slot_draft_pending[sid].valid) {
                impl_->release_slot_draft_locked(sid);
                impl_->slot_draft_suppressed[sid] = true;
            } else {
                impl_->slot_verify_meta[sid].clear();
                impl_->slot_draft_pending[sid].clear();
            }

            int32_t argmax_id = -1;
            impl_->engine.forward(
                &s.committed_token,
                1u,
                logits_slice,
                /*out_logits_all=*/nullptr,
                &argmax_id,
                batch_loops,
                sid,
                /*parity_hooks=*/nullptr
            );
            impl_->zero_completed_pages_inactive_planes_locked(
                sid, s.past_len, s.past_len + 1u, batch_loops);
            impl_->tracker_record_tokens_locked(sid, s.past_len, &s.committed_token, 1u, batch_loops);

            auto& o = outputs[i];
            o.slot_id = sid;
            o.target_logits_view = logits_slice;
            o.target_logits_count = kDoryVocabSize;
            o.target_row_vocab = kDoryVocabSize;
            o.target_argmax = {argmax_id};
            continue;
        }

        const auto& pend = impl_->slot_draft_pending[sid];
        const bool matches_pending =
            impl_->cfg.loop_draft &&
            impl_->slot_draft_active[sid] &&
            pend.valid &&
            pend.base_seq == s.past_len &&
            pend.committed_token == s.committed_token &&
            pend.target_loops == batch_loops &&
            pend.draft_tokens.size() == s.draft_tokens.size() &&
            std::equal(pend.draft_tokens.begin(), pend.draft_tokens.end(), s.draft_tokens.begin());

        std::vector<int32_t> seq_toks;
        seq_toks.reserve(M);
        seq_toks.push_back(s.committed_token);
        seq_toks.insert(seq_toks.end(), s.draft_tokens.begin(), s.draft_tokens.end());

        if (matches_pending) {
            // Mode 2: VerifyMode::GpuRing (production loop_draft: single-CB GPU ring verify + DMA commit!)
            impl_->engine.verify_draft_target(
                sid,
                seq_toks.data(),
                M,
                batch_loops,
                logits_slice,
                argmax_slice
            );

            auto& meta = impl_->slot_verify_meta[sid];
            meta.clear();
            meta.mode = Impl::VerifyMode::GpuRing;
            meta.base_seq = s.past_len;
            meta.gamma = static_cast<uint32_t>(s.draft_tokens.size());
            meta.eff_loops = batch_loops;
            meta.seq_toks = std::move(seq_toks);
            // Defer slot_trackers update until commit_slots_verify_batch so rejected drafts NEVER pollute hashes!

            auto& o = outputs[i];
            o.slot_id = sid;
            o.target_logits_view = logits_slice;
            o.target_logits_count = size_t(M) * size_t(kDoryVocabSize);
            o.target_row_vocab = kDoryVocabSize;
            o.target_argmax.assign(argmax_slice, argmax_slice + M);
        } else {
            // Mode 3: VerifyMode::SnapshotReplay (external synthetic draft not from draft_mtp3)
            if (impl_->slot_draft_active[sid] ||
                !impl_->slot_draft_pages[sid].empty() ||
                impl_->slot_draft_pending[sid].valid) {
                impl_->release_slot_draft_locked(sid);
            }

            auto& meta = impl_->slot_verify_meta[sid];
            meta.clear();
            meta.mode = Impl::VerifyMode::SnapshotReplay;
            meta.base_seq = s.past_len;
            meta.gamma = static_cast<uint32_t>(s.draft_tokens.size());
            meta.eff_loops = batch_loops;
            meta.pre_snap = impl_->engine.snapshot_slot_state(sid);
            meta.seq_toks = seq_toks;
            meta.pre_tracker_tokens = impl_->slot_trackers[sid].tokens.size();
            meta.pre_tracker_pages = impl_->slot_trackers[sid].page_hashes.size();

            impl_->engine.forward(
                seq_toks.data(),
                M,
                /*out_logits_last=*/nullptr,
                logits_slice,
                /*out_argmax_last=*/nullptr,
                batch_loops,
                sid,
                /*parity_hooks=*/nullptr
            );
            impl_->tracker_record_tokens_locked(sid, s.past_len, seq_toks.data(), M, batch_loops);

            auto& o = outputs[i];
            o.slot_id = sid;
            o.target_logits_view = logits_slice;
            o.target_logits_count = size_t(M) * size_t(kDoryVocabSize);
            o.target_row_vocab = kDoryVocabSize;
        }
    }
    return outputs;
}

uint32_t Dory2BatchEngine::max_single_slot_burst_k() const noexcept {
    return kDoryMaxBurstK;
}

DecodeBurstResult Dory2BatchEngine::decode_burst_single(const DecodeBurstInput& req) {
    DecodeBurstResult res{};

    // GPU-resident burst in Dory2Engine is greedy-only (temperature <= 0, no penalties).
    // For sampled or penalized requests, return empty so scheduler uses decode_verify_batch.
    const bool greedy_unpenalized =
        (req.sampling_params.temperature <= 0.0f &&
         req.sampling_params.presence_penalty == 0.0f &&
         req.sampling_params.repetition_penalty == 1.0f);
    if (!greedy_unpenalized || req.burst_k < 2u || req.slot_id >= impl_->max_slots) {
        return res;
    }

    const Impl::IncomingPageCheck inc[1] = {
        Impl::IncomingPageCheck{req.slot_id, req.past_len, req.kv_page_ids}
    };
    const auto replacements = impl_->find_recycled_slot_pages_unlocked(inc);

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->apply_page_replacements_locked(replacements);

    // Never advance Target via burst when decoupled loop_draft is active on this slot!
    if (impl_->slot_draft_active[req.slot_id]) {
        return res;
    }

    const uint32_t eff_loops = impl_->resolve_exec_loops(req.exec_variant);
    if (impl_->engine.slot_seq_len(req.slot_id) != req.past_len) {
        return res;
    }

    impl_->apply_slot_page_table_locked(
        req.slot_id, uint64_t(req.past_len) + uint64_t(req.burst_k), req.kv_page_ids);
    impl_->slot_num_loops[req.slot_id] = eff_loops;
    impl_->slot_verify_meta[req.slot_id].clear();

    res.emitted_tokens.resize(req.burst_k);
    const uint32_t got = impl_->engine.decode_burst_greedy(
        req.committed_token,
        req.burst_k,
        res.emitted_tokens.data(),
        eff_loops,
        req.slot_id,
        /*stop_on_eos=*/false
    );
    res.emitted_tokens.resize(got);
    if (got > 0u) {
        impl_->zero_completed_pages_inactive_planes_locked(
            req.slot_id, req.past_len, req.past_len + got, eff_loops);
        std::vector<int32_t> written_toks;
        written_toks.reserve(got);
        written_toks.push_back(req.committed_token);
        for (uint32_t j = 0; j + 1u < got; ++j) {
            written_toks.push_back(res.emitted_tokens[j]);
        }
        impl_->tracker_record_tokens_locked(
            req.slot_id, req.past_len, written_toks.data(), got, eff_loops);
    }
    return res;
}

void Dory2BatchEngine::commit_slot_verify(
    uint32_t slot_id,
    uint32_t new_seq_len,
    uint32_t num_drafted,
    uint32_t num_accepted
) {
    CommitVerifySlotInput single[1] = {
        CommitVerifySlotInput{slot_id, new_seq_len, num_drafted, num_accepted}
    };
    commit_slots_verify_batch(single);
}

void Dory2BatchEngine::commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) {
    if (commits.empty()) return;
    std::lock_guard<std::mutex> lk(impl_->engine_mu);

    // Phase 1: Validate all GpuRing commits upfront before executing ONE batched GPU-DMA commit!
    std::vector<Dory2SpecCommitItem> ring_items;
    std::vector<size_t> ring_commit_indices;
    ring_items.reserve(commits.size());
    ring_commit_indices.reserve(commits.size());

    std::unordered_set<uint32_t> seen_slots;
    seen_slots.reserve(commits.size());

    for (size_t idx = 0; idx < commits.size(); ++idx) {
        const auto& c = commits[idx];
        if (c.slot_id >= impl_->max_slots) {
            throw std::out_of_range("Dory2BatchEngine::commit_slots_verify_batch: invalid slot_id");
        }
        if (!seen_slots.insert(c.slot_id).second) {
            throw std::invalid_argument("Dory2BatchEngine::commit_slots_verify_batch: duplicate slot_id");
        }
        const auto& meta = impl_->slot_verify_meta[c.slot_id];
        if (meta.mode == Impl::VerifyMode::GpuRing) {
            if (c.num_accepted > meta.gamma ||
                c.new_seq_len != meta.base_seq + 1u + c.num_accepted ||
                meta.seq_toks.size() < size_t(1u + meta.gamma)) {
                throw std::invalid_argument(
                    "Dory2BatchEngine::commit_slots_verify_batch: GpuRing commit metadata mismatch");
            }
            Dory2SpecCommitItem item{};
            item.slot_id = c.slot_id;
            item.target_num_loops = meta.eff_loops;
            item.accepted = c.num_accepted;
            item.gamma = meta.gamma;
            item.last_draft_tok = (meta.gamma > 0u) ? meta.seq_toks[meta.gamma] : 0;
            item.base_seq = meta.base_seq;
            ring_items.push_back(item);
            ring_commit_indices.push_back(idx);
        }
    }

    // Phase 2: Execute ONE single batched Metal GPU-DMA commit across all GpuRing slots!
    if (!ring_items.empty()) {
        impl_->engine.commit_spec_verify_batch(ring_items);
    }

    // Phase 3: Update trackers (committed tokens ONLY!), P0.5 zeroing, telemetry & clear metadata!
    for (size_t k = 0; k < ring_commit_indices.size(); ++k) {
        const auto& c = commits[ring_commit_indices[k]];
        auto& meta = impl_->slot_verify_meta[c.slot_id];
        const uint32_t committed_n = 1u + c.num_accepted;
        impl_->zero_completed_pages_inactive_planes_locked(
            c.slot_id, meta.base_seq, c.new_seq_len, meta.eff_loops);
        impl_->tracker_record_tokens_locked(
            c.slot_id, meta.base_seq, meta.seq_toks.data(), committed_n, meta.eff_loops);
        impl_->spec_commits_total.fetch_add(1, std::memory_order_relaxed);
        impl_->spec_accepted_total.fetch_add(c.num_accepted, std::memory_order_relaxed);
        impl_->spec_drafted_total.fetch_add(meta.gamma, std::memory_order_relaxed);
        meta.clear();
        impl_->slot_draft_pending[c.slot_id].clear();
    }

    // Phase 4: Handle any SnapshotReplay (external synthetic drafts) and Mode::None commits
    for (const auto& c : commits) {
        auto& meta = impl_->slot_verify_meta[c.slot_id];
        if (meta.mode == Impl::VerifyMode::SnapshotReplay) {
            if (c.num_drafted > 0u && c.num_accepted < c.num_drafted) {
                impl_->engine.rollback_slot_state(c.slot_id, meta.pre_snap);
                auto& tr = impl_->slot_trackers[c.slot_id];
                if (tr.tokens.size() > meta.pre_tracker_tokens) {
                    tr.tokens.resize(meta.pre_tracker_tokens);
                }
                if (tr.page_hashes.size() > meta.pre_tracker_pages) {
                    tr.page_hashes.resize(meta.pre_tracker_pages);
                }
                if (tr.zero_root_page_hashes.size() > meta.pre_tracker_pages) {
                    tr.zero_root_page_hashes.resize(meta.pre_tracker_pages);
                }
                const uint32_t replay_n = std::min<uint32_t>(
                    1u + c.num_accepted, static_cast<uint32_t>(meta.seq_toks.size()));
                if (replay_n > 0u) {
                    impl_->engine.forward(
                        meta.seq_toks.data(),
                        replay_n,
                        /*out_logits_last=*/nullptr,
                        /*out_logits_all=*/nullptr,
                        /*out_argmax_last=*/nullptr,
                        meta.eff_loops,
                        c.slot_id,
                        /*parity_hooks=*/nullptr
                    );
                    impl_->tracker_record_tokens_locked(
                        c.slot_id, meta.pre_snap.seq_len, meta.seq_toks.data(), replay_n, meta.eff_loops);
                }
            }
            impl_->zero_completed_pages_inactive_planes_locked(
                c.slot_id, meta.base_seq, meta.base_seq + 1u + c.num_accepted, meta.eff_loops);
            meta.clear();
        } else if (meta.mode == Impl::VerifyMode::None) {
            meta.clear();
        }
    }
}

MtpDraftResult Dory2BatchEngine::draft_mtp3(const DraftMtp3Request& req) {
    auto batch = draft_mtp3_batch(std::span<const DraftMtp3Request>(&req, 1u));
    return batch.empty() ? MtpDraftResult{} : std::move(batch[0]);
}

std::vector<MtpDraftResult> Dory2BatchEngine::draft_mtp3_batch(std::span<const DraftMtp3Request> reqs) {
    std::vector<MtpDraftResult> results(reqs.size());
    if (!impl_->cfg.loop_draft || reqs.empty()) {
        return results;
    }

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    const uint32_t min_spec_loops = resolve_min_spec_loops(impl_->cfg);

    // Defensive per-K concurrency count within this batch (mirrors scheduler's mtp_same_variant_only cap)
    std::unordered_map<uint32_t, uint32_t> batch_k_counts;
    for (const auto& dreq : reqs) {
        if (dreq.slot_id >= impl_->max_slots) continue;
        const uint32_t eff_loops = impl_->resolve_exec_loops(dreq.exec_variant);
        ++batch_k_counts[eff_loops];
    }

    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto& dreq = reqs[i];
        const uint32_t sid = dreq.slot_id;
        if (sid >= impl_->max_slots || dreq.k == 0u) continue;

        const uint32_t eff_loops = impl_->resolve_exec_loops(dreq.exec_variant);
        if (eff_loops < min_spec_loops ||
            !impl_->slot_draft_active[sid] ||
            impl_->slot_draft_suppressed[sid]) {
            continue;
        }
        if (batch_k_counts[eff_loops] > impl_->cfg.loop_draft_max_same_k_slots) {
            impl_->release_slot_draft_locked(sid);
            impl_->slot_draft_suppressed[sid] = true;
            continue;
        }

        const uint32_t target_seq = impl_->engine.slot_seq_len(sid);
        const uint32_t base_seq = dreq.pos + 1u;
        const uint32_t logical_draft_len = impl_->engine.slot_draft_seq_len(sid);
        if (target_seq == 0u ||
            base_seq != target_seq ||
            logical_draft_len != base_seq ||
            impl_->slot_num_loops[sid] != eff_loops) {
            impl_->slot_draft_pending[sid].clear();
            continue;
        }

        const uint32_t gamma = std::min<uint32_t>({
            dreq.k,
            effective_draft_k_for_loops(impl_->cfg, eff_loops),
            kDoryServerMaxDraftK
        });
        if (gamma == 0u) continue;

        if (uint64_t(base_seq) + uint64_t(gamma) > uint64_t(impl_->max_seq_len)) {
            impl_->release_slot_draft_locked(sid);
            impl_->slot_draft_suppressed[sid] = true;
            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
            continue;
        }

        impl_->slot_draft_pending[sid].clear();
        const auto t0 = std::chrono::steady_clock::now();
        MtpDraftResult& dres = results[i];
        dres.start_pos = dreq.pos;
        dres.end_pos = dreq.pos + gamma;

        const SamplingParams default_sampling{};
        const SamplingParams& sp = dreq.sampling ? *dreq.sampling : default_sampling;
        const bool is_greedy_unpenalized =
            !dreq.return_dists &&
            (sp.temperature <= 0.0f &&
             sp.presence_penalty == 0.0f &&
             sp.repetition_penalty == 1.0f);

        try {
            if (!impl_->ensure_draft_pages_locked(sid, uint64_t(base_seq) + uint64_t(gamma))) {
                dres = MtpDraftResult{};
                impl_->release_slot_draft_locked(sid);
                impl_->slot_draft_suppressed[sid] = true;
                impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (is_greedy_unpenalized) {
                dres.draft_tokens.resize(gamma);
                impl_->engine.draft_rollout_greedy(
                    sid, dreq.committed_token, gamma, dres.draft_tokens.data());
            } else {
                std::mt19937_64 fallback_rng(sp.seed);
                std::mt19937_64& rng_ref = dreq.rng ? *dreq.rng : fallback_rng;
                impl_->engine.draft_rollout_sampled(
                    sid, dreq.committed_token, gamma, sp, rng_ref, dreq.seen_counts,
                    dres.draft_tokens, dres.draft_dists);
                if (!dreq.return_dists) {
                    dres.draft_dists.clear();
                }
            }
        } catch (const std::exception& e) {
            dres = MtpDraftResult{};
            impl_->release_slot_draft_locked(sid);
            impl_->slot_draft_suppressed[sid] = true;
            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
            if (impl_->engine.slot_seq_len(sid) != target_seq) {
                throw;
            }
            log_warn("HeavyMetal/Dory2", detail::format_log_message(
                "Draft rollout failed on slot %u (%s) — degrading slot to target-only",
                sid, e.what()));
            continue;
        } catch (...) {
            dres = MtpDraftResult{};
            impl_->release_slot_draft_locked(sid);
            impl_->slot_draft_suppressed[sid] = true;
            impl_->spec_fallbacks_total.fetch_add(1, std::memory_order_relaxed);
            if (impl_->engine.slot_seq_len(sid) != target_seq) {
                throw;
            }
            log_warn("HeavyMetal/Dory2", detail::format_log_message(
                "Draft rollout failed on slot %u (unknown error) — degrading slot to target-only",
                sid));
            continue;
        }

        dres.draft_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        auto& pend = impl_->slot_draft_pending[sid];
        pend.base_seq = base_seq;
        pend.committed_token = dreq.committed_token;
        pend.draft_tokens = dres.draft_tokens;
        pend.target_loops = eff_loops;
        pend.valid = !dres.draft_tokens.empty();
    }

    return results;
}

bool Dory2BatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob
) {
    return restore_gdn_anchor(slot_id, seq_len, kv_page_ids, anchor_blob, /*exec_variant=*/0u);
}

bool Dory2BatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob,
    uint8_t exec_variant
) {
    // Inspect PrefixCache OUTSIDE engine_mu so lock order PrefixCache::mu_ -> engine_mu holds!
    const Impl::IncomingPageCheck inc[1] = {
        Impl::IncomingPageCheck{slot_id, seq_len, kv_page_ids}
    };
    const auto replacements = impl_->find_recycled_slot_pages_unlocked(inc);
    std::vector<Hash256> restored_hashes;
    if (impl_->prefix_cache && !kv_page_ids.empty()) {
        const size_t needed = size_t(seq_len / kDoryKvPageTokens);
        restored_hashes.reserve(std::min(needed, kv_page_ids.size()));
        for (size_t i = 0; i < needed && i < kv_page_ids.size(); ++i) {
            const auto info = impl_->prefix_cache->inspect_page_by_id(kv_page_ids[i]);
            if (info.has_value()) {
                restored_hashes.push_back(info->page_hash);
            } else {
                restored_hashes.clear();
                break;
            }
        }
    }

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->apply_page_replacements_locked(replacements);
    return impl_->restore_anchor_locked(
        slot_id, seq_len, kv_page_ids, anchor_blob, exec_variant, restored_hashes);
}

std::vector<uint8_t> Dory2BatchEngine::capture_gdn_anchor(uint32_t slot_id, uint32_t seq_len) {
    // Scheduler calls capture_gdn_anchor ONLY after PrefixCache::commit_pages() succeeded cleanly,
    // so immediately sync any deduplicated canonical pages onto Dory2Engine BEFORE returning!
    const auto replacements = impl_->find_recycled_slot_pages_unlocked({}, /*force_committed_slot=*/slot_id);

    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    impl_->apply_page_replacements_locked(replacements);
    if (slot_id >= impl_->max_slots) return {};
    if (impl_->engine.slot_seq_len(slot_id) != seq_len) return {};
    return impl_->engine.capture_gdp_anchor(slot_id);
}

const ServerEngineConfig& Dory2BatchEngine::config() const noexcept { return impl_->cfg.base; }
const Dory2ServerConfig& Dory2BatchEngine::dory_config() const noexcept { return impl_->cfg; }
const Dory2Tokenizer& Dory2BatchEngine::tokenizer() const noexcept { return impl_->engine.tokenizer(); }
const HmqManifest& Dory2BatchEngine::manifest() const noexcept { return impl_->engine.manifest(); }
const MetalContext& Dory2BatchEngine::metal_context() const noexcept { return impl_->engine.metal_context(); }
const HmqModelLoader& Dory2BatchEngine::loader() const noexcept { return impl_->engine.loader(); }
PrefixCache* Dory2BatchEngine::prefix_cache() noexcept { return impl_->prefix_cache.get(); }
const PrefixCache* Dory2BatchEngine::prefix_cache() const noexcept { return impl_->prefix_cache.get(); }
void Dory2BatchEngine::flush_cache() {
    if (impl_->prefix_cache) impl_->prefix_cache->flush();
}

size_t Dory2BatchEngine::draft_pages_in_use() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    size_t used = 0u;
    for (const auto& pages : impl_->slot_draft_pages) {
        used += pages.size();
    }
    return used;
}

size_t Dory2BatchEngine::draft_pages_total() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return static_cast<size_t>(impl_->draft_kv_pool_pages);
}

uint64_t Dory2BatchEngine::spec_commits_total() const noexcept {
    return impl_->spec_commits_total.load(std::memory_order_relaxed);
}

uint64_t Dory2BatchEngine::spec_accepted_total() const noexcept {
    return impl_->spec_accepted_total.load(std::memory_order_relaxed);
}

uint64_t Dory2BatchEngine::spec_drafted_total() const noexcept {
    return impl_->spec_drafted_total.load(std::memory_order_relaxed);
}

uint64_t Dory2BatchEngine::spec_fallbacks_total() const noexcept {
    return impl_->spec_fallbacks_total.load(std::memory_order_relaxed);
}

uint32_t Dory2BatchEngine::slot_seq_len(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    if (slot_id >= impl_->max_slots) {
        throw std::out_of_range("Dory2BatchEngine::slot_seq_len: invalid slot_id");
    }
    return impl_->engine.slot_seq_len(slot_id);
}

void Dory2BatchEngine::debug_detach_slot_draft_table_for_test(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    if (slot_id >= impl_->max_slots) {
        throw std::out_of_range("Dory2BatchEngine::debug_detach_slot_draft_table_for_test: invalid slot_id");
    }
    impl_->engine.clear_slot_draft_page_table(slot_id);
}

void Dory2BatchEngine::debug_fail_next_draft_alloc_for_test(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    if (slot_id >= impl_->max_slots) {
        throw std::out_of_range("Dory2BatchEngine::debug_fail_next_draft_alloc_for_test: invalid slot_id");
    }
    impl_->debug_fail_next_draft_alloc_slot = slot_id;
}

// ============================================================================
// 2. Dory2HttpBackend (OpenAI + Anthropic + Jev <-> ContinuousBatchScheduler)
// ============================================================================

struct Dory2HttpBackend::Impl {
    Dory2ServerConfig cfg;
    Dory2BatchEngine engine;
    std::unique_ptr<ContinuousBatchScheduler> scheduler;

    std::atomic<bool> stop_worker{false};
    std::atomic<bool> shutting_down{false};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::mutex pending_mu;
    std::unordered_map<uint64_t, std::function<void()>> pending_waiters;
    std::mutex shutdown_join_mu;
    bool shutdown_completed = false;
    std::thread worker_thread;

    std::chrono::steady_clock::time_point start_time;
    std::atomic<uint64_t> total_prefill_tokens{0};
    std::atomic<uint64_t> total_prefill_us{0};

    std::once_flag vocab_pieces_once;
    std::vector<std::string_view> vocab_pieces_cache;

    const std::vector<std::string_view>& vocab_pieces() {
        std::call_once(vocab_pieces_once, [&]() {
            const size_t vsz = engine.vocab_size();
            const int32_t tvsz = engine.tokenizer().vocab_size();
            vocab_pieces_cache.resize(vsz);
            for (size_t i = 0; i < vsz; ++i) {
                if (static_cast<int32_t>(i) < tvsz) {
                    vocab_pieces_cache[i] = engine.tokenizer().token_bytes(static_cast<int32_t>(i));
                }
            }
        });
        return vocab_pieces_cache;
    }

    uint32_t resolve_request_num_loops(
        std::optional<int> explicit_loops,
        std::string_view effective_effort,
        bool explicit_effort_requested
    ) const {
        if (explicit_loops.has_value()) {
            const int k = *explicit_loops;
            if (k < 1 || k > static_cast<int>(cfg.max_loops)) {
                throw std::invalid_argument(
                    "Requested num_loops=" + std::to_string(k) +
                    " exceeds configured max_loops=" + std::to_string(cfg.max_loops) +
                    " for model '" + cfg.base.model_id + "'");
            }
            return static_cast<uint32_t>(k);
        }
        if (cfg.effort_scales_loops && !effective_effort.empty()) {
            if (effective_effort == "off" || effective_effort == "low") {
                return 1u;
            }
            if (effective_effort == "medium") {
                return std::min<uint32_t>(2u, cfg.max_loops);
            }
            if (effective_effort == "high" && explicit_effort_requested) {
                return std::min<uint32_t>(3u, cfg.max_loops);
            }
            if (effective_effort == "xhigh") {
                return cfg.max_loops;
            }
        }
        return cfg.num_loops;
    }

    Hash256 root_hash_for_loops(uint32_t num_loops) const noexcept {
        return compute_dory2_root_hash(
            static_cast<uint8_t>(num_loops),
            static_cast<uint8_t>(cfg.kv_mode),
            static_cast<uint8_t>(cfg.kv_quant)
        );
    }

    detail::RepeatedErrorLog step_errors{"HeavyMetal/Dory2"}; // worker_thread only

    void worker_loop() {
        while (!stop_worker.load(std::memory_order_acquire)) {
            if (!scheduler->has_work()) {
                std::unique_lock<std::mutex> lk(wake_mu);
                wake_cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                    return stop_worker.load(std::memory_order_acquire) || scheduler->has_work();
                });
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            StepSummary s{};
            try {
                s = scheduler->step();
            } catch (const std::exception& e) {
                step_errors.report(std::string("ERROR in scheduler step: ") + e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            } catch (...) {
                step_errors.report("ERROR: unknown exception in scheduler step");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            if (s.ran_prefill && s.prefill_tokens > 0) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                total_prefill_tokens.fetch_add(s.prefill_tokens, std::memory_order_relaxed);
                total_prefill_us.fetch_add(
                    static_cast<uint64_t>(std::max<int64_t>(us, 1)), std::memory_order_relaxed);
            } else if (!s.did_work) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    }
};

Dory2HttpBackend::Dory2HttpBackend(const Dory2ServerConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->cfg.base.mtp3_enabled = false;
    impl_->cfg.base.enable_lite_endpoint = false;
    impl_->start_time = std::chrono::steady_clock::now();
    impl_->engine.init(impl_->cfg);
    impl_->cfg = impl_->engine.dory_config();

    SchedulerConfig scfg;
    scfg.max_slots = impl_->engine.config().max_slots;
    scfg.max_batch_tokens = impl_->cfg.loop_draft
        ? std::max<uint32_t>(scfg.max_slots * (1u + impl_->cfg.loop_draft_k), 16u)
        : std::max<uint32_t>(scfg.max_slots, 16u);
    scfg.prefill_chunk = std::clamp<uint32_t>(impl_->engine.config().prefill_chunk, 64u, 4096u);
    scfg.adaptive_tail_chunk = 1024;
    scfg.interactive_prefill_chunk = 512;
    scfg.decode_steps_per_prefill = 1;
    scfg.max_seq_len = impl_->engine.config().max_seq_len;
    scfg.commit_generated_pages = true;
    scfg.mtp_max_active_slots = impl_->cfg.loop_draft ? impl_->cfg.loop_draft_max_same_k_slots : 0u;
    scfg.mtp_adaptive_k = false;
    scfg.mtp_same_variant_only = true;

    impl_->scheduler = std::make_unique<ContinuousBatchScheduler>(
        &impl_->engine, impl_->engine.prefix_cache(), scfg);
    impl_->worker_thread = std::thread([this] { impl_->worker_loop(); });
}

Dory2HttpBackend::~Dory2HttpBackend() { shutdown(); }

void Dory2HttpBackend::shutdown() {
    // Review #2 P1-C: Serialize the entire shutdown sequence under shutdown_join_mu so concurrent
    // shutdown() callers NEVER return before waiter wakeup, cancellation, worker join,
    // drain_cancellations(), and L2 cache flush have ALL completed!
    // Lock order: shutdown_join_mu -> pending_mu (released before notify/cancel/join/flush);
    // notify_fn() only signals sync->cv (never calls external on_chunk callbacks).
    std::lock_guard<std::mutex> join_lk(impl_->shutdown_join_mu);
    if (impl_->shutdown_completed) return;

    std::vector<uint64_t> active_ids;
    std::vector<std::function<void()>> waiters;
    {
        std::lock_guard<std::mutex> lk(impl_->pending_mu);
        impl_->shutting_down.store(true, std::memory_order_release);
        active_ids.reserve(impl_->pending_waiters.size());
        waiters.reserve(impl_->pending_waiters.size());
        for (auto& [rid, notify_fn] : impl_->pending_waiters) {
            active_ids.push_back(rid);
            waiters.push_back(std::move(notify_fn));
        }
        impl_->pending_waiters.clear();
    }

    impl_->stop_worker.store(true, std::memory_order_release);
    impl_->wake_cv.notify_all();

    // Wake EVERY waiting caller FIRST (setting aborted_shutdown before cancel_request triggers on_delta!)
    // and then cancel all queued/active requests BEFORE joining worker_thread!
    for (auto& notify_fn : waiters) {
        if (notify_fn) notify_fn();
    }
    if (impl_->scheduler) {
        for (uint64_t rid : active_ids) {
            impl_->scheduler->cancel_request(rid);
        }
    }

    if (impl_->worker_thread.joinable()) impl_->worker_thread.join();
    if (impl_->scheduler) impl_->scheduler->drain_cancellations();
    impl_->engine.flush_cache();
    impl_->shutdown_completed = true;
}

std::string Dory2HttpBackend::model_id() { return impl_->cfg.base.model_id; }
std::vector<std::string> Dory2HttpBackend::model_ids() { return {impl_->cfg.base.model_id}; }

MetricsSnapshot Dory2HttpBackend::get_metrics() {
    MetricsSnapshot ms;
    const auto sm = impl_->scheduler->metrics();
    ms.active_slots = sm.active_slots;
    ms.queued = sm.queued_requests;
    ms.tok_s = sm.avg_decode_tok_s;
    const uint64_t pt = impl_->total_prefill_tokens.load(std::memory_order_relaxed);
    const uint64_t pu = impl_->total_prefill_us.load(std::memory_order_relaxed);
    ms.prefill_tok_s = (pu > 0) ? (1e6 * static_cast<double>(pt) / static_cast<double>(pu)) : 0.0;
    ms.prefix_cache_hit_rate = (sm.total_prompt_tokens > 0)
        ? (static_cast<double>(sm.prefix_cache_tokens_saved) / static_cast<double>(sm.total_prompt_tokens))
        : 0.0;
    if (auto* pc = impl_->engine.prefix_cache()) {
        const auto ps = pc->stats();
        ms.l1_pages_used = ps.l1_pages_cached + ps.l1_pages_in_use;
        ms.l2_bytes = ps.l2_bytes_used;
    }
    ms.mtp_accept_rate = sm.mtp_accept_rate;
    ms.uptime_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->start_time).count();
    ms.total_requests = sm.total_requests_completed;
    ms.total_prompt_tokens = sm.total_prompt_tokens;
    ms.total_completion_tokens = sm.total_gen_tokens;
    return ms;
}

void Dory2HttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    if (messages_contain_images(req.messages)) {
        throw std::invalid_argument(
            "Model '" + impl_->cfg.base.model_id +
            "' (Dory 2.0) is a text-only model and does not support image inputs; use 'auto' or a Qwen4 vision model");
    }

    const Dory2ThinkingControls ctrl = Dory2ChatRenderer::normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort, req.medium_effort);
    const uint32_t eff_loops = impl_->resolve_request_num_loops(
        req.num_loops, ctrl.effective_reasoning_effort, req.reasoning_effort.has_value());

    ChatTemplateRequest ctr = req.to_chat_template_request(/*add_generation_prompt=*/true);
    ctr.medium_effort = ctrl.medium_effort;

    RenderedTokens rendered = Dory2ChatRenderer::render_tokens(impl_->engine.tokenizer(), ctr);
    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        std::atomic<uint32_t> thinking_tokens_used{0};
        std::atomic<bool> thinking_capped{false};
        bool done = false;
        bool aborted_shutdown = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_req_id_gen{0x40000000ULL};
    ireq.request_id = s_req_id_gen.fetch_add(1, std::memory_order_relaxed);
    if (req.priority.has_value()) {
        if (*req.priority == "background") {
            ireq.priority = RequestPriority::Background;
        } else if (*req.priority == "normal") {
            ireq.priority = RequestPriority::Normal;
        } else {
            ireq.priority = RequestPriority::Interactive;
        }
    } else {
        ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    }
    ireq.profile = ModelProfile::Full;
    ireq.exec_variant = static_cast<uint8_t>(eff_loops);
    ireq.prefix_root_hash = impl_->root_hash_for_loops(eff_loops);
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    // Dory 2.0 default sampling uses top_k = 0 (no top-k truncation) ONLY when request omits top_k!
    if (!req.has_top_k) {
        ireq.sampling_params.top_k = 0;
    }
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0) {
        ireq.sampling_params.max_tokens = 2048;
    }
    ireq.sampling_params.stop_token_ids = dory2_stop_tokens(impl_->engine.tokenizer());

    const bool starts_in_thinking =
        (rendered.effective_reasoning_effort != "off") && !req.effective_force_empty_think();

    // Dory 2.0 emits Qwen4-compatible XML tool calls: <tool_call><function=NAME>...</function></tool_call>
    auto constraint = std::make_shared<StructuredConstraint>(
        StructuredConstraint::create(
            parse_response_format(req.response_format),
            parse_tool_choice(req.tool_choice, req.tools.empty() ? nullptr : &req.tools),
            ToolCallFormat::Qwen4,
            starts_in_thinking));

    std::string injected_prefix;
    if (constraint->is_active() && !starts_in_thinking) {
        const std::string fp = constraint->forced_prefix();
        if (!fp.empty()) {
            auto pfx_ids = impl_->engine.tokenizer().encode(fp, /*allow_special=*/true);
            ireq.prompt_ids.insert(ireq.prompt_ids.end(), pfx_ids.begin(), pfx_ids.end());
            constraint->mark_prefix_injected();
            injected_prefix = fp;
        }
    }
    if (constraint->is_active()) {
        const auto* vp = &impl_->vocab_pieces();
        const auto stop_ids = ireq.sampling_params.stop_token_ids;
        ireq.apply_logit_mask = [constraint, vp, stop_ids](
                                    float* logits, size_t row_vocab, const int32_t* /*id_map*/) {
            constraint->mask_logits(logits, row_vocab, *vp, stop_ids);
        };
        const Dory2Tokenizer* tok_ptr = &impl_->engine.tokenizer();
        ireq.on_token_accepted = [constraint, tok_ptr](int32_t tok) {
            constraint->accept_bytes(tok_ptr->token_bytes(tok));
        };
    }

    if (starts_in_thinking && req.max_thinking_tokens.has_value() && *req.max_thinking_tokens > 0u) {
        const int32_t close_id = impl_->engine.tokenizer().think_close_id();
        if (close_id >= 0) {
            ireq.max_thinking_tokens = *req.max_thinking_tokens;
            ireq.think_close_token_id = close_id;
        }
    }
    const bool constraint_active = constraint->is_active();
    const uint32_t min_spec_loops = resolve_min_spec_loops(impl_->cfg);
    ireq.mtp_enabled = impl_->cfg.loop_draft &&
                       (eff_loops >= min_spec_loops) &&
                       (ireq.sampling_params.max_tokens >= 4u) &&
                       !constraint_active;
    ireq.mtp_draft_k = ireq.mtp_enabled
                           ? effective_draft_k_for_loops(impl_->cfg, eff_loops)
                           : 0u;
    ireq.is_turn_boundary = true;
    ireq.persist_l2 = req.persist_cache;
    ireq.pin_prefix_on_commit = req.pin_prefix && req.persist_cache;

    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_complete = [sync](const RequestCompletionStats& stats) {
        sync->thinking_tokens_used.store(stats.thinking_tokens_used, std::memory_order_release);
        sync->thinking_capped.store(stats.thinking_capped, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && (!finished || reason == FinishReason::Length)) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    uint64_t req_id = 0;
    bool rejected_shutdown = false;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            rejected_shutdown = true;
        } else {
            req_id = impl_->scheduler->submit(std::move(ireq));
            impl_->pending_waiters.emplace(req_id, [sync]() {
                {
                    std::lock_guard<std::mutex> slk(sync->mu);
                    if (!sync->done) {
                        sync->done = true;
                        sync->aborted_shutdown = true;
                        sync->finish_reason = FinishReason::Error;
                    }
                }
                sync->cv.notify_all();
            });
        }
    }
    if (rejected_shutdown) {
        // Release pending_mu BEFORE invoking external callback to prevent reentrancy deadlock (P1.4)!
        StreamChunk fin;
        fin.is_final = true;
        fin.usage.prompt_tokens = prompt_token_count;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        Dory2HttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            // Review #4 P2-2: submit cancellation BEFORE erasing from pending_waiters (and
            // outside pending_mu) so concurrent shutdown() can never miss an active request!
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), req_id};

    if (!injected_prefix.empty()) {
        StreamChunk pfx_ch;
        pfx_ch.raw_text = injected_prefix;
        on_chunk(pfx_ch);
    }

    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto log_summary = [&](const char* finish_label) {
        const auto now = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(now - req_t0).count();
        const double ttft_ms = has_first_tok
            ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
            : total_s * 1000.0;
        const double gen_s = has_first_tok
            ? std::chrono::duration<double>(now - first_tok_at).count()
            : 0.0;
        const double tok_s = (completion_tokens > 1 && gen_s > 0.0)
            ? (static_cast<double>(completion_tokens - 1u) / gen_s)
            : 0.0;
        log_info("HeavyMetal/Dory2", detail::format_log_message(
            "req=%s loops=%u/%u prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f finish=%s",
            req.request_id.c_str(),
            eff_loops,
            impl_->cfg.max_loops,
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            finish_label));
    };

    auto check_disc = [&]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire)) return true;
        if (req.poll_disconnected && req.poll_disconnected()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    while (true) {
        if (check_disc()) {
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            pending_guard.finished = true;
            log_summary("cancelled");
            return;
        }

        std::vector<std::pair<int32_t, bool>> batch;
        bool is_done = false;
        bool is_shutdown_abort = false;
        FinishReason reason = FinishReason::None;
        {
            std::unique_lock<std::mutex> lk(sync->mu);
            sync->cv.wait_for(lk, std::chrono::milliseconds(15), [&] {
                return !sync->queue.empty() || sync->done ||
                       impl_->shutting_down.load(std::memory_order_acquire) ||
                       client_disconnected.load(std::memory_order_acquire);
            });
            batch.swap(sync->queue);
            is_done = sync->done;
            is_shutdown_abort = sync->aborted_shutdown ||
                                (!is_done && impl_->shutting_down.load(std::memory_order_acquire));
            reason = sync->finish_reason;
        }

        if (is_shutdown_abort) {
            pending_guard.finished = true;
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            fin.error_message = "Server shutting down";
            log_summary("shutdown");
            on_chunk(fin);
            return;
        }

        for (const auto& [tid, _] : batch) {
            if (check_disc()) {
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                pending_guard.finished = true;
                log_summary("cancelled");
                return;
            }
            if (!has_first_tok) {
                first_tok_at = std::chrono::steady_clock::now();
                has_first_tok = true;
            }
            std::string_view piece = impl_->engine.tokenizer().token_bytes(tid);
            ++completion_tokens;

            if (!req.stop.empty()) {
                stop_acc.append(piece.data(), piece.size());
                size_t earliest = std::string::npos;
                for (const auto& st : req.stop) {
                    if (st.empty()) continue;
                    size_t p = stop_acc.find(st);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        StreamChunk ch;
                        ch.raw_text = stop_acc.substr(0, earliest);
                        on_chunk(ch);
                    }
                    stop_acc.clear();
                    hit_user_stop = true;
                    impl_->scheduler->cancel_request(req_id);
                    break;
                }
                if (stop_acc.size() > max_stop_len) {
                    const size_t safe = stop_acc.size() - max_stop_len;
                    StreamChunk ch;
                    ch.raw_text = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.raw_text.assign(piece.data(), piece.size());
                on_chunk(ch);
            }
        }

        if (hit_user_stop || is_done) {
            pending_guard.finished = true;
            if (!stop_acc.empty() && !hit_user_stop) {
                StreamChunk ch;
                ch.raw_text = std::move(stop_acc);
                on_chunk(ch);
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (hit_user_stop || reason == FinishReason::Stop) fin.finish_reason = "stop";
            else if (reason == FinishReason::Length) fin.finish_reason = "length";
            else if (reason == FinishReason::Error) fin.error_message = "Inference error in Dory2 backend";
            else fin.finish_reason = "stop";
            log_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

void Dory2HttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    const uint32_t eff_loops = impl_->resolve_request_num_loops(req.num_loops, "", false);
    std::vector<int32_t> prompt_ids = impl_->engine.tokenizer().encode(req.prompt, /*allow_special=*/true);
    if (prompt_ids.empty()) prompt_ids.push_back(impl_->engine.tokenizer().eos_id());
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        bool done = false;
        bool aborted_shutdown = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_cmpl_id{0x48000000ULL};
    ireq.request_id = s_cmpl_id.fetch_add(1, std::memory_order_relaxed);
    ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    ireq.profile = ModelProfile::Full;
    ireq.exec_variant = static_cast<uint8_t>(eff_loops);
    ireq.prefix_root_hash = impl_->root_hash_for_loops(eff_loops);
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    if (!req.has_top_k) {
        ireq.sampling_params.top_k = 0;
    }
    if (req.max_tokens.has_value()) ireq.sampling_params.max_tokens = *req.max_tokens;
    else if (ireq.sampling_params.max_tokens == 0) ireq.sampling_params.max_tokens = 512;
    ireq.sampling_params.stop_token_ids = dory2_stop_tokens(impl_->engine.tokenizer());
    const uint32_t min_spec_loops = resolve_min_spec_loops(impl_->cfg);
    ireq.mtp_enabled = impl_->cfg.loop_draft &&
                       (eff_loops >= min_spec_loops) &&
                       (ireq.sampling_params.max_tokens >= 4u);
    ireq.mtp_draft_k = ireq.mtp_enabled
                           ? effective_draft_k_for_loops(impl_->cfg, eff_loops)
                           : 0u;
    ireq.is_turn_boundary = true;
    ireq.on_admitted = [sync](uint32_t matched, bool, bool) {
        sync->cached_tokens.store(matched, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && (!finished || reason == FinishReason::Length)) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    uint64_t req_id = 0;
    bool rejected_shutdown = false;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            rejected_shutdown = true;
        } else {
            req_id = impl_->scheduler->submit(std::move(ireq));
            impl_->pending_waiters.emplace(req_id, [sync]() {
                {
                    std::lock_guard<std::mutex> slk(sync->mu);
                    if (!sync->done) {
                        sync->done = true;
                        sync->aborted_shutdown = true;
                        sync->finish_reason = FinishReason::Error;
                    }
                }
                sync->cv.notify_all();
            });
        }
    }
    if (rejected_shutdown) {
        // Release pending_mu BEFORE invoking external callback to prevent reentrancy deadlock (P1.4)!
        StreamChunk fin;
        fin.is_final = true;
        fin.usage.prompt_tokens = prompt_token_count;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        Dory2HttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            // Review #4 P2-2: submit cancellation BEFORE erasing from pending_waiters (and
            // outside pending_mu) so concurrent shutdown() can never miss an active request!
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), req_id};

    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto log_summary = [&](const char* finish_label) {
        const auto now = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(now - req_t0).count();
        const double ttft_ms = has_first_tok
            ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
            : total_s * 1000.0;
        const double gen_s = has_first_tok
            ? std::chrono::duration<double>(now - first_tok_at).count()
            : 0.0;
        const double tok_s = (completion_tokens > 1 && gen_s > 0.0)
            ? (static_cast<double>(completion_tokens - 1u) / gen_s)
            : 0.0;
        log_info("HeavyMetal/Dory2", detail::format_log_message(
            "req=%s loops=%u/%u prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f finish=%s",
            req.request_id.c_str(),
            eff_loops,
            impl_->cfg.max_loops,
            prompt_token_count,
            sync->cached_tokens.load(std::memory_order_acquire),
            completion_tokens,
            ttft_ms,
            total_s,
            tok_s,
            finish_label));
    };

    while (true) {
        if (client_disconnected.load(std::memory_order_acquire) ||
            (req.poll_disconnected && req.poll_disconnected())) {
            client_disconnected.store(true, std::memory_order_release);
            impl_->scheduler->cancel_request(req_id);
            impl_->wake_cv.notify_one();
            pending_guard.finished = true;
            log_summary("cancelled");
            return;
        }
        std::vector<std::pair<int32_t, bool>> batch;
        bool is_done = false;
        bool is_shutdown_abort = false;
        FinishReason reason = FinishReason::None;
        {
            std::unique_lock<std::mutex> lk(sync->mu);
            sync->cv.wait_for(lk, std::chrono::milliseconds(15), [&] {
                return !sync->queue.empty() || sync->done ||
                       impl_->shutting_down.load(std::memory_order_acquire) ||
                       client_disconnected.load(std::memory_order_acquire);
            });
            batch.swap(sync->queue);
            is_done = sync->done;
            is_shutdown_abort = sync->aborted_shutdown ||
                                (!is_done && impl_->shutting_down.load(std::memory_order_acquire));
            reason = sync->finish_reason;
        }
        if (is_shutdown_abort) {
            pending_guard.finished = true;
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            fin.error_message = "Server shutting down";
            log_summary("shutdown");
            on_chunk(fin);
            return;
        }
        for (const auto& [tid, _] : batch) {
            if (!has_first_tok) {
                first_tok_at = std::chrono::steady_clock::now();
                has_first_tok = true;
            }
            std::string_view piece = impl_->engine.tokenizer().token_bytes(tid);
            ++completion_tokens;
            if (!req.stop.empty()) {
                stop_acc.append(piece.data(), piece.size());
                size_t earliest = std::string::npos;
                for (const auto& st : req.stop) {
                    if (st.empty()) continue;
                    size_t p = stop_acc.find(st);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    if (earliest > 0) {
                        StreamChunk ch;
                        ch.content_delta = stop_acc.substr(0, earliest);
                        on_chunk(ch);
                    }
                    stop_acc.clear();
                    hit_user_stop = true;
                    impl_->scheduler->cancel_request(req_id);
                    break;
                }
                if (stop_acc.size() > max_stop_len) {
                    const size_t safe = stop_acc.size() - max_stop_len;
                    StreamChunk ch;
                    ch.content_delta = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.content_delta.assign(piece.data(), piece.size());
                on_chunk(ch);
            }
        }
        if (hit_user_stop || is_done) {
            pending_guard.finished = true;
            if (!stop_acc.empty() && !hit_user_stop) {
                StreamChunk ch;
                ch.content_delta = std::move(stop_acc);
                on_chunk(ch);
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (hit_user_stop || reason == FinishReason::Stop) fin.finish_reason = "stop";
            else if (reason == FinishReason::Length) fin.finish_reason = "length";
            else if (reason == FinishReason::Error) fin.error_message = "Inference error in Dory2 backend";
            else fin.finish_reason = "stop";
            log_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

Dory2BatchEngine& Dory2HttpBackend::engine() noexcept { return impl_->engine; }
ContinuousBatchScheduler& Dory2HttpBackend::scheduler() noexcept { return *impl_->scheduler; }

JevScoreOutput Dory2HttpBackend::score_decision_candidates(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected
) {
    return score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels,
        allow_local_file_images, client_disconnected, JevScoreOptions{});
}

JevScoreOutput Dory2HttpBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool /*allow_local_file_images*/,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (!images.empty()) {
        throw std::invalid_argument(
            "Model '" + model + "' (Dory 2.0) does not support image inputs in /v1/decide; use 'auto' or a Qwen4 vision model");
    }
    if (candidate_labels.empty()) {
        throw std::invalid_argument("score_decision_candidates: candidate_labels must not be empty");
    }

    const std::optional<int> req_loops = opts.num_loops.has_value()
        ? std::optional<int>(static_cast<int>(*opts.num_loops))
        : std::nullopt;
    const uint32_t jev_loops = impl_->resolve_request_num_loops(req_loops, "off", false);

    JsonValue user_msg = JsonValue::object();
    user_msg.set("role", JsonValue("user"));
    user_msg.set("content", JsonValue(prefix + suffix));

    ChatTemplateRequest ctr;
    ctr.messages.push_back(std::move(user_msg));
    ctr.add_generation_prompt = true;
    ctr.enable_thinking = false;
    ctr.force_empty_think = true;

    RenderedTokens rendered = Dory2ChatRenderer::render_tokens(impl_->engine.tokenizer(), ctr);

    // Compute exact 64-token-aligned anchor hints on the rendered Dory2 chat token sequence (P1.8).
    std::vector<uint32_t> anchor_hints;
    if (impl_->engine.prefix_cache() != nullptr) {
        anchor_hints = detail::decision_anchor_hints(
            prefix, rendered.token_ids.size(), [&](const std::string& text) -> size_t {
                JsonValue msg = JsonValue::object();
                msg.set("role", JsonValue("user"));
                msg.set("content", JsonValue(text));
                ChatTemplateRequest hint_req = ctr;
                hint_req.messages.assign(1, std::move(msg));
                return detail::common_token_prefix(
                    rendered.token_ids,
                    Dory2ChatRenderer::render_tokens(impl_->engine.tokenizer(), hint_req).token_ids);
            });
    }

    // Expand each candidate label into single-token lexical variants (exact, leading space,
    // and lowercase for multi-char semantic labels like "Yes"/"No") and reduce via log-sum-exp.
    std::vector<int32_t> cand_ids;
    std::vector<std::vector<size_t>> label_slots(candidate_labels.size());
    cand_ids.reserve(candidate_labels.size() * 3);
    auto add_variant = [&](size_t opt_idx, const std::string& text) {
        auto toks = impl_->engine.tokenizer().encode_literal(text);
        if (toks.size() != 1u) return false;
        const int32_t tid = toks[0];
        for (size_t existing : label_slots[opt_idx]) {
            if (cand_ids[existing] == tid) return true;
        }
        label_slots[opt_idx].push_back(cand_ids.size());
        cand_ids.push_back(tid);
        return true;
    };
    for (size_t i = 0; i < candidate_labels.size(); ++i) {
        const std::string& lbl = candidate_labels[i];
        if (!add_variant(i, lbl)) {
            auto toks = impl_->engine.tokenizer().encode_literal(lbl);
            if (toks.empty()) {
                throw std::invalid_argument("Invalid decision candidate label: '" + lbl + "'");
            }
            label_slots[i].push_back(cand_ids.size());
            cand_ids.push_back(toks[0]);
        }
        (void)add_variant(i, " " + lbl);
        if (lbl.size() > 1u) {
            std::string low = lbl;
            for (char& ch : low) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (low != lbl) {
                (void)add_variant(i, low);
                (void)add_variant(i, " " + low);
            }
        }
    }

    struct DecSync {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool aborted_shutdown = false;
        bool has_logits = false;
        FinishReason reason = FinishReason::None;
        std::vector<float> logits;
        uint32_t cached_tokens = 0;
        float label_mass = -1.0f;
    };
    auto sync = std::make_shared<DecSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_jev_req_id{0x50000000ULL};
    ireq.request_id = s_jev_req_id.fetch_add(1, std::memory_order_relaxed);
    if (opts.priority == "background") {
        ireq.priority = RequestPriority::Background;
    } else if (opts.priority == "normal") {
        ireq.priority = RequestPriority::Normal;
    } else {
        ireq.priority = RequestPriority::Interactive;
    }
    ireq.profile = ModelProfile::Full;
    ireq.exec_variant = static_cast<uint8_t>(jev_loops);
    ireq.prefix_root_hash = impl_->root_hash_for_loops(jev_loops);
    const uint32_t prompt_tok_count = static_cast<uint32_t>(rendered.token_ids.size());
    ireq.prompt_ids = std::move(rendered.token_ids);
    ireq.sampling_params.max_tokens = 1;
    ireq.mtp_enabled = false;
    ireq.mtp_draft_k = 0;
    ireq.is_turn_boundary = true;
    ireq.persist_l2 = opts.persist_cache;
    ireq.anchor_hints = std::move(anchor_hints);
    const size_t flat_count = cand_ids.size();
    ireq.decision_candidate_tokens = std::move(cand_ids);
    ireq.on_decision_logits = [sync](std::vector<float> logits, uint32_t cached, float mass) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            sync->logits = std::move(logits);
            sync->cached_tokens = cached;
            sync->label_mass = mass;
            sync->has_logits = true;
        }
        sync->cv.notify_one();
    };
    ireq.on_delta = [sync](int32_t, bool finished, FinishReason reason) {
        if (finished) {
            {
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->done = true;
                sync->reason = reason;
            }
            sync->cv.notify_one();
        }
    };

    uint64_t rid = 0;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            throw std::runtime_error("Server shutting down");
        }
        rid = impl_->scheduler->submit(std::move(ireq));
        impl_->pending_waiters.emplace(rid, [sync]() {
            {
                std::lock_guard<std::mutex> slk(sync->mu);
                if (!sync->done) {
                    sync->done = true;
                    sync->aborted_shutdown = true;
                    sync->reason = FinishReason::Error;
                }
            }
            sync->cv.notify_all();
        });
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        Dory2HttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            // Review #4 P2-2: submit cancellation BEFORE erasing from pending_waiters (and
            // outside pending_mu) so concurrent shutdown() can never miss an active request!
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), rid};

    {
        std::unique_lock<std::mutex> lk(sync->mu);
        while (!sync->done) {
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
                throw std::runtime_error("Server shutting down");
            }
            // Review #3 P2: invoke external poll_disconnected() strictly WITHOUT holding sync->mu!
            bool disconnected = client_disconnected.load(std::memory_order_acquire);
            if (!disconnected && opts.poll_disconnected) {
                lk.unlock();
                disconnected = opts.poll_disconnected();
                lk.lock();
            }
            if (disconnected) {
                client_disconnected.store(true, std::memory_order_release);
                lk.unlock();
                impl_->scheduler->cancel_request(rid);
                impl_->wake_cv.notify_one();
                pending_guard.finished = true;
                lk.lock();
                sync->cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return sync->done || impl_->shutting_down.load(std::memory_order_acquire);
                });
                throw std::runtime_error("Client disconnected during /v1/decide");
            }
            if (sync->done) break;
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
                throw std::runtime_error("Server shutting down");
            }
            sync->cv.wait_for(lk, std::chrono::milliseconds(10), [&] {
                return sync->done || impl_->shutting_down.load(std::memory_order_acquire) ||
                       client_disconnected.load(std::memory_order_acquire);
            });
        }
        pending_guard.finished = true;
        if (sync->aborted_shutdown ||
            (!sync->has_logits && impl_->shutting_down.load(std::memory_order_acquire))) {
            throw std::runtime_error("Server shutting down");
        }
    }

    if (!sync->has_logits || sync->logits.size() != flat_count) {
        throw std::runtime_error("Failed to extract single-pass decision logits on Dory2 backend");
    }
    std::vector<float> reduced(candidate_labels.size(), -1e9f);
    for (size_t i = 0; i < candidate_labels.size(); ++i) {
        double m = -std::numeric_limits<double>::infinity();
        for (size_t idx : label_slots[i]) m = std::max(m, static_cast<double>(sync->logits[idx]));
        double s = 0.0;
        for (size_t idx : label_slots[i]) s += std::exp(static_cast<double>(sync->logits[idx]) - m);
        reduced[i] = static_cast<float>(m + std::log(s));
    }
    return JevScoreOutput{std::move(reduced), sync->cached_tokens, sync->label_mass, prompt_tok_count};
}

// ============================================================================
// 3. LazyDory2HttpBackend (Auto-Unload on Idle + Instant Auto-Wake)
// ============================================================================

struct LazyDory2HttpBackend::Impl {
    Dory2ServerConfig cfg;
    std::chrono::steady_clock::time_point server_start;

    mutable std::mutex lifecycle_mu;
    std::shared_ptr<Dory2HttpBackend> active;
    std::atomic<bool> loaded_flag{false};
    std::atomic<bool> shutting_down{false};
    std::atomic<uint32_t> inflight{0};
    std::atomic<int64_t> last_activity_ms{0};
    std::atomic<uint32_t> idle_timeout_sec{0};
    std::atomic<uint64_t> policy_rev{0};

    mutable std::mutex metrics_mu;
    MetricsSnapshot cached_metrics{};
    uint64_t cum_requests = 0;
    uint64_t cum_prompt_tokens = 0;
    uint64_t cum_completion_tokens = 0;
    uint64_t last_l2_bytes = 0;

    std::mutex shutdown_mu;
    bool shutdown_completed = false;

    std::mutex watchdog_mu;
    std::condition_variable watchdog_cv;
    bool stop_watchdog = false;
    std::thread watchdog_thread;

    int64_t now_ms() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - server_start).count();
    }
    void touch_activity() noexcept {
        last_activity_ms.store(now_ms(), std::memory_order_release);
    }

    void ensure_awake_locked(const char* trigger, bool& out_was_loaded, double& out_wake_ms) {
        if (shutting_down.load(std::memory_order_acquire)) {
            throw std::runtime_error("HeavyMetal Dory2 backend is shutting down");
        }
        if (!active) {
            out_was_loaded = false;
            const auto t0 = std::chrono::steady_clock::now();
            log_info("HeavyMetal/Dory2", detail::format_log_message("Waking engine on %s...", trigger));
            @autoreleasepool {
                Dory2ServerConfig wake_cfg = cfg;
                wake_cfg.base.warmup = false;
                active = std::make_shared<Dory2HttpBackend>(wake_cfg);
            }
            loaded_flag.store(true, std::memory_order_release);
            out_wake_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const auto& dc = active->engine().dory_config();
            log_info("HeavyMetal/Dory2", detail::format_log_message(
                "Awake in %.0f ms! Loops=%u/%u | KV=%s/%s | Slots=%u | MaxSeq=%u | Pages=%u | PrefixCache=%s",
                out_wake_ms,
                dc.num_loops,
                dc.max_loops,
                std::string(dory2_kv_mode_name(dc.kv_mode)).c_str(),
                std::string(dory_kv_quant_name(dc.kv_quant)).c_str(),
                dc.base.max_slots,
                dc.base.max_seq_len,
                dc.base.kv_pool_pages,
                dc.base.enable_prefix_cache
                    ? ((active->engine().prefix_cache() && active->engine().prefix_cache()->l2_active())
                           ? "L1+L2 GPU-Paged"
                           : "L1 GPU-Paged")
                    : "OFF"));
        } else {
            out_was_loaded = true;
            out_wake_ms = 0.0;
        }
        touch_activity();
    }

    std::shared_ptr<Dory2HttpBackend> acquire_or_wake(
        bool no_wake = false,
        bool no_touch_idle = false
    ) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (no_wake && !active) {
            throw ModelSleepingError("Model is currently unloaded (no_wake=true)");
        }
        if (active && no_touch_idle) {
            inflight.fetch_add(1, std::memory_order_acq_rel);
            return active;
        }
        bool was = false;
        double wms = 0.0;
        ensure_awake_locked("incoming request", was, wms);
        inflight.fetch_add(1, std::memory_order_acq_rel);
        return active;
    }

    bool unload_if_idle_impl(const char* reason, int64_t required_idle_ms = 0, bool from_watchdog = false) {
        std::lock_guard<std::mutex> lk(lifecycle_mu);
        if (!active) return true;
        if (inflight.load(std::memory_order_acquire) > 0) return false;
        if (from_watchdog) {
            const uint32_t timeout_s = idle_timeout_sec.load(std::memory_order_acquire);
            if (timeout_s == 0) return false;
            required_idle_ms = std::max(required_idle_ms, int64_t(timeout_s) * 1000LL);
        }
        if (required_idle_ms > 0) {
            const int64_t elapsed = now_ms() - last_activity_ms.load(std::memory_order_acquire);
            if (elapsed < required_idle_ms) return false;
        }
        const MetricsSnapshot m = active->get_metrics();
        if (m.active_slots > 0 || m.queued > 0) return false;
        {
            std::lock_guard<std::mutex> mlk(metrics_mu);
            cum_requests += m.total_requests;
            cum_prompt_tokens += m.total_prompt_tokens;
            cum_completion_tokens += m.total_completion_tokens;
            last_l2_bytes = m.l2_bytes;
            cached_metrics = m;
            cached_metrics.active_slots = 0;
            cached_metrics.queued = 0;
            cached_metrics.l1_pages_used = 0;
            cached_metrics.l2_bytes = last_l2_bytes;
            cached_metrics.total_requests = cum_requests;
            cached_metrics.total_prompt_tokens = cum_prompt_tokens;
            cached_metrics.total_completion_tokens = cum_completion_tokens;
        }
        @autoreleasepool {
            active->shutdown();
            active.reset();
        }
        loaded_flag.store(false, std::memory_order_release);
        ::malloc_zone_pressure_relief(nullptr, 0);
        log_info("HeavyMetal/Dory2", detail::format_log_message(
            "Engine unloaded (%s) — GPU/KV RAM released (auto-wake active)", reason));
        return true;
    }

    void watchdog_loop() {
        std::unique_lock<std::mutex> lk(watchdog_mu);
        while (!stop_watchdog && !shutting_down.load(std::memory_order_acquire)) {
            const uint64_t rev = policy_rev.load(std::memory_order_acquire);
            const uint32_t timeout_s = idle_timeout_sec.load(std::memory_order_acquire);
            int64_t wait_ms = 5000LL;
            if (timeout_s > 0 &&
                loaded_flag.load(std::memory_order_acquire) &&
                inflight.load(std::memory_order_acquire) == 0) {
                const int64_t timeout_ms = int64_t(timeout_s) * 1000LL;
                const int64_t idle_ms = now_ms() - last_activity_ms.load(std::memory_order_acquire);
                if (idle_ms >= timeout_ms) {
                    lk.unlock();
                    char reason[64];
                    std::snprintf(reason, sizeof(reason), "idle %.0fs", double(idle_ms) / 1000.0);
                    const bool unloaded = unload_if_idle_impl(reason, 0, /*from_watchdog=*/true);
                    lk.lock();
                    if (unloaded) continue;
                    wait_ms = 250LL;
                } else {
                    wait_ms = std::clamp<int64_t>(timeout_ms - idle_ms, 50LL, 5000LL);
                }
            }
            watchdog_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
                return stop_watchdog || shutting_down.load(std::memory_order_acquire) ||
                       policy_rev.load(std::memory_order_acquire) != rev;
            });
        }
    }

    struct ActiveLease {
        Impl& impl;
        const bool touch_idle;
        std::shared_ptr<Dory2HttpBackend> backend;

        ActiveLease(Impl& owner, bool no_wake, bool no_touch_idle)
            : impl(owner),
              touch_idle(!no_touch_idle),
              backend(owner.acquire_or_wake(no_wake, no_touch_idle)) {}
        ~ActiveLease() {
            @autoreleasepool {
                backend.reset();
            }
            if (touch_idle) impl.touch_activity();
            impl.inflight.fetch_sub(1, std::memory_order_acq_rel);
        }
        ActiveLease(const ActiveLease&) = delete;
        ActiveLease& operator=(const ActiveLease&) = delete;
    };
};

LazyDory2HttpBackend::LazyDory2HttpBackend(const Dory2ServerConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    validate_dory2_server_config_raw(cfg);
    impl_->cfg = cfg;
    impl_->cfg.base.mtp3_enabled = false;
    impl_->cfg.base.enable_lite_endpoint = false;
    impl_->idle_timeout_sec.store(cfg.base.idle_timeout_sec, std::memory_order_release);
    impl_->server_start = std::chrono::steady_clock::now();
    impl_->touch_activity();

    if (!cfg.base.start_idle) {
        @autoreleasepool {
            impl_->active = std::make_shared<Dory2HttpBackend>(impl_->cfg);
        }
        impl_->loaded_flag.store(true, std::memory_order_release);
        impl_->touch_activity();
    }

    if (cfg.base.idle_timeout_sec > 0) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
}

LazyDory2HttpBackend::~LazyDory2HttpBackend() { shutdown(); }

std::string LazyDory2HttpBackend::model_id() { return impl_->cfg.base.model_id; }
std::vector<std::string> LazyDory2HttpBackend::model_ids() { return {impl_->cfg.base.model_id}; }

MetricsSnapshot LazyDory2HttpBackend::get_metrics() {
    const double uptime = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->server_start).count();

    std::unique_lock<std::mutex> lk(impl_->lifecycle_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        MetricsSnapshot ms = impl_->cached_metrics;
        ms.active_slots = 0;
        ms.queued = 0;
        ms.uptime_sec = uptime;
        return ms;
    }

    MetricsSnapshot ms{};
    if (impl_->active) {
        ms = impl_->active->get_metrics();
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        ms.total_requests += impl_->cum_requests;
        ms.total_prompt_tokens += impl_->cum_prompt_tokens;
        ms.total_completion_tokens += impl_->cum_completion_tokens;
        ms.uptime_sec = uptime;
        impl_->cached_metrics = ms;
    } else {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        ms = impl_->cached_metrics;
        ms.active_slots = 0;
        ms.queued = 0;
        ms.l1_pages_used = 0;
        ms.l2_bytes = impl_->last_l2_bytes;
        ms.total_requests = impl_->cum_requests;
        ms.total_prompt_tokens = impl_->cum_prompt_tokens;
        ms.total_completion_tokens = impl_->cum_completion_tokens;
        ms.uptime_sec = uptime;
    }
    ms.gpu_allocated_bytes = query_gpu_allocated_bytes();
    return ms;
}

void LazyDory2HttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, req.no_wake, req.no_touch_idle);
    lease.backend->run_chat_completion(req, on_chunk, client_disconnected);
}

void LazyDory2HttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, /*no_wake=*/false, /*no_touch_idle=*/false);
    lease.backend->run_completion(req, on_chunk, client_disconnected);
}

JevScoreOutput LazyDory2HttpBackend::score_decision_candidates(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected
) {
    return score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels,
        allow_local_file_images, client_disconnected, JevScoreOptions{});
}

JevScoreOutput LazyDory2HttpBackend::score_decision_candidates_ex(
    const std::string& model,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (client_disconnected.load(std::memory_order_acquire) ||
        (opts.poll_disconnected && opts.poll_disconnected())) {
        client_disconnected.store(true, std::memory_order_release);
        throw std::runtime_error("Client disconnected during /v1/decide");
    }
    Impl::ActiveLease lease(*impl_, opts.no_wake, opts.no_touch_idle);
    return lease.backend->score_decision_candidates_ex(
        model, prefix, suffix, images, candidate_labels, allow_local_file_images, client_disconnected, opts);
}

WakeResult LazyDory2HttpBackend::wake() {
    std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
    bool was = false;
    double wms = 0.0;
    impl_->ensure_awake_locked("/v1/wake", was, wms);
    return WakeResult{true, was, wms};
}

IdleStatus LazyDory2HttpBackend::idle_status() const noexcept {
    IdleStatus st;
    st.idle_timeout_sec = impl_->idle_timeout_sec.load(std::memory_order_acquire);
    if (impl_->loaded_flag.load(std::memory_order_acquire) &&
        impl_->inflight.load(std::memory_order_acquire) == 0) {
        const int64_t elapsed_ms = impl_->now_ms() - impl_->last_activity_ms.load(std::memory_order_acquire);
        st.idle_seconds = std::max(0.0, double(elapsed_ms) / 1000.0);
    }
    return st;
}

void LazyDory2HttpBackend::set_idle_timeout_sec(uint32_t timeout_sec) {
    impl_->idle_timeout_sec.store(timeout_sec, std::memory_order_release);
    std::lock_guard<std::mutex> lk(impl_->watchdog_mu);
    impl_->policy_rev.fetch_add(1, std::memory_order_acq_rel);
    if (timeout_sec > 0 && !impl_->stop_watchdog &&
        !impl_->shutting_down.load(std::memory_order_acquire) &&
        !impl_->watchdog_thread.joinable()) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
    impl_->watchdog_cv.notify_all();
}

bool LazyDory2HttpBackend::unload_if_idle() {
    return unload_if_idle("manual /unload", 0);
}

bool LazyDory2HttpBackend::unload_if_idle(const char* reason, int64_t required_idle_ms) {
    return impl_->unload_if_idle_impl(reason ? reason : "unspecified", required_idle_ms);
}

bool LazyDory2HttpBackend::is_loaded() const noexcept {
    return impl_->loaded_flag.load(std::memory_order_acquire);
}

void LazyDory2HttpBackend::shutdown() {
    // Review #2 P1-C: Serialize concurrent shutdown() callers so watchdog_thread.join() can NEVER
    // be raced and no caller returns before watchdog join + active backend shutdown complete!
    std::lock_guard<std::mutex> slk(impl_->shutdown_mu);
    if (impl_->shutdown_completed) return;

    impl_->shutting_down.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->watchdog_mu);
        impl_->stop_watchdog = true;
    }
    impl_->watchdog_cv.notify_all();
    if (impl_->watchdog_thread.joinable()) impl_->watchdog_thread.join();
    {
        std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
        if (impl_->active) {
            impl_->active->shutdown();
            impl_->active.reset();
        }
        impl_->loaded_flag.store(false, std::memory_order_release);
    }
    impl_->shutdown_completed = true;
}

} // namespace hm
