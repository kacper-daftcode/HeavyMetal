#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/nemochonk_server_backend.hpp"
#include "hm/blake3.hpp"
#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/logging.hpp"
#include "hm/structured_output.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <malloc/malloc.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hm {
namespace {

constexpr uint32_t kNcServerPageTokens = kNcKvPageTokens; // 64
constexpr uint32_t kNcServerMaxSlots = 16u;
constexpr uint32_t kNcServerMaxDraftK = 3u;

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else out.push_back(c);
    }
    return out;
}

void validate_nemochonk_server_config_raw(const NemoChonkServerConfig& cfg) {
    if (cfg.mtp_k > kNcServerMaxDraftK) {
        throw std::invalid_argument(
            "NemoChonkServerConfig: mtp_k (" + std::to_string(cfg.mtp_k) +
            ") must be in [0, 3]");
    }
    if (cfg.base.max_slots > kNcServerMaxSlots) {
        throw std::invalid_argument(
            "NemoChonkServerConfig: max_slots (" + std::to_string(cfg.base.max_slots) +
            ") must be <= " + std::to_string(kNcServerMaxSlots));
    }
}

// Compute a domain-separated image embedding cache key (isolates Pixtral BF16 embeddings
// from other vision architectures even if sharing a PrefixCache instance).
Hash256 compute_pixtral_embed_cache_key(
    const Hash256& img_hash,
    std::string_view vision_blake3
) noexcept {
    Blake3Hasher h;
    static constexpr std::string_view kDomain = "HM_NEMOCHONK_PIXTRAL_EMBED_V1";
    h.update(kDomain.data(), kDomain.size());
    h.update(img_hash.bytes.data(), img_hash.bytes.size());
    h.update_u64_le(static_cast<uint64_t>(vision_blake3.size()));
    if (!vision_blake3.empty()) {
        h.update(vision_blake3.data(), vision_blake3.size());
    }
    return h.finalize();
}

// Pure C++20 PrefixCache L1/L2 storage bridge into NemoChonkEngine's immutable trunk KV+Indexer pool.
// Note: Does NOT acquire engine_mu — PrefixCache exclusively owns the page_id being read (committed RO)
// or written (freshly allocated uncommitted / L2->L1 promotion), eliminating lock-order inversion!
class NemoChonkKvStorageAdapter final : public KvPageStorageAdapter {
public:
    explicit NemoChonkKvStorageAdapter(NemoChonkEngine& eng) noexcept : eng_(eng) {}

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override {
        if (!eng_.read_kv_page_bytes(page_id, dst, byte_len)) {
            throw std::runtime_error(
                "NemoChonkKvStorageAdapter::read_page_bytes failed for page " +
                std::to_string(page_id));
        }
    }

    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override {
        if (!eng_.write_kv_page_bytes(page_id, src, byte_len)) {
            throw std::runtime_error(
                "NemoChonkKvStorageAdapter::write_page_bytes failed for page " +
                std::to_string(page_id));
        }
    }

private:
    NemoChonkEngine& eng_;
};

// Isolated per-slot physical MTP KV/Indexer page allocator (strictly separate from trunk PrefixCache!).
// Prevents MTP slot-63 writes from ever mutating shared committed PrefixCache pages.
class MtpPageAllocator {
public:
    MtpPageAllocator() = default;

    void reset(uint32_t total_pages) {
        total_pages_ = total_pages;
        free_pages_.clear();
        free_pages_.reserve(total_pages);
        for (uint32_t i = total_pages; i > 0u; --i) {
            free_pages_.push_back(i - 1u);
        }
        in_use_ = 0;
    }

    bool alloc_n(size_t count, std::vector<uint32_t>& out_pages) {
        if (free_pages_.size() < count) return false;
        out_pages.reserve(out_pages.size() + count);
        for (size_t i = 0; i < count; ++i) {
            out_pages.push_back(free_pages_.back());
            free_pages_.pop_back();
            ++in_use_;
        }
        return true;
    }

    void free_all(std::vector<uint32_t>& pages) {
        for (uint32_t p : pages) {
            free_pages_.push_back(p);
            if (in_use_ > 0) --in_use_;
        }
        pages.clear();
    }

    size_t in_use() const noexcept { return in_use_; }
    size_t total() const noexcept { return total_pages_; }

private:
    uint32_t total_pages_ = 0;
    std::vector<uint32_t> free_pages_;
    size_t in_use_ = 0;
};

// Build sanitized vocabulary piece table for StructuredConstraint / JsonSchemaConstraint:
// leaves unused Tekken special tokens [0..999] as "" so structured grammar masking never
// emits stray <SPECIAL_*> control tokens, while preserving active Mistral 5 control tags.
std::vector<std::string> build_mistral5_constraint_vocab(const TekkenTokenizer& tok) {
    const size_t V = tok.vocab_size();
    std::vector<std::string> pieces(V);
    const int32_t think_open  = tok.think_open_id();
    const int32_t think_close = tok.think_close_id();
    const int32_t tool_calls  = tok.tool_calls_id();
    const int32_t args_id     = tok.args_id();
    const int32_t num_special = tok.num_special_tokens();

    for (size_t i = 0; i < V; ++i) {
        const int32_t tid = static_cast<int32_t>(i);
        if (tid < num_special) {
            if (tid == think_open)       pieces[i] = "[THINK]";
            else if (tid == think_close) pieces[i] = "[/THINK]";
            else if (tid == tool_calls)  pieces[i] = "[TOOL_CALLS]";
            else if (tid == args_id)     pieces[i] = "[ARGS]";
            else                         pieces[i].clear();
        } else {
            pieces[i] = tok.token_bytes(tid);
        }
    }
    return pieces;
}

} // namespace

// ============================================================================
// make_nemochonk_server_config
// ============================================================================

NemoChonkServerConfig make_nemochonk_server_config(
    const ServerEngineConfig& sc,
    const ModelEntryConfig& entry
) {
    NemoChonkServerConfig out(sc);
    out.base.enable_lite_endpoint = false;

    // Default KV quant for NemoChonk is Q8_0_G64 unless explicitly configured in ModelEntryConfig.
    if (entry.has_kv_quant) {
        if (!parse_nemochonk_kv_quant(entry.kv_quant, out.kv_quant)) {
            throw std::invalid_argument(
                "Unsupported NemoChonk kv_quant '" + entry.kv_quant +
                "' (expected 'bf16', 'q8_0', or 'trellis4b')");
        }
    } else {
        out.kv_quant = NemoChonkKvQuant::Q8_0_G64;
    }

    if (entry.mtp_k.has_value()) {
        out.mtp_k = *entry.mtp_k;
    } else {
        out.mtp_k = entry.mtp3_enabled ? 2u : 0u;
    }
    out.base.mtp3_enabled = (out.mtp_k > 0u);
    out.preload_vision = false;

    validate_nemochonk_server_config_raw(out);
    return out;
}

// ============================================================================
// 1. NemoChonkBatchEngine (BatchStepBackend over NemoChonkEngine)
// ============================================================================

struct NemoChonkBatchEngine::Impl {
    NemoChonkServerConfig cfg;
    NemoChonkEngine engine;
    std::unique_ptr<NemoChonkKvStorageAdapter> kv_adapter;
    // Strict leaf lock: ONLY copy/swap `prefix_cache` under `prefix_cache_mu`
    // (NEVER flush/destroy/call PrefixCache methods or acquire engine_mu while holding it!).
    mutable std::mutex prefix_cache_mu;
    std::shared_ptr<PrefixCache> prefix_cache;
    std::vector<std::string> constraint_vocab;
    std::vector<std::string_view> constraint_vocab_views;

    // Strict lock ordering: PrefixCache::mu_ -> engine_mu (NEVER acquire PrefixCache under engine_mu!)
    mutable std::mutex engine_mu;
    MtpPageAllocator mtp_alloc;

    struct SlotRuntime {
        uint64_t active_request_id = 0;
        std::vector<uint32_t> mtp_pages;
        bool mtp_active = false;
        bool has_last_hidden = false;
        std::vector<bf16_t> last_hidden;        // [3072] BF16 post-norm target hidden
        // Pending multimodal attachment for multi-chunk prefill on this slot
        bool has_mm = false;
        std::vector<bf16_t> mm_embeds;
        size_t mm_total_img_tokens = 0;
        size_t mm_img_cursor = 0;
        // Pending verify ring state (when decode_verify_batch ran with K > 0)
        bool used_verify_ring = false;
        std::vector<int32_t> verify_draft_tokens;
        std::vector<bf16_t> verify_hidden_all;  // [(1 + K) * 3072] BF16
        std::vector<float> verify_logits_buf;   // [(1 + K) * vocab] FP32
        std::vector<int32_t> verify_argmax_buf; // [1 + K] int32
    };
    std::vector<SlotRuntime> slot_rt;

    // Reusable buffers for prefill & batched M=1 decode
    std::vector<float> prefill_logits_buf;      // [vocab] FP32
    std::vector<float> batch_logits_buf;        // [max_slots * vocab] FP32
    std::vector<bf16_t> batch_hidden_buf;       // [max_slots * 3072] BF16
    std::vector<int32_t> batch_argmax_buf;      // [max_slots] int32

    // Pending multimodal inputs keyed by request_id (protected by mm_mu)
    std::mutex mm_mu;
    std::unordered_map<uint64_t, SlotMultimodalInput> pending_mm;

    std::atomic<uint64_t> mtp_drafted_count{0};
    std::atomic<uint64_t> mtp_accepted_count{0};

    void release_slot_mtp_locked(uint32_t sid) {
        auto& rt = slot_rt[sid];
        rt.mtp_active = false;
        rt.has_last_hidden = false;
        rt.used_verify_ring = false;
        rt.verify_draft_tokens.clear();
        if (engine.has_mtp()) {
            engine.clear_slot_mtp_page_table(sid);
        }
        mtp_alloc.free_all(rt.mtp_pages);
    }

    bool ensure_slot_mtp_pages_locked(uint32_t sid, uint32_t target_mtp_tokens) {
        if (!engine.has_mtp() || cfg.mtp_k == 0u) return false;
        const uint32_t needed = (target_mtp_tokens + kNcServerPageTokens - 1u) / kNcServerPageTokens;
        auto& rt = slot_rt[sid];
        if (rt.mtp_pages.size() >= needed) return true;
        const size_t delta = needed - rt.mtp_pages.size();
        if (!mtp_alloc.alloc_n(delta, rt.mtp_pages)) {
            return false;
        }
        try {
            engine.set_slot_mtp_page_table(sid, rt.mtp_pages);
            return true;
        } catch (const std::exception& e) {
            log_warn("HeavyMetal/NemoChonk", detail::format_log_message(
                "slot=%u set_slot_mtp_page_table failed (%s) — degrading slot to K=0",
                sid, e.what()));
            release_slot_mtp_locked(sid);
            return false;
        }
    }

    PrefixCacheConfig build_prefix_cache_config(const PrefixCacheConfig* override_cfg = nullptr) const {
        PrefixCacheConfig pc = override_cfg ? *override_cfg : PrefixCacheConfig{};
        if (!override_cfg) {
            pc.max_l1_pages = engine.kv_pool_pages();
            pc.kv_page_bytes = engine.kv_page_byte_size();
            pc.gdn_snapshot_budget = cfg.base.gdn_snapshot_budget;
            pc.anchor_interval = 4096u;
            pc.enable_l2 = !cfg.base.cache_dir.empty() && cfg.base.max_l2_bytes > 0;
            pc.cache_dir = cfg.base.cache_dir;
            pc.max_l2_bytes = cfg.base.max_l2_bytes;
        } else {
            if (pc.max_l1_pages == 0u) pc.max_l1_pages = engine.kv_pool_pages();
            if (pc.max_l1_pages > engine.kv_pool_pages()) {
                throw std::invalid_argument(
                    "NemoChonkBatchEngine::set_prefix_cache_config: max_l1_pages (" +
                    std::to_string(pc.max_l1_pages) + ") exceeds engine kv_pool_pages (" +
                    std::to_string(engine.kv_pool_pages()) + ")");
            }
            if (pc.kv_page_bytes == 0u) pc.kv_page_bytes = engine.kv_page_byte_size();
            if (pc.kv_page_bytes != engine.kv_page_byte_size()) {
                throw std::invalid_argument(
                    "NemoChonkBatchEngine::set_prefix_cache_config: kv_page_bytes mismatch");
            }
            if (pc.anchor_interval > 0u && (pc.anchor_interval % kNcServerPageTokens) != 0u) {
                throw std::invalid_argument(
                    "NemoChonkBatchEngine::set_prefix_cache_config: anchor_interval must be a multiple of 64");
            }
        }
        if (pc.namespace_fingerprint.empty()) {
            pc.namespace_fingerprint = compute_model_cache_fingerprint(
                engine.manifest(),
                /*fast_i8_prefill=*/false,
                /*dory2_kv_mode=*/"",
                nemochonk_kv_quant_name(cfg.kv_quant),
                /*dory2_max_loops=*/1u,
                cfg.base.model_dir,
                /*dory2_sparse_mlp_down=*/false);
        }
        return pc;
    }
};

NemoChonkBatchEngine::NemoChonkBatchEngine() : impl_(std::make_unique<Impl>()) {}

NemoChonkBatchEngine::~NemoChonkBatchEngine() {
    // Destroy PrefixCache (joins L2 writer & flushes index) BEFORE NemoChonkEngine tears down Metal pools!
    if (impl_) {
        std::shared_ptr<PrefixCache> old_pc;
        {
            std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
            old_pc = std::move(impl_->prefix_cache);
        }
        if (old_pc) {
            try {
                old_pc->flush();
            } catch (...) {}
            old_pc.reset();
        }
    }
}

void NemoChonkBatchEngine::init(const NemoChonkServerConfig& cfg) {
    validate_nemochonk_server_config_raw(cfg);

    auto& st = *impl_;
    st.cfg = cfg;
    st.cfg.base.enable_lite_endpoint = false;
    st.cfg.base.max_slots = std::clamp<uint32_t>(
        st.cfg.base.max_slots > 0 ? st.cfg.base.max_slots : 4u, 1u, kNcServerMaxSlots);
    st.cfg.base.max_seq_len = std::clamp<uint32_t>(
        st.cfg.base.max_seq_len > 0 ? st.cfg.base.max_seq_len : 262144u, 256u, 1048576u);
    st.cfg.base.prefill_chunk = std::clamp<uint32_t>(
        st.cfg.base.prefill_chunk > 0 ? st.cfg.base.prefill_chunk : 512u, 64u, 2048u);
    st.cfg.base.kv_pool_pages = std::max<uint32_t>(
        st.cfg.base.kv_pool_pages > 0 ? st.cfg.base.kv_pool_pages : 4096u,
        st.cfg.base.max_slots * 4u);
    st.cfg.base.gdn_snapshot_budget = std::max<uint32_t>(
        st.cfg.base.gdn_snapshot_budget > 0 ? st.cfg.base.gdn_snapshot_budget : 8u, 2u);

    NemoChonkEngineConfig ecfg;
    ecfg.model_dir = st.cfg.base.model_dir;
    ecfg.metallib_path = st.cfg.base.metallib_path;
    ecfg.kv_quant = st.cfg.kv_quant;
    ecfg.auto_mtp_kv_quant = st.cfg.auto_mtp_kv_quant;
    ecfg.mtp_kv_quant = st.cfg.mtp_kv_quant;
    ecfg.max_seq = st.cfg.base.max_seq_len;
    ecfg.max_slots = st.cfg.base.max_slots;
    // In uncached mode (enable_prefix_cache == false), auto-size kv_pool_pages = max_slots * pages_per_slot
    // so every slot owns a full disjoint default identity page table!
    ecfg.kv_pool_pages = st.cfg.base.enable_prefix_cache ? st.cfg.base.kv_pool_pages : 0u;
    ecfg.prefill_chunk = st.cfg.base.prefill_chunk;
    ecfg.use_wy_prefill = st.cfg.use_wy_prefill;
    ecfg.enable_sparse_w2 = st.cfg.enable_sparse_w2;
    ecfg.enable_mtp = (st.cfg.mtp_k > 0u);
    ecfg.mtp_draft_k = st.cfg.mtp_k;
    ecfg.dsa_topk_override = st.cfg.dsa_topk_override;
    ecfg.preload_vision = st.cfg.preload_vision;
    ecfg.load_tokenizer = true;

    st.engine.load(ecfg);

    if (!st.engine.has_mtp()) {
        st.cfg.mtp_k = 0u;
    }
    st.cfg.base.mtp3_enabled = (st.cfg.mtp_k > 0u);
    st.cfg.base.kv_pool_pages = st.engine.kv_pool_pages();

    if (st.cfg.base.warmup) {
        (void)st.engine.warmup();
    }

    // In PrefixCache mode, clear default standalone identity page tables so PrefixCache
    // exclusively owns all trunk KV pages; in uncached mode, keep disjoint per-slot identity tables!
    for (uint32_t s = 0; s < st.cfg.base.max_slots; ++s) {
        st.engine.reset_slot(s);
        if (st.cfg.base.enable_prefix_cache) {
            st.engine.clear_slot_page_table(s);
        }
        if (st.engine.has_mtp()) {
            st.engine.clear_slot_mtp_page_table(s);
        }
    }

    st.mtp_alloc.reset(st.engine.mtp_pool_pages());

    const size_t V = st.engine.tokenizer().vocab_size();
    st.constraint_vocab = build_mistral5_constraint_vocab(st.engine.tokenizer());
    st.constraint_vocab_views.clear();
    st.constraint_vocab_views.reserve(st.constraint_vocab.size());
    for (const auto& s : st.constraint_vocab) st.constraint_vocab_views.emplace_back(s);

    st.slot_rt.assign(st.cfg.base.max_slots, Impl::SlotRuntime{});
    for (auto& rt : st.slot_rt) {
        rt.last_hidden.resize(kNcHiddenSize);
        rt.verify_hidden_all.resize(size_t(kNcServerMaxDraftK + 1u) * kNcHiddenSize);
        rt.verify_logits_buf.resize(size_t(kNcServerMaxDraftK + 1u) * V);
        rt.verify_argmax_buf.resize(kNcServerMaxDraftK + 1u);
    }

    st.prefill_logits_buf.resize(V);
    st.batch_logits_buf.resize(size_t(st.cfg.base.max_slots) * V);
    st.batch_hidden_buf.resize(size_t(st.cfg.base.max_slots) * kNcHiddenSize);
    st.batch_argmax_buf.resize(st.cfg.base.max_slots);

    st.kv_adapter = std::make_unique<NemoChonkKvStorageAdapter>(st.engine);
    if (st.cfg.base.enable_prefix_cache) {
        PrefixCacheConfig pc = st.build_prefix_cache_config(nullptr);
        auto new_pc = std::make_shared<PrefixCache>(pc, st.kv_adapter.get());
        std::lock_guard<std::mutex> lk(st.prefix_cache_mu);
        st.prefix_cache = std::move(new_pc);
    }
}

void NemoChonkBatchEngine::warmup() {
    // Only safe when idle; used by callers that construct with warmup=false.
    const bool has_pc = (snapshot_prefix_cache() != nullptr);
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    (void)impl_->engine.warmup();
    for (uint32_t s = 0; s < impl_->cfg.base.max_slots; ++s) {
        impl_->engine.reset_slot(s);
        if (has_pc) {
            impl_->engine.clear_slot_page_table(s);
        }
        if (impl_->engine.has_mtp()) {
            impl_->engine.clear_slot_mtp_page_table(s);
        }
    }
    impl_->mtp_alloc.reset(impl_->engine.mtp_pool_pages());
}

size_t NemoChonkBatchEngine::vocab_size() const noexcept {
    return impl_->engine.tokenizer().vocab_size();
}

void NemoChonkBatchEngine::reset_slot(uint32_t slot_id) {
    const bool has_pc = (snapshot_prefix_cache() != nullptr);
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    if (slot_id >= st.slot_rt.size()) {
        throw std::out_of_range("NemoChonkBatchEngine::reset_slot: slot_id out of range");
    }
    st.engine.reset_slot(slot_id);
    if (has_pc) {
        st.engine.clear_slot_page_table(slot_id);
    }
    st.release_slot_mtp_locked(slot_id);
    auto& rt = st.slot_rt[slot_id];
    rt.active_request_id = 0;
    rt.has_mm = false;
    rt.mm_embeds.clear();
    rt.mm_total_img_tokens = 0;
    rt.mm_img_cursor = 0;
}

void NemoChonkBatchEngine::release_slot(uint32_t slot_id) {
    reset_slot(slot_id);
}

NemoChonkBatchEngine::SlotMultimodalInput NemoChonkBatchEngine::prepare_multimodal(
    const std::vector<int32_t>& token_ids,
    const std::vector<ExtractedImage>& extracted_images,
    const std::vector<PixtralPreprocessedImage>& preprocessed_images
) {
    if (extracted_images.size() != preprocessed_images.size()) {
        throw std::invalid_argument(
            "NemoChonkBatchEngine::prepare_multimodal: extracted/preprocessed image count mismatch");
    }

    SlotMultimodalInput out;
    out.token_ids = token_ids;
    if (preprocessed_images.empty()) {
        return out;
    }

    const int32_t img_tok_id = impl_->engine.nemochonk_config().vision_image_token_id;
    const std::string& vis_b3 = impl_->engine.manifest().vision_blake3;

    // 1. Locate exact token spans for each preprocessed image inside token_ids and compute image hashes.
    out.vision_spans.reserve(preprocessed_images.size());
    size_t search_pos = 0;
    for (size_t i = 0; i < preprocessed_images.size(); ++i) {
        const auto& prep = preprocessed_images[i];
        const auto& ext = extracted_images[i];
        const auto& pat = prep.tokens;
        if (pat.empty()) {
            throw std::invalid_argument("NemoChonkBatchEngine::prepare_multimodal: empty image token pattern");
        }
        auto it = std::search(
            token_ids.begin() + static_cast<ptrdiff_t>(search_pos),
            token_ids.end(),
            pat.begin(),
            pat.end());
        if (it == token_ids.end()) {
            throw std::runtime_error(
                "NemoChonkBatchEngine::prepare_multimodal: failed to locate image token span in rendered prompt");
        }
        const uint32_t span_start = static_cast<uint32_t>(it - token_ids.begin());
        const uint32_t span_count = static_cast<uint32_t>(pat.size());
        const Hash256 img_hash = compute_image_hash(
            ext.bytes,
            static_cast<uint32_t>(prep.grid.resized_width),
            static_cast<uint32_t>(prep.grid.resized_height));
        out.vision_spans.push_back(VisionSpan{span_start, span_count, img_hash});
        search_pos = static_cast<size_t>(span_start) + span_count;
    }

    // 2. Encode images (checking PrefixCache image embedding cache BEFORE acquiring engine_mu!).
    double total_vis_ms = 0.0;
    for (size_t i = 0; i < preprocessed_images.size(); ++i) {
        const auto& prep = preprocessed_images[i];
        const Hash256 cache_key = compute_pixtral_embed_cache_key(
            out.vision_spans[i].image_hash, vis_b3);
        const size_t expected_merged = static_cast<size_t>(prep.grid.num_img_placeholders());
        const size_t expected_bytes = expected_merged * kNcHiddenSize * sizeof(bf16_t);

        std::shared_ptr<const std::vector<uint8_t>> cached_blob;
        if (auto pc = snapshot_prefix_cache()) {
            cached_blob = pc->get_image_embedding(cache_key);
        }

        if (cached_blob != nullptr && cached_blob->size() == expected_bytes) {
            const size_t old_sz = out.vision_embeds.size();
            out.vision_embeds.resize(old_sz + expected_merged * kNcHiddenSize);
            std::memcpy(out.vision_embeds.data() + old_sz, cached_blob->data(), expected_bytes);
            out.total_img_tokens += expected_merged;
            ++out.cache_hits;
        } else {
            NemoChonkImageInput img_in = NemoChonkImageInput::from_preprocessed(prep);
            double one_ms = 0.0;
            std::vector<bf16_t> emb;
            {
                std::lock_guard<std::mutex> lk(impl_->engine_mu);
                auto res = impl_->engine.encode_images(
                    std::span<const NemoChonkImageInput>(&img_in, 1), &one_ms);
                emb = std::move(res[0]);
            }
            if (emb.size() != expected_merged * kNcHiddenSize) {
                throw std::runtime_error(
                    "NemoChonkBatchEngine::prepare_multimodal: vision encoder output size mismatch");
            }
            total_vis_ms += one_ms;
            if (auto pc = snapshot_prefix_cache()) {
                auto blob = std::make_shared<std::vector<uint8_t>>(expected_bytes);
                std::memcpy(blob->data(), emb.data(), expected_bytes);
                pc->put_image_embedding(cache_key, std::move(blob));
            }
            out.vision_embeds.insert(out.vision_embeds.end(), emb.begin(), emb.end());
            out.total_img_tokens += expected_merged;
            ++out.cache_misses;
        }
    }

    // Verify exact [IMG] token parity across full prompt
    size_t prompt_img_cnt = 0;
    for (int32_t tid : token_ids) {
        if (tid == img_tok_id) ++prompt_img_cnt;
    }
    if (prompt_img_cnt != out.total_img_tokens) {
        throw std::runtime_error(
            "NemoChonkBatchEngine::prepare_multimodal: prompt [IMG] count (" +
            std::to_string(prompt_img_cnt) + ") != encoded vision tokens (" +
            std::to_string(out.total_img_tokens) + ")");
    }
    out.vision_ms = total_vis_ms;
    return out;
}

void NemoChonkBatchEngine::attach_slot_multimodal(uint64_t request_id, SlotMultimodalInput input) {
    std::lock_guard<std::mutex> lk(impl_->mm_mu);
    impl_->pending_mm[request_id] = std::move(input);
}

void NemoChonkBatchEngine::erase_pending_multimodal(uint64_t request_id) {
    std::lock_guard<std::mutex> lk(impl_->mm_mu);
    impl_->pending_mm.erase(request_id);
}

PrefillChunkOutput NemoChonkBatchEngine::prefill_slot(const PrefillChunkRequest& req) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    if (req.slot_id >= st.slot_rt.size()) {
        throw std::out_of_range("NemoChonkBatchEngine::prefill_slot: slot_id out of range");
    }
    auto& rt = st.slot_rt[req.slot_id];

    // Attach pending multimodal vision embeddings on first chunk for this request_id
    if (rt.active_request_id != req.request_id) {
        rt.active_request_id = req.request_id;
        rt.has_mm = false;
        rt.mm_embeds.clear();
        rt.mm_total_img_tokens = 0;
        rt.mm_img_cursor = 0;

        std::optional<SlotMultimodalInput> attached;
        {
            std::lock_guard<std::mutex> mlk(st.mm_mu);
            auto it = st.pending_mm.find(req.request_id);
            if (it != st.pending_mm.end()) {
                attached = std::move(it->second);
                st.pending_mm.erase(it);
            }
        }
        if (attached.has_value() && attached->total_img_tokens > 0) {
            rt.has_mm = true;
            rt.mm_embeds = std::move(attached->vision_embeds);
            rt.mm_total_img_tokens = attached->total_img_tokens;
            // On a PrefixCache hit (past_len > 0), advance mm_img_cursor past already-cached [IMG] tokens!
            const int32_t img_tok_id = st.engine.nemochonk_config().vision_image_token_id;
            size_t skipped = 0;
            const auto& full_prompt = !req.prompt_tokens.empty()
                                          ? req.prompt_tokens
                                          : std::span<const int32_t>(attached->token_ids);
            const size_t limit = std::min<size_t>(req.past_len, full_prompt.size());
            for (size_t i = 0; i < limit; ++i) {
                if (full_prompt[i] == img_tok_id) ++skipped;
            }
            rt.mm_img_cursor = skipped;
        }
    }

    // Bind exact trunk KV page table for this chunk (skip when uncached mode passes empty kv_page_ids)
    if (!req.kv_page_ids.empty()) {
        const std::vector<uint32_t> pages(req.kv_page_ids.begin(), req.kv_page_ids.end());
        st.engine.set_slot_page_table(req.slot_id, pages);
    }

    const uint32_t target_seq = req.past_len + static_cast<uint32_t>(req.tokens.size());
    bool update_mtp = false;
    if (req.prepare_mtp && st.cfg.mtp_k > 0u && st.engine.has_mtp()) {
        if (req.past_len == 0u) {
            // Cold prompt start: allocate private MTP pages!
            if (st.ensure_slot_mtp_pages_locked(req.slot_id, target_seq)) {
                rt.mtp_active = true;
                update_mtp = true;
            } else {
                st.release_slot_mtp_locked(req.slot_id);
            }
        } else if (rt.mtp_active && rt.has_last_hidden && st.engine.slot_mtp_synced(req.slot_id)) {
            // Multi-chunk continuation of a cold prompt: extend private MTP pages!
            if (st.ensure_slot_mtp_pages_locked(req.slot_id, target_seq)) {
                update_mtp = true;
            } else {
                st.release_slot_mtp_locked(req.slot_id);
            }
        }
    }

    const bf16_t* prev_h = (update_mtp && req.past_len > 0u && rt.has_last_hidden)
                               ? rt.last_hidden.data()
                               : nullptr;

    std::vector<bf16_t> new_last_h(kNcHiddenSize);
    int32_t argmax_out = -1;
    const bool want_logits = req.need_last_logits;

    st.engine.prefill_slot_with_embeds(
        req.slot_id,
        req.tokens,
        rt.has_mm ? rt.mm_embeds.data() : nullptr,
        rt.has_mm ? rt.mm_total_img_tokens : 0u,
        rt.has_mm ? &rt.mm_img_cursor : nullptr,
        update_mtp,
        prev_h,
        want_logits ? st.prefill_logits_buf.data() : nullptr,
        new_last_h.data(),
        want_logits ? &argmax_out : nullptr);

    rt.last_hidden = std::move(new_last_h);
    rt.has_last_hidden = true;

    PrefillChunkOutput out;
    if (want_logits) {
        out.last_logits_view = st.prefill_logits_buf.data();
        out.last_logits_vocab = st.prefill_logits_buf.size();
        out.last_argmax = argmax_out;
    }
    return out;
}

MtpDraftResult NemoChonkBatchEngine::draft_mtp3(const DraftMtp3Request& req) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    MtpDraftResult res;

    if (req.slot_id >= st.slot_rt.size()) return res;
    if (st.cfg.mtp_k == 0u || req.k == 0u || !st.engine.has_mtp()) return res;

    auto& rt = st.slot_rt[req.slot_id];
    if (!rt.mtp_active || !rt.has_last_hidden || !st.engine.slot_mtp_synced(req.slot_id)) {
        return res;
    }

    const uint32_t eff_k = std::min<uint32_t>({req.k, st.cfg.mtp_k, kNcServerMaxDraftK});
    if (eff_k == 0u) return res;

    // Ensure private MTP pages cover current mtp_seq_len + catchup + speculative drafts
    const uint32_t needed_mtp_end = st.engine.slot_seq_len(req.slot_id) + eff_k + 1u;
    if (needed_mtp_end > st.cfg.base.max_seq_len) return res;
    if (!st.ensure_slot_mtp_pages_locked(req.slot_id, needed_mtp_end)) {
        st.release_slot_mtp_locked(req.slot_id);
        return res;
    }

    const bool has_penalties = (req.sampling != nullptr && req.seen_counts != nullptr &&
                                !req.seen_counts->empty() &&
                                (req.sampling->presence_penalty != 0.0f ||
                                 req.sampling->repetition_penalty != 1.0f));
    const bool greedy = (!req.return_dists) &&
                        (req.sampling == nullptr || req.sampling->temperature <= 0.0f) &&
                        !has_penalties;

    try {
        st.engine.draft_mtp_tokens_slot(
            req.slot_id,
            rt.last_hidden.data(),
            req.committed_token,
            eff_k,
            greedy,
            req.sampling,
            req.rng,
            req.seen_counts,
            res.draft_tokens,
            req.return_dists ? &res.draft_dists : nullptr);
        rt.verify_draft_tokens = res.draft_tokens;
    } catch (const std::exception& e) {
        log_warn("HeavyMetal/NemoChonk", detail::format_log_message(
            "slot=%u draft_mtp_tokens_slot failed (%s) — degrading slot to K=0",
            req.slot_id, e.what()));
        st.release_slot_mtp_locked(req.slot_id);
        res.draft_tokens.clear();
        res.draft_dists.clear();
    }
    return res;
}

std::vector<DecodeVerifySlotOutput> NemoChonkBatchEngine::decode_verify_batch(
    std::span<const DecodeVerifySlotInput> inputs
) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    const size_t V = st.engine.tokenizer().vocab_size();

    std::vector<DecodeVerifySlotOutput> outputs(inputs.size());
    std::vector<size_t> plain_indices;
    plain_indices.reserve(inputs.size());

    // Upfront validation pass BEFORE mutating any slot page table or dispatching GPU work:
    // reject out-of-range slot_id, duplicate slot_id, or oversized draft_tokens (> kNcServerMaxDraftK).
    std::vector<uint8_t> seen_slots(st.slot_rt.size(), 0u);
    for (const auto& in : inputs) {
        if (in.slot_id >= st.slot_rt.size()) {
            throw std::out_of_range("NemoChonkBatchEngine::decode_verify_batch: slot_id out of range");
        }
        if (seen_slots[in.slot_id] != 0u) {
            throw std::invalid_argument("NemoChonkBatchEngine::decode_verify_batch: duplicate slot_id in batch");
        }
        seen_slots[in.slot_id] = 1u;
        if (in.draft_tokens.size() > kNcServerMaxDraftK) {
            throw std::invalid_argument(
                "NemoChonkBatchEngine::decode_verify_batch: draft_tokens exceeds max draft K (" +
                std::to_string(kNcServerMaxDraftK) + ")");
        }
    }

    // Partition into speculative verify slots (K > 0, using per-slot 5-slot GDP verify ring)
    // and plain M=1 slots (K == 0, fused into ONE multi-slot NemoChonkEngine::decode_batch!).
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto& in = inputs[i];
        if (!in.kv_page_ids.empty()) {
            const std::vector<uint32_t> pages(in.kv_page_ids.begin(), in.kv_page_ids.end());
            st.engine.set_slot_page_table(in.slot_id, pages);
        }

        if (!in.draft_tokens.empty()) {
            auto& rt = st.slot_rt[in.slot_id];
            const uint32_t K = static_cast<uint32_t>(in.draft_tokens.size());
            const uint32_t M = 1u + K;
            std::array<int32_t, kNcServerMaxDraftK + 1u> vtoks{};
            vtoks[0] = in.committed_token;
            for (uint32_t d = 0; d < K; ++d) vtoks[d + 1u] = in.draft_tokens[d];

            st.engine.verify_batch_tokens(
                in.slot_id,
                std::span<const int32_t>(vtoks.data(), M),
                rt.verify_logits_buf.data(),
                rt.verify_hidden_all.data(),
                rt.verify_argmax_buf.data(),
                /*commit_state=*/false);

            rt.used_verify_ring = true;
            rt.verify_draft_tokens.assign(in.draft_tokens.begin(), in.draft_tokens.end());

            auto& out = outputs[i];
            out.slot_id = in.slot_id;
            out.target_logits_view = rt.verify_logits_buf.data();
            out.target_logits_count = size_t(M) * V;
            out.target_row_vocab = V;
            out.target_argmax.assign(rt.verify_argmax_buf.begin(),
                                     rt.verify_argmax_buf.begin() + static_cast<ptrdiff_t>(M));
        } else {
            plain_indices.push_back(i);
        }
    }

    if (!plain_indices.empty()) {
        const size_t C = plain_indices.size();
        std::vector<uint32_t> sids(C);
        std::vector<int32_t> toks(C);
        for (size_t j = 0; j < C; ++j) {
            const auto& in = inputs[plain_indices[j]];
            sids[j] = in.slot_id;
            toks[j] = in.committed_token;
        }

        st.engine.decode_batch(
            sids,
            toks,
            st.batch_logits_buf.data(),
            st.batch_hidden_buf.data(),
            st.batch_argmax_buf.data());

        for (size_t j = 0; j < C; ++j) {
            const size_t idx = plain_indices[j];
            const uint32_t sid = sids[j];
            auto& rt = st.slot_rt[sid];
            rt.used_verify_ring = false;
            rt.verify_draft_tokens.clear();
            std::memcpy(rt.last_hidden.data(),
                        st.batch_hidden_buf.data() + j * kNcHiddenSize,
                        kNcHiddenSize * sizeof(bf16_t));
            rt.has_last_hidden = true;

            auto& out = outputs[idx];
            out.slot_id = sid;
            out.target_logits_view = st.batch_logits_buf.data() + j * V;
            out.target_logits_count = V;
            out.target_row_vocab = V;
            out.target_argmax = {st.batch_argmax_buf[j]};
        }
    }

    return outputs;
}

void NemoChonkBatchEngine::commit_slot_verify(
    uint32_t slot_id,
    uint32_t new_seq_len,
    uint32_t num_drafted,
    uint32_t num_accepted
) {
    const CommitVerifySlotInput one{slot_id, new_seq_len, num_drafted, num_accepted};
    commit_slots_verify_batch(std::span<const CommitVerifySlotInput>(&one, 1));
}

void NemoChonkBatchEngine::commit_slots_verify_batch(std::span<const CommitVerifySlotInput> commits) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;

    for (const auto& c : commits) {
        if (c.slot_id >= st.slot_rt.size()) {
            throw std::out_of_range("NemoChonkBatchEngine::commit_slots_verify_batch: slot_id out of range");
        }
        auto& rt = st.slot_rt[c.slot_id];
        if (rt.used_verify_ring) {
            const uint32_t committed_toks = 1u + c.num_accepted;
            st.engine.commit_verify_ring(c.slot_id, committed_toks);

            st.mtp_drafted_count.fetch_add(c.num_drafted, std::memory_order_relaxed);
            st.mtp_accepted_count.fetch_add(c.num_accepted, std::memory_order_relaxed);

            // Next root token's target hidden state is row `num_accepted` of verify_hidden_all!
            std::memcpy(rt.last_hidden.data(),
                        rt.verify_hidden_all.data() + static_cast<size_t>(c.num_accepted) * kNcHiddenSize,
                        kNcHiddenSize * sizeof(bf16_t));
            rt.has_last_hidden = true;

            // Queue true target hidden states [0 .. num_accepted - 1] for accepted drafts so
            // the next MTP cycle fuses catch-up cleanly into MTP KV!
            if (c.num_accepted > 0u && rt.mtp_active &&
                c.num_accepted <= rt.verify_draft_tokens.size()) {
                st.engine.queue_pending_mtp_catchup(
                    c.slot_id,
                    std::span<const int32_t>(rt.verify_draft_tokens.data(), c.num_accepted),
                    rt.verify_hidden_all.data());
            }
            rt.used_verify_ring = false;
            rt.verify_draft_tokens.clear();
        } else {
            // Plain K==0 decode step: decode_batch already advanced trunk seq_len by 1.
            // If MTP was active before (e.g. a C>1 transition or thinking cap), detach MTP cleanly
            // so MTP KV never drifts out of sync with trunk!
            if (rt.mtp_active) {
                st.release_slot_mtp_locked(c.slot_id);
            }
        }
    }
}

bool NemoChonkBatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob
) {
    return restore_gdn_anchor(slot_id, seq_len, kv_page_ids, anchor_blob, /*exec_variant=*/0u);
}

bool NemoChonkBatchEngine::restore_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len,
    std::span<const uint32_t> kv_page_ids,
    const std::vector<uint8_t>& anchor_blob,
    uint8_t /*exec_variant*/
) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    if (slot_id >= st.slot_rt.size()) return false;
    if (anchor_blob.size() < sizeof(NemoChonkAnchorHeader)) return false;

    NemoChonkAnchorHeader hdr{};
    std::memcpy(&hdr, anchor_blob.data(), sizeof(hdr));
    if (hdr.seq_len != seq_len) {
        log_warn("HeavyMetal/NemoChonk", detail::format_log_message(
            "slot=%u restore_gdn_anchor seq_len mismatch (hdr=%u vs req=%u) — falling back to cold prefill",
            slot_id, hdr.seq_len, seq_len));
        return false;
    }

    const std::vector<uint32_t> pages(kv_page_ids.begin(), kv_page_ids.end());
    try {
        // Transactional restore: validates header, provenance, bounds & non-aliasing BEFORE mutating state!
        st.engine.restore_anchor_with_page_table(slot_id, anchor_blob, pages);
        // Trunk restored cleanly from PrefixCache -> keep private MTP disabled for this slot!
        st.release_slot_mtp_locked(slot_id);
        return true;
    } catch (const std::exception& e) {
        log_warn("HeavyMetal/NemoChonk", detail::format_log_message(
            "slot=%u restore_gdn_anchor rejected (%s) — rolling back cleanly to cold prefill",
            slot_id, e.what()));
        return false;
    }
}

std::vector<uint8_t> NemoChonkBatchEngine::capture_gdn_anchor(
    uint32_t slot_id,
    uint32_t seq_len
) {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    auto& st = *impl_;
    if (slot_id >= st.slot_rt.size()) {
        throw std::out_of_range("NemoChonkBatchEngine::capture_gdn_anchor: slot_id out of range");
    }
    const uint32_t actual_seq = st.engine.slot_seq_len(slot_id);
    if (actual_seq != seq_len) {
        throw std::runtime_error(
            "NemoChonkBatchEngine::capture_gdn_anchor: slot seq_len (" +
            std::to_string(actual_seq) + ") != requested (" + std::to_string(seq_len) + ")");
    }
    return st.engine.capture_anchor(slot_id);
}

const ServerEngineConfig& NemoChonkBatchEngine::config() const noexcept { return impl_->cfg.base; }
const NemoChonkServerConfig& NemoChonkBatchEngine::nemochonk_config() const noexcept { return impl_->cfg; }
const TekkenTokenizer& NemoChonkBatchEngine::tokenizer() const noexcept { return impl_->engine.tokenizer(); }
const HmqManifest& NemoChonkBatchEngine::manifest() const noexcept { return impl_->engine.manifest(); }
const MetalContext& NemoChonkBatchEngine::metal_context() const noexcept { return impl_->engine.metal_context(); }
const HmqModelLoader& NemoChonkBatchEngine::loader() const noexcept { return impl_->engine.loader(); }
NemoChonkEngine& NemoChonkBatchEngine::raw_engine() noexcept { return impl_->engine; }
const NemoChonkEngine& NemoChonkBatchEngine::raw_engine() const noexcept { return impl_->engine; }
const std::vector<std::string>& NemoChonkBatchEngine::constraint_vocab_pieces() const noexcept {
    return impl_->constraint_vocab;
}
// Reads atomic std::atomic<bool> inside NemoChonkEngine::vision_loaded() (lock-free, race-free).
bool NemoChonkBatchEngine::vision_loaded() const noexcept { return impl_->engine.vision_loaded(); }
bool NemoChonkBatchEngine::has_vision_file() const noexcept { return impl_->engine.has_vision_file(); }

std::shared_ptr<PrefixCache> NemoChonkBatchEngine::snapshot_prefix_cache() const {
    std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
    return impl_->prefix_cache;
}

PrefixCache* NemoChonkBatchEngine::prefix_cache() {
    std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
    return impl_->prefix_cache.get();
}

const PrefixCache* NemoChonkBatchEngine::prefix_cache() const {
    std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
    return impl_->prefix_cache.get();
}

void NemoChonkBatchEngine::flush_cache() {
    // Hold a local shared_ptr snapshot and flush OUTSIDE prefix_cache_mu & engine_mu
    // (strict lock ordering: PrefixCache::mu_ -> engine_mu).
    if (auto pc = snapshot_prefix_cache()) {
        pc->flush();
    }
}

void NemoChonkBatchEngine::set_prefix_cache_config(const PrefixCacheConfig& pc_cfg) {
    // Caller (NemoChonkHttpBackend::set_prefix_cache_config) guarantees all slots are idle and
    // ContinuousBatchScheduler has detached its PrefixCache pointer.
    // Validate first so invalid configs never tear down a live cache.
    PrefixCacheConfig validated = impl_->build_prefix_cache_config(&pc_cfg);

    // Swap out old shared_ptr under prefix_cache_mu, then flush & release OUTSIDE all locks
    // so concurrent HTTP readers (get_metrics / prepare_multimodal / flush_cache) never UAF!
    std::shared_ptr<PrefixCache> old_pc;
    {
        std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
        old_pc = std::move(impl_->prefix_cache);
    }

    if (old_pc) {
        old_pc->flush();
        std::weak_ptr<PrefixCache> old_weak = old_pc;
        old_pc.reset();
        // Wait briefly for any transient snapshot_prefix_cache() readers to finish before
        // re-opening the same L2 cache_dir (ensures ~L2Store releases flock cleanly).
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        for (int spin = 0; !old_weak.expired(); ++spin) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (spin < 256) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    {
        std::lock_guard<std::mutex> lk(impl_->engine_mu);
        for (uint32_t s = 0; s < impl_->cfg.base.max_slots; ++s) {
            impl_->engine.reset_slot(s);
            impl_->engine.clear_slot_page_table(s);
            impl_->release_slot_mtp_locked(s);
        }
    }

    std::shared_ptr<PrefixCache> new_pc;
    try {
        new_pc = std::make_shared<PrefixCache>(validated, impl_->kv_adapter.get());
    } catch (...) {
        // Install a guaranteed-non-throwing L1-only fallback so impl_->prefix_cache is
        // NEVER left null after old_pc teardown & slot page-table clearing (New P1-2).
        PrefixCacheConfig fallback = validated;
        fallback.max_l1_pages = impl_->engine.kv_pool_pages();
        fallback.kv_page_bytes = impl_->engine.kv_page_byte_size();
        fallback.anchor_interval = 4096u;
        fallback.enable_l2 = false;
        fallback.cache_dir.clear();
        fallback.max_l2_bytes = 0;
        auto fb_pc = std::make_shared<PrefixCache>(fallback, impl_->kv_adapter.get());
        {
            std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
            impl_->cfg.base.enable_prefix_cache = true;
            impl_->cfg.base.cache_dir.clear();
            impl_->cfg.base.max_l2_bytes = 0;
            impl_->cfg.base.gdn_snapshot_budget = fallback.gdn_snapshot_budget;
            impl_->prefix_cache = std::move(fb_pc);
        }
        throw;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->prefix_cache_mu);
        impl_->cfg.base.enable_prefix_cache = true;
        impl_->cfg.base.cache_dir = validated.cache_dir;
        impl_->cfg.base.max_l2_bytes = validated.max_l2_bytes;
        impl_->cfg.base.gdn_snapshot_budget = validated.gdn_snapshot_budget;
        impl_->prefix_cache = std::move(new_pc);
    }
}

size_t NemoChonkBatchEngine::mtp_pages_in_use() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->mtp_alloc.in_use();
}

size_t NemoChonkBatchEngine::mtp_pages_total() const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->mtp_alloc.total();
}

uint32_t NemoChonkBatchEngine::slot_seq_len(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lk(impl_->engine_mu);
    return impl_->engine.slot_seq_len(slot_id);
}

uint64_t NemoChonkBatchEngine::mtp_drafted_total() const noexcept {
    return impl_->mtp_drafted_count.load(std::memory_order_relaxed);
}

uint64_t NemoChonkBatchEngine::mtp_accepted_total() const noexcept {
    return impl_->mtp_accepted_count.load(std::memory_order_relaxed);
}

// ============================================================================
// 2. NemoChonkHttpBackend (InferenceBackend)
// ============================================================================

struct NemoChonkHttpBackend::Impl {
    NemoChonkServerConfig cfg;
    NemoChonkBatchEngine engine;
    std::unique_ptr<ContinuousBatchScheduler> scheduler;
    Hash256 prefix_root_hash{};

    std::chrono::steady_clock::time_point start_time;
    std::atomic<uint64_t> total_prefill_tokens{0};
    std::atomic<uint64_t> total_prefill_us{0};

    std::atomic<bool> stop_worker{false};
    std::atomic<bool> shutting_down{false};
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::thread worker_thread;

    // Pause handshake for safe live PrefixCache L2 reinitialization (`set_prefix_cache_config`)
    std::mutex reinit_mu;
    bool pause_requested = false;
    bool worker_paused = false;
    std::condition_variable pause_cv;

    // Concurrent shutdown serialization & active request wakeup registry
    // Strict lock order: shutdown_join_mu -> pending_mu (released BEFORE invoking any external callback!).
    std::mutex shutdown_join_mu;
    bool shutdown_completed = false;
    std::mutex pending_mu;
    std::unordered_map<uint64_t, std::function<void()>> pending_waiters;

    void worker_loop() {
        while (!stop_worker.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(wake_mu);
                if (pause_requested && !scheduler->has_work()) {
                    worker_paused = true;
                    pause_cv.notify_all();
                    wake_cv.wait(lk, [&] {
                        return !pause_requested || stop_worker.load(std::memory_order_acquire);
                    });
                    worker_paused = false;
                    continue;
                }
                if (!scheduler->has_work()) {
                    wake_cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                        return stop_worker.load(std::memory_order_acquire) ||
                               pause_requested ||
                               scheduler->has_work();
                    });
                    continue;
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            StepSummary s;
            @autoreleasepool {
                s = scheduler->step();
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

NemoChonkHttpBackend::NemoChonkHttpBackend(const NemoChonkServerConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->cfg.base.enable_lite_endpoint = false;
    impl_->start_time = std::chrono::steady_clock::now();
    impl_->engine.init(impl_->cfg);
    impl_->cfg = impl_->engine.nemochonk_config();
    impl_->prefix_root_hash = compute_nemochonk_root_hash(
        impl_->cfg.base.model_id,
        static_cast<uint8_t>(impl_->cfg.kv_quant));

    SchedulerConfig scfg;
    scfg.max_slots = impl_->engine.config().max_slots;
    scfg.max_batch_tokens = std::max<uint32_t>(
        scfg.max_slots * (1u + std::max(impl_->cfg.mtp_k, 1u)), 16u);
    scfg.prefill_chunk = std::clamp<uint32_t>(impl_->engine.config().prefill_chunk, 64u, 2048u);
    scfg.adaptive_tail_chunk = std::min<uint32_t>(scfg.prefill_chunk, 1024u);
    scfg.interactive_prefill_chunk = std::min<uint32_t>(scfg.prefill_chunk, 512u);
    scfg.decode_steps_per_prefill = 1;
    scfg.max_seq_len = impl_->engine.config().max_seq_len;
    scfg.commit_generated_pages = true;
    // Native MTP runs for C == 1; C >= 2 automatically switches to fused multi-slot decode_batch!
    scfg.mtp_max_active_slots = (impl_->cfg.mtp_k > 0u && impl_->engine.raw_engine().has_mtp()) ? 1u : 0u;
    scfg.mtp_adaptive_k = false;
    scfg.mtp_same_variant_only = false;

    auto init_pc = impl_->engine.snapshot_prefix_cache();
    impl_->scheduler = std::make_unique<ContinuousBatchScheduler>(
        &impl_->engine, init_pc.get(), scfg);
    impl_->worker_thread = std::thread([this] { impl_->worker_loop(); });
}

NemoChonkHttpBackend::~NemoChonkHttpBackend() { shutdown(); }

void NemoChonkHttpBackend::set_prefix_cache_config(const PrefixCacheConfig& pc_cfg) {
    std::lock_guard<std::mutex> rlk(impl_->reinit_mu);
    if (impl_->shutting_down.load(std::memory_order_acquire)) {
        throw std::runtime_error("NemoChonkHttpBackend::set_prefix_cache_config: backend is shutting down");
    }

    // Park the scheduler worker thread once idle (no active/queued requests).
    {
        std::unique_lock<std::mutex> lk(impl_->wake_mu);
        impl_->pause_requested = true;
        impl_->wake_cv.notify_all();
        impl_->pause_cv.wait(lk, [&] {
            return impl_->worker_paused || impl_->stop_worker.load(std::memory_order_acquire);
        });
    }

    struct UnpauseGuard {
        Impl* impl;
        ~UnpauseGuard() {
            {
                std::lock_guard<std::mutex> lk(impl->wake_mu);
                impl->pause_requested = false;
            }
            impl->wake_cv.notify_all();
        }
    } unpause_guard{impl_.get()};

    if (impl_->stop_worker.load(std::memory_order_acquire)) {
        throw std::runtime_error("NemoChonkHttpBackend::set_prefix_cache_config: backend stopped");
    }

    // Strict teardown/reinit sequence: detach from scheduler -> flush/recreate PrefixCache -> reattach!
    impl_->scheduler->set_prefix_cache(nullptr);
    try {
        impl_->engine.set_prefix_cache_config(pc_cfg);
    } catch (...) {
        auto cur_pc = impl_->engine.snapshot_prefix_cache();
        impl_->scheduler->set_prefix_cache(cur_pc.get());
        throw;
    }
    auto cur_pc = impl_->engine.snapshot_prefix_cache();
    impl_->scheduler->set_prefix_cache(cur_pc.get());
}

void NemoChonkHttpBackend::shutdown() {
    // Serialize ALL concurrent shutdown() callers so no caller returns before waiters are woken,
    // requests are cancelled, worker_thread is joined, drain_cancellations() finishes, and L2 is flushed!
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

    {
        std::lock_guard<std::mutex> wlk(impl_->wake_mu);
        impl_->stop_worker.store(true, std::memory_order_release);
        impl_->pause_requested = false;
    }
    impl_->wake_cv.notify_all();
    impl_->pause_cv.notify_all();

    // Wake every waiting caller FIRST (never calling external callbacks under locks!)
    for (auto& notify_fn : waiters) {
        if (notify_fn) notify_fn();
    }
    if (impl_->scheduler) {
        for (uint64_t rid : active_ids) {
            impl_->scheduler->cancel_request(rid);
        }
    }

    if (impl_->worker_thread.joinable()) impl_->worker_thread.join();
    // Serialize against any in-flight set_prefix_cache_config() AFTER stop_worker + notify +
    // worker join (strict acyclic order: shutdown_join_mu -> reinit_mu; any parked reinit has
    // already been woken by pause_cv.notify_all() and observed stop_worker == true) so no
    // concurrent L2 reinit can complete or spawn an L2 writer thread after shutdown() returns!
    {
        std::lock_guard<std::mutex> rlk(impl_->reinit_mu);
        if (impl_->scheduler) impl_->scheduler->drain_cancellations();
        impl_->engine.flush_cache();
        impl_->shutdown_completed = true;
    }
}

std::string NemoChonkHttpBackend::model_id() { return impl_->cfg.base.model_id; }
std::vector<std::string> NemoChonkHttpBackend::model_ids() { return {impl_->cfg.base.model_id}; }

MetricsSnapshot NemoChonkHttpBackend::get_metrics() {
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
    if (auto pc = impl_->engine.snapshot_prefix_cache()) {
        const auto ps = pc->stats();
        ms.l1_pages_used = ps.l1_pages_cached + ps.l1_pages_in_use;
        ms.l2_bytes = ps.l2_bytes_used;
    }
    ms.mtp_accept_rate = sm.mtp_accept_rate;
    ms.uptime_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - impl_->start_time).count();
    ms.total_requests = sm.total_requests_submitted;
    ms.total_prompt_tokens = sm.total_prompt_tokens;
    ms.total_completion_tokens = sm.total_gen_tokens;
    ms.gpu_allocated_bytes = query_gpu_allocated_bytes();
    return ms;
}

void NemoChonkHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    if (impl_->shutting_down.load(std::memory_order_acquire)) {
        StreamChunk fin;
        fin.is_final = true;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }

    const auto& tok = impl_->engine.tokenizer();

    // Build ChatTemplateRequest for Mistral 5 V15 renderer (preserving response_format!)
    ChatTemplateRequest ctr = req.to_chat_template_request(/*add_generation_prompt=*/true);
    const std::string raw_eff_lower = req.reasoning_effort.has_value()
                                          ? to_lower_ascii(*req.reasoning_effort)
                                          : std::string{};
    const bool explicit_no_think =
        req.effective_force_empty_think() ||
        (req.enable_thinking.has_value() && !*req.enable_thinking) ||
        raw_eff_lower == "off" || raw_eff_lower == "none";
    if (explicit_no_think) {
        ctr.enable_thinking = false;
        ctr.reasoning_effort = "low";
    }
    const std::string eff_effort = Mistral5ChatRenderer::normalize_reasoning_effort(
        ctr.enable_thinking, ctr.reasoning_effort);

    Mistral5RenderedTokens rendered = Mistral5ChatRenderer::render_tokens(tok, ctr);
    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);

    // Prepare multimodal Pixtral Vision embeddings (lazy-loads vision.hmq on first image; cached in PrefixCache!)
    std::vector<VisionSpan> vision_spans;
    std::optional<NemoChonkBatchEngine::SlotMultimodalInput> mm_opt;
    if (!rendered.preprocessed_images.empty()) {
        auto mm = impl_->engine.prepare_multimodal(
            prompt_ids, rendered.extracted_images, rendered.preprocessed_images);
        vision_spans = mm.vision_spans;
        mm_opt = std::move(mm);
    }

    // Build unified StructuredConstraint for response_format (json_object / json_schema) & tool_choice
    ResponseFormatSpec rf_spec;
    if (!req.response_format.is_null()) {
        rf_spec = parse_response_format(req.response_format);
    }
    ToolChoiceSpec tc_spec;
    if (!req.tool_choice.is_null()) {
        tc_spec = parse_tool_choice(req.tool_choice, req.tools.empty() ? nullptr : &req.tools);
    }

    std::shared_ptr<StructuredConstraint> constraint;
    std::string injected_prefix;
    std::vector<int32_t> injected_prefix_tokens;
    const bool allow_think_before_structured =
        (eff_effort != "low") && !explicit_no_think;

    if (rf_spec.active() || tc_spec.mode != ToolChoiceMode::Auto) {
        constraint = std::make_shared<StructuredConstraint>(StructuredConstraint::create(
            rf_spec, tc_spec, ToolCallFormat::Mistral5, allow_think_before_structured,
            req.tools.empty() ? nullptr : &req.tools));
        injected_prefix = constraint->forced_prefix(ToolCallFormat::Mistral5);
    }

    // Append empty [THINK][/THINK] block right after [/INST] when thinking is explicitly disabled
    // ("off"/"none"/enable_thinking=false/force_empty_think) OR right before an injected [TOOL_CALLS]
    // prefix so Mistral 5 immediately enters post-thinking content / tool-call emission!
    const bool need_empty_think_prefix = explicit_no_think || !injected_prefix.empty();
    if (need_empty_think_prefix && tok.think_open_id() >= 0 && tok.think_close_id() >= 0) {
        prompt_ids.push_back(tok.think_open_id());
        prompt_ids.push_back(tok.think_close_id());
    }
    if (!injected_prefix.empty() && constraint) {
        injected_prefix_tokens = tok.encode(
            injected_prefix, /*add_bos=*/false, /*add_eos=*/false, /*parse_special=*/true);
        prompt_ids.insert(prompt_ids.end(),
                          injected_prefix_tokens.begin(), injected_prefix_tokens.end());
        constraint->mark_prefix_injected();
    }

    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_seq = impl_->engine.config().max_seq_len;
    if (prompt_token_count >= max_seq) {
        throw std::invalid_argument(
            "Prompt length (" + std::to_string(prompt_token_count) +
            " tokens) exceeds model max_seq (" + std::to_string(max_seq) + ")");
    }

    const auto req_t0 = std::chrono::steady_clock::now();
    auto first_tok_at = req_t0;
    bool has_first_tok = false;

    struct ReqSync {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::pair<int32_t, bool>> queue;
        std::atomic<uint32_t> cached_tokens{0};
        std::atomic<uint64_t> mtp_accepted{0};
        std::atomic<uint64_t> mtp_drafted{0};
        bool done = false;
        bool aborted_shutdown = false;
        FinishReason finish_reason = FinishReason::None;
    };
    auto sync = std::make_shared<ReqSync>();

    InferenceRequest ireq;
    static std::atomic<uint64_t> s_nc_req_id{0x40000000ULL};
    const uint64_t req_id = s_nc_req_id.fetch_add(1, std::memory_order_relaxed);
    ireq.request_id = req_id;
    ireq.profile = ModelProfile::Full;
    ireq.prefix_root_hash = impl_->prefix_root_hash;
    if (req.priority.has_value()) {
        if (*req.priority == "interactive") ireq.priority = RequestPriority::Interactive;
        else if (*req.priority == "background") ireq.priority = RequestPriority::Background;
        else ireq.priority = RequestPriority::Normal;
    } else {
        ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    }

    ireq.prompt_ids = std::move(prompt_ids);
    ireq.vision_spans = std::move(vision_spans);
    ireq.sampling_params = req.sampling;
    // Mistral 5 default: do not inherit Qwen4's default top_k=20 unless explicitly specified!
    if (!req.has_top_k && ireq.sampling_params.temperature > 0.0f) {
        ireq.sampling_params.top_k = 0;
    }
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0u) {
        ireq.sampling_params.max_tokens = 2048u;
    }
    ireq.sampling_params.stop_token_ids = tok.eos_ids();

    if (req.max_thinking_tokens.has_value() && *req.max_thinking_tokens > 0u &&
        eff_effort != "low" && !req.effective_force_empty_think() &&
        !need_empty_think_prefix &&
        tok.think_open_id() >= 0 && tok.think_close_id() >= 0) {
        ireq.max_thinking_tokens = *req.max_thinking_tokens;
        ireq.think_open_token_id = tok.think_open_id();
        ireq.think_close_token_id = tok.think_close_id();
    }

    const bool can_mtp = (impl_->cfg.mtp_k > 0u && impl_->engine.raw_engine().has_mtp() &&
                          (!constraint || !constraint->is_active()));
    ireq.mtp_enabled = can_mtp;
    ireq.mtp_draft_k = can_mtp ? impl_->cfg.mtp_k : 0u;
    ireq.is_turn_boundary = req.persist_cache;
    ireq.pin_prefix_on_commit = req.pin_prefix;
    ireq.persist_l2 = req.persist_cache;

    if (constraint && constraint->is_active()) {
        const auto& vocab_pieces = impl_->engine.constraint_vocab_pieces();
        auto vocab_views = std::make_shared<std::vector<std::string_view>>();
        vocab_views->reserve(vocab_pieces.size());
        for (const auto& s : vocab_pieces) vocab_views->emplace_back(s);
        const std::vector<int32_t> eos_ids = tok.eos_ids();
        ireq.apply_logit_mask = [constraint, vocab_views, eos_ids](
                                    float* logits, size_t row_vocab, const int32_t* /*id_map*/) {
            (void)constraint->mask_logits(logits, row_vocab, *vocab_views, eos_ids);
        };
        ireq.on_token_accepted = [constraint, &vocab_pieces](int32_t tid) {
            if (tid >= 0 && static_cast<size_t>(tid) < vocab_pieces.size()) {
                const std::string& p = vocab_pieces[static_cast<size_t>(tid)];
                if (!p.empty()) (void)constraint->accept_bytes(p);
            }
        };
    }

    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_complete = [sync](const RequestCompletionStats& stats) {
        sync->mtp_accepted.store(stats.mtp_accepted, std::memory_order_release);
        sync->mtp_drafted.store(stats.mtp_drafted, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && !finished) {
                sync->queue.emplace_back(tok_id, false);
            } else if (tok_id >= 0 && finished && reason == FinishReason::Length) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    // Attach multimodal embeddings before submission with RAII cleanup guard
    struct PendingMmGuard {
        NemoChonkBatchEngine* eng;
        uint64_t id;
        bool active = false;
        ~PendingMmGuard() {
            if (active && eng) eng->erase_pending_multimodal(id);
        }
    } mm_guard{&impl_->engine, req_id, false};

    if (mm_opt.has_value()) {
        impl_->engine.attach_slot_multimodal(req_id, std::move(*mm_opt));
        mm_guard.active = true;
    }

    // Register waiter & submit atomically under pending_mu so shutdown() never misses an active request!
    bool rejected_shutdown = false;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            rejected_shutdown = true;
        } else {
            impl_->scheduler->submit(std::move(ireq));
            impl_->pending_waiters.emplace(req_id, [sync]() {
                {
                    std::lock_guard<std::mutex> slk(sync->mu);
                    sync->aborted_shutdown = true;
                    sync->done = true;
                    sync->finish_reason = FinishReason::Cancelled;
                }
                sync->cv.notify_all();
            });
        }
    }
    if (rejected_shutdown) {
        // Release pending_mu BEFORE invoking external callback to prevent reentrant shutdown deadlock!
        StreamChunk fin;
        fin.is_final = true;
        fin.usage.prompt_tokens = prompt_token_count;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        NemoChonkHttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            // Submit cancellation BEFORE erasing from pending_waiters (and outside pending_mu)
            // so concurrent shutdown() can never miss an active request!
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), req_id};

    // Mistral 5 token-level stream parser ([THINK]/[/THINK] + [TOOL_CALLS]name[ARGS]{...})
    Mistral5StreamParserConfig mpcfg;
    mpcfg.start_in_thinking = false;
    mpcfg.call_id_prefix = (req.request_id.rfind("msg_", 0) == 0) ? "toolu_" : "call_";
    Mistral5StreamParser parser(std::move(mpcfg));

    bool has_emitted_tools = false;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

    auto emit_parsed_delta = [&](const StreamDelta& d) {
        if (d.empty() || hit_user_stop) return;
        if (!d.reasoning_content.empty()) {
            StreamChunk ch;
            ch.reasoning_delta = d.reasoning_content;
            on_chunk(ch);
        }
        if (!d.content.empty()) {
            if (!req.stop.empty()) {
                stop_acc.append(d.content);
                size_t earliest = std::string::npos;
                for (const auto& st : req.stop) {
                    if (st.empty()) continue;
                    const size_t p = stop_acc.find(st);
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
                    impl_->wake_cv.notify_one();
                } else if (stop_acc.size() > max_stop_len) {
                    const size_t safe = stop_acc.size() - max_stop_len;
                    StreamChunk ch;
                    ch.content_delta = stop_acc.substr(0, safe);
                    stop_acc.erase(0, safe);
                    on_chunk(ch);
                }
            } else {
                StreamChunk ch;
                ch.content_delta = d.content;
                on_chunk(ch);
            }
        }
        if (!d.tool_calls.empty()) {
            has_emitted_tools = true;
            StreamChunk ch;
            ch.tool_calls = d.tool_calls;
            on_chunk(ch);
        }
    };

    // Feed any injected forced tool prefix tokens through Mistral5StreamParser!
    for (int32_t ptid : injected_prefix_tokens) {
        emit_parsed_delta(parser.feed_token(ptid, tok));
    }

    uint32_t completion_tokens = 0;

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
        log_info("HeavyMetal/NemoChonk", detail::format_log_message(
            "req=%s effort=%s kv=%s mtp_k=%u prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs tok_s=%.1f finish=%s",
            req.request_id.c_str(),
            eff_effort.c_str(),
            std::string(nemochonk_kv_quant_name(impl_->cfg.kv_quant)).c_str(),
            can_mtp ? impl_->cfg.mtp_k : 0u,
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
            ++completion_tokens;
            emit_parsed_delta(parser.feed_token(tid, tok));
            if (hit_user_stop) break;
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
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
        }

        if (hit_user_stop || is_done) {
            pending_guard.finished = true;
            if (!hit_user_stop) {
                emit_parsed_delta(parser.finish());
                if (!stop_acc.empty() && !hit_user_stop) {
                    StreamChunk ch;
                    ch.content_delta = std::move(stop_acc);
                    on_chunk(ch);
                }
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (reason == FinishReason::Error) {
                fin.error_message = "Inference error in NemoChonk scheduler backend";
            } else if (has_emitted_tools || parser.has_tool_calls()) {
                fin.finish_reason = "tool_calls";
            } else if (!hit_user_stop && reason == FinishReason::Length) {
                fin.finish_reason = "length";
            } else {
                fin.finish_reason = "stop";
            }
            log_summary(fin.error_message.empty() ? fin.finish_reason.c_str() : "error");
            on_chunk(fin);
            return;
        }
    }
}

void NemoChonkHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    if (impl_->shutting_down.load(std::memory_order_acquire)) {
        StreamChunk fin;
        fin.is_final = true;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }

    const auto& tok = impl_->engine.tokenizer();
    std::vector<int32_t> prompt_ids = tok.encode(
        req.prompt, /*add_bos=*/true, /*add_eos=*/false, /*parse_special=*/true);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tok.bos_id());
    }
    const uint32_t prompt_token_count = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_seq = impl_->engine.config().max_seq_len;
    if (prompt_token_count >= max_seq) {
        throw std::invalid_argument(
            "Prompt length (" + std::to_string(prompt_token_count) +
            " tokens) exceeds model max_seq (" + std::to_string(max_seq) + ")");
    }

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
    static std::atomic<uint64_t> s_nc_cmpl_id{0x50000000ULL};
    const uint64_t req_id = s_nc_cmpl_id.fetch_add(1, std::memory_order_relaxed);
    ireq.request_id = req_id;
    ireq.profile = ModelProfile::Full;
    ireq.prefix_root_hash = impl_->prefix_root_hash;
    ireq.priority = req.stream ? RequestPriority::Interactive : RequestPriority::Normal;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.sampling_params = req.sampling;
    if (!req.has_top_k && ireq.sampling_params.temperature > 0.0f) {
        ireq.sampling_params.top_k = 0;
    }
    if (req.max_tokens.has_value()) {
        ireq.sampling_params.max_tokens = *req.max_tokens;
    } else if (ireq.sampling_params.max_tokens == 0u) {
        ireq.sampling_params.max_tokens = 512u;
    }
    ireq.sampling_params.stop_token_ids = tok.eos_ids();

    const bool can_mtp = (impl_->cfg.mtp_k > 0u && impl_->engine.raw_engine().has_mtp());
    ireq.mtp_enabled = can_mtp;
    ireq.mtp_draft_k = can_mtp ? impl_->cfg.mtp_k : 0u;
    ireq.is_turn_boundary = true;

    ireq.on_admitted = [sync](uint32_t matched_tokens, bool, bool) {
        sync->cached_tokens.store(matched_tokens, std::memory_order_release);
    };
    ireq.on_delta = [sync](int32_t tok_id, bool finished, FinishReason reason) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            if (tok_id >= 0 && !finished) {
                sync->queue.emplace_back(tok_id, false);
            } else if (tok_id >= 0 && finished && reason == FinishReason::Length) {
                sync->queue.emplace_back(tok_id, false);
            }
            if (finished) {
                sync->done = true;
                sync->finish_reason = reason;
            }
        }
        sync->cv.notify_one();
    };

    bool rejected_shutdown = false;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            rejected_shutdown = true;
        } else {
            impl_->scheduler->submit(std::move(ireq));
            impl_->pending_waiters.emplace(req_id, [sync]() {
                {
                    std::lock_guard<std::mutex> slk(sync->mu);
                    sync->aborted_shutdown = true;
                    sync->done = true;
                    sync->finish_reason = FinishReason::Cancelled;
                }
                sync->cv.notify_all();
            });
        }
    }
    if (rejected_shutdown) {
        StreamChunk fin;
        fin.is_final = true;
        fin.usage.prompt_tokens = prompt_token_count;
        fin.error_message = "Server shutting down";
        on_chunk(fin);
        return;
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        NemoChonkHttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), req_id};

    TekkenStreamDecoder dec = tok.make_stream_decoder(/*skip_special=*/true);
    uint32_t completion_tokens = 0;
    std::string stop_acc;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop) max_stop_len = std::max(max_stop_len, s.size());
    bool hit_user_stop = false;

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
            const auto now = std::chrono::steady_clock::now();
            const double total_s = std::chrono::duration<double>(now - req_t0).count();
            const double ttft_ms = has_first_tok
                ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
                : total_s * 1000.0;
            log_info("HeavyMetal/NemoChonk", detail::format_log_message(
                "cmpl=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs finish=%s",
                req.request_id.c_str(),
                prompt_token_count,
                sync->cached_tokens.load(std::memory_order_acquire),
                completion_tokens,
                ttft_ms,
                total_s,
                fin.error_message.empty() ? fin.finish_reason.c_str() : "error"));
            on_chunk(fin);
            return;
        }

        for (const auto& [tid, _] : batch) {
            if (check_disc()) {
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                pending_guard.finished = true;
                return;
            }
            if (!has_first_tok) {
                first_tok_at = std::chrono::steady_clock::now();
                has_first_tok = true;
            }
            ++completion_tokens;
            const std::string piece = dec.push(tid);
            if (!piece.empty()) {
                if (!req.stop.empty()) {
                    stop_acc.append(piece);
                    size_t earliest = std::string::npos;
                    for (const auto& st : req.stop) {
                        if (st.empty()) continue;
                        const size_t p = stop_acc.find(st);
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
                        impl_->wake_cv.notify_one();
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
                    ch.raw_text = piece;
                    on_chunk(ch);
                }
            }
        }

        if (hit_user_stop || is_done) {
            pending_guard.finished = true;
            if (!hit_user_stop) {
                const std::string rem = dec.flush();
                if (!rem.empty()) stop_acc.append(rem);
                if (!stop_acc.empty()) {
                    StreamChunk ch;
                    ch.raw_text = std::move(stop_acc);
                    on_chunk(ch);
                }
            }
            StreamChunk fin;
            fin.is_final = true;
            fin.usage.prompt_tokens = prompt_token_count;
            fin.usage.completion_tokens = completion_tokens;
            fin.usage.cached_tokens = sync->cached_tokens.load(std::memory_order_acquire);
            if (reason == FinishReason::Error) {
                fin.error_message = "Inference error in NemoChonk scheduler backend";
            } else if (!hit_user_stop && reason == FinishReason::Length) {
                fin.finish_reason = "length";
            } else {
                fin.finish_reason = "stop";
            }
            const auto now = std::chrono::steady_clock::now();
            const double total_s = std::chrono::duration<double>(now - req_t0).count();
            const double ttft_ms = has_first_tok
                ? std::chrono::duration<double, std::milli>(first_tok_at - req_t0).count()
                : total_s * 1000.0;
            log_info("HeavyMetal/NemoChonk", detail::format_log_message(
                "cmpl=%s prompt=%u cached=%u gen=%u ttft=%.0fms total=%.2fs finish=%s",
                req.request_id.c_str(),
                prompt_token_count,
                sync->cached_tokens.load(std::memory_order_acquire),
                completion_tokens,
                ttft_ms,
                total_s,
                fin.error_message.empty() ? fin.finish_reason.c_str() : "error"));
            on_chunk(fin);
            return;
        }
    }
}

JevScoreOutput NemoChonkHttpBackend::score_decision_candidates(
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

JevScoreOutput NemoChonkHttpBackend::score_decision_candidates_ex(
    const std::string& /*model*/,
    const std::string& prefix,
    const std::string& suffix,
    const std::vector<std::string>& images,
    const std::vector<std::string>& candidate_labels,
    bool allow_local_file_images,
    std::atomic<bool>& client_disconnected,
    const JevScoreOptions& opts
) {
    if (impl_->shutting_down.load(std::memory_order_acquire)) {
        throw std::runtime_error("Server shutting down");
    }
    if (candidate_labels.empty()) {
        throw std::invalid_argument("score_decision_candidates: candidate_labels must not be empty");
    }

    const auto& tok = impl_->engine.tokenizer();

    // Build single-turn low-effort Mistral 5 prompt with images + prefix BEFORE suffix so
    // L1/L2 PrefixCache + Pixtral Vision embedding cache hit 100% across batch decisions!
    JsonValue user_msg = JsonValue::object();
    user_msg.set("role", JsonValue("user"));
    if (images.empty()) {
        user_msg.set("content", JsonValue(prefix + suffix));
    } else {
        JsonValue parts = JsonValue::array();
        for (const auto& img_uri : images) {
            JsonValue iu = JsonValue::object();
            iu.set("url", JsonValue(img_uri));
            JsonValue p = JsonValue::object();
            p.set("type", JsonValue("image_url"));
            p.set("image_url", std::move(iu));
            parts.push_back(std::move(p));
        }
        JsonValue tp = JsonValue::object();
        tp.set("type", JsonValue("text"));
        tp.set("text", JsonValue(prefix + suffix));
        parts.push_back(std::move(tp));
        user_msg.set("content", std::move(parts));
    }

    ChatTemplateRequest ctr;
    ctr.messages.push_back(std::move(user_msg));
    ctr.add_generation_prompt = true;
    ctr.enable_thinking = false;
    ctr.reasoning_effort = "low";
    ctr.allow_local_file_images = allow_local_file_images;

    Mistral5RenderedTokens rendered = Mistral5ChatRenderer::render_tokens(tok, ctr);
    std::vector<int32_t> prompt_ids = std::move(rendered.token_ids);

    // Append empty [THINK][/THINK] block right after [/INST] so Mistral 5 immediately places
    // probability mass on the direct answer label token (Yes/No/A..P/1..5) instead of [THINK]!
    const int32_t think_open_id = tok.think_open_id();
    const int32_t think_close_id = tok.think_close_id();
    if (think_open_id >= 0 && think_close_id >= 0) {
        prompt_ids.push_back(think_open_id);
        prompt_ids.push_back(think_close_id);
    }

    std::vector<VisionSpan> vision_spans;
    std::optional<NemoChonkBatchEngine::SlotMultimodalInput> mm_opt;
    if (!rendered.preprocessed_images.empty()) {
        auto mm = impl_->engine.prepare_multimodal(
            prompt_ids, rendered.extracted_images, rendered.preprocessed_images);
        vision_spans = mm.vision_spans;
        mm_opt = std::move(mm);
    }

    std::vector<uint32_t> anchor_hints;
    if (auto pc = impl_->engine.snapshot_prefix_cache()) {
        (void)pc;
        anchor_hints = detail::decision_anchor_hints(prefix, prompt_ids.size(), [&](const std::string& text) -> size_t {
            if (vision_spans.empty()) {
                JsonValue msg = JsonValue::object();
                msg.set("role", JsonValue("user"));
                msg.set("content", JsonValue(text));
                ChatTemplateRequest hint_req = ctr;
                hint_req.messages.assign(1, std::move(msg));
                return detail::common_token_prefix(
                    prompt_ids, Mistral5ChatRenderer::render_tokens(tok, hint_req).token_ids);
            }
            const VisionSpan& last = vision_spans.back();
            const size_t text_start = std::min<size_t>(
                size_t(last.token_start) + last.token_count, prompt_ids.size());
            return text_start + detail::common_token_prefix(
                std::span<const int32_t>(prompt_ids).subspan(text_start),
                tok.encode_literal(text));
        });
    }

    // Expand each candidate label into single-token lexical variants and reduce via log-sum-exp.
    std::vector<int32_t> cand_ids;
    std::vector<std::vector<size_t>> label_slots(candidate_labels.size());
    cand_ids.reserve(candidate_labels.size() * 4);
    auto add_variant = [&](size_t opt_idx, const std::string& text) {
        auto toks = tok.encode_literal(text);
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
            auto toks = tok.encode_literal(lbl);
            if (toks.empty()) {
                throw std::invalid_argument("Invalid decision candidate label: '" + lbl + "'");
            }
            label_slots[i].push_back(cand_ids.size());
            cand_ids.push_back(toks[0]);
        }
        (void)add_variant(i, " " + lbl);
        if (lbl.size() > 1u) {
            const std::string low = to_lower_ascii(lbl);
            if (low != lbl) {
                (void)add_variant(i, low);
                (void)add_variant(i, " " + low);
            }
        }
    }

    const uint32_t prompt_tok_count = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_seq = impl_->engine.config().max_seq_len;
    if (prompt_tok_count >= max_seq) {
        throw std::invalid_argument(
            "Jev prompt length (" + std::to_string(prompt_tok_count) +
            " tokens) exceeds model max_seq (" + std::to_string(max_seq) + ")");
    }
    const size_t flat_count = cand_ids.size();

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
    static std::atomic<uint64_t> s_nc_jev_id{0x60000000ULL};
    const uint64_t req_id = s_nc_jev_id.fetch_add(1, std::memory_order_relaxed);
    ireq.request_id = req_id;
    ireq.profile = ModelProfile::Full;
    ireq.prefix_root_hash = impl_->prefix_root_hash;
    if (opts.priority == "background") ireq.priority = RequestPriority::Background;
    else if (opts.priority == "normal") ireq.priority = RequestPriority::Normal;
    else ireq.priority = RequestPriority::Interactive;
    ireq.prompt_ids = std::move(prompt_ids);
    ireq.vision_spans = std::move(vision_spans);
    ireq.sampling_params.max_tokens = 1;
    ireq.mtp_enabled = false;
    ireq.mtp_draft_k = 0;
    ireq.is_turn_boundary = opts.persist_cache;
    ireq.persist_l2 = opts.persist_cache;
    ireq.anchor_hints = std::move(anchor_hints);
    ireq.decision_candidate_tokens = std::move(cand_ids);

    ireq.on_decision_logits = [sync](std::vector<float> logits, uint32_t cached, float label_mass) {
        {
            std::lock_guard<std::mutex> lk(sync->mu);
            sync->logits = std::move(logits);
            sync->cached_tokens = cached;
            sync->label_mass = label_mass;
            sync->has_logits = true;
        }
        sync->cv.notify_all();
    };
    ireq.on_delta = [sync](int32_t, bool finished, FinishReason reason) {
        if (finished) {
            {
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->done = true;
                sync->reason = reason;
            }
            sync->cv.notify_all();
        }
    };

    struct PendingMmGuard {
        NemoChonkBatchEngine* eng;
        uint64_t id;
        bool active = false;
        ~PendingMmGuard() {
            if (active && eng) eng->erase_pending_multimodal(id);
        }
    } mm_guard{&impl_->engine, req_id, false};

    if (mm_opt.has_value()) {
        impl_->engine.attach_slot_multimodal(req_id, std::move(*mm_opt));
        mm_guard.active = true;
    }

    bool rejected_shutdown = false;
    {
        std::lock_guard<std::mutex> plk(impl_->pending_mu);
        if (impl_->shutting_down.load(std::memory_order_acquire)) {
            rejected_shutdown = true;
        } else {
            impl_->scheduler->submit(std::move(ireq));
            impl_->pending_waiters.emplace(req_id, [sync]() {
                {
                    std::lock_guard<std::mutex> slk(sync->mu);
                    sync->aborted_shutdown = true;
                    sync->done = true;
                    sync->reason = FinishReason::Cancelled;
                }
                sync->cv.notify_all();
            });
        }
    }
    if (rejected_shutdown) {
        throw std::runtime_error("Server shutting down");
    }
    impl_->wake_cv.notify_one();

    struct PendingGuard {
        NemoChonkHttpBackend::Impl* impl;
        uint64_t id;
        bool finished = false;
        ~PendingGuard() {
            if (!finished && impl->scheduler) {
                impl->scheduler->cancel_request(id);
                impl->wake_cv.notify_one();
            }
            std::lock_guard<std::mutex> plk(impl->pending_mu);
            impl->pending_waiters.erase(id);
        }
    } pending_guard{impl_.get(), req_id};

    auto check_disc = [&]() -> bool {
        if (client_disconnected.load(std::memory_order_acquire)) return true;
        if (opts.poll_disconnected && opts.poll_disconnected()) {
            client_disconnected.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    {
        std::unique_lock<std::mutex> lk(sync->mu);
        while (!sync->done) {
            if (check_disc()) {
                lk.unlock();
                impl_->scheduler->cancel_request(req_id);
                impl_->wake_cv.notify_one();
                pending_guard.finished = true;
                throw std::runtime_error("Client disconnected during /v1/decide");
            }
            if (impl_->shutting_down.load(std::memory_order_acquire)) {
                pending_guard.finished = true;
                throw std::runtime_error("Server shutting down");
            }
            sync->cv.wait_for(lk, std::chrono::milliseconds(10), [&] {
                return sync->done ||
                       impl_->shutting_down.load(std::memory_order_acquire) ||
                       client_disconnected.load(std::memory_order_acquire);
            });
        }
        pending_guard.finished = true;
        if (sync->aborted_shutdown) {
            throw std::runtime_error("Server shutting down");
        }
    }

    if (!sync->has_logits || sync->logits.size() != flat_count) {
        throw std::runtime_error("Failed to extract single-pass decision logits on NemoChonk backend");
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

NemoChonkBatchEngine& NemoChonkHttpBackend::engine() noexcept { return impl_->engine; }
ContinuousBatchScheduler& NemoChonkHttpBackend::scheduler() noexcept { return *impl_->scheduler; }

// ============================================================================
// 3. LazyNemoChonkHttpBackend (0.00 GiB Idle GPU RAM + Auto-Wake + Idle Unload)
// ============================================================================

struct LazyNemoChonkHttpBackend::Impl {
    NemoChonkServerConfig cfg;
    std::chrono::steady_clock::time_point server_start;

    mutable std::mutex lifecycle_mu;
    std::shared_ptr<NemoChonkHttpBackend> active;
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
            throw std::runtime_error("HeavyMetal NemoChonk backend is shutting down");
        }
        if (!active) {
            out_was_loaded = false;
            const auto t0 = std::chrono::steady_clock::now();
            log_info("HeavyMetal/NemoChonk", detail::format_log_message(
                "Waking Engine 8 (NemoChonk-Nano-95B-A7B) on %s...", trigger));
            @autoreleasepool {
                NemoChonkServerConfig wake_cfg = cfg;
                wake_cfg.base.warmup = false;
                active = std::make_shared<NemoChonkHttpBackend>(wake_cfg);
            }
            loaded_flag.store(true, std::memory_order_release);
            out_wake_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const auto& nc = active->engine().nemochonk_config();
            auto awake_pc = active->engine().snapshot_prefix_cache();
            log_info("HeavyMetal/NemoChonk", detail::format_log_message(
                "Awake in %.0f ms! KV=%s | MTP_K=%u | Slots=%u | MaxSeq=%u | Pages=%u | Vision=%s | PrefixCache=%s",
                out_wake_ms,
                std::string(nemochonk_kv_quant_name(nc.kv_quant)).c_str(),
                nc.mtp_k,
                nc.base.max_slots,
                nc.base.max_seq_len,
                nc.base.kv_pool_pages,
                active->engine().has_vision_file() ? "lazy-ready" : "none",
                nc.base.enable_prefix_cache
                    ? ((awake_pc && awake_pc->l2_active())
                           ? "L1+L2 GPU-Paged"
                           : "L1 GPU-Paged")
                    : "OFF"));
        } else {
            out_was_loaded = true;
            out_wake_ms = 0.0;
        }
        touch_activity();
    }

    std::shared_ptr<NemoChonkHttpBackend> acquire_or_wake(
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
        log_info("HeavyMetal/NemoChonk", detail::format_log_message(
            "Engine unloaded (%s) — 0.00 GiB GPU RAM resident (auto-wake active)", reason));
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
        std::shared_ptr<NemoChonkHttpBackend> backend;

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

LazyNemoChonkHttpBackend::LazyNemoChonkHttpBackend(const NemoChonkServerConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    validate_nemochonk_server_config_raw(cfg);
    impl_->cfg = cfg;
    impl_->cfg.base.enable_lite_endpoint = false;
    impl_->idle_timeout_sec.store(cfg.base.idle_timeout_sec, std::memory_order_release);
    impl_->server_start = std::chrono::steady_clock::now();
    impl_->touch_activity();

    if (!cfg.base.start_idle) {
        @autoreleasepool {
            impl_->active = std::make_shared<NemoChonkHttpBackend>(impl_->cfg);
        }
        impl_->loaded_flag.store(true, std::memory_order_release);
        impl_->touch_activity();
    }

    if (cfg.base.idle_timeout_sec > 0) {
        impl_->watchdog_thread = std::thread([this] { impl_->watchdog_loop(); });
    }
}

LazyNemoChonkHttpBackend::~LazyNemoChonkHttpBackend() { shutdown(); }

std::string LazyNemoChonkHttpBackend::model_id() { return impl_->cfg.base.model_id; }
std::vector<std::string> LazyNemoChonkHttpBackend::model_ids() { return {impl_->cfg.base.model_id}; }

MetricsSnapshot LazyNemoChonkHttpBackend::get_metrics() {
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

void LazyNemoChonkHttpBackend::run_chat_completion(
    const ChatCompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, req.no_wake, req.no_touch_idle);
    lease.backend->run_chat_completion(req, on_chunk, client_disconnected);
}

void LazyNemoChonkHttpBackend::run_completion(
    const CompletionRequest& req,
    const StreamCallback& on_chunk,
    std::atomic<bool>& client_disconnected
) {
    Impl::ActiveLease lease(*impl_, /*no_wake=*/false, /*no_touch_idle=*/false);
    lease.backend->run_completion(req, on_chunk, client_disconnected);
}

JevScoreOutput LazyNemoChonkHttpBackend::score_decision_candidates(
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

JevScoreOutput LazyNemoChonkHttpBackend::score_decision_candidates_ex(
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

WakeResult LazyNemoChonkHttpBackend::wake() {
    std::lock_guard<std::mutex> lk(impl_->lifecycle_mu);
    bool was = false;
    double wms = 0.0;
    impl_->ensure_awake_locked("/v1/wake", was, wms);
    return WakeResult{true, was, wms};
}

IdleStatus LazyNemoChonkHttpBackend::idle_status() const noexcept {
    IdleStatus st;
    st.idle_timeout_sec = impl_->idle_timeout_sec.load(std::memory_order_acquire);
    if (impl_->loaded_flag.load(std::memory_order_acquire) &&
        impl_->inflight.load(std::memory_order_acquire) == 0) {
        const int64_t elapsed_ms = impl_->now_ms() - impl_->last_activity_ms.load(std::memory_order_acquire);
        st.idle_seconds = std::max(0.0, double(elapsed_ms) / 1000.0);
    }
    return st;
}

void LazyNemoChonkHttpBackend::set_idle_timeout_sec(uint32_t timeout_sec) {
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

bool LazyNemoChonkHttpBackend::unload_if_idle() {
    return unload_if_idle("manual /unload", 0);
}

bool LazyNemoChonkHttpBackend::unload_if_idle(const char* reason, int64_t required_idle_ms) {
    return impl_->unload_if_idle_impl(reason ? reason : "unspecified", required_idle_ms);
}

bool LazyNemoChonkHttpBackend::is_loaded() const noexcept {
    return impl_->loaded_flag.load(std::memory_order_acquire);
}

void LazyNemoChonkHttpBackend::shutdown() {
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
