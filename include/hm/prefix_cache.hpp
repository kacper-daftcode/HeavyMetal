#pragma once

#include "hm/blake3.hpp"
#include "hm/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hm {

// KV cache page granularity: 64 tokens = 16 four-token QSA FP8 indexer blocks.
inline constexpr uint32_t kKvPageTokens = 64;

// Default GDN recurrent state anchor interval in tokens (must be a multiple of kKvPageTokens).
inline constexpr uint32_t kDefaultGdnAnchorInterval = 4096;

// Qwen4-35B-A3B default per-page raw byte size:
// 11 QSA layers (10 trunk + 1 MTP) x 64 tokens of 4-bit L=12 trellis-kv + FP8 indexer
// (~6,160 B/tok x 64 = 394,240 B; configurable per PrefixCacheConfig).
inline constexpr size_t kDefaultKvPageBytes = 64u * 6160u; // 394,240 B

// Multimodal vision span inside a prompt token stream.
// Any 64-token page overlapping [token_start, token_start + token_count) mixes `image_hash`
// (and its relative overlap coordinates) into its chained BLAKE3 page key.
struct VisionSpan {
    uint32_t token_start = 0;
    uint32_t token_count = 0;
    Hash256 image_hash{};
};

// Domain-specific BLAKE3 key derivations for HeavyMetal's 2-tier hybrid prefix cache:
//
// 1. Chained page key:
//    H_i = BLAKE3(H_{i-1} || tokens[0..63] || vision_hashes_in_page)
Hash256 compute_page_hash(const Hash256& parent_hash,
                          std::span<const int32_t> page_tokens,
                          uint32_t token_offset = 0,
                          std::span<const VisionSpan> vision_spans = {}) noexcept;

// 2. GDN recurrent state anchor key:
//    A_i = BLAKE3("GDN_ANCHOR" || H_i || seq_len)
Hash256 compute_gdn_anchor_key(const Hash256& page_hash, uint32_t seq_len) noexcept;

// 3. Content-addressed image embedding key:
//    I = BLAKE3(image_bytes || width || height)
Hash256 compute_image_hash(const void* image_bytes, size_t byte_len,
                           uint32_t width, uint32_t height) noexcept;
Hash256 compute_image_hash(std::span<const uint8_t> image_bytes,
                           uint32_t width, uint32_t height) noexcept;

// 4. Profile domain root hash partitioning Full vs Lite KV/GDN chains:
//    Full -> Hash256::zero() (100% backwards-compatible with existing L2 caches)
//    Lite -> BLAKE3("HM_PROFILE_LITE_V1")
Hash256 compute_profile_root_hash(ModelProfile profile) noexcept;

// 5. Dory 2.0 domain root hash isolating prefix trees & GDP anchors across
//    (num_loops, kv_mode, kv_quant):
//    BLAKE3("HM_DORY2_PREFIX_V1" || num_loops || kv_mode || kv_quant)
//    kv_mode:  0 = per_loop, 1 = last_loop (matches Dory2KvMode)
//    kv_quant: 0 = bf16,     1 = q8_0_g64  (matches DoryKvQuant)
Hash256 compute_dory2_root_hash(uint8_t num_loops,
                                uint8_t kv_mode = 0,
                                uint8_t kv_quant = 0) noexcept;
Hash256 compute_dory2_root_hash(uint8_t num_loops,
                                std::string_view kv_mode,
                                std::string_view kv_quant = "bf16") noexcept;

// 6. NemoChonk (Mistral 5 Nano 95B-A7B) domain root hash isolating prefix trees &
//    GDP/conv anchors across (model_id, kv_quant, arch_version):
//    BLAKE3("HM_NEMOCHONK_PREFIX_V1" || kv_quant_code || len(model_id) || model_id)
//    kv_quant_code: 0 = bf16, 1 = q8_0_g64, 2 = trellis4b
Hash256 compute_nemochonk_root_hash(std::string_view model_id,
                                    uint8_t kv_quant_code) noexcept;
Hash256 compute_nemochonk_root_hash(std::string_view model_id,
                                    std::string_view kv_quant = "q8_0") noexcept;

// Zero-copy storage bridge keeping PrefixCache 100% pure C++20 in hm_core while
// reading/writing directly to Metal 4.1 unified-memory TrellisKvPool MTLBuffer slots.
class KvPageStorageAdapter {
public:
    virtual ~KvPageStorageAdapter() = default;

    // Copy `byte_len` bytes of L1 page `page_id` into `dst`.
    virtual void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) = 0;

    // Copy `byte_len` bytes from `src` into L1 page `page_id`.
    virtual void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) = 0;

    // Optional zero-copy direct unified-memory host pointer (e.g. MTLBuffer.contents + stride * id).
    // Returns nullptr if direct pointer access is unavailable.
    virtual uint8_t* direct_page_ptr(uint32_t /*page_id*/) noexcept { return nullptr; }
    virtual const uint8_t* direct_page_ptr(uint32_t /*page_id*/) const noexcept { return nullptr; }
};

// Built-in 16 KiB-aligned unified/host RAM KvPageStorageAdapter for CPU workflows and tests.
class MemoryKvPageStorage final : public KvPageStorageAdapter {
public:
    MemoryKvPageStorage(uint32_t num_pages, size_t page_bytes);
    ~MemoryKvPageStorage() override;

    MemoryKvPageStorage(const MemoryKvPageStorage&) = delete;
    MemoryKvPageStorage& operator=(const MemoryKvPageStorage&) = delete;

    void read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) override;
    void write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) override;
    uint8_t* direct_page_ptr(uint32_t page_id) noexcept override;
    const uint8_t* direct_page_ptr(uint32_t page_id) const noexcept override;

    uint32_t num_pages() const noexcept { return num_pages_; }
    size_t page_bytes() const noexcept { return page_bytes_; }
    size_t page_stride() const noexcept { return page_stride_; }

private:
    uint32_t num_pages_ = 0;
    size_t page_bytes_ = 0;
    size_t page_stride_ = 0;
    uint8_t* base_ = nullptr;
};

// Reference descriptor for Qwen4-35B-A3B hybrid recurrent snapshot payloads:
// 30 GDN recurrent states S[30, 32, 128, 128] + 30 GDN conv_state + 1 PLE conv_state +
// 1 PLE last-2-tokens + 11 QSA indexer compression tails.
// PrefixCache stores arbitrary caller-supplied byte blobs so compressed/FP32/test blobs all work.
struct GdnAnchorLayout {
    uint32_t num_gdn_layers = 30;
    uint32_t num_value_heads = 32;
    uint32_t key_head_dim = 128;
    uint32_t value_head_dim = 128;
    uint32_t gdn_conv_dim = 8192;
    uint32_t gdn_conv_state_len = 3;   // linear_conv_kernel_dim - 1
    uint32_t ple_conv_dim = 2048;
    uint32_t ple_conv_state_len = 9;   // (ple_conv_kernel_size - 1) * dilation
    uint32_t num_qsa_layers = 11;      // 10 trunk + 1 MTP
    uint32_t qsa_tail_bytes_per_layer = 256;
    uint32_t state_elem_bytes = 4;     // 4 for FP32, 2 for FP16/BF16

    size_t gdn_state_bytes() const noexcept;
    size_t gdn_conv_bytes() const noexcept;
    size_t ple_state_bytes() const noexcept;
    size_t qsa_tail_bytes() const noexcept;
    size_t total_bytes() const noexcept;
};

// Public snapshot of an L1 KV page's Radix metadata.
struct KvPageInfo {
    uint32_t page_id = 0;
    Hash256 page_hash{};
    Hash256 parent_hash{};
    uint32_t token_offset = 0;
    int32_t ref_count = 0;
    bool pinned = false;
    uint64_t last_access_tick = 0;
    uint32_t child_count = 0;
};

// L1 GDN recurrent state anchor entry.
struct GdnAnchor {
    Hash256 anchor_hash{};
    Hash256 page_hash{};
    uint32_t seq_len = 0;
    std::shared_ptr<const std::vector<uint8_t>> state_blob;
    int32_t ref_count = 0;
    bool pinned = false;
    // L1-only anchor (saved with write_l2=false). Lives in its own small LRU pool so
    // short-lived /v1/decide traffic never evicts persistent chat anchors.
    bool ephemeral = false;
    // Ancestor KV page hashes recorded at save time so orphan-subtree conflict detection still
    // protects ancestors even if an intermediate leaf page is evicted from L1.
    std::vector<Hash256> ancestor_page_hashes;
    uint64_t last_access_tick = 0;
};

// Result returned by PrefixCache::match_prefix().
// All `kv_page_ids` have had their L1 `ref_count` atomically incremented by +1;
// the caller MUST call `release_pages(result.kv_page_ids)` once the request completes.
struct PrefixMatchResult {
    uint32_t matched_tokens = 0;         // Longest matched prefix length with valid GDN anchor (multiple of 64)
    std::vector<uint32_t> kv_page_ids;   // Ref-counted L1 TrellisKvPool page IDs
    Hash256 anchor_hash{};               // Key A_i of matched GDN anchor (zero when matched_tokens == 0)
    bool hit_l1 = false;                 // True if any matched page or anchor was served from L1 RAM
    bool hit_l2 = false;                 // True if any matched page or anchor was promoted from L2 NVMe
    double restore_ms = 0.0;             // Elapsed wall time in ms spent restoring from L2 NVMe

    // Extended telemetry & zero-copy anchor state handle
    uint32_t kv_matched_tokens = 0;      // Raw matched KV tokens before GDN anchor rollback
    uint32_t l1_pages_hit = 0;           // Count of matched pages already resident in L1
    uint32_t l2_pages_promoted = 0;      // Count of matched pages promoted L2 -> L1
    Hash256 matched_page_hash{};         // Chained hash H_i of final matched KV page
    std::shared_ptr<const std::vector<uint8_t>> anchor_state;
};

struct CommitPagesResult {
    std::vector<uint32_t> page_ids;      // Canonical L1 page IDs (deduplicated on concurrent race)
    std::vector<Hash256> page_hashes;    // Chained hashes H_i for each committed page
    Hash256 last_page_hash{};
    uint32_t deduplicated_count = 0;
    uint32_t enqueued_l2_count = 0;
    double commit_ms = 0.0;
    // On conflict no pages were committed or recycled. The caller still owns
    // every input page and must keep the suffix private until release.
    bool payload_conflict = false;
};

struct PrefixCacheStats {
    uint32_t l1_pages_total = 0;
    uint32_t l1_pages_free = 0;
    uint32_t l1_pages_cached = 0;
    uint32_t l1_pages_pinned = 0;
    uint32_t l1_pages_in_use = 0;
    uint32_t l1_anchors_cached = 0;
    uint32_t l1_anchors_pinned = 0;

    uint64_t l2_pages_indexed = 0;
    uint64_t l2_anchors_indexed = 0;
    uint64_t l2_bytes_used = 0;
    uint64_t l2_bytes_budget = 0;

    uint64_t l1_evictions = 0;
    uint64_t l1_anchor_evictions = 0;
    uint64_t l2_evictions = 0;
    uint64_t l2_pages_written = 0;
    uint64_t l2_anchors_written = 0;
    uint64_t l2_write_dropped = 0;
    uint64_t l2_pages_restored = 0;
    uint64_t l2_anchors_restored = 0;
    uint64_t l2_corruption_events = 0;

    double index_load_ms = 0.0;
};

struct PrefixCacheConfig {
    // L1 Unified RAM Radix cache settings
    uint32_t max_l1_pages = 4096;                         // Pre-allocated TrellisKvPool capacity
    size_t kv_page_bytes = kDefaultKvPageBytes;           // Raw byte size of each 64-token KV page
    // Max live persistent GDN anchors in L1 RAM. L1-only (ephemeral) anchors use a separate pool of
    // clamp(gdn_snapshot_budget / 4, 2, 8) entries (never more than gdn_snapshot_budget).
    uint32_t gdn_snapshot_budget = 64;
    uint32_t anchor_interval = kDefaultGdnAnchorInterval; // Auto-anchor interval (tokens, multiple of 64)
    uint32_t min_turn_anchor_seq_len = 0;                 // Minimum seq_len for turn-boundary anchors (0 = all multiples of 64)
    uint32_t image_cache_budget = 256;                    // Max L1 cached Vision embedding blobs

    // L2 Persistent NVMe cache settings
    bool enable_l2 = true;                                // Persist KV pages & GDN anchors to NVMe
    std::filesystem::path cache_dir;                      // Empty -> ~/.cache/heavymetal/kv_l2
    uint64_t max_l2_bytes = 64ULL * 1024 * 1024 * 1024;   // Max NVMe disk budget (default 64 GiB)
    double max_l2_anchor_ratio = 0.50;                    // Max fraction of max_l2_bytes for anchors (prevents starving KV segments)
    uint64_t l2_segment_bytes = 128ULL * 1024 * 1024;     // Pack segment target size (default 128 MiB)
    bool use_f_nocache = true;                            // fcntl(F_NOCACHE) bypassing macOS UBC
    bool verify_l2_checksums = true;                      // Hardware CRC32C check on L2 restores
    bool drop_l2_writes_when_queue_full = true;           // Keep decode loop strictly non-blocking
    size_t l2_write_queue_capacity = 4096;                // Bounded async write-through queue depth
    uint32_t l2_read_threads = 8;                         // Parallel pread threads for cold restore

    // Multi-model & multi-process safety
    std::string namespace_fingerprint;                    // Model+quant+mode fingerprint mixed into root hash
    bool lock_cache_dir = true;                           // Acquire exclusive flock() on L2 dir
    bool fail_on_lock_conflict = false;                   // If false, gracefully degrade to L1-only when locked
};

// 2-Tier Hybrid Radix Prefix Cache with GDN State Anchors (L1 Unified RAM + L2 Persistent NVMe).
// Thread-safe for concurrent continuous-batching requests (C = 1..8) and background L2 write-through.
class PrefixCache {
public:
    explicit PrefixCache(PrefixCacheConfig config, KvPageStorageAdapter* storage = nullptr);
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    PrefixCache(PrefixCache&&) = delete;
    PrefixCache& operator=(PrefixCache&&) = delete;

    // Lookup longest cached prefix with an available GDN anchor at `anchor_tokens <= matched_tokens`.
    // Transparently promotes missing L2 pages & anchor into L1 via parallel F_NOCACHE pread.
    // Atomically increments `ref_count` on all returned `kv_page_ids`.
    PrefixMatchResult match_prefix(std::span<const int32_t> tokens,
                                   std::span<const VisionSpan> vision_spans = {},
                                   const Hash256& root_hash = Hash256::zero());

    // Release active request references acquired via match_prefix() or commit_pages(..., keep_ref=true).
    void release_pages(std::span<const uint32_t> page_ids);
    void release_page(uint32_t page_id);

    // Allocate free L1 TrellisKvPool page IDs, running leaf-first LRU eviction if needed.
    std::optional<uint32_t> allocate_page();
    std::vector<uint32_t> allocate_pages(uint32_t count);
    void free_uncommitted_page(uint32_t page_id);
    void free_uncommitted_pages(std::span<const uint32_t> page_ids);

    // Commit newly populated 64-token KV pages into L1 Radix tree and asynchronously enqueue
    // non-blocking L2 write-through (< 0.1 ms).
    // `tokens` must cover `page_ids.size() * kKvPageTokens` tokens starting at `start_token_offset`.
    // With verify_duplicates, check overlapping pages before publishing any
    // part of the batch. L1 compares bytes and L2 uses the stored CRC32C.
    // A conflicting page is replaced together with all of its descendants when none of
    // them is anchored, pinned or referenced; otherwise the batch is rejected.
    // With write_l2=false new pages stay in L1. They reach L2 only if a later anchor on
    // the same chain is persisted (see save_anchor / promote_prefix_to_l2).
    CommitPagesResult commit_pages(const Hash256& parent_hash,
                                   uint32_t start_token_offset,
                                   std::span<const int32_t> tokens,
                                   std::span<const uint32_t> page_ids,
                                   std::span<const VisionSpan> vision_spans = {},
                                   bool keep_ref = false,
                                   bool pin = false,
                                   bool verify_duplicates = false,
                                   bool write_l2 = true);

    // Convenience overload for committing a single 64-token page.
    Hash256 commit_page(const Hash256& parent_hash,
                        uint32_t token_offset,
                        std::span<const int32_t> page_tokens,
                        uint32_t page_id,
                        std::span<const VisionSpan> vision_spans = {},
                        bool keep_ref = false,
                        bool pin = false,
                        bool write_l2 = true);

    // GDN recurrent state anchor policy & management.
    // should_anchor() gates L2 persistence (honors min_turn_anchor_seq_len);
    // should_anchor_l1() gates L1 capture and accepts any page-aligned boundary.
    bool should_anchor(uint32_t seq_len, bool is_turn_or_tool_boundary = false) const noexcept;
    bool should_anchor_l1(uint32_t seq_len, bool is_turn_or_tool_boundary) const noexcept;

    // Save an anchor in L1 and, with write_l2=true, in L2. Before the anchor is queued for L2,
    // every page of its chain that L2 lacks is queued from L1. If any page is unavailable or
    // the queue is full the anchor stays in L1, so L2 never holds an unusable anchor.

    Hash256 save_anchor(const Hash256& page_hash,
                        uint32_t seq_len,
                        std::shared_ptr<const std::vector<uint8_t>> state_blob,
                        bool pin = false,
                        bool write_l2 = true);
    Hash256 save_anchor(const Hash256& page_hash,
                        uint32_t seq_len,
                        std::vector<uint8_t>&& state_blob,
                        bool pin = false,
                        bool write_l2 = true);
    Hash256 save_anchor(const Hash256& page_hash,
                        uint32_t seq_len,
                        std::span<const uint8_t> state_blob,
                        bool pin = false,
                        bool write_l2 = true);

    // Aliases matching runtime naming.
    Hash256 commit_anchor(const Hash256& page_hash,
                          uint32_t seq_len,
                          std::shared_ptr<const std::vector<uint8_t>> state_blob,
                          bool pin = false,
                          bool write_l2 = true) {
        return save_anchor(page_hash, seq_len, std::move(state_blob), pin, write_l2);
    }
    Hash256 commit_anchor(const Hash256& page_hash,
                          uint32_t seq_len,
                          std::vector<uint8_t>&& state_blob,
                          bool pin = false,
                          bool write_l2 = true) {
        return save_anchor(page_hash, seq_len, std::move(state_blob), pin, write_l2);
    }
    Hash256 commit_anchor(const Hash256& page_hash,
                          uint32_t seq_len,
                          std::span<const uint8_t> state_blob,
                          bool pin = false,
                          bool write_l2 = true) {
        return save_anchor(page_hash, seq_len, state_blob, pin, write_l2);
    }

    // Persist an existing L1 anchor and its page chain to L2 (no-op when the anchor is not in L1,
    // is already persisted, or should_anchor(seq_len, true) rejects it).
    void promote_prefix_to_l2(const Hash256& page_hash, uint32_t seq_len);

    // Retrieve a GDN anchor blob (L1 hit or transparent L2 -> L1 promotion).
    std::shared_ptr<const std::vector<uint8_t>> get_anchor(const Hash256& anchor_hash);
    bool has_anchor(const Hash256& anchor_hash) const;
    bool pin_anchor(const Hash256& anchor_hash);
    bool unpin_anchor(const Hash256& anchor_hash);

    // Pin / unpin KV pages or an entire prefix (all L1 pages + matched L1 anchors).
    bool pin_page(const Hash256& page_hash);
    bool unpin_page(const Hash256& page_hash);
    uint32_t pin_prefix(std::span<const int32_t> tokens,
                        std::span<const VisionSpan> vision_spans = {},
                        const Hash256& root_hash = Hash256::zero());
    uint32_t unpin_prefix(std::span<const int32_t> tokens,
                          std::span<const VisionSpan> vision_spans = {},
                          const Hash256& root_hash = Hash256::zero());

    // Content-addressed Vision image embedding cache (keyed by compute_image_hash).
    void put_image_embedding(const Hash256& image_hash,
                             std::shared_ptr<const std::vector<uint8_t>> embedding_blob);
    std::shared_ptr<const std::vector<uint8_t>> get_image_embedding(const Hash256& image_hash);

    // Drain all pending async L2 writes and atomically persist the L2 index to disk.
    void flush();

    // Evict all unpinned, zero-ref pages and anchors from L1 RAM (L2 NVMe remains intact).
    void clear_l1();

    // Inspection & diagnostics.
    std::optional<KvPageInfo> inspect_page(const Hash256& page_hash) const;
    std::optional<KvPageInfo> inspect_page_by_id(uint32_t page_id) const;
    // Count distinct L1 pages that cannot be evicted even after all transient
    // external refs drain: pages in `held_page_ids`, pinned cached pages, and
    // their Radix-tree ancestors.
    size_t count_permanently_occupied_pages(std::span<const uint32_t> held_page_ids) const;
    PrefixCacheStats stats() const;
    const PrefixCacheConfig& config() const noexcept { return config_; }
    bool l2_active() const noexcept;

private:
    struct L1PageNode {
        uint32_t page_id = 0;
        Hash256 page_hash{};
        Hash256 parent_hash{};
        uint32_t token_offset = 0;
        int32_t ref_count = 0;
        bool pinned = false;
        uint64_t last_access_tick = 0;
        uint32_t child_count = 0;
        bool l2_queued = false; // An async L2 write holding +1 ref_count is in flight
    };

    struct L1ImageEntry {
        Hash256 image_hash{};
        std::shared_ptr<const std::vector<uint8_t>> data;
        uint64_t last_access_tick = 0;
    };

    struct L2Store;

    static bool is_evictable_leaf(const L1PageNode& node) noexcept {
        return node.ref_count == 0 && !node.pinned && node.child_count == 0;
    }

    uint64_t next_tick_locked() noexcept { return ++tick_; }
    void insert_evictable_leaf_locked(const L1PageNode& node);
    void erase_evictable_leaf_locked(const L1PageNode& node);
    bool evict_one_l1_page_locked();
    void evict_l1_anchors_if_needed_locked();
    bool enqueue_l2_page_locked(L1PageNode& node, uint64_t tick);
    bool verify_l2_chain_locked(const Hash256& page_hash, uint32_t seq_len) const;
    bool enqueue_l2_chain_locked(const Hash256& page_hash, uint32_t seq_len, uint64_t tick);
    bool enqueue_l2_anchor_locked(const Hash256& anchor_hash, const Hash256& page_hash,
                                  uint32_t seq_len,
                                  std::shared_ptr<const std::vector<uint8_t>> state_blob,
                                  bool pin, uint64_t tick);
    bool collect_orphan_subtree_locked(const Hash256& root_page, uint32_t root_token_offset,
                                       std::unordered_set<Hash256>& subtree) const;
    std::vector<Hash256> collect_ancestor_hashes_locked(const Hash256& leaf_page, uint32_t seq_len) const;
    void remove_subtree_locked(const std::unordered_set<Hash256>& subtree);
    void refresh_l2_recency_locked(std::span<const Hash256> page_hashes,
                                   const Hash256& anchor_hash, uint64_t tick);
    std::optional<uint32_t> acquire_page_id_locked(std::unique_lock<std::mutex>& lk);
    void release_page_hash_locked(const Hash256& page_hash);

    PrefixCacheConfig config_;
    KvPageStorageAdapter* storage_ = nullptr;
    Hash256 namespace_hash_{};
    bool has_namespace_ = false;

    Hash256 apply_namespace(const Hash256& root_hash) const noexcept; // Non-owning; may be nullptr for metadata-only tests

    mutable std::mutex mu_;
    std::condition_variable l1_page_released_cv_;
    std::condition_variable l2_promotion_cv_;
    uint64_t tick_ = 0;

    // L1 KV Radix Cache
    std::vector<uint32_t> free_page_ids_;
    std::vector<std::optional<Hash256>> l1_id_to_hash_;
    std::unordered_map<Hash256, L1PageNode> l1_pages_;
    std::set<std::pair<uint64_t, Hash256>> evictable_leaves_; // (last_access_tick, page_hash)
    std::unordered_set<Hash256> l2_inflight_promotions_;      // Singleflight coalescing for concurrent cold hits

    // L1 GDN Recurrent State Anchors
    std::unordered_map<Hash256, GdnAnchor> l1_anchors_;
    std::set<std::pair<uint64_t, Hash256>> evictable_anchors_; // (last_access_tick, anchor_hash)

    // L1 Content-Addressed Vision Embeddings
    std::unordered_map<Hash256, L1ImageEntry> l1_images_;
    std::set<std::pair<uint64_t, Hash256>> l1_image_lru_;

    // Counters
    size_t inflight_l2_page_writes_ = 0;
    uint64_t l1_evictions_ = 0;
    uint64_t l1_anchor_evictions_ = 0;
    uint32_t l1_hits_since_l2_dirty_ = 0;

    // L2 Persistent NVMe Store (async write-through worker + parallel F_NOCACHE read pool)
    std::unique_ptr<L2Store> l2_;
};

} // namespace hm
