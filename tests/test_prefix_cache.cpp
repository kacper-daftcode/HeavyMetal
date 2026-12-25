#include "hm/blake3.hpp"
#include "hm/prefix_cache.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(const std::string& tag) {
        const auto pid = static_cast<unsigned long>(::getpid());
        const auto now = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path = std::filesystem::temp_directory_path() /
               ("hm_prefix_test_" + tag + "_" + std::to_string(pid) + "_" + std::to_string(now));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

// Fast deterministic page filler (unique per page_seed) for bit-exact verification.
void fill_pattern(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        std::memcpy(dst + i, &z, 8);
    }
    if (i < len) {
        x += 0x9E3779B97F4A7C15ULL;
        std::memcpy(dst + i, &x, len - i);
    }
}

bool verify_pattern(const uint8_t* src, size_t len, uint64_t seed) noexcept {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        uint64_t got = 0;
        std::memcpy(&got, src + i, 8);
        if (got != z) return false;
    }
    if (i < len) {
        x += 0x9E3779B97F4A7C15ULL;
        uint8_t tail[8];
        std::memcpy(tail, &x, 8);
        if (std::memcmp(src + i, tail, len - i) != 0) return false;
    }
    return true;
}

std::vector<int32_t> make_tokens(uint32_t count, int32_t base = 1000) {
    std::vector<int32_t> toks(count);
    for (uint32_t i = 0; i < count; ++i) {
        toks[i] = base + static_cast<int32_t>((i * 2654435761u) % 200000u);
    }
    return toks;
}

// =============================================================================
// Test 1: BLAKE3 Official Spec Test Vectors + Streaming Parity
// =============================================================================
void test_blake3_vectors() {
    std::printf("[1/6] Testing BLAKE3 official test vectors & streaming parity...\n");

    // 1. Empty string ""
    const hm::Hash256 h_empty = hm::blake3(std::string_view(""));
    CHECK(h_empty.to_hex() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    CHECK(!h_empty.is_zero());

    // 2. "abc"
    const hm::Hash256 h_abc = hm::blake3(std::string_view("abc"));
    CHECK(h_abc.to_hex() == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85");

    // Helper for official BLAKE3 test_vectors.json sequential byte stream (i % 251).
    auto make_b3_seq = [](size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(i % 251u);
        return v;
    };

    // 3. 1024-byte sequential input (single full chunk)
    {
        auto buf = make_b3_seq(1024);
        CHECK(hm::blake3(buf).to_hex() ==
              "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7");
    }

    // 4. 1025-byte sequential input (exact Merkle tree transition: 1 chunk + 1 byte)
    {
        auto buf = make_b3_seq(1025);
        CHECK(hm::blake3(buf).to_hex() ==
              "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444");
    }

    // 5. 2048-byte sequential input (2 chunks)
    {
        auto buf = make_b3_seq(2048);
        CHECK(hm::blake3(buf).to_hex() ==
              "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a");
    }

    // 6. 102400-byte sequential input (100 chunks -> exercises 4-way NEON + deep Merkle tree)
    {
        auto buf = make_b3_seq(102400);
        const hm::Hash256 oneshot = hm::blake3(buf);
        CHECK(oneshot.to_hex() ==
              "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085");

        // Compare NEON one-shot against unaligned variable-chunk streaming (scalar path).
        hm::Blake3Hasher st;
        size_t pos = 0;
        const size_t steps[] = {1, 7, 19, 63, 64, 65, 513, 1023, 1024, 1025, 4096, 37};
        size_t sidx = 0;
        while (pos < buf.size()) {
            const size_t n = std::min(steps[sidx++ % (sizeof(steps) / sizeof(steps[0]))],
                                      buf.size() - pos);
            st.update(buf.data() + pos, n);
            pos += n;
        }
        CHECK(st.finalize() == oneshot);
    }

    // 7. Boundary streaming parity around 4-chunk NEON threshold (4096, 4097, 8192, 8193)
    for (size_t sz : {0u, 1u, 63u, 64u, 65u, 1023u, 1024u, 1025u, 4096u, 4097u, 8192u, 8193u}) {
        auto buf = make_b3_seq(sz);
        const hm::Hash256 oneshot = hm::blake3(buf);
        hm::Blake3Hasher byte_by_byte;
        for (uint8_t b : buf) byte_by_byte.update(&b, 1);
        CHECK(byte_by_byte.finalize() == oneshot);
    }

    // 8. Hex round-trip & domain key helpers
    hm::Hash256 parsed{};
    CHECK(hm::Hash256::from_hex(h_abc.to_hex(), parsed));
    CHECK(parsed == h_abc);
    CHECK(!hm::Hash256::from_hex("not_valid_hex", parsed));

    const uint8_t img_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const hm::Hash256 i1 = hm::compute_image_hash(img_bytes, sizeof(img_bytes), 1024, 768);
    const hm::Hash256 i2 = hm::compute_image_hash(img_bytes, sizeof(img_bytes), 1024, 768);
    const hm::Hash256 i3 = hm::compute_image_hash(img_bytes, sizeof(img_bytes), 768, 1024);
    CHECK(i1 == i2);
    CHECK(i1 != i3);

    std::printf("      PASS (empty, abc, 1024, 1025, 2048, 102400 + NEON/scalar parity)\n");
}

// =============================================================================
// Test 2: Zero-Copy Sharing, Ref-Count Protection, Leaf-First & Pinned LRU Eviction
// =============================================================================
void test_l1_sharing_and_eviction() {
    std::printf("[2/6] Testing multi-request sharing, ref_count, pinning & leaf-first LRU...\n");

    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 8;
    cfg.kv_page_bytes = 4096;
    cfg.gdn_snapshot_budget = 2;
    cfg.anchor_interval = 128;
    cfg.enable_l2 = false;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    // Prefix A: 3 pages (192 tokens), pinned (system prompt).
    const auto tok_a = make_tokens(192, 100);
    auto pids_a = cache.allocate_pages(3);
    CHECK(pids_a.size() == 3);
    auto commit_a = cache.commit_pages(hm::Hash256::zero(), 0, tok_a, pids_a, {}, false, true);
    CHECK(commit_a.page_ids.size() == 3);
    std::vector<uint8_t> anc_a(256, 0xAA);
    const hm::Hash256 a_anchor = cache.save_anchor(commit_a.last_page_hash, 192, anc_a, true);

    // Prefix B: 3 pages (192 tokens), unpinned.
    const auto tok_b = make_tokens(192, 5000);
    auto pids_b = cache.allocate_pages(3);
    CHECK(pids_b.size() == 3);
    auto commit_b = cache.commit_pages(hm::Hash256::zero(), 0, tok_b, pids_b, {}, false, false);
    std::vector<uint8_t> anc_b(256, 0xBB);
    const hm::Hash256 b_anchor = cache.save_anchor(commit_b.last_page_hash, 192, anc_b, false);

    // Multi-request zero-copy sharing: 2 concurrent requests match Prefix B simultaneously.
    auto m1 = cache.match_prefix(tok_b);
    auto m2 = cache.match_prefix(tok_b);
    CHECK(m1.matched_tokens == 192);
    CHECK(m2.matched_tokens == 192);
    CHECK(m1.hit_l1 && !m1.hit_l2);
    CHECK(m1.kv_page_ids == m2.kv_page_ids); // Zero-copy identical page_ids!
    CHECK(m1.anchor_hash == b_anchor);
    CHECK(m1.anchor_state && *m1.anchor_state == anc_b);

    for (uint32_t pid : m1.kv_page_ids) {
        auto info = cache.inspect_page_by_id(pid);
        CHECK(info.has_value());
        CHECK(info->ref_count == 2);
    }

    // Pool has 8 total: 3 pinned (A) + 3 ref_count==2 (B) + 2 free.
    // Allocating 3 pages MUST FAIL because only 2 are free and none are evictable!
    CHECK(cache.allocate_pages(3).empty());
    // Allocating 2 pages succeeds.
    auto pids_c = cache.allocate_pages(2);
    CHECK(pids_c.size() == 2);
    cache.free_uncommitted_pages(pids_c);

    // Release m1: ref_count drops to 1 -> still protected from eviction!
    cache.release_pages(m1.kv_page_ids);
    CHECK(cache.inspect_page_by_id(m1.kv_page_ids[2])->ref_count == 1);
    CHECK(cache.allocate_pages(3).empty());

    // Release m2: ref_count drops to 0 -> B's leaf (page 2) becomes evictable first!
    cache.release_pages(m2.kv_page_ids);
    CHECK(cache.inspect_page_by_id(m2.kv_page_ids[2])->ref_count == 0);

    // Now allocate 3 pages: 2 free + 1 evicted (MUST evict B's leaf page 2 first, NOT B's root 0, NOT pinned A!).
    auto pids_d = cache.allocate_pages(3);
    CHECK(pids_d.size() == 3);
    CHECK(!cache.inspect_page(commit_b.page_hashes[2]).has_value()); // B leaf evicted!
    CHECK(cache.inspect_page(commit_b.page_hashes[1]).has_value());  // B mid still intact!
    CHECK(cache.inspect_page(commit_b.page_hashes[0]).has_value());  // B root still intact!
    for (const auto& h : commit_a.page_hashes) {
        CHECK(cache.inspect_page(h).has_value()); // Pinned A untouched!
    }

    // Allocate 2 more pages -> evicts B's page 1 then B's page 0 (leaf-first cascade!).
    auto pids_e = cache.allocate_pages(2);
    CHECK(pids_e.size() == 2);
    CHECK(!cache.inspect_page(commit_b.page_hashes[1]).has_value());
    CHECK(!cache.inspect_page(commit_b.page_hashes[0]).has_value());
    // Pool is now 3 pinned (A) + 5 uncommitted -> allocating 1 more must fail (pinned A protected!).
    CHECK(!cache.allocate_page().has_value());

    // Unpin A -> now A's pages can be evicted leaf-first!
    CHECK(cache.unpin_prefix(tok_a) == 3);
    auto extra = cache.allocate_page();
    CHECK(extra.has_value());
    CHECK(!cache.inspect_page(commit_a.page_hashes[2]).has_value()); // A leaf evicted
    CHECK(cache.inspect_page(commit_a.page_hashes[0]).has_value());  // A root still intact
    cache.free_uncommitted_page(*extra);
    cache.free_uncommitted_pages(pids_d);
    cache.free_uncommitted_pages(pids_e);

    // Re-pin a_anchor explicitly (unpin_prefix above also unpinned it) to test pin_anchor() + budget eviction.
    CHECK(cache.pin_anchor(a_anchor));
    // Verify GDN anchor snapshot budget (budget=2: a_anchor is pinned, b_anchor unpinned).
    // Adding c_anchor (unpinned) exceeds budget=2 -> b_anchor evicted, pinned a_anchor preserved!
    std::vector<uint8_t> anc_c(256, 0xCC);
    const hm::Hash256 c_anchor = cache.save_anchor(hm::blake3("fake_page_c"), 64, anc_c, false);
    CHECK(cache.has_anchor(a_anchor)); // Pinned preserved!
    CHECK(!cache.has_anchor(b_anchor)); // Oldest unpinned evicted!
    CHECK(cache.has_anchor(c_anchor)); // Newest preserved!

    // Concurrent multi-thread stress test (8 threads sharing & releasing L1).
    {
        hm::PrefixCacheConfig scfg{};
        scfg.max_l1_pages = 64;
        scfg.kv_page_bytes = 1024;
        scfg.gdn_snapshot_budget = 16;
        scfg.enable_l2 = false;
        hm::MemoryKvPageStorage sstore(scfg.max_l1_pages, scfg.kv_page_bytes);
        hm::PrefixCache scache(scfg, &sstore);

        const auto shared_tok = make_tokens(256, 777);
        auto spids = scache.allocate_pages(4);
        auto sc = scache.commit_pages(hm::Hash256::zero(), 0, shared_tok, spids, {}, false, true);
        scache.save_anchor(sc.last_page_hash, 256, std::vector<uint8_t>(128, 0x5A), true);

        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t] {
                for (int it = 0; it < 200; ++it) {
                    auto m = scache.match_prefix(shared_tok);
                    CHECK(m.matched_tokens == 256);
                    CHECK(m.kv_page_ids == sc.page_ids);
                    auto extra_tok = make_tokens(64, 10000 + t * 500 + it);
                    if (auto pid = scache.allocate_page()) {
                        scache.commit_page(sc.last_page_hash, 256, extra_tok, *pid, {}, false, false);
                    }
                    scache.release_pages(m.kv_page_ids);
                }
            });
        }
        for (auto& th : threads) th.join();
        for (uint32_t pid : sc.page_ids) {
            CHECK(scache.inspect_page_by_id(pid)->ref_count == 0);
        }
    }

    std::printf("      PASS (zero-copy sharing, ref_count protection, pinned & leaf-first LRU, 8-thread stress)\n");
}

// =============================================================================
// Test 3: Multimodal Vision Hash Sensitivity
// =============================================================================
void test_vision_hash_sensitivity() {
    std::printf("[3/6] Testing multimodal Vision hash sensitivity...\n");

    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 32;
    cfg.kv_page_bytes = 2048;
    cfg.enable_l2 = false;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    // Prompt has 3 pages (192 tokens):
    //   Page 0 (tokens   0..63): text system prompt (anchored at 64)
    //   Page 1 (tokens 64..127): contains image_pad tokens [70..110)
    //   Page 2 (tokens 128..191): user question after image (anchored at 192)
    const auto tokens = make_tokens(192, 42);

    std::vector<uint8_t> img_a(4096, 0x11);
    std::vector<uint8_t> img_b(4096, 0x22);
    const hm::Hash256 hash_img_a = hm::compute_image_hash(img_a, 640, 480);
    const hm::Hash256 hash_img_b = hm::compute_image_hash(img_b, 640, 480);
    CHECK(hash_img_a != hash_img_b);

    const std::vector<hm::VisionSpan> spans_a = {{70, 40, hash_img_a}};
    const std::vector<hm::VisionSpan> spans_b = {{70, 40, hash_img_b}};

    auto pids = cache.allocate_pages(3);
    CHECK(pids.size() == 3);
    auto committed = cache.commit_pages(hm::Hash256::zero(), 0, tokens, pids, spans_a, false, false);
    cache.save_anchor(committed.page_hashes[0], 64, std::vector<uint8_t>(64, 0x01));
    cache.save_anchor(committed.page_hashes[2], 192, std::vector<uint8_t>(64, 0x03));

    // Same tokens + SAME image hash -> FULL 192-token HIT!
    auto hit_same = cache.match_prefix(tokens, spans_a);
    CHECK(hit_same.matched_tokens == 192);
    CHECK(hit_same.kv_page_ids == committed.page_ids);
    cache.release_pages(hit_same.kv_page_ids);

    // Same tokens + DIFFERENT image hash -> MISS at page 1! Only pre-image page 0 (64 tok) hits!
    auto hit_diff = cache.match_prefix(tokens, spans_b);
    CHECK(hit_diff.kv_matched_tokens == 64);
    CHECK(hit_diff.matched_tokens == 64);
    CHECK(hit_diff.kv_page_ids.size() == 1);
    CHECK(hit_diff.kv_page_ids[0] == committed.page_ids[0]);
    cache.release_pages(hit_diff.kv_page_ids);

    // Same tokens + NO image -> also misses at page 1!
    auto hit_no_img = cache.match_prefix(tokens, {});
    CHECK(hit_no_img.matched_tokens == 64);
    cache.release_pages(hit_no_img.kv_page_ids);

    // Same image placed at a DIFFERENT token offset -> misses at page 1!
    const std::vector<hm::VisionSpan> spans_shifted = {{72, 40, hash_img_a}};
    auto hit_shifted = cache.match_prefix(tokens, spans_shifted);
    CHECK(hit_shifted.matched_tokens == 64);
    cache.release_pages(hit_shifted.kv_page_ids);

    std::printf("      PASS (same image -> 192-tok hit; diff image / shifted offset -> miss at image page)\n");
}

// =============================================================================
// Test 4: Hybrid GDN Anchor Rollback
// =============================================================================
void test_gdn_anchor_rollback() {
    std::printf("[4/6] Testing hybrid GDN anchor rollback invariant...\n");

    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 32;
    cfg.kv_page_bytes = 2048;
    cfg.anchor_interval = 4096;
    cfg.enable_l2 = false;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    CHECK(!cache.should_anchor(0, false));
    CHECK(!cache.should_anchor(100, true));   // Not a multiple of 64
    CHECK(!cache.should_anchor(128, false));  // Not at anchor_interval (4096)
    CHECK(cache.should_anchor(128, true));    // Turn/tool boundary!
    CHECK(cache.should_anchor(4096, false));  // Automatic anchor_interval!
    CHECK(cache.should_anchor(8192, false));

    // Commit 4 KV pages (256 tokens) with NO GDN anchor yet.
    const auto tokens = make_tokens(256, 999);
    auto pids = cache.allocate_pages(4);
    auto committed = cache.commit_pages(hm::Hash256::zero(), 0, tokens, pids, {}, false, false);

    // With no GDN anchor anywhere, match_prefix MUST return 0 matched_tokens and leave ref_count == 0!
    auto m_none = cache.match_prefix(tokens);
    CHECK(m_none.kv_matched_tokens == 256);
    CHECK(m_none.matched_tokens == 0);
    CHECK(m_none.kv_page_ids.empty());
    CHECK(m_none.anchor_hash.is_zero());
    for (uint32_t pid : committed.page_ids) {
        CHECK(cache.inspect_page_by_id(pid)->ref_count == 0);
    }

    // Now save a GDN anchor ONLY at 128 tokens (page index 1), while KV pages exist up to 256 tokens.
    std::vector<uint8_t> anchor_128(1024);
    fill_pattern(anchor_128.data(), anchor_128.size(), 128);
    const hm::Hash256 a128 = cache.save_anchor(committed.page_hashes[1], 128, anchor_128);

    // Match 256 tokens -> KV matches 256, cleanly rolls back to 128 tokens!
    auto m_roll = cache.match_prefix(tokens);
    CHECK(m_roll.kv_matched_tokens == 256);
    CHECK(m_roll.matched_tokens == 128);
    CHECK(m_roll.kv_page_ids.size() == 2);
    CHECK(m_roll.kv_page_ids[0] == committed.page_ids[0]);
    CHECK(m_roll.kv_page_ids[1] == committed.page_ids[1]);
    CHECK(m_roll.anchor_hash == a128);
    CHECK(m_roll.anchor_state && *m_roll.anchor_state == anchor_128);

    // Pages 0..1 have ref_count==1; rolled-back tail pages 2..3 MUST still have ref_count==0!
    CHECK(cache.inspect_page_by_id(committed.page_ids[0])->ref_count == 1);
    CHECK(cache.inspect_page_by_id(committed.page_ids[1])->ref_count == 1);
    CHECK(cache.inspect_page_by_id(committed.page_ids[2])->ref_count == 0);
    CHECK(cache.inspect_page_by_id(committed.page_ids[3])->ref_count == 0);
    cache.release_pages(m_roll.kv_page_ids);

    std::printf("      PASS (256-tok KV match cleanly rolled back to 128-tok GDN anchor)\n");
}

// =============================================================================
// Test 5: L2 NVMe Persistence Across Process Restart + Crash Recovery + Budget Eviction
// =============================================================================
void test_l2_persistence_and_recovery() {
    std::printf("[5/6] Testing L2 NVMe persistence across restart, crash recovery & CRC...\n");

    TempDirGuard tmp("persist");
    constexpr uint32_t kNumPages = 16;          // 1,024 tokens
    constexpr size_t kPageBytes = 64 * 1024;    // 64 KiB
    constexpr size_t kAnchorBytes = 2 * 1024 * 1024 + 137; // Non-block-aligned size to test exact length!

    const auto tokens = make_tokens(kNumPages * hm::kKvPageTokens, 31415);
    std::vector<uint8_t> anchor_payload(kAnchorBytes);
    fill_pattern(anchor_payload.data(), anchor_payload.size(), 0xA11C0DEULL);

    const std::vector<uint8_t> img_raw(2048, 0x7E);
    const hm::Hash256 img_hash = hm::compute_image_hash(img_raw, 512, 512);
    const std::vector<hm::VisionSpan> spans = {{128, 32, img_hash}};
    auto img_emb = std::make_shared<std::vector<uint8_t>>(8192);
    fill_pattern(img_emb->data(), img_emb->size(), 0x1A6E001ULL);

    hm::Hash256 expected_anchor_hash{};

    // Recomputing a page can produce different KV despite identical token
    // hashes. Reject the entire batch, including any earlier matching pages.
    auto verify_conflict = [&](hm::PrefixCache& cache, hm::MemoryKvPageStorage& storage) {
        const auto free_before = cache.stats().l1_pages_free;
        auto ids = cache.allocate_pages(2);
        CHECK(ids.size() == 2);
        for (size_t i = 0; i < ids.size(); ++i) {
            fill_pattern(storage.direct_page_ptr(ids[i]), kPageBytes, 10000ULL + i);
        }
        storage.direct_page_ptr(ids[1])[kPageBytes - 1] ^= 1;
        const auto rejected = cache.commit_pages({}, 0, tokens, ids, spans, true, false, true);
        CHECK(rejected.payload_conflict && rejected.page_ids.empty());
        CHECK(cache.stats().l1_pages_free == free_before - 2);
        cache.free_uncommitted_pages(ids);
        CHECK(cache.stats().l1_pages_free == free_before);
    };

    // --- Session 1: populate & destroy PrefixCache + Storage (simulating process exit) ---
    {
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 4;
        cfg.kv_page_bytes = kPageBytes;
        cfg.gdn_snapshot_budget = 8;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        cfg.use_f_nocache = true;
        cfg.verify_l2_checksums = true;

        hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &storage);

        auto pids = cache.allocate_pages(kNumPages);
        CHECK(pids.size() == kNumPages);
        for (uint32_t i = 0; i < kNumPages; ++i) {
            fill_pattern(storage.direct_page_ptr(pids[i]), kPageBytes, 10000ULL + i);
        }

        auto committed = cache.commit_pages(hm::Hash256::zero(), 0, tokens, pids, spans, false, false);
        CHECK(committed.enqueued_l2_count == kNumPages);
        expected_anchor_hash =
            cache.save_anchor(committed.last_page_hash, kNumPages * hm::kKvPageTokens, anchor_payload);
        cache.put_image_embedding(img_hash, img_emb);
        cache.flush();

        verify_conflict(cache, storage);
        auto dup = cache.allocate_page();
        CHECK(dup.has_value());
        fill_pattern(storage.direct_page_ptr(*dup), kPageBytes, 10000ULL);
        const auto same = cache.commit_pages({}, 0, tokens, std::span(&*dup, 1), spans, true, false, true);
        CHECK(!same.payload_conflict && same.deduplicated_count == 1);
        CHECK(same.page_ids.front() == pids.front());
        cache.release_pages(same.page_ids);

        auto st = cache.stats();
        CHECK(st.l2_pages_indexed == kNumPages);
        CHECK(st.l2_anchors_indexed == 1);
    } // Completely destroyed! L1 RAM is gone.

    // --- Session 2: fresh storage (zeroed) + fresh PrefixCache -> verify bit-exact L2 restore ---
    {
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 4;
        cfg.kv_page_bytes = kPageBytes;
        cfg.gdn_snapshot_budget = 8;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        cfg.use_f_nocache = true;
        cfg.verify_l2_checksums = true;

        hm::MemoryKvPageStorage fresh_storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache fresh_cache(cfg, &fresh_storage);

        auto st = fresh_cache.stats();
        CHECK(st.l1_pages_cached == 0);
        CHECK(st.l2_pages_indexed == kNumPages);
        CHECK(st.l2_anchors_indexed == 1);
        CHECK(st.index_load_ms < 5.0);

        verify_conflict(fresh_cache, fresh_storage);
        auto m = fresh_cache.match_prefix(tokens, spans);
        CHECK(m.matched_tokens == kNumPages * hm::kKvPageTokens);
        CHECK(m.kv_page_ids.size() == kNumPages);
        CHECK(!m.hit_l1 && m.hit_l2);
        CHECK(m.l2_pages_promoted == kNumPages);
        CHECK(m.anchor_hash == expected_anchor_hash);
        CHECK(m.anchor_state != nullptr);
        CHECK(m.anchor_state->size() == anchor_payload.size());
        CHECK(std::memcmp(m.anchor_state->data(), anchor_payload.data(), anchor_payload.size()) == 0);

        // Verify EVERY SINGLE BYTE of all 16 restored KV pages is 100% bit-exact!
        for (uint32_t i = 0; i < kNumPages; ++i) {
            CHECK(verify_pattern(fresh_storage.direct_page_ptr(m.kv_page_ids[i]),
                                 kPageBytes, 10000ULL + i));
        }

        // Verify persisted Vision image embedding restored bit-exact!
        auto restored_emb = fresh_cache.get_image_embedding(img_hash);
        CHECK(restored_emb != nullptr);
        CHECK(*restored_emb == *img_emb);

        // Second match_prefix MUST now be a pure L1 hit!
        auto m2 = fresh_cache.match_prefix(tokens, spans);
        CHECK(m2.matched_tokens == kNumPages * hm::kKvPageTokens);
        CHECK(m2.hit_l1 && !m2.hit_l2);
        CHECK(m2.restore_ms == 0.0);
        CHECK(m2.kv_page_ids == m.kv_page_ids);

        fresh_cache.release_pages(m.kv_page_ids);
        fresh_cache.release_pages(m2.kv_page_ids);

        // Concurrent 4-thread cold L2 promotion deduplication test:
        fresh_cache.clear_l1();
        CHECK(fresh_cache.stats().l1_pages_cached == 0);
        std::vector<std::thread> racers;
        std::vector<hm::PrefixMatchResult> race_results(4);
        for (int t = 0; t < 4; ++t) {
            racers.emplace_back([&, t] {
                race_results[t] = fresh_cache.match_prefix(tokens, spans);
            });
        }
        for (auto& th : racers) th.join();
        for (int t = 0; t < 4; ++t) {
            CHECK(race_results[t].matched_tokens == kNumPages * hm::kKvPageTokens);
            CHECK(race_results[t].kv_page_ids == race_results[0].kv_page_ids);
            fresh_cache.release_pages(race_results[t].kv_page_ids);
        }
        for (uint32_t pid : race_results[0].kv_page_ids) {
            CHECK(fresh_cache.inspect_page_by_id(pid)->ref_count == 0);
        }
    }

    // --- Session 3: Simulate crash by deleting index.bin -> verify pack/anchor recovery ---
    {
        std::filesystem::remove(tmp.path / "index.bin");
        CHECK(!std::filesystem::exists(tmp.path / "index.bin"));

        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 4;
        cfg.kv_page_bytes = kPageBytes;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        hm::MemoryKvPageStorage rec_storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache rec_cache(cfg, &rec_storage);

        auto m = rec_cache.match_prefix(tokens, spans);
        CHECK(m.matched_tokens == kNumPages * hm::kKvPageTokens);
        CHECK(m.hit_l2);
        for (uint32_t i = 0; i < kNumPages; ++i) {
            CHECK(verify_pattern(rec_storage.direct_page_ptr(m.kv_page_ids[i]),
                                 kPageBytes, 10000ULL + i));
        }
        rec_cache.release_pages(m.kv_page_ids);
        rec_cache.flush();
    }

    // --- Session 4: Corruption detection via hardware CRC32C ---
    {
        const auto seg0 = tmp.path / "segments" / "kv_seg_00000000.pack";
        CHECK(std::filesystem::exists(seg0));
        // Flip one bit inside the first KV page payload on disk.
        const int fd = ::open(seg0.c_str(), O_RDWR);
        CHECK(fd >= 0);
        uint8_t b = 0;
        CHECK(::pread(fd, &b, 1, 1234) == 1);
        b ^= 0xFFu;
        CHECK(::pwrite(fd, &b, 1, 1234) == 1);
        ::close(fd);

        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 4;
        cfg.kv_page_bytes = kPageBytes;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        cfg.verify_l2_checksums = true;
        hm::MemoryKvPageStorage cor_storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cor_cache(cfg, &cor_storage);

        auto m = cor_cache.match_prefix(tokens, spans);
        CHECK(m.matched_tokens == 0); // Rejected corrupt data cleanly!
        CHECK(cor_cache.stats().l2_corruption_events >= 1);
    }

    // --- Session 5: L2 size budget eviction ---
    {
        TempDirGuard tmp_ev("l2evict");
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = 32;
        cfg.kv_page_bytes = 256 * 1024;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp_ev.path;
        cfg.max_l2_bytes = 6ULL * 1024 * 1024;    // 6 MiB budget
        cfg.l2_segment_bytes = 1ULL * 1024 * 1024; // 1 MiB segments

        hm::MemoryKvPageStorage stg(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &stg);

        // Write 10 MiB of distinct anchors (1 MiB each) -> budget eviction must keep disk <= 6 MiB!
        for (int i = 0; i < 10; ++i) {
            std::vector<uint8_t> blob(1024 * 1024, static_cast<uint8_t>(i));
            auto pids = cache.allocate_pages(1);
            CHECK(pids.size() == 1);
            const auto page = cache.commit_pages({}, 0, make_tokens(64, 300000 + i * 1000), pids);
            cache.save_anchor(page.last_page_hash, 64, std::move(blob));
        }
        cache.flush();
        auto st = cache.stats();
        CHECK(st.l2_evictions >= 4);
        CHECK(st.l2_bytes_used <= cfg.max_l2_bytes);
    }

    std::printf("      PASS (restart bit-exact KV+GDN+Vision, crash recovery, CRC32C check, L2 LRU budget)\n");
}

// =============================================================================
// Test 6: Real NVMe 100K-Token Cold Restore Benchmark (1,563 pages x 394 KiB)
// =============================================================================
void test_nvme_100k_benchmark() {
    std::printf("[6/6] Running real NVMe 100K-token benchmark (1,563 pages x 394 KiB, F_NOCACHE)...\n");

    TempDirGuard tmp("bench100k");

    constexpr uint32_t kNumPages = 1563;               // 100,032 tokens
    constexpr size_t kPageBytes = 394u * 1024u;        // 403,456 B (394 KiB -> ~601.4 MiB KV payload)
    constexpr size_t kAnchorBytes = 35u * 1024u * 1024u; // 35 MiB realistic Qwen4 GDN anchor
    const double kv_mib = static_cast<double>(kNumPages) * static_cast<double>(kPageBytes) /
                          (1024.0 * 1024.0);
    const double total_mib = kv_mib + static_cast<double>(kAnchorBytes) / (1024.0 * 1024.0);

    const auto tokens = make_tokens(kNumPages * hm::kKvPageTokens, 2026);
    auto anchor_blob = std::make_shared<std::vector<uint8_t>>(kAnchorBytes);
    fill_pattern(anchor_blob->data(), anchor_blob->size(), 0x6D4A11C0ULL);

    double max_single_commit_ms = 0.0;
    double sum_single_commit_ms = 0.0;
    int single_commit_count = 0;
    double max_chunk_commit_ms = 0.0;
    double anchor_commit_ms = 0.0;

    // --- Phase A: Populate & measure async write_through enqueue pause ---
    {
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 64;
        cfg.kv_page_bytes = kPageBytes;
        cfg.gdn_snapshot_budget = 8;
        cfg.anchor_interval = 4096;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        cfg.max_l2_bytes = 4ULL * 1024 * 1024 * 1024;
        cfg.l2_segment_bytes = 128ULL * 1024 * 1024;
        cfg.use_f_nocache = true;
        cfg.verify_l2_checksums = true;
        cfg.l2_write_queue_capacity = 4096;
        cfg.l2_read_threads = 8;

        hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &storage);

        auto all_pids = cache.allocate_pages(kNumPages);
        CHECK(all_pids.size() == kNumPages);

        // Fill all 1,563 pages in unified RAM with unique deterministic data.
        for (uint32_t i = 0; i < kNumPages; ++i) {
            fill_pattern(storage.direct_page_ptr(all_pids[i]), kPageBytes, 700000ULL + i);
        }

        // Commit first 16 pages one-by-one (simulating decode loop single-page commits).
        hm::Hash256 parent = hm::Hash256::zero();
        uint32_t idx = 0;
        for (; idx < 16; ++idx) {
            const uint32_t pid_arr[1] = {all_pids[idx]};
            const auto slice = std::span<const int32_t>(tokens).subspan(
                static_cast<size_t>(idx) * hm::kKvPageTokens, hm::kKvPageTokens);
            auto res = cache.commit_pages(parent, idx * hm::kKvPageTokens, slice, pid_arr);
            parent = res.last_page_hash;
            if (res.commit_ms > max_single_commit_ms) max_single_commit_ms = res.commit_ms;
            sum_single_commit_ms += res.commit_ms;
            ++single_commit_count;
        }

        // Commit remaining pages in 64-page (4096-token) prefill chunks.
        while (idx < kNumPages) {
            const uint32_t chunk = std::min<uint32_t>(64, kNumPages - idx);
            const auto tok_slice = std::span<const int32_t>(tokens).subspan(
                static_cast<size_t>(idx) * hm::kKvPageTokens,
                static_cast<size_t>(chunk) * hm::kKvPageTokens);
            const auto pid_slice = std::span<const uint32_t>(all_pids).subspan(idx, chunk);
            auto res = cache.commit_pages(parent, idx * hm::kKvPageTokens, tok_slice, pid_slice);
            parent = res.last_page_hash;
            if (res.commit_ms > max_chunk_commit_ms) max_chunk_commit_ms = res.commit_ms;
            idx += chunk;
        }

        // Commit 35 MiB GDN anchor asynchronously and measure enqueue pause.
        const auto ta0 = std::chrono::steady_clock::now();
        (void)cache.save_anchor(parent, kNumPages * hm::kKvPageTokens, anchor_blob);
        const auto ta1 = std::chrono::steady_clock::now();
        anchor_commit_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();

        const auto tf0 = std::chrono::steady_clock::now();
        cache.flush();
        const auto tf1 = std::chrono::steady_clock::now();
        const double flush_s = std::chrono::duration<double>(tf1 - tf0).count();
        std::printf("      Async write-through enqueue: single-page avg=%.4f ms max=%.4f ms | "
                    "64-page chunk max=%.4f ms | 35 MiB anchor=%.4f ms\n",
                    sum_single_commit_ms / single_commit_count, max_single_commit_ms,
                    max_chunk_commit_ms, anchor_commit_ms);
        std::printf("      Background F_NOCACHE write flush (%.1f MiB total): %.3f s (%.2f GiB/s)\n",
                    total_mib, flush_s, (total_mib / 1024.0) / std::max(flush_s, 1e-6));

#if defined(__has_feature)
#define HM_TSAN_ENABLED __has_feature(thread_sanitizer)
#else
#define HM_TSAN_ENABLED 0
#endif

        if (!HM_TSAN_ENABLED) {
            CHECK(max_single_commit_ms < 1.0);
            CHECK(max_chunk_commit_ms < 1.0);
            CHECK(anchor_commit_ms < 1.0);
        }
    } // Destroy first cache + RAM pool completely!

    // --- Phase B: Cold reload from NVMe with F_NOCACHE into a brand-new RAM pool ---
    {
        hm::PrefixCacheConfig cfg{};
        cfg.max_l1_pages = kNumPages + 64;
        cfg.kv_page_bytes = kPageBytes;
        cfg.gdn_snapshot_budget = 8;
        cfg.anchor_interval = 4096;
        cfg.enable_l2 = true;
        cfg.cache_dir = tmp.path;
        cfg.max_l2_bytes = 4ULL * 1024 * 1024 * 1024;
        cfg.l2_segment_bytes = 128ULL * 1024 * 1024;
        cfg.use_f_nocache = true;
        cfg.verify_l2_checksums = true;
        cfg.l2_read_threads = 8;

        hm::MemoryKvPageStorage cold_storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cold_cache(cfg, &cold_storage);

        const auto st0 = cold_cache.stats();
        CHECK(st0.l2_pages_indexed == kNumPages);
        CHECK(st0.l2_anchors_indexed == 1);
        CHECK(st0.index_load_ms < 5.0);

        // Run cold 100K-token match_prefix!
        const auto tr0 = std::chrono::steady_clock::now();
        auto match = cold_cache.match_prefix(tokens);
        const auto tr1 = std::chrono::steady_clock::now();
        const double total_match_s = std::chrono::duration<double>(tr1 - tr0).count();
        const double restore_s = match.restore_ms / 1000.0;

        CHECK(match.matched_tokens == kNumPages * hm::kKvPageTokens);
        CHECK(match.kv_page_ids.size() == kNumPages);
        CHECK(!match.hit_l1 && match.hit_l2);
        CHECK(match.l2_pages_promoted == kNumPages);
        CHECK(match.anchor_state != nullptr && match.anchor_state->size() == kAnchorBytes);

        // Verify 100% bit-exactness of ALL 1,563 restored KV pages + 35 MiB GDN anchor!
        for (uint32_t i = 0; i < kNumPages; ++i) {
            CHECK(verify_pattern(cold_storage.direct_page_ptr(match.kv_page_ids[i]),
                                 kPageBytes, 700000ULL + i));
        }
        CHECK(std::memcmp(match.anchor_state->data(), anchor_blob->data(), kAnchorBytes) == 0);

        const double gib_per_s = (total_mib / 1024.0) / std::max(restore_s, 1e-6);
        std::printf("      Index reload: %.3f ms | 100K NVMe cold restore (%.1f MiB KV + %.1f MiB GDN = %.1f MiB): "
                    "restore=%.4f s, total_match=%.4f s (%.2f GiB/s)\n",
                    st0.index_load_ms, kv_mib,
                    static_cast<double>(kAnchorBytes) / (1024.0 * 1024.0), total_mib,
                    restore_s, total_match_s, gib_per_s);

        // Measure pure KV-only cold restore (with anchor already in L1) for clean comparison too.
        cold_cache.release_pages(match.kv_page_ids);
        // Pin anchor in L1, clear KV pages from L1 -> measure pure 601.4 MiB KV restore!
        CHECK(cold_cache.pin_anchor(match.anchor_hash));
        cold_cache.clear_l1();
        auto kv_only = cold_cache.match_prefix(tokens);
        CHECK(kv_only.matched_tokens == kNumPages * hm::kKvPageTokens);
        CHECK(kv_only.l2_pages_promoted == kNumPages);
        const double kv_only_s = kv_only.restore_ms / 1000.0;
        std::printf("      100K KV-only NVMe cold restore (%.1f MiB, 1,563 pages): %.4f s (%.2f GiB/s)\n",
                    kv_mib, kv_only_s, (kv_mib / 1024.0) / std::max(kv_only_s, 1e-6));
        cold_cache.release_pages(kv_only.kv_page_ids);

        if (!HM_TSAN_ENABLED) {
            CHECK(total_match_s < 0.20);
            CHECK(kv_only_s < 0.20);
        }
    }

    std::printf("      PASS (100K NVMe cold restore < 0.20 s, write_through < 1 ms, 100%% bit-exact)\n");
}

void test_profile_root_hash_isolation() {
    std::printf("  [7] Full vs Lite profile root-hash isolation (L1 + L2)...\n");
    TempDirGuard tmp("hm_prof_iso");

    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 32;
    cfg.kv_page_bytes = 4096;
    cfg.gdn_snapshot_budget = 8;
    cfg.anchor_interval = 64;
    cfg.enable_l2 = true;
    cfg.cache_dir = tmp.path;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    const auto tokens = make_tokens(192, 4242);
    const hm::Hash256 full_root = hm::compute_profile_root_hash(hm::ModelProfile::Full);
    const hm::Hash256 lite_root = hm::compute_profile_root_hash(hm::ModelProfile::Lite);
    CHECK(full_root.is_zero());
    CHECK(!lite_root.is_zero());
    CHECK(full_root != lite_root);

    // Commit 2 pages + GDN anchor under Full profile
    auto full_pages = cache.allocate_pages(2);
    CHECK(full_pages.size() == 2);
    fill_pattern(storage.direct_page_ptr(full_pages[0]), cfg.kv_page_bytes, 1001);
    fill_pattern(storage.direct_page_ptr(full_pages[1]), cfg.kv_page_bytes, 1002);
    auto cres_full = cache.commit_pages(full_root, 0,
                                        std::span<const int32_t>(tokens).first(128),
                                        full_pages, {}, false, false);
    std::vector<uint8_t> full_anc(256, 0xAA);
    cache.save_anchor(cres_full.last_page_hash, 128, full_anc);

    // Lookup SAME tokens under Lite profile -> MUST be 0 matched tokens!
    auto miss_lite = cache.match_prefix(tokens, {}, lite_root);
    CHECK(miss_lite.matched_tokens == 0);
    CHECK(miss_lite.kv_page_ids.empty());

    // Commit 2 pages + DIFFERENT GDN anchor under Lite profile (same tokens!)
    auto lite_pages = cache.allocate_pages(2);
    CHECK(lite_pages.size() == 2);
    fill_pattern(storage.direct_page_ptr(lite_pages[0]), cfg.kv_page_bytes, 2001);
    fill_pattern(storage.direct_page_ptr(lite_pages[1]), cfg.kv_page_bytes, 2002);
    auto cres_lite = cache.commit_pages(lite_root, 0,
                                        std::span<const int32_t>(tokens).first(128),
                                        lite_pages, {}, false, false);
    CHECK(cres_lite.last_page_hash != cres_full.last_page_hash);
    std::vector<uint8_t> lite_anc(256, 0x55);
    cache.save_anchor(cres_lite.last_page_hash, 128, lite_anc);

    // Flush to L2, clear L1, verify cold L2 restore keeps Full & Lite 100% isolated!
    cache.flush();
    cache.clear_l1();

    auto hit_full = cache.match_prefix(tokens, {}, full_root);
    CHECK(hit_full.matched_tokens == 128);
    CHECK(hit_full.anchor_state != nullptr && (*hit_full.anchor_state)[0] == 0xAA);
    CHECK(verify_pattern(storage.direct_page_ptr(hit_full.kv_page_ids[0]), cfg.kv_page_bytes, 1001));
    CHECK(verify_pattern(storage.direct_page_ptr(hit_full.kv_page_ids[1]), cfg.kv_page_bytes, 1002));
    cache.release_pages(hit_full.kv_page_ids);

    auto hit_lite = cache.match_prefix(tokens, {}, lite_root);
    CHECK(hit_lite.matched_tokens == 128);
    CHECK(hit_lite.anchor_state != nullptr && (*hit_lite.anchor_state)[0] == 0x55);
    CHECK(verify_pattern(storage.direct_page_ptr(hit_lite.kv_page_ids[0]), cfg.kv_page_bytes, 2001));
    CHECK(verify_pattern(storage.direct_page_ptr(hit_lite.kv_page_ids[1]), cfg.kv_page_bytes, 2002));
    cache.release_pages(hit_lite.kv_page_ids);

    std::printf("      PASS (Full & Lite chains isolated in both L1 & L2 with shared KV pool)\n");
}

void test_anchor_hygiene_and_ratio_cap() {
    std::printf("[7/7] L2 anchor min_turn_anchor_seq_len & max_l2_anchor_ratio cap...\n");
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("hm_anchor_cap_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    hm::PrefixCacheConfig cfg;
    cfg.max_l1_pages = 32;
    cfg.kv_page_bytes = 4096;
    cfg.gdn_snapshot_budget = 16;
    cfg.anchor_interval = 4096;
    cfg.min_turn_anchor_seq_len = 512;
    cfg.enable_l2 = true;
    cfg.cache_dir = dir;
    cfg.max_l2_bytes = 512ULL * 1024ULL; // 512 KiB budget -> 50% anchor cap = 256 KiB
    cfg.max_l2_anchor_ratio = 0.50;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    // min_turn_anchor_seq_len=512 skips short turns (64..448) while allowing >= 512
    CHECK(!cache.should_anchor(64, true));
    CHECK(!cache.should_anchor(448, true));
    CHECK(cache.should_anchor(512, true));
    CHECK(cache.should_anchor(4096, false));

    // Write 10 x 64 KiB anchors (~68 KiB on disk each = 680 KiB > 256 KiB cap) on real 512-token
    // chains sharing a 7-page (448-token) prefix + 1 unique leaf page (17 KV pages = 136 KiB total).
    const auto shared_prefix_toks = make_tokens(448, 9000);
    auto shared_pids = cache.allocate_pages(7);
    auto shared_res = cache.commit_pages(hm::Hash256::zero(), 0, shared_prefix_toks, shared_pids, {}, false, false);
    for (int i = 0; i < 10; ++i) {
        std::vector<uint8_t> blob(64 * 1024, static_cast<uint8_t>(i + 1));
        auto leaf_pid = cache.allocate_pages(1);
        const auto leaf = cache.commit_pages(shared_res.last_page_hash, 448, make_tokens(64, 20000 + i * 1000), leaf_pid);
        cache.save_anchor(leaf.last_page_hash, 512, std::move(blob), false);
    }
    cache.flush();

    auto st = cache.stats();
    // Anchor ratio cap (256 KiB) must keep anchors <= 3 files and preserve the KV page untouched!
    CHECK(st.l2_anchors_indexed <= 3);
    CHECK(st.l2_pages_indexed >= 1);
    CHECK(st.l2_bytes_used <= cfg.max_l2_bytes);

    std::filesystem::remove_all(dir, ec);
    std::printf("      PASS (min_turn_anchor_seq_len=512 & max_l2_anchor_ratio=0.50 verified: anchors=%llu, pages=%llu)\n",
                static_cast<unsigned long long>(st.l2_anchors_indexed),
                static_cast<unsigned long long>(st.l2_pages_indexed));
}

void test_permanently_occupied_pages() {
    std::printf("  [9] Permanently occupied L1 pages (Radix ancestors + pins + transient refs)...\n");
    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 6;
    cfg.kv_page_bytes = 256;
    cfg.enable_l2 = false;

    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);

    auto chain_ids = cache.allocate_pages(3);
    CHECK(chain_ids.size() == 3);
    auto chain_toks = make_tokens(3 * hm::kKvPageTokens, 7100);
    auto chain = cache.commit_pages(hm::Hash256::zero(), 0, chain_toks, chain_ids, {}, /*keep_ref=*/false, /*pin=*/false);
    CHECK(chain.page_ids.size() == 3);

    // Separate page held by an external transient user (unpinned, ref_count=1).
    auto ext_ids = cache.allocate_pages(1);
    CHECK(ext_ids.size() == 1);
    auto ext_toks = make_tokens(hm::kKvPageTokens, 7900);
    auto ext = cache.commit_pages(hm::Hash256::zero(), 0, ext_toks, ext_ids, {}, /*keep_ref=*/true, /*pin=*/false);
    CHECK(ext.page_ids.size() == 1);

    // Uncommitted page owned privately by a caller.
    auto uncomm = cache.allocate_page();
    CHECK(uncomm.has_value());

    // External transient refs are retryable, so they must not count as permanently occupied.
    CHECK(cache.count_permanently_occupied_pages({}) == 0);
    const std::vector<uint32_t> only_uncomm{*uncomm};
    CHECK(cache.count_permanently_occupied_pages(only_uncomm) == 1);

    // Pinning only the leaf blocks eviction of its unpinned Radix-tree ancestors too.
    CHECK(cache.pin_page(chain.page_hashes[2]));
    CHECK(cache.count_permanently_occupied_pages({}) == 3);

    // Overlapping held IDs, pinned pages, and ancestors must not be double-counted.
    const std::vector<uint32_t> overlap{chain.page_ids[0], chain.page_ids[2], *uncomm, *uncomm};
    CHECK(cache.count_permanently_occupied_pages(overlap) == 4);

    // Unpinning the leaf restores ancestor evictability unless held by the caller.
    CHECK(cache.unpin_page(chain.page_hashes[2]));
    const std::vector<uint32_t> hold_mid{chain.page_ids[1]};
    CHECK(cache.count_permanently_occupied_pages(hold_mid) == 2);

    cache.release_pages(ext.page_ids);
    cache.free_uncommitted_page(*uncomm);
    std::printf("      PASS\n");
}

// =============================================================================
// Orphan replacement, L1-only commits, anchor pools, L2 recency & segment reopening
// =============================================================================

constexpr size_t kSmallPage = 4096;
constexpr size_t kSmallSlot = 8192; // 4096-byte payload + footer, aligned to 4 KiB

hm::PrefixCacheConfig small_l2_config(const std::filesystem::path& dir) {
    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 32;
    cfg.kv_page_bytes = kSmallPage;
    cfg.gdn_snapshot_budget = 16;
    cfg.enable_l2 = true;
    cfg.cache_dir = dir;
    return cfg;
}

// Commit consecutive pages from offset 0; page i is filled with pattern seeds[i].
hm::CommitPagesResult commit_chain(hm::PrefixCache& cache, hm::MemoryKvPageStorage& storage,
                                   std::span<const int32_t> tokens, const std::vector<uint64_t>& seeds,
                                   bool keep_ref = false, bool write_l2 = true) {
    auto pids = cache.allocate_pages(static_cast<uint32_t>(seeds.size()));
    CHECK(pids.size() == seeds.size());
    for (size_t i = 0; i < seeds.size(); ++i) {
        fill_pattern(storage.direct_page_ptr(pids[i]), storage.page_bytes(), seeds[i]);
    }
    auto res = cache.commit_pages({}, 0, tokens, pids, {}, keep_ref, /*pin=*/false,
                                  /*verify_duplicates=*/true, write_l2);
    if (res.payload_conflict) cache.free_uncommitted_pages(pids);
    return res;
}

void check_match(hm::PrefixCache& cache, hm::MemoryKvPageStorage& storage,
                 std::span<const int32_t> tokens, const std::vector<uint64_t>& seeds, bool from_l2) {
    auto m = cache.match_prefix(tokens);
    CHECK(m.matched_tokens == seeds.size() * hm::kKvPageTokens);
    CHECK(m.hit_l2 == from_l2);
    for (size_t i = 0; i < seeds.size(); ++i) {
        CHECK(verify_pattern(storage.direct_page_ptr(m.kv_page_ids[i]), storage.page_bytes(), seeds[i]));
    }
    cache.release_pages(m.kv_page_ids);
}

size_t count_files(const std::filesystem::path& dir) {
    size_t n = 0;
    for (const auto& ent : std::filesystem::directory_iterator(dir)) n += ent.is_regular_file();
    return n;
}

void test_orphan_subtree_replacement() {
    std::printf("  [10] Orphan subtree replacement on payload conflict...\n");
    TempDirGuard tmp("orphan");
    const auto cfg = small_l2_config(tmp.path);
    const auto tokens = make_tokens(256, 50000);
    const std::vector<uint8_t> anchor(128, 0x42);
    {
        hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &storage);

        // 4 unanchored pages in L1 + L2. A shorter batch conflicting at page 1 replaces pages 1..2
        // and drops descendant page 3, while page 0 (identical bytes) is deduplicated.
        const auto old = commit_chain(cache, storage, tokens, {1, 2, 3, 4});
        cache.flush();
        CHECK(cache.stats().l2_pages_indexed == 4);
        const auto fresh = commit_chain(cache, storage, tokens, {1, 12, 13});
        CHECK(!fresh.payload_conflict && fresh.deduplicated_count == 1);
        CHECK(fresh.page_ids[0] == old.page_ids[0]);
        CHECK(!cache.inspect_page(old.page_hashes[3]).has_value());
        CHECK(cache.inspect_page(old.page_hashes[0])->child_count == 1);
        cache.flush();
        auto st = cache.stats();
        CHECK(st.l1_pages_cached == 3 && st.l1_pages_free == cfg.max_l1_pages - 3);
        CHECK(st.l1_pages_in_use == 0 && st.l2_pages_indexed == 3);

        // The same works when the orphans survive only in L2.
        cache.clear_l1();
        CHECK(!commit_chain(cache, storage, tokens, {1, 22, 23}).payload_conflict);
        cache.flush();
        CHECK(cache.stats().l2_pages_indexed == 3);

        // A referenced descendant blocks replacement, and nothing is modified.
        auto held = commit_chain(cache, storage, tokens, {1, 22, 23}, /*keep_ref=*/true);
        cache.release_pages(std::span(held.page_ids).first(2));
        CHECK(commit_chain(cache, storage, tokens, {1, 32}).payload_conflict);
        cache.release_pages(std::span(held.page_ids).last(1));

        // So does a pinned one.
        CHECK(cache.pin_page(held.page_hashes[2]));
        CHECK(commit_chain(cache, storage, tokens, {1, 32}).payload_conflict);
        CHECK(cache.unpin_page(held.page_hashes[2]));

        // So does an anchor on a descendant, in L1 or only in L2.
        cache.save_anchor(held.last_page_hash, 192, anchor);
        CHECK(commit_chain(cache, storage, tokens, {1, 32}).payload_conflict);
        cache.flush();
        cache.clear_l1();
        CHECK(commit_chain(cache, storage, tokens, {1, 32}).payload_conflict);
        CHECK(cache.stats().l1_pages_free == cfg.max_l1_pages);
        CHECK(cache.stats().l2_pages_indexed == 3);
        check_match(cache, storage, tokens, {1, 22, 23}, /*from_l2=*/true);
    }

    // The pack file still holds the superseded payloads. A full index rebuild must pick the newest
    // and prune the unanchored orphan descendant page 3.
    std::filesystem::remove(tmp.path / "index.bin");
    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);
    CHECK(cache.stats().l2_pages_indexed == 3);
    check_match(cache, storage, tokens, {1, 22, 23}, /*from_l2=*/true);

    // L1-only chain A -> B with an anchor on B: evicting leaf B from L1 must STILL prevent a
    // conflicting A' from replacing A (because B's surviving anchor records A as an ancestor).
    {
        hm::PrefixCacheConfig l1cfg{};
        l1cfg.max_l1_pages = 3;
        l1cfg.kv_page_bytes = kSmallPage;
        l1cfg.gdn_snapshot_budget = 4;
        l1cfg.enable_l2 = false;
        hm::MemoryKvPageStorage l1store(l1cfg.max_l1_pages, l1cfg.kv_page_bytes);
        hm::PrefixCache l1cache(l1cfg, &l1store);

        const auto ab_toks = make_tokens(128, 55000);
        const auto ab = commit_chain(l1cache, l1store, ab_toks, {71, 72}, false, false);
        l1cache.save_anchor(ab.last_page_hash, 128, anchor, false, false);
        // Allocate 2 pages (1 free + evicts leaf B, leaving root A resident and anchor on B alive).
        auto scratch = l1cache.allocate_pages(2);
        CHECK(scratch.size() == 2);
        CHECK(!l1cache.inspect_page(ab.page_hashes[1]).has_value());
        CHECK(l1cache.inspect_page(ab.page_hashes[0]).has_value());
        l1cache.free_uncommitted_pages(scratch);

        // Conflicting replacement of A MUST be rejected.
        CHECK(commit_chain(l1cache, l1store, ab_toks, {99}, false, false).payload_conflict);
    }
    std::printf("      PASS\n");
}

void test_l1_only_commit_and_promotion() {
    std::printf("  [11] write_l2=false commits, chain persistence & promote_prefix_to_l2...\n");
    TempDirGuard tmp("l1only");
    auto cfg = small_l2_config(tmp.path);
    cfg.min_turn_anchor_seq_len = 192;
    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);
    CHECK(!cache.should_anchor(128, true) && cache.should_anchor_l1(128, true));
    CHECK(!cache.should_anchor_l1(128, false) && cache.should_anchor_l1(4096, false));
    CHECK(!cache.should_anchor_l1(0, true) && !cache.should_anchor_l1(100, true));

    const std::vector<uint8_t> anchor(128, 0x11);
    auto expect_l2 = [&](uint64_t pages, uint64_t anchors) {
        cache.flush();
        const auto st = cache.stats();
        CHECK(st.l2_pages_indexed == pages && st.l2_pages_written == pages);
        CHECK(st.l2_anchors_indexed == anchors && st.l2_anchors_written == anchors);
        CHECK(st.l1_pages_in_use == 0);
    };

    const auto tok_a = make_tokens(192, 60000);
    const auto a = commit_chain(cache, storage, tok_a, {101, 102, 103}, false, /*write_l2=*/false);
    CHECK(a.enqueued_l2_count == 0);
    cache.save_anchor(a.last_page_hash, 192, anchor, false, /*write_l2=*/false);
    expect_l2(0, 0);
    CHECK(count_files(tmp.path / "segments") == 0 && count_files(tmp.path / "anchors") == 0);
    check_match(cache, storage, tok_a, {101, 102, 103}, /*from_l2=*/false);

    // A persistent anchor on the same chain also writes the pages L2 is missing.
    cache.save_anchor(a.last_page_hash, 192, anchor, false, /*write_l2=*/true);
    expect_l2(3, 1);

    // promote_prefix_to_l2 does the same for an existing ephemeral anchor, exactly once.
    const auto tok_b = make_tokens(192, 70000);
    const auto b = commit_chain(cache, storage, tok_b, {201, 202, 203}, false, /*write_l2=*/false);
    cache.save_anchor(b.page_hashes[1], 128, anchor, false, false);
    cache.save_anchor(b.last_page_hash, 192, anchor, false, false);
    cache.promote_prefix_to_l2(b.page_hashes[1], 128); // Below min_turn_anchor_seq_len
    expect_l2(3, 1);
    cache.promote_prefix_to_l2(b.last_page_hash, 192);
    cache.promote_prefix_to_l2(b.last_page_hash, 192);
    expect_l2(6, 2);

    // An anchor whose page chain is unavailable must never reach L2.
    cache.save_anchor(hm::blake3("missing page"), 192, anchor);
    expect_l2(6, 2);

    cache.clear_l1();
    check_match(cache, storage, tok_a, {101, 102, 103}, /*from_l2=*/true);
    check_match(cache, storage, tok_b, {201, 202, 203}, /*from_l2=*/true);
    std::printf("      PASS\n");
}

// Storage whose reads block until opened, so the L2 write queue can be filled deterministically.
class GatedStorage final : public hm::KvPageStorageAdapter {
public:
    void read_page_bytes(uint32_t, void* dst, size_t byte_len) override {
        std::unique_lock<std::mutex> lk(mu_);
        reader_waiting_ = true;
        cv_.notify_all();
        cv_.wait(lk, [&] { return open_; });
        std::memset(dst, 0x5C, byte_len);
    }
    void write_page_bytes(uint32_t, const void*, size_t) override {}
    void wait_for_reader() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return reader_waiting_; });
    }
    void open() {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool reader_waiting_ = false;
    bool open_ = false;
};

void test_l2_queue_full_keeps_anchor_out() {
    std::printf("  [12] Full L2 queue never persists an anchor with missing pages...\n");
    TempDirGuard tmp("queuefull");
    auto cfg = small_l2_config(tmp.path);
    cfg.l2_write_queue_capacity = 2;
    GatedStorage storage;
    hm::PrefixCache cache(cfg, &storage);
    const auto tokens = make_tokens(320, 80000);
    const std::vector<uint8_t> anchor(128, 0x22);

    hm::Hash256 parent{};
    auto commit_next = [&](uint32_t page) {
        auto pids = cache.allocate_pages(1);
        const auto res = cache.commit_pages(parent, page * 64, std::span(tokens).subspan(page * 64, 64), pids);
        parent = res.last_page_hash;
        return res.enqueued_l2_count;
    };
    CHECK(commit_next(0) == 1);
    storage.wait_for_reader(); // Writer holds page 0; pages 1 and 2 fill the queue
    CHECK(commit_next(1) == 1 && commit_next(2) == 1);
    CHECK(commit_next(3) == 0);
    cache.save_anchor(parent, 256, anchor);
    storage.open();
    cache.flush();
    CHECK(cache.stats().l2_pages_indexed == 3 && cache.stats().l2_anchors_indexed == 0);

    // Page 4 is written although its parent was dropped. The next anchor repairs the gap.
    CHECK(commit_next(4) == 1);
    cache.flush();
    cache.save_anchor(parent, 320, anchor);
    cache.flush();
    const auto st = cache.stats();
    CHECK(st.l2_pages_indexed == 5 && st.l2_anchors_indexed == 1 && st.l1_pages_in_use == 0);
    cache.clear_l1();
    auto m = cache.match_prefix(tokens);
    CHECK(m.matched_tokens == 320 && m.l2_pages_promoted == 5);
    cache.release_pages(m.kv_page_ids);
    std::printf("      PASS\n");
}

void test_ephemeral_anchor_pool() {
    std::printf("  [13] Ephemeral anchors never evict persistent anchors...\n");
    hm::PrefixCacheConfig cfg{};
    cfg.max_l1_pages = 4;
    cfg.kv_page_bytes = kSmallPage;
    cfg.gdn_snapshot_budget = 4; // Ephemeral cap: clamp(4 / 4, 2, 8) = 2
    cfg.enable_l2 = false;
    hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
    hm::PrefixCache cache(cfg, &storage);
    const std::vector<uint8_t> blob(64, 0x33);
    auto save = [&](const std::string& name, bool write_l2) {
        return cache.save_anchor(hm::blake3(name), 64, blob, false, write_l2);
    };

    std::vector<hm::Hash256> chat, decide;
    for (int i = 0; i < 4; ++i) chat.push_back(save("chat" + std::to_string(i), true));
    for (int i = 0; i < 10; ++i) decide.push_back(save("decide" + std::to_string(i), false));
    for (const auto& h : chat) CHECK(cache.has_anchor(h));
    for (int i = 0; i < 10; ++i) CHECK(cache.has_anchor(decide[i]) == (i >= 8));

    // Upgrading an ephemeral anchor moves it to the persistent pool and evicts the oldest one there.
    CHECK(save("decide9", true) == decide[9]);
    CHECK(!cache.has_anchor(chat[0]) && cache.has_anchor(chat[1]));
    CHECK(cache.has_anchor(decide[8]) && cache.has_anchor(decide[9]));
    std::printf("      PASS\n");
}

void test_l1_hits_refresh_l2_recency() {
    std::printf("  [14] L1 hits keep L2 anchors and segments fresh...\n");
    const std::vector<uint8_t> small_anchor(64, 0x44);
    {
        // Anchors: the cap (256 KiB) fits three 68 KiB files, so the fourth evicts the coldest.
        for (const bool via_get_anchor : {false, true}) {
            TempDirGuard tmp("recency_anchor");
            auto cfg = small_l2_config(tmp.path);
            cfg.max_l2_bytes = 512 * 1024;
            hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
            hm::PrefixCache cache(cfg, &storage);
            std::vector<hm::Hash256> anchors;
            auto add = [&](int i) {
                const auto res = commit_chain(cache, storage, make_tokens(64, 90000 + i * 1000), {uint64_t(i)});
                anchors.push_back(cache.save_anchor(res.last_page_hash, 64, std::vector<uint8_t>(64 * 1024, 1)));
                cache.flush();
            };
            for (int i = 0; i < 3; ++i) add(i);
            if (via_get_anchor) {
                CHECK(cache.get_anchor(anchors[0]) != nullptr);
            } else {
                check_match(cache, storage, make_tokens(64, 90000), {0}, /*from_l2=*/false);
            }
            add(3);
            cache.clear_l1();
            CHECK(cache.has_anchor(anchors[0]) && !cache.has_anchor(anchors[1]));
            CHECK(cache.has_anchor(anchors[2]) && cache.has_anchor(anchors[3]));
        }
    }
    {
        // Segments: three 1 MiB pages per 4 MiB segment, 16 MiB budget -> the sixth chain evicts one.
        TempDirGuard tmp("recency_segment");
        auto cfg = small_l2_config(tmp.path);
        cfg.kv_page_bytes = 1024 * 1024;
        cfg.l2_segment_bytes = 4 * 1024 * 1024;
        cfg.max_l2_bytes = 16 * 1024 * 1024;
        hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &storage);
        auto toks = [](int i) { return make_tokens(192, 100000 + i * 1000); };
        auto seeds = [](int i) { return std::vector<uint64_t>{i * 10ull + 1, i * 10ull + 2, i * 10ull + 3}; };
        auto add = [&](int i) {
            const auto res = commit_chain(cache, storage, toks(i), seeds(i));
            cache.save_anchor(res.last_page_hash, 192, small_anchor);
            cache.flush();
        };
        for (int i = 0; i < 5; ++i) add(i);
        check_match(cache, storage, toks(0), seeds(0), /*from_l2=*/false);
        add(5);
        cache.clear_l1();
        check_match(cache, storage, toks(0), seeds(0), /*from_l2=*/true);
        CHECK(cache.match_prefix(toks(1)).matched_tokens == 0);
    }
    std::printf("      PASS\n");
}

void test_segment_reopen_across_restart() {
    std::printf("  [15] Underfilled L2 segment reopened across restarts...\n");
    TempDirGuard tmp("reopen");
    const auto cfg = small_l2_config(tmp.path);
    const auto segments = tmp.path / "segments";
    const auto seg0 = segments / "kv_seg_00000000.pack";
    const auto index = tmp.path / "index.bin";
    const auto stale_index = tmp.path / "index.copy";
    const std::vector<uint8_t> anchor(128, 0x55);
    const auto tok_a = make_tokens(192, 110000);
    const auto tok_b = make_tokens(128, 120000);
    const auto tok_c = make_tokens(64, 130000);
    const std::vector<uint64_t> seed_a{1, 2, 3}, seed_b{4, 5}, seed_c{6};

    auto session = [&](auto&& body) {
        hm::MemoryKvPageStorage storage(cfg.max_l1_pages, cfg.kv_page_bytes);
        hm::PrefixCache cache(cfg, &storage);
        body(cache, storage);
        cache.flush();
    };
    auto add = [&](hm::PrefixCache& cache, hm::MemoryKvPageStorage& storage,
                   const std::vector<int32_t>& tokens, const std::vector<uint64_t>& seeds) {
        const auto res = commit_chain(cache, storage, tokens, seeds);
        cache.save_anchor(res.last_page_hash, static_cast<uint32_t>(tokens.size()), anchor);
        cache.flush();
    };

    session([&](auto& cache, auto& storage) { add(cache, storage, tok_a, seed_a); });
    CHECK(std::filesystem::file_size(seg0) == 3 * kSmallSlot);
    std::filesystem::copy_file(index, stale_index);

    // Torn append: one and a half slots of garbage. It is cut off and new pages land right there.
    {
        const std::vector<uint8_t> garbage(kSmallSlot * 3 / 2, 0xFF);
        const int fd = ::open(seg0.c_str(), O_WRONLY | O_APPEND);
        CHECK(fd >= 0);
        CHECK(::write(fd, garbage.data(), garbage.size()) == static_cast<ssize_t>(garbage.size()));
        ::close(fd);
    }
    session([&](auto& cache, auto& storage) {
        CHECK(std::filesystem::file_size(seg0) == 3 * kSmallSlot);
        CHECK(cache.stats().l2_pages_indexed == 3);
        const uint64_t used = cache.stats().l2_bytes_used;
        CHECK(used == 3 * kSmallSlot + std::filesystem::file_size(*std::filesystem::directory_iterator(tmp.path / "anchors")));
        add(cache, storage, tok_b, seed_b);
        cache.clear_l1();
        check_match(cache, storage, tok_a, seed_a, true);
        check_match(cache, storage, tok_b, seed_b, true);
    });
    CHECK(count_files(segments) == 1 && std::filesystem::file_size(seg0) == 5 * kSmallSlot);

    // Crash before the index was saved: valid unindexed pages are recovered, never overwritten.
    std::filesystem::rename(stale_index, index);
    session([&](auto& cache, auto& storage) {
        CHECK(cache.stats().l2_pages_indexed == 5);
        add(cache, storage, tok_c, seed_c);
    });
    CHECK(count_files(segments) == 1 && std::filesystem::file_size(seg0) == 6 * kSmallSlot);

    // Full rebuild without an index still finds everything.
    std::filesystem::remove(index);
    session([&](auto& cache, auto& storage) {
        check_match(cache, storage, tok_a, seed_a, true);
        check_match(cache, storage, tok_b, seed_b, true);
        check_match(cache, storage, tok_c, seed_c, true);
    });

    // A different slot layout must not touch the existing segment.
    {
        auto other = cfg;
        other.kv_page_bytes = 3 * kSmallPage;
        hm::MemoryKvPageStorage storage(other.max_l1_pages, other.kv_page_bytes);
        hm::PrefixCache cache(other, &storage);
        CHECK(cache.stats().l2_pages_indexed == 0);
        add(cache, storage, make_tokens(64, 140000), {7});
    }
    CHECK(count_files(segments) == 2 && std::filesystem::file_size(seg0) == 6 * kSmallSlot);
    session([&](auto& cache, auto& storage) { check_match(cache, storage, tok_a, seed_a, true); });
    std::printf("      PASS\n");
}

} // namespace

int main() {
    std::printf("=== HeavyMetal 2-Tier Hybrid Prefix Cache & BLAKE3 Test Suite ===\n");
    test_blake3_vectors();
    test_l1_sharing_and_eviction();
    test_vision_hash_sensitivity();
    test_gdn_anchor_rollback();
    test_l2_persistence_and_recovery();
    test_nvme_100k_benchmark();
    test_profile_root_hash_isolation();
    test_anchor_hygiene_and_ratio_cap();
    test_permanently_occupied_pages();
    test_orphan_subtree_replacement();
    test_l1_only_commit_and_promotion();
    test_l2_queue_full_keeps_anchor_out();
    test_ephemeral_anchor_pool();
    test_l1_hits_refresh_l2_recency();
    test_segment_reopen_across_restart();
    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
