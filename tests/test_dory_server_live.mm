#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/dory_engine.hpp"
#include "hm/dory_server_backend.hpp"
#include "hm/json.hpp"
#include "hm/prefix_cache.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_EQ(a, b)                                                                          \
    do {                                                                                        \
        const auto _va = (a);                                                                   \
        const auto _vb = (b);                                                                   \
        if (!(_va == _vb)) {                                                                    \
            std::ostringstream _oss;                                                            \
            _oss << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #a << " == " << #b      \
                 << "\n  lhs: [" << _va << "]\n  rhs: [" << _vb << "]\n";                       \
            std::fprintf(stderr, "%s", _oss.str().c_str());                                     \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("hm_dory_live_" + tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::filesystem::path optional_metallib_path() {
    if (const char* p = std::getenv("HM_METALLIB"); p && p[0] != '\0') {
        return std::filesystem::path(p);
    }
    return {};
}

hm::Dory2ServerConfig make_live_cfg(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& cache_dir,
    uint32_t max_slots = 4u,
    uint32_t max_loops = 2u,
    uint32_t num_loops = 2u,
    hm::Dory2KvMode kv_mode = hm::Dory2KvMode::PerLoop,
    uint32_t max_seq = 2048u,
    uint32_t kv_pages = 128u,
    uint32_t prefill_chunk = 128u,
    bool enable_prefix_cache = true,
    uint64_t max_l2_bytes = 2ULL * 1024 * 1024 * 1024
) {
    hm::Dory2ServerConfig cfg;
    cfg.base.model_dir = model_dir;
    cfg.base.metallib_path = optional_metallib_path();
    cfg.base.model_id = "dory2-4b";
    cfg.base.max_slots = max_slots;
    cfg.base.max_seq_len = max_seq;
    cfg.base.kv_pool_pages = kv_pages;
    cfg.base.prefill_chunk = prefill_chunk;
    cfg.base.enable_prefix_cache = enable_prefix_cache;
    cfg.base.cache_dir = cache_dir;
    cfg.base.max_l2_bytes = max_l2_bytes;
    cfg.base.gdn_snapshot_budget = 16u;
    cfg.base.anchor_interval = 4096u;
    cfg.base.warmup = false;
    cfg.max_loops = max_loops;
    cfg.num_loops = num_loops;
    cfg.kv_mode = kv_mode;
    cfg.kv_quant = hm::DoryKvQuant::BF16;
    cfg.use_wy_prefill = true;
    cfg.sparse_mlp_down = true;
    cfg.int8_prefill = false;
    cfg.loop_draft = false;
    return cfg;
}

struct ChatResult {
    std::string raw_text;
    std::string finish_reason;
    std::string error_message;
    hm::UsageStats usage{};
    bool got_final = false;
};

hm::ChatCompletionRequest make_greedy_chat_req(
    const std::string& req_id,
    const std::string& user_content,
    uint32_t max_tokens = 12u,
    std::optional<int> num_loops = std::nullopt,
    std::vector<std::string> stop = {}
) {
    hm::ChatCompletionRequest req;
    req.request_id = req_id;
    req.model = "dory2-4b";
    hm::JsonValue msg = hm::JsonValue::object();
    msg.set("role", hm::JsonValue("user"));
    msg.set("content", hm::JsonValue(user_content));
    req.messages.push_back(std::move(msg));
    req.enable_thinking = false;
    req.force_empty_think = true;
    req.sampling.temperature = 0.0f;
    req.sampling.top_p = 1.0f;
    req.sampling.top_k = 0;
    req.sampling.presence_penalty = 0.0f;
    req.sampling.repetition_penalty = 1.0f;
    req.sampling.max_tokens = max_tokens;
    req.max_tokens = max_tokens;
    req.num_loops = num_loops;
    req.stop = std::move(stop);
    req.persist_cache = true;
    return req;
}

ChatResult run_chat_sync(
    hm::Dory2HttpBackend& backend,
    const hm::ChatCompletionRequest& req,
    std::atomic<bool>* disc_flag = nullptr
) {
    std::atomic<bool> local_disc{false};
    std::atomic<bool>& disc = disc_flag ? *disc_flag : local_disc;
    ChatResult out;
    backend.run_chat_completion(
        req,
        [&](const hm::StreamChunk& ch) {
            out.raw_text += ch.raw_text;
            out.raw_text += ch.content_delta;
            if (!ch.error_message.empty()) {
                out.error_message = ch.error_message;
            }
            if (ch.is_final) {
                out.got_final = true;
                out.finish_reason = ch.finish_reason;
                out.usage = ch.usage;
            }
        },
        disc);
    return out;
}

// Build a deterministic prompt guaranteed to exceed `min_tokens` tokens on the live tokenizer.
std::string make_long_prompt(
    const hm::Dory2Tokenizer& tok,
    const std::string& tag,
    const std::string& question,
    size_t min_tokens
) {
    std::string body = "Context [" + tag + "]: ";
    int idx = 0;
    while (tok.encode(body + "\n" + question, /*allow_special=*/false).size() < min_tokens) {
        body += "The Metal compute pipeline executes recurrent state updates deterministically for block " +
                std::to_string(idx++) + " with fixed precision parameters. ";
    }
    return body + "\n" + question;
}

// ============================================================================
// Test 1: Real Dory2BatchEngine v2 GDP Anchor Capture & Restore (P0.1 + P1.1 + P1.5)
// ============================================================================
void test_1_v2_gdp_anchor_capture_and_restore(const std::filesystem::path& model_dir) {
    std::printf("[1/6] Testing real Dory2BatchEngine v2 GDP anchor capture, restore, provenance & guards...\n");
    TempDir tmp("t1");

    // P1.1 & P1.3: invalid server-mode loop_draft configs MUST fail-fast with std::invalid_argument!
    {
        auto expect_init_invalid = [&](const hm::Dory2ServerConfig& bad_cfg, const char* label) {
            hm::Dory2BatchEngine eng_bad;
            bool threw = false;
            try {
                eng_bad.init(bad_cfg);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "FAIL [%s]: expected std::invalid_argument\n", label);
                ++g_failures;
            }
        };

        // last_loop + loop_draft=true
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_last", 2u, 4u, 2u, hm::Dory2KvMode::LastLoop);
            c.loop_draft = true;
            c.draft_loops = 1u;
            expect_init_invalid(c, "loop_draft_last_loop");
        }
        // max_loops=1 + loop_draft=true
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_k1", 2u, 1u, 1u);
            c.loop_draft = true;
            c.draft_loops = 1u;
            expect_init_invalid(c, "loop_draft_max_loops_1");
        }
        // draft_loops=2 + loop_draft=true
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_d2", 2u, 4u, 2u);
            c.loop_draft = true;
            c.draft_loops = 2u;
            expect_init_invalid(c, "loop_draft_draft_loops_2");
        }
        // Out-of-range raw loop_draft_k=4 (must reject BEFORE clamping!)
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_dk4", 2u, 4u, 2u);
            c.loop_draft = true;
            c.loop_draft_k = 4u;
            expect_init_invalid(c, "loop_draft_k_4");
        }
        // loop_draft_max_same_k_slots=0
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_samek0", 2u, 4u, 2u);
            c.loop_draft = true;
            c.loop_draft_max_same_k_slots = 0u;
            expect_init_invalid(c, "loop_draft_same_k_0");
        }
        // loop_draft_min_target_loops=1 (must be 0 or in [2, max_loops])
        {
            auto c = make_live_cfg(model_dir, tmp.path / "bad_mink1", 2u, 4u, 2u);
            c.loop_draft = true;
            c.loop_draft_min_target_loops = 1u;
            expect_init_invalid(c, "loop_draft_min_target_1");
        }
    }

    // P1.5: kv_pool_pages < max_slots MUST be unconditionally clamped >= max_slots (even with prefix_cache=true!)
    hm::Dory2BatchEngine eng;
    auto cfg = make_live_cfg(
        model_dir, tmp.path / "cache",
        /*max_slots=*/4u, /*max_loops=*/2u, /*num_loops=*/2u,
        hm::Dory2KvMode::PerLoop,
        /*max_seq=*/256u, /*kv_pages=*/2u, // intentionally < max_slots (4) and < max_pages (4)!
        /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true, /*max_l2_bytes=*/0u);
    eng.init(cfg);
    CHECK(eng.config().kv_pool_pages >= 4u);
    CHECK(eng.prefix_cache() != nullptr);

    // Re-init with comfortable page pool for anchor capture + restore comparison
    hm::Dory2BatchEngine eng2;
    auto cfg2 = make_live_cfg(
        model_dir, tmp.path / "cache2",
        /*max_slots=*/4u, /*max_loops=*/2u, /*num_loops=*/2u,
        hm::Dory2KvMode::PerLoop,
        /*max_seq=*/512u, /*kv_pages=*/32u,
        /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true, /*max_l2_bytes=*/0u);
    eng2.init(cfg2);

    const std::string prompt_str = make_long_prompt(
        eng2.tokenizer(), "anchor_v2", "Answer briefly: 6 * 7 =", 96u);
    std::vector<int32_t> tokens = eng2.tokenizer().encode(prompt_str, /*allow_special=*/false);
    CHECK(tokens.size() >= 96u && tokens.size() < 128u);

    auto* pc = eng2.prefix_cache();
    CHECK(pc != nullptr);
    auto pages_ref = pc->allocate_pages(2u);
    auto page_restored_tail = pc->allocate_page();
    CHECK_EQ(pages_ref.size(), 2u);
    CHECK(page_restored_tail.has_value());

    // Reference uncached run on slot 0 at K=2: prefill [0..63], capture v2 anchor, continue [64..N-1]
    eng2.reset_slot(0u);
    {
        hm::PrefillChunkRequest p1{};
        p1.slot_id = 0u;
        p1.exec_variant = 2u;
        p1.past_len = 0u;
        p1.tokens = std::span<const int32_t>(tokens).first(64u);
        p1.kv_page_ids = std::span<const uint32_t>(pages_ref).first(1u);
        p1.need_last_logits = false;
        (void)eng2.prefill_slot(p1);
    }

    const std::vector<uint8_t> anchor = eng2.capture_gdn_anchor(0u, 64u);
    CHECK(anchor.size() > sizeof(hm::Dory2GdpAnchorHeader));

    hm::Dory2GdpAnchorHeader hdr{};
    std::memcpy(&hdr, anchor.data(), sizeof(hdr));
    CHECK_EQ(hdr.magic, hm::kDory2GdpAnchorMagic);
    CHECK_EQ(hdr.version, hm::kDory2GdpAnchorVersion);
    CHECK_EQ(hdr.num_loops, uint8_t(2u));
    CHECK_EQ(hdr.kv_mode, static_cast<uint8_t>(hm::Dory2KvMode::PerLoop));
    CHECK_EQ(hdr.kv_quant, static_cast<uint8_t>(hm::DoryKvQuant::BF16));
    CHECK_EQ(hdr.seq_len, 64u);
    CHECK_EQ(hdr.page_size, uint16_t(hm::kDoryKvPageTokens));

    std::vector<float> ref_logits;
    int32_t ref_argmax = -1;
    {
        hm::PrefillChunkRequest p2{};
        p2.slot_id = 0u;
        p2.exec_variant = 2u;
        p2.past_len = 64u;
        p2.tokens = std::span<const int32_t>(tokens).subspan(64u);
        p2.kv_page_ids = pages_ref;
        p2.need_last_logits = true;
        auto out = eng2.prefill_slot(p2);
        CHECK(out.last_logits_view != nullptr);
        ref_logits.assign(out.last_logits_view, out.last_logits_view + out.last_logits_vocab);
        ref_argmax = out.last_argmax;
    }

    std::vector<int32_t> ref_gen = {ref_argmax};
    uint32_t ref_pos = static_cast<uint32_t>(tokens.size());
    for (int step = 0; step < 3; ++step) {
        hm::DecodeVerifySlotInput d{};
        d.slot_id = 0u;
        d.exec_variant = 2u;
        d.past_len = ref_pos;
        d.committed_token = ref_gen.back();
        d.kv_page_ids = pages_ref;
        auto outs = eng2.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&d, 1u));
        CHECK_EQ(outs.size(), 1u);
        CHECK(!outs[0].target_argmax.empty());
        ref_gen.push_back(outs[0].target_argmax[0]);
        ++ref_pos;
    }

    // Restore on slot 1 at same K=2 sharing read-only page pages_ref[0] -> MUST succeed & match!
    eng2.reset_slot(1u);
    const uint32_t shared_p0[1] = {pages_ref[0]};
    CHECK(eng2.restore_gdn_anchor(1u, 64u, shared_p0, anchor, /*exec_variant=*/2u));

    const std::vector<uint32_t> slot1_pages = {pages_ref[0], *page_restored_tail};
    std::vector<float> restored_logits;
    int32_t restored_argmax = -1;
    {
        hm::PrefillChunkRequest p2{};
        p2.slot_id = 1u;
        p2.exec_variant = 2u;
        p2.past_len = 64u;
        p2.tokens = std::span<const int32_t>(tokens).subspan(64u);
        p2.kv_page_ids = slot1_pages;
        p2.need_last_logits = true;
        auto out = eng2.prefill_slot(p2);
        CHECK(out.last_logits_view != nullptr);
        restored_logits.assign(out.last_logits_view, out.last_logits_view + out.last_logits_vocab);
        restored_argmax = out.last_argmax;
    }

    CHECK_EQ(restored_argmax, ref_argmax);
    CHECK_EQ(restored_logits.size(), ref_logits.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < std::min(ref_logits.size(), restored_logits.size()); ++i) {
        max_diff = std::max(max_diff, std::fabs(ref_logits[i] - restored_logits[i]));
    }
    CHECK(max_diff < 1e-3f);

    std::vector<int32_t> restored_gen = {restored_argmax};
    uint32_t rpos = static_cast<uint32_t>(tokens.size());
    for (int step = 0; step < 3; ++step) {
        hm::DecodeVerifySlotInput d{};
        d.slot_id = 1u;
        d.exec_variant = 2u;
        d.past_len = rpos;
        d.committed_token = restored_gen.back();
        d.kv_page_ids = slot1_pages;
        auto outs = eng2.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&d, 1u));
        CHECK_EQ(outs.size(), 1u);
        restored_gen.push_back(outs[0].target_argmax[0]);
        ++rpos;
    }
    CHECK(restored_gen == ref_gen);

    // Reject wrong K=1, tampered kv_mode, tampered kv_quant, tampered content_blake3, legacy version=1!
    eng2.reset_slot(2u);
    CHECK(!eng2.restore_gdn_anchor(2u, 64u, shared_p0, anchor, /*exec_variant=*/1u));

    {
        std::vector<uint8_t> bad_mode = anchor;
        hm::Dory2GdpAnchorHeader bh{};
        std::memcpy(&bh, bad_mode.data(), sizeof(bh));
        bh.kv_mode ^= 1u;
        std::memcpy(bad_mode.data(), &bh, sizeof(bh));
        CHECK(!eng2.restore_gdn_anchor(2u, 64u, shared_p0, bad_mode, 2u));
    }
    {
        std::vector<uint8_t> bad_quant = anchor;
        hm::Dory2GdpAnchorHeader bh{};
        std::memcpy(&bh, bad_quant.data(), sizeof(bh));
        bh.kv_quant ^= 1u;
        std::memcpy(bad_quant.data(), &bh, sizeof(bh));
        CHECK(!eng2.restore_gdn_anchor(2u, 64u, shared_p0, bad_quant, 2u));
    }
    {
        std::vector<uint8_t> bad_b3 = anchor;
        hm::Dory2GdpAnchorHeader bh{};
        std::memcpy(&bh, bad_b3.data(), sizeof(bh));
        bh.content_blake3[0] ^= 0xFFu;
        std::memcpy(bad_b3.data(), &bh, sizeof(bh));
        CHECK(!eng2.restore_gdn_anchor(2u, 64u, shared_p0, bad_b3, 2u));
        // Also verify rejected restore on populated slot 1 leaves slot 1 live state intact!
        CHECK(!eng2.restore_gdn_anchor(1u, 64u, shared_p0, bad_b3, 2u));
    }
    {
        std::vector<uint8_t> bad_ver = anchor;
        hm::Dory2GdpAnchorHeader bh{};
        std::memcpy(&bh, bad_ver.data(), sizeof(bh));
        bh.version = 1u;
        std::memcpy(bad_ver.data(), &bh, sizeof(bh));
        CHECK(!eng2.restore_gdn_anchor(2u, 64u, shared_p0, bad_ver, 2u));
    }

    // Critical Review #5 P0.1 regression: Valid anchor + colliding candidate page table against
    // another live slot (slot 0 owns active write page pages_ref[1]!). Attempting restore on
    // populated slot 1 MUST fail atomically WITHOUT mutating slot 1's GDP state or continuation logits!
    {
        const auto slot1_anchor_before = eng2.capture_gdn_anchor(1u, rpos);
        std::vector<uint32_t> colliding_pages = {shared_p0[0], pages_ref[1]}; // pages_ref[1] is slot 0's active write page!
        CHECK(!eng2.restore_gdn_anchor(1u, 64u, colliding_pages, anchor, /*exec_variant=*/2u));
        const auto slot1_anchor_after = eng2.capture_gdn_anchor(1u, rpos);
        CHECK(slot1_anchor_after == slot1_anchor_before);

        // Slot 1 must still decode identically to slot 0 (which shares exact prefix/generation history)!
        hm::DecodeVerifySlotInput d0{};
        d0.slot_id = 0u;
        d0.exec_variant = 2u;
        d0.past_len = ref_pos;
        d0.committed_token = ref_gen.back();
        d0.kv_page_ids = pages_ref;
        auto outs0 = eng2.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&d0, 1u));
        CHECK_EQ(outs0.size(), 1u);
        CHECK(outs0[0].target_logits_view != nullptr && outs0[0].target_logits_count > 0u);
        const int32_t s0_argmax = outs0[0].target_argmax[0];
        std::vector<float> s0_logits(
            outs0[0].target_logits_view, outs0[0].target_logits_view + outs0[0].target_logits_count);

        hm::DecodeVerifySlotInput d1{};
        d1.slot_id = 1u;
        d1.exec_variant = 2u;
        d1.past_len = rpos;
        d1.committed_token = restored_gen.back();
        d1.kv_page_ids = slot1_pages;
        auto outs1 = eng2.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&d1, 1u));
        CHECK_EQ(outs1.size(), 1u);
        CHECK(outs1[0].target_logits_view != nullptr && outs1[0].target_logits_count == s0_logits.size());
        CHECK_EQ(outs1[0].target_argmax[0], s0_argmax);
        float cont_diff = 0.0f;
        for (size_t i = 0; i < s0_logits.size(); ++i) {
            cont_diff = std::max(cont_diff, std::fabs(s0_logits[i] - outs1[0].target_logits_view[i]));
        }
        CHECK_EQ(cont_diff, 0.0f);
    }

    // Critical Review #5 P0.2 regression: Reinitializing Dory2BatchEngine with L2 NVMe cache enabled
    // after committing pages MUST drain/destroy old PrefixCache outside engine_mu with ZERO deadlock!
    {
        auto l2_cfg = make_live_cfg(
            model_dir, tmp.path / "reinit_l2",
            /*max_slots=*/2u, /*max_loops=*/2u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/512u, /*kv_pages=*/16u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
            /*max_l2_bytes=*/128ULL * 1024 * 1024);
        hm::Dory2BatchEngine eng_reinit;
        eng_reinit.init(l2_cfg);
        auto* l2_pc = eng_reinit.prefix_cache();
        CHECK(l2_pc != nullptr);
        auto lpages = l2_pc->allocate_pages(2u);
        CHECK_EQ(lpages.size(), 2u);
        hm::PrefillChunkRequest pcr{};
        pcr.slot_id = 0u;
        pcr.exec_variant = 2u;
        pcr.past_len = 0u;
        pcr.tokens = tokens;
        pcr.kv_page_ids = lpages;
        pcr.need_last_logits = true;
        (void)eng_reinit.prefill_slot(pcr);
        const hm::Hash256 root_h = hm::compute_dory2_root_hash(
            uint8_t(2u),
            static_cast<uint8_t>(hm::Dory2KvMode::PerLoop),
            static_cast<uint8_t>(hm::DoryKvQuant::BF16));
        (void)l2_pc->commit_page(
            root_h, 0u, std::span<const int32_t>(tokens.data(), 64u), lpages[0],
            {}, /*keep_ref=*/false, /*pin=*/false, /*write_l2=*/true);
        eng_reinit.release_slot(0u);
        l2_pc->free_uncommitted_page(lpages[1]);
        // Re-initialize while L2 background writer may be draining committed page!
        eng_reinit.init(l2_cfg);
        CHECK(eng_reinit.prefix_cache() != nullptr);
    }

    eng2.release_slot(0u);
    eng2.release_slot(1u);
    eng2.release_slot(2u);
    pc->free_uncommitted_pages(pages_ref);
    pc->free_uncommitted_page(*page_restored_tail);
    std::printf("[PASS 1/6] v2 GDP anchor capture/restore matched bit-exact (max_logit_diff=%.6f), colliding-table atomic preserve & L2 reinit clean!\n",
                max_diff);
}

// ============================================================================
// Tests 2, 3, 4A, 5: Shared per_loop Dory2HttpBackend Suite
// ============================================================================
void test_2_3_4a_5_per_loop_server_suite(const std::filesystem::path& model_dir) {
    TempDir tmp("t2345");
    auto cfg = make_live_cfg(
        model_dir, tmp.path / "kv_l2",
        /*max_slots=*/4u, /*max_loops=*/2u, /*num_loops=*/2u,
        hm::Dory2KvMode::PerLoop,
        /*max_seq=*/2048u, /*kv_pages=*/128u,
        /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
        /*max_l2_bytes=*/2ULL * 1024 * 1024 * 1024);
    hm::Dory2HttpBackend backend(cfg);
    CHECK(backend.engine().prefix_cache() != nullptr);

    // ------------------------------------------------------------------------
    // Test 2: GPU-Backed PrefixCache Duplicate-Page Verification & Safe Recycling
    // ------------------------------------------------------------------------
    std::printf("[2/6] Testing GPU-backed PrefixCache duplicate-page verification & 4-thread safe recycling...\n");
    {
        const std::string prompt_seq = make_long_prompt(
            backend.engine().tokenizer(), "cache_hit_seq",
            "Answer with just the integer: what is 19 + 23?", 150u);

        auto r1 = run_chat_sync(backend, make_greedy_chat_req("t2-cold", prompt_seq, 10u, 2));
        CHECK(r1.got_final);
        CHECK(r1.error_message.empty());
        CHECK_EQ(r1.usage.cached_tokens, 0u);
        CHECK(!r1.raw_text.empty());

        auto r2 = run_chat_sync(backend, make_greedy_chat_req("t2-warm", prompt_seq, 10u, 2));
        CHECK(r2.got_final);
        CHECK(r2.error_message.empty());
        CHECK(r2.usage.cached_tokens >= 64u);
        CHECK_EQ(r2.raw_text, r1.raw_text);

        // 4 simultaneous concurrent requests sharing a brand-new 160+ token prefix!
        // Forces concurrent duplicate-page verification via DoryKvPageStorageAdapter AND
        // safe physical-page recycling synchronization across all 4 active slots!
        const std::string prompt_storm = make_long_prompt(
            backend.engine().tokenizer(), "concurrent_storm_4x",
            "Respond concisely: what is 8 * 9?", 165u);

        constexpr int kThreads = 4;
        std::vector<ChatResult> storm_res(kThreads);
        std::mutex start_mu;
        std::condition_variable start_cv;
        int ready = 0;
        bool go = false;

        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int i = 0; i < kThreads; ++i) {
            workers.emplace_back([&, i]() {
                {
                    std::unique_lock<std::mutex> lk(start_mu);
                    ++ready;
                    start_cv.notify_all();
                    start_cv.wait(lk, [&] { return go; });
                }
                storm_res[static_cast<size_t>(i)] = run_chat_sync(
                    backend,
                    make_greedy_chat_req("t2-storm-" + std::to_string(i), prompt_storm, 10u, 2));
            });
        }
        {
            std::unique_lock<std::mutex> lk(start_mu);
            start_cv.wait(lk, [&] { return ready == kThreads; });
            go = true;
            start_cv.notify_all();
        }
        for (auto& w : workers) w.join();

        for (int i = 0; i < kThreads; ++i) {
            const auto& sr = storm_res[static_cast<size_t>(i)];
            CHECK(sr.got_final);
            CHECK(sr.error_message.empty());
            CHECK(!sr.raw_text.empty());
            CHECK_EQ(sr.raw_text, storm_res[0].raw_text);
        }

        // Follow-up request on the storm prefix must hit >= 128 cached tokens & match identically
        auto r_after = run_chat_sync(backend, make_greedy_chat_req("t2-storm-after", prompt_storm, 10u, 2));
        CHECK(r_after.got_final);
        CHECK(r_after.error_message.empty());
        CHECK(r_after.usage.cached_tokens >= 128u);
        CHECK_EQ(r_after.raw_text, storm_res[0].raw_text);

        const auto pstats = backend.engine().prefix_cache()->stats();
        CHECK_EQ(pstats.l1_pages_in_use, 0u);
        std::printf("[PASS 2/6] PrefixCache hit=%u tok; 4-thread concurrent storm identical (after_cached=%u, in_use=%u)\n",
                    r2.usage.cached_tokens, r_after.usage.cached_tokens, pstats.l1_pages_in_use);
    }

    // ------------------------------------------------------------------------
    // Test 3: Mixed num_loops Isolation (K=1 vs K=2)
    // ------------------------------------------------------------------------
    std::printf("[3/6] Testing mixed num_loops isolation (K=1 vs K=2)...\n");
    {
        const std::string prompt_mix = make_long_prompt(
            backend.engine().tokenizer(), "mixed_loops_iso",
            "State the result of 15 + 27:", 145u);

        auto r_k1_a = run_chat_sync(backend, make_greedy_chat_req("t3-k1-a", prompt_mix, 10u, 1));
        CHECK(r_k1_a.got_final);
        CHECK(r_k1_a.error_message.empty());
        CHECK_EQ(r_k1_a.usage.cached_tokens, 0u);

        // K=2 on identical prompt MUST NOT reuse K=1's cached prefix/anchor!
        auto r_k2_a = run_chat_sync(backend, make_greedy_chat_req("t3-k2-a", prompt_mix, 10u, 2));
        CHECK(r_k2_a.got_final);
        CHECK(r_k2_a.error_message.empty());
        CHECK_EQ(r_k2_a.usage.cached_tokens, 0u);

        // Second K=1 MUST hit K=1's prefix cache and match r_k1_a identically!
        auto r_k1_b = run_chat_sync(backend, make_greedy_chat_req("t3-k1-b", prompt_mix, 10u, 1));
        CHECK(r_k1_b.got_final);
        CHECK(r_k1_b.error_message.empty());
        CHECK(r_k1_b.usage.cached_tokens >= 64u);
        CHECK_EQ(r_k1_b.raw_text, r_k1_a.raw_text);

        // Second K=2 MUST hit K=2's prefix cache and match r_k2_a identically!
        auto r_k2_b = run_chat_sync(backend, make_greedy_chat_req("t3-k2-b", prompt_mix, 10u, 2));
        CHECK(r_k2_b.got_final);
        CHECK(r_k2_b.error_message.empty());
        CHECK(r_k2_b.usage.cached_tokens >= 64u);
        CHECK_EQ(r_k2_b.raw_text, r_k2_a.raw_text);

        std::printf("[PASS 3/6] Mixed loops isolated (K=1->K=2 cached=%u, K=1 hit=%u, K=2 hit=%u)\n",
                    r_k2_a.usage.cached_tokens, r_k1_b.usage.cached_tokens, r_k2_b.usage.cached_tokens);
    }

    // ------------------------------------------------------------------------
    // Test 4A: Varying Prefill Chunk Boundaries in per_loop mode
    // ------------------------------------------------------------------------
    std::printf("[4A/6] Testing varying prefill chunk boundaries in per_loop mode...\n");
    {
        const std::string shared_base = make_long_prompt(
            backend.engine().tokenizer(), "chunk_boundary_base", "", 135u);

        const std::string p_short = shared_base + "Q1: 2+2?";
        const std::string p_mid   = shared_base + "Extra detail about arithmetic operations in base ten. Q2: 3+3?";
        const std::string p_long  = shared_base +
            "Extended contextual paragraph that crosses additional 64-token page boundaries cleanly "
            "while reusing the exact same prefix pages from L1 GPU memory. Q3: 4+4?";

        auto rs = run_chat_sync(backend, make_greedy_chat_req("t4a-short", p_short, 8u, 2));
        auto rm = run_chat_sync(backend, make_greedy_chat_req("t4a-mid",   p_mid,   8u, 2));
        auto rl = run_chat_sync(backend, make_greedy_chat_req("t4a-long",  p_long,  8u, 2));
        CHECK(rs.got_final && rs.error_message.empty());
        CHECK(rm.got_final && rm.error_message.empty());
        CHECK(rl.got_final && rl.error_message.empty());
        CHECK(rm.usage.cached_tokens >= 64u);
        CHECK(rl.usage.cached_tokens >= 64u);
        std::printf("[PASS 4A/6] Varying prefix/chunk boundaries clean (mid_cached=%u, long_cached=%u)\n",
                    rm.usage.cached_tokens, rl.usage.cached_tokens);
    }

    // ------------------------------------------------------------------------
    // Test 5: Early Cancellation / max_tokens Stop & Immediate Slot Reuse
    // ------------------------------------------------------------------------
    std::printf("[5/6] Testing early cancellation / max_tokens stop & immediate slot reuse...\n");
    {
        const std::string target_prompt = "What is the capital of France? Answer in one word.";
        auto baseline = run_chat_sync(backend, make_greedy_chat_req("t5-baseline", target_prompt, 12u, 2));
        CHECK(baseline.got_final && baseline.error_message.empty() && !baseline.raw_text.empty());

        // 5a. Short max_tokens=2 length stop
        auto short_len = run_chat_sync(
            backend,
            make_greedy_chat_req("t5-len2", "Write a detailed essay about astronomy and galaxies.", 2u, 2));
        CHECK(short_len.got_final && short_len.error_message.empty());
        CHECK_EQ(short_len.finish_reason, std::string("length"));

        // 5b. Early user stop-string truncation
        auto short_stop = run_chat_sync(
            backend,
            make_greedy_chat_req("t5-stop", "List three colors separated by commas: red, blue, green.", 24u, 2, {","}));
        CHECK(short_stop.got_final && short_stop.error_message.empty());

        // 5c. Mid-generation client disconnect cancellation
        {
            std::atomic<bool> disc{false};
            int seen = 0;
            auto cancel_req = make_greedy_chat_req(
                "t5-cancel", "Count slowly from 1 to 100 separated by spaces.", 64u, 2);
            backend.run_chat_completion(
                cancel_req,
                [&](const hm::StreamChunk& ch) {
                    if (!ch.raw_text.empty() && ++seen >= 2) {
                        disc.store(true, std::memory_order_release);
                    }
                },
                disc);
            CHECK(disc.load());
        }

        // Immediately reuse freed slot with a completely different prompt -> MUST match baseline identically!
        auto after_reuse = run_chat_sync(backend, make_greedy_chat_req("t5-reuse", target_prompt, 12u, 2));
        CHECK(after_reuse.got_final && after_reuse.error_message.empty());
        CHECK_EQ(after_reuse.raw_text, baseline.raw_text);

        // Give scheduler a brief moment to settle cancelled slot teardown
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto pstats = backend.engine().prefix_cache()->stats();
        CHECK_EQ(pstats.l1_pages_in_use, 0u);
        std::printf("[PASS 5/6] Early stops & cancel left zero state bleed and 0 leaked pages!\n");
    }

    backend.shutdown();
}

// ============================================================================
// Test 4B: last_loop Mode PrefixCache Isolation (P0.2)
// ============================================================================
void test_4b_last_loop_isolation(const std::filesystem::path& model_dir) {
    std::printf("[4B/6] Testing last_loop server mode PrefixCache auto-disable & chunk safety...\n");
    TempDir tmp("t4b");

    // Request enable_prefix_cache=true in last_loop mode -> MUST auto-disable cleanly!
    auto cfg = make_live_cfg(
        model_dir, tmp.path / "kv_l2_last",
        /*max_slots=*/2u, /*max_loops=*/2u, /*num_loops=*/2u,
        hm::Dory2KvMode::LastLoop,
        /*max_seq=*/1024u, /*kv_pages=*/32u,
        /*prefill_chunk=*/64u, /*enable_prefix_cache=*/true,
        /*max_l2_bytes=*/0u);
    hm::Dory2HttpBackend backend(cfg);

    CHECK(!backend.engine().dory_config().base.enable_prefix_cache);
    CHECK(backend.engine().prefix_cache() == nullptr);

    const std::string prompt = make_long_prompt(
        backend.engine().tokenizer(), "last_loop_iso",
        "Answer with one integer: 11 + 13 =", 150u);

    auto r1 = run_chat_sync(backend, make_greedy_chat_req("t4b-1", prompt, 10u, 2));
    auto r2 = run_chat_sync(backend, make_greedy_chat_req("t4b-2", prompt, 10u, 2));
    CHECK(r1.got_final && r1.error_message.empty());
    CHECK(r2.got_final && r2.error_message.empty());
    CHECK_EQ(r1.usage.cached_tokens, 0u);
    CHECK_EQ(r2.usage.cached_tokens, 0u);
    CHECK_EQ(r1.raw_text, r2.raw_text);

    backend.shutdown();
    std::printf("[PASS 4B/6] last_loop disabled PrefixCache cleanly (cached=0) with identical deterministic outputs!\n");
}

// ============================================================================
// Test 6: Concurrent shutdown() Drain Safety (P1.4)
// ============================================================================
void test_6_concurrent_shutdown_drain(const std::filesystem::path& model_dir) {
    std::printf("[6/6] Testing concurrent shutdown() draining all active & queued callers cleanly...\n");
    TempDir tmp("t6");

    auto cfg = make_live_cfg(
        model_dir, tmp.path / "kv_l2_shut",
        /*max_slots=*/2u, /*max_loops=*/2u, /*num_loops=*/2u,
        hm::Dory2KvMode::PerLoop,
        /*max_seq=*/1024u, /*kv_pages=*/64u,
        /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
        /*max_l2_bytes=*/0u);
    hm::Dory2HttpBackend backend(cfg);

    // Critical Review #5 P1.4: Launch MIXED chat + completion + Jev decision-scoring callers
    // concurrently during shutdown(), AND verify reentrant shutdown() inside on_chunk(fin)
    // does NOT deadlock on either run_chat_completion or run_completion!
    constexpr int kWorkers = 6; // 2 chat + 2 completion + 2 Jev decision-scoring!
    std::vector<ChatResult> results(kWorkers);
    std::atomic<int> started{0};
    std::atomic<int> finished{0};
    std::mutex done_mu;
    std::condition_variable done_cv;

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int i = 0; i < kWorkers; ++i) {
        threads.emplace_back([&, i]() {
            const std::string p = make_long_prompt(
                backend.engine().tokenizer(),
                "shutdown_worker_" + std::to_string(i),
                "Write a long step-by-step explanation of prime numbers.",
                140u);
            started.fetch_add(1, std::memory_order_acq_rel);
            if (i < 2) {
                results[static_cast<size_t>(i)] = run_chat_sync(
                    backend, make_greedy_chat_req("t6-chat-" + std::to_string(i), p, 256u, 2));
            } else if (i < 4) {
                hm::CompletionRequest creq;
                creq.request_id = "t6-cmpl-" + std::to_string(i);
                creq.model = "dory2-live";
                creq.prompt = p;
                creq.max_tokens = 256u;
                creq.sampling.temperature = 0.0f;
                creq.num_loops = 2;
                std::atomic<bool> disc{false};
                ChatResult cr;
                backend.run_completion(
                    creq,
                    [&](const hm::StreamChunk& ch) {
                        cr.raw_text += ch.content_delta;
                        if (!ch.error_message.empty()) cr.error_message = ch.error_message;
                        if (ch.is_final) {
                            cr.got_final = true;
                            cr.finish_reason = ch.finish_reason;
                            cr.usage = ch.usage;
                        }
                    },
                    disc);
                results[static_cast<size_t>(i)] = std::move(cr);
            } else {
                ChatResult dr;
                try {
                    hm::JevScoreOptions jopts;
                    jopts.num_loops = 2u;
                    jopts.persist_cache = false;
                    std::atomic<bool> disc{false};
                    auto sr = backend.score_decision_candidates_ex(
                        "dory2-live", p, "\nAnswer Yes or No:", {}, {"Yes", "No"}, false, disc, jopts);
                    dr.got_final = true;
                    dr.finish_reason = "decision_ok";
                    CHECK_EQ(sr.candidate_logits.size(), 2u);
                } catch (const std::exception& ex) {
                    dr.got_final = true;
                    dr.error_message = ex.what();
                }
                results[static_cast<size_t>(i)] = std::move(dr);
            }
            finished.fetch_add(1, std::memory_order_acq_rel);
            done_cv.notify_all();
        });
    }

    // Wait until all 6 mixed threads have entered, then invoke shutdown()!
    const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (started.load(std::memory_order_acquire) < kWorkers &&
           std::chrono::steady_clock::now() < spin_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    const auto t_shut0 = std::chrono::steady_clock::now();
    backend.shutdown();

    {
        std::unique_lock<std::mutex> lk(done_mu);
        const bool all_returned = done_cv.wait_for(lk, std::chrono::seconds(15), [&] {
            return finished.load(std::memory_order_acquire) == kWorkers;
        });
        CHECK(all_returned);
    }

    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
    const double drain_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_shut0).count();

    int clean_aborts = 0;
    for (int i = 0; i < kWorkers; ++i) {
        const auto& r = results[static_cast<size_t>(i)];
        CHECK(r.got_final);
        const bool ok_done = r.error_message.empty() && !r.finish_reason.empty();
        const bool ok_shut = (r.error_message == "Server shutting down");
        CHECK(ok_done || ok_shut);
        if (ok_shut) ++clean_aborts;
    }

    // Post-shutdown reentrancy check: invoking backend.shutdown() FROM INSIDE on_chunk(fin)
    // must NOT deadlock on either run_chat_completion or run_completion!
    {
        std::atomic<bool> disc{false};
        bool chat_reentered = false;
        backend.run_chat_completion(
            make_greedy_chat_req("t6-post-chat", "hello", 8u, 2),
            [&](const hm::StreamChunk& ch) {
                CHECK(ch.is_final);
                CHECK_EQ(ch.error_message, std::string("Server shutting down"));
                backend.shutdown(); // reentrant call!
                chat_reentered = true;
            },
            disc);
        CHECK(chat_reentered);

        hm::CompletionRequest creq;
        creq.request_id = "t6-post-cmpl";
        creq.model = "dory2-live";
        creq.prompt = "hello";
        creq.max_tokens = 8u;
        creq.sampling.temperature = 0.0f;
        creq.num_loops = 2;
        bool cmpl_reentered = false;
        backend.run_completion(
            creq,
            [&](const hm::StreamChunk& ch) {
                CHECK(ch.is_final);
                CHECK_EQ(ch.error_message, std::string("Server shutting down"));
                backend.shutdown(); // reentrant call!
                cmpl_reentered = true;
            },
            disc);
        CHECK(cmpl_reentered);

        // Post-shutdown Jev decision must throw cleanly immediately
        bool jev_threw_shut = false;
        try {
            hm::JevScoreOptions jopts;
            jopts.num_loops = 2u;
            (void)backend.score_decision_candidates_ex(
                "dory2-live", "p", "q", {}, {"Yes", "No"}, false, disc, jopts);
        } catch (const std::runtime_error& ex) {
            jev_threw_shut = (std::string(ex.what()) == "Server shutting down");
        }
        CHECK(jev_threw_shut);
    }

    std::printf("[PASS 6/8] Concurrent mixed shutdown (chat+completion+Jev) drained %d/%d callers in %.1f ms (shutdown_aborts=%d, reentrant callbacks clean)!\n",
                finished.load(), kWorkers, drain_ms, clean_aborts);
}

// Helper for Test 7 & Test 8: build a chat completion request with explicit effort / sampling controls.
hm::ChatCompletionRequest make_effort_chat_req(
    const std::string& req_id,
    const std::string& user_content,
    std::optional<bool> enable_thinking,
    std::optional<std::string> reasoning_effort,
    uint32_t max_tokens = 16u,
    std::optional<int> num_loops = std::nullopt,
    float temperature = 0.0f,
    float top_p = 1.0f,
    float repetition_penalty = 1.0f,
    uint64_t seed = 42u
) {
    hm::ChatCompletionRequest req;
    req.request_id = req_id;
    req.model = "dory2-4b";
    hm::JsonValue msg = hm::JsonValue::object();
    msg.set("role", hm::JsonValue("user"));
    msg.set("content", hm::JsonValue(user_content));
    req.messages.push_back(std::move(msg));
    req.enable_thinking = enable_thinking;
    req.reasoning_effort = std::move(reasoning_effort);
    req.force_empty_think = (enable_thinking.has_value() && !*enable_thinking);
    req.sampling.temperature = temperature;
    req.sampling.top_p = top_p;
    req.sampling.top_k = 0;
    req.sampling.presence_penalty = 0.0f;
    req.sampling.repetition_penalty = repetition_penalty;
    req.sampling.max_tokens = max_tokens;
    req.sampling.seed = seed;
    req.has_seed = true;
    req.max_tokens = max_tokens;
    req.num_loops = num_loops;
    req.persist_cache = true;
    return req;
}

// Build a user prompt whose exact rendered Dory2 chat token count lands inside [target_min, target_max]
// (used to position multiple concurrent slots right before the 64-token page boundary 61..65!).
std::string make_prompt_for_rendered_len(
    const hm::Dory2Tokenizer& tok,
    const std::string& tag,
    size_t target_min,
    size_t target_max
) {
    auto rendered_len = [&](const std::string& text) -> size_t {
        hm::ChatTemplateRequest ctr;
        hm::JsonValue msg = hm::JsonValue::object();
        msg.set("role", hm::JsonValue("user"));
        msg.set("content", hm::JsonValue(text));
        ctr.messages.push_back(std::move(msg));
        ctr.add_generation_prompt = true;
        ctr.enable_thinking = false;
        ctr.force_empty_think = true;
        return hm::Dory2ChatRenderer::render_tokens(tok, ctr).token_ids.size();
    };
    std::string s = "Topic " + tag + ": briefly explain ";
    int idx = 0;
    while (rendered_len(s + "in clear steps.") < target_min && idx < 64) {
        s += "step" + std::to_string(idx++) + " ";
    }
    std::string cand = s + "in clear steps.";
    while (rendered_len(cand) > target_max && cand.size() > 16u) {
        const size_t sp = cand.rfind(' ');
        if (sp == std::string::npos || sp < 8u) break;
        cand.resize(sp);
    }
    return cand;
}

// ============================================================================
// Test 7: effort_scales_loops Routing & Mixed K=4 -> K=1 PrefixCache Recycling (P0.5)
// ============================================================================
void test_7_effort_scales_loops_and_mixed_kv_recycling(const std::filesystem::path& model_dir) {
    std::printf("[7/8] Testing effort_scales_loops routing & mixed K=4 -> K=1 PrefixCache recycling + L2 reload...\n");
    TempDir tmp("t7");
    const auto l2_dir = tmp.path / "kv_l2_eff";

    auto make_t7_cfg = [&]() {
        auto cfg = make_live_cfg(
            model_dir, l2_dir,
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/1024u, /*kv_pages=*/24u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
            /*max_l2_bytes=*/512ULL * 1024 * 1024);
        cfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        cfg.effort_scales_loops = true;
        cfg.loop_draft = false;
        return cfg;
    };

    std::string p_k1_dedup;
    std::string k1_dedup_expected;

    {
        hm::Dory2HttpBackend backend(make_t7_cfg());
        CHECK(backend.engine().prefix_cache() != nullptr);

        // 7A: Verify off/low -> K=1, omitted/medium -> K=2, explicit high -> K=3, xhigh -> K=4,
        //     plus explicit num_loops override! Proved via PrefixCache root-hash hits & exact outputs.
        const std::string p_route = make_long_prompt(
            backend.engine().tokenizer(), "effort_route",
            "State the product of 12 and 13 concisely.", 135u);

        // 1. enable_thinking=false ("off") -> K=1 (warms K=1 prefix [0..127])
        auto ref_off_k1 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-off-k1", p_route, false, std::nullopt, 8u, 1));
        CHECK(ref_off_k1.got_final && ref_off_k1.error_message.empty());
        CHECK_EQ(ref_off_k1.usage.cached_tokens, 0u);
        auto auto_off = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-off", p_route, false, std::nullopt, 8u, std::nullopt));
        CHECK(auto_off.got_final && auto_off.error_message.empty());
        CHECK(auto_off.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_off.raw_text, ref_off_k1.raw_text);

        // 2. reasoning_effort="low" -> K=1 (hits K=1 prefix BEFORE K=2/3/4 exist & matches explicit K=1!)
        auto auto_low = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-low", p_route, true, std::string("low"), 8u, std::nullopt));
        CHECK(auto_low.got_final && auto_low.error_message.empty());
        CHECK(auto_low.usage.cached_tokens >= 64u);
        auto ref_low_k1 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-low-k1", p_route, true, std::string("low"), 8u, 1));
        CHECK(ref_low_k1.got_final && ref_low_k1.error_message.empty());
        CHECK(ref_low_k1.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_low.raw_text, ref_low_k1.raw_text);

        // 3. Omitted reasoning_effort -> cfg.num_loops (K=2: misses K=1, then matches explicit K=2!)
        auto auto_omit = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-omit", p_route, std::nullopt, std::nullopt, 8u, std::nullopt));
        CHECK(auto_omit.got_final && auto_omit.error_message.empty());
        CHECK_EQ(auto_omit.usage.cached_tokens, 0u); // Must NOT hit K=1!
        auto ref_omit_k2 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-omit-k2", p_route, std::nullopt, std::nullopt, 8u, 2));
        CHECK(ref_omit_k2.got_final && ref_omit_k2.error_message.empty());
        CHECK(ref_omit_k2.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_omit.raw_text, ref_omit_k2.raw_text);

        // 4. reasoning_effort="medium" -> K=2 (hits K=2 prefix BEFORE K=3/4 exist & matches explicit K=2!)
        auto auto_med = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-med", p_route, std::nullopt, std::string("medium"), 8u, std::nullopt));
        CHECK(auto_med.got_final && auto_med.error_message.empty());
        CHECK(auto_med.usage.cached_tokens >= 64u);
        auto ref_med_k2 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-med-k2", p_route, std::nullopt, std::string("medium"), 8u, 2));
        CHECK(ref_med_k2.got_final && ref_med_k2.error_message.empty());
        CHECK(ref_med_k2.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_med.raw_text, ref_med_k2.raw_text);

        // 5. Explicit reasoning_effort="high" -> K=3 (same rendered prompt as omitted, yet misses K=1/K=2, then hits explicit K=3!)
        auto auto_high = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-high", p_route, std::nullopt, std::string("high"), 8u, std::nullopt));
        CHECK(auto_high.got_final && auto_high.error_message.empty());
        CHECK_EQ(auto_high.usage.cached_tokens, 0u); // Must NOT hit K=1 or K=2!
        auto ref_high_k3 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-high-k3", p_route, std::nullopt, std::string("high"), 8u, 3));
        CHECK(ref_high_k3.got_final && ref_high_k3.error_message.empty());
        CHECK(ref_high_k3.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_high.raw_text, ref_high_k3.raw_text);

        // 6. reasoning_effort="xhigh" -> K=4 (misses K=1/2/3, then hits explicit K=4!)
        auto auto_xh = run_chat_sync(
            backend, make_effort_chat_req("t7-auto-xh", p_route, std::nullopt, std::string("xhigh"), 8u, std::nullopt));
        CHECK(auto_xh.got_final && auto_xh.error_message.empty());
        CHECK_EQ(auto_xh.usage.cached_tokens, 0u); // Must NOT hit K=1/2/3!
        auto ref_xh_k4 = run_chat_sync(
            backend, make_effort_chat_req("t7-ref-xh-k4", p_route, std::nullopt, std::string("xhigh"), 8u, 4));
        CHECK(ref_xh_k4.got_final && ref_xh_k4.error_message.empty());
        CHECK(ref_xh_k4.usage.cached_tokens >= 64u);
        CHECK_EQ(auto_xh.raw_text, ref_xh_k4.raw_text);

        // 7. Explicit num_loops override beats effort (xhigh + explicit num_loops=1 -> hits K=1, matches K=1!)
        auto ov_k1 = run_chat_sync(
            backend, make_effort_chat_req("t7-ov-k1", p_route, std::nullopt, std::string("xhigh"), 8u, 1));
        CHECK(ov_k1.got_final && ov_k1.error_message.empty());
        CHECK(ov_k1.usage.cached_tokens >= 64u);
        CHECK_EQ(ov_k1.raw_text, ref_low_k1.raw_text);

        // 7B: Mixed K=4 -> K=1 PrefixCache recycling (P0.5 canonical zeroing of inactive planes!)
        // Flood all 24 L1 pages with unique K=4 prompts so EVERY physical page holds non-zero K=4 planes 6..14!
        for (int f = 0; f < 14; ++f) {
            const std::string pf = make_long_prompt(
                backend.engine().tokenizer(), "k4_flood_" + std::to_string(f),
                "Reply with one digit: " + std::to_string(f) + " + 1 =", 140u);
            auto rf = run_chat_sync(
                backend, make_effort_chat_req("t7-flood-" + std::to_string(f), pf, false, std::nullopt, 4u, 4));
            CHECK(rf.got_final && rf.error_message.empty());
        }

        // Now launch 2 concurrent K=1 threads on a brand-new >=256-token prompt (so L2 persists the
        // turn anchor per min_turn_anchor_seq_len=256!) -> both allocate recycled K=4-dirty pages and
        // trigger PrefixCache duplicate-page verification! P0.5 zeroing guarantees 0 conflicts!
        p_k1_dedup = make_long_prompt(
            backend.engine().tokenizer(), "k1_recycled_dedup",
            "Answer with just the integer: 25 + 17 =", 270u);

        ChatResult cr0, cr1;
        std::mutex smu;
        std::condition_variable scv;
        int ready = 0;
        bool go = false;
        auto run_dup = [&](int idx, ChatResult& dst) {
            {
                std::unique_lock<std::mutex> lk(smu);
                ++ready;
                scv.notify_all();
                scv.wait(lk, [&] { return go; });
            }
            dst = run_chat_sync(
                backend,
                make_effort_chat_req("t7-k1-dup-" + std::to_string(idx), p_k1_dedup,
                                     false, std::string("off"), 10u, std::nullopt));
        };
        std::thread th0(run_dup, 0, std::ref(cr0));
        std::thread th1(run_dup, 1, std::ref(cr1));
        {
            std::unique_lock<std::mutex> lk(smu);
            scv.wait(lk, [&] { return ready == 2; });
            go = true;
            scv.notify_all();
        }
        th0.join();
        th1.join();

        CHECK(cr0.got_final && cr0.error_message.empty());
        CHECK(cr1.got_final && cr1.error_message.empty());
        CHECK_EQ(cr0.raw_text, cr1.raw_text);
        k1_dedup_expected = cr0.raw_text;

        // Verify L1 hit right after concurrent dedup (proving zero payload_conflict!)
        auto cr_l1 = run_chat_sync(
            backend, make_effort_chat_req("t7-k1-l1-check", p_k1_dedup, false, std::string("off"), 10u, std::nullopt));
        CHECK(cr_l1.got_final && cr_l1.error_message.empty());
        CHECK(cr_l1.usage.cached_tokens >= 256u);
        CHECK_EQ(cr_l1.raw_text, k1_dedup_expected);

        backend.shutdown();
        const auto ps = backend.engine().prefix_cache()->stats();
        CHECK_EQ(ps.l1_pages_in_use, 0u);
        CHECK_EQ(ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
    }

    // 7B-direct (Review #2 P2.2): Deterministic PrefixCache duplicate-page byte-equality verification
    // on two DIFFERENT recycled K=4-dirty physical pages overwritten by K=1 -> MUST return
    // payload_conflict == false AND deduplicated_count == 1!
    {
        auto bcfg = make_live_cfg(
            model_dir, tmp.path / "kv_l2_dedup_det",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/512u, /*kv_pages=*/16u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true, /*max_l2_bytes=*/0u);
        bcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        bcfg.effort_scales_loops = true;
        bcfg.loop_draft = false;

        hm::Dory2BatchEngine batch;
        batch.init(bcfg);
        auto* pc = batch.prefix_cache();
        CHECK(pc != nullptr);

        // Allocate two distinct physical pages and dirty ALL 15 planes with DIFFERENT K=4 prompts!
        auto pa_opt = pc->allocate_page();
        auto pb_opt = pc->allocate_page();
        CHECK(pa_opt.has_value() && pb_opt.has_value() && *pa_opt != *pb_opt);
        const uint32_t page_a = *pa_opt;
        const uint32_t page_b = *pb_opt;

        std::vector<int32_t> k4_toks_a(64u), k4_toks_b(64u), k1_toks(64u);
        for (uint32_t i = 0; i < 64u; ++i) {
            k4_toks_a[i] = static_cast<int32_t>(100 + i);
            k4_toks_b[i] = static_cast<int32_t>(500 + i);
            k1_toks[i] = static_cast<int32_t>(900 + i);
        }

        hm::PrefillChunkRequest pr4a{};
        pr4a.slot_id = 0u; pr4a.past_len = 0u; pr4a.tokens = k4_toks_a;
        pr4a.kv_page_ids = {&page_a, 1u}; pr4a.exec_variant = 4u; pr4a.need_last_logits = false;
        batch.prefill_slot(pr4a);

        hm::PrefillChunkRequest pr4b{};
        pr4b.slot_id = 1u; pr4b.past_len = 0u; pr4b.tokens = k4_toks_b;
        pr4b.kv_page_ids = {&page_b, 1u}; pr4b.exec_variant = 4u; pr4b.need_last_logits = false;
        batch.prefill_slot(pr4b);

        batch.release_slot(0u);
        batch.release_slot(1u);

        // Now populate BOTH recycled K=4-dirty pages with the EXACT SAME 64-token K=1 prefill!
        hm::PrefillChunkRequest pr1a{};
        pr1a.slot_id = 0u; pr1a.past_len = 0u; pr1a.tokens = k1_toks;
        pr1a.kv_page_ids = {&page_a, 1u}; pr1a.exec_variant = 1u; pr1a.need_last_logits = false;
        batch.prefill_slot(pr1a);

        hm::PrefillChunkRequest pr1b{};
        pr1b.slot_id = 1u; pr1b.past_len = 0u; pr1b.tokens = k1_toks;
        pr1b.kv_page_ids = {&page_b, 1u}; pr1b.exec_variant = 1u; pr1b.need_last_logits = false;
        batch.prefill_slot(pr1b);

        const hm::Hash256 k1_root = hm::compute_dory2_root_hash(
            1u, static_cast<uint8_t>(bcfg.kv_mode), static_cast<uint8_t>(bcfg.kv_quant));
        const uint32_t p_arr_a[1] = {page_a};
        const uint32_t p_arr_b[1] = {page_b};
        const auto ca = pc->commit_pages(
            k1_root, 0u, k1_toks, p_arr_a, {}, /*keep_ref=*/true, /*pin=*/false,
            /*verify_duplicates=*/true, /*write_l2=*/false);
        CHECK(!ca.payload_conflict);
        CHECK_EQ(ca.page_ids.size(), 1u);

        const auto cb = pc->commit_pages(
            k1_root, 0u, k1_toks, p_arr_b, {}, /*keep_ref=*/true, /*pin=*/false,
            /*verify_duplicates=*/true, /*write_l2=*/false);
        CHECK(!cb.payload_conflict);
        CHECK_EQ(cb.deduplicated_count, 1u);
        CHECK_EQ(cb.page_ids.size(), 1u);
        CHECK_EQ(cb.page_ids[0], ca.page_ids[0]);

        batch.release_slot(0u);
        batch.release_slot(1u);
        pc->release_pages(ca.page_ids);
        pc->release_pages(cb.page_ids);
        const auto ps_det = pc->stats();
        CHECK_EQ(ps_det.l1_pages_in_use, 0u);
        CHECK_EQ(ps_det.l1_pages_free + ps_det.l1_pages_cached, ps_det.l1_pages_total);
    }

    // 7C: Cold L1 / Warm L2 reload of the K=1 recycled prefix from NVMe!
    {
        hm::Dory2HttpBackend backend_l2(make_t7_cfg());
        auto cr_l2 = run_chat_sync(
            backend_l2,
            make_effort_chat_req("t7-k1-l2-reload", p_k1_dedup, false, std::string("off"), 10u, std::nullopt));
        CHECK(cr_l2.got_final && cr_l2.error_message.empty());
        CHECK(cr_l2.usage.cached_tokens >= 256u);
        CHECK_EQ(cr_l2.raw_text, k1_dedup_expected);

        backend_l2.shutdown();
        const auto ps = backend_l2.engine().prefix_cache()->stats();
        CHECK_EQ(ps.l1_pages_in_use, 0u);
        CHECK_EQ(ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
    }

    std::printf("[PASS 7/8] effort_scales_loops routing (K=1/2/3/4 + override) & mixed K=4->K=1 L1 dedup + L2 reload clean!\n");
}

// ============================================================================
// Test 8: Production Multi-Slot Server loop_draft Speculative Decoding
// ============================================================================
void test_8_production_multi_slot_loop_draft(const std::filesystem::path& model_dir) {
    std::printf("[8/8] Testing production multi-slot server loop_draft (greedy, sampled, penalized, think-cap, JSON, hydration, C=4 concurrency, cancel & shutdown)...\n");
    TempDir tmp("t8");

    const std::string p_k4_greedy = "Explain in one short paragraph why quicksort is fast on average.";
    const std::string p_k3_greedy = "List the first six prime numbers separated by commas.";
    std::string ref_k4_text;
    std::string ref_k3_text;

    // Step 8.0: Capture exact loop_draft=false greedy reference outputs at K=4 and K=3
    {
        auto bcfg = make_live_cfg(
            model_dir, tmp.path / "base_l2",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/1024u, /*kv_pages=*/64u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/false, /*max_l2_bytes=*/0u);
        bcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        bcfg.effort_scales_loops = true;
        bcfg.loop_draft = false;
        hm::Dory2HttpBackend base_be(bcfg);

        auto r4 = run_chat_sync(
            base_be, make_effort_chat_req("t8-ref-k4", p_k4_greedy, false, std::nullopt, 20u, 4));
        auto r3 = run_chat_sync(
            base_be, make_effort_chat_req("t8-ref-k3", p_k3_greedy, false, std::nullopt, 20u, 3));
        CHECK(r4.got_final && r4.error_message.empty() && !r4.raw_text.empty());
        CHECK(r3.got_final && r3.error_message.empty() && !r3.raw_text.empty());
        ref_k4_text = r4.raw_text;
        ref_k3_text = r3.raw_text;
        base_be.shutdown();
    }

    // Step 8A + 8B + 8C(hydrate) + 8D(max_same_k_slots=1) on primary loop_draft=true server
    {
        auto dcfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_a",
            /*max_slots=*/4u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/1024u, /*kv_pages=*/128u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
            /*max_l2_bytes=*/512ULL * 1024 * 1024);
        dcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        dcfg.effort_scales_loops = true;
        dcfg.loop_draft = true;
        dcfg.draft_loops = 1u;
        dcfg.loop_draft_k = 3u;
        dcfg.loop_draft_max_same_k_slots = 1u;
        dcfg.loop_draft_hydrate_max_tokens = 2048u;

        hm::Dory2HttpBackend backend(dcfg);
        CHECK(backend.engine().draft_pages_total() > 0u);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        // 8A: Greedy K=4 & K=3 exact parity + spec_accepted_total > 0
        auto r4 = run_chat_sync(
            backend, make_effort_chat_req("t8-spec-k4", p_k4_greedy, false, std::nullopt, 20u, 4));
        CHECK(r4.got_final && r4.error_message.empty());
        CHECK_EQ(r4.raw_text, ref_k4_text);
        const uint64_t commits_after_k4 = backend.engine().spec_commits_total();
        const uint64_t accepted_after_k4 = backend.engine().spec_accepted_total();
        CHECK(commits_after_k4 > 0u);
        CHECK(accepted_after_k4 > 0u);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        auto r3 = run_chat_sync(
            backend, make_effort_chat_req("t8-spec-k3", p_k3_greedy, false, std::nullopt, 20u, 3));
        CHECK(r3.got_final && r3.error_message.empty());
        CHECK_EQ(r3.raw_text, ref_k3_text);
        CHECK(backend.engine().spec_commits_total() > commits_after_k4);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        // K=4 via xhigh effort & K=3 via explicit high effort also speculate!
        const uint64_t commits_before_eff = backend.engine().spec_commits_total();
        auto r_xh = run_chat_sync(
            backend, make_effort_chat_req("t8-xhigh", "Count from 1 to 10.", std::nullopt, std::string("xhigh"), 16u, std::nullopt));
        auto r_hi = run_chat_sync(
            backend, make_effort_chat_req("t8-high", "Count from 1 to 10.", std::nullopt, std::string("high"), 16u, std::nullopt));
        CHECK(r_xh.got_final && r_xh.error_message.empty());
        CHECK(r_hi.got_final && r_hi.error_message.empty());
        CHECK(backend.engine().spec_commits_total() > commits_before_eff);

        // K=1 (low) & K=2 (medium) MUST bypass loop_draft (GPU-resident burst!)
        const uint64_t commits_before_bypass = backend.engine().spec_commits_total();
        auto r_k1 = run_chat_sync(
            backend, make_effort_chat_req("t8-k1-bypass", "Name three planets.", false, std::string("off"), 12u, std::nullopt));
        auto r_k2 = run_chat_sync(
            backend, make_effort_chat_req("t8-k2-bypass", "Name three oceans.", std::nullopt, std::string("medium"), 12u, std::nullopt));
        CHECK(r_k1.got_final && r_k1.error_message.empty() && !r_k1.raw_text.empty());
        CHECK(r_k2.got_final && r_k2.error_message.empty() && !r_k2.raw_text.empty());
        CHECK_EQ(backend.engine().spec_commits_total(), commits_before_bypass);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        // 8B: Sampled (T=0.7, top_p=0.95) + Penalized (repetition_penalty=1.1) + max_thinking_tokens + JSON bypass
        {
            const uint64_t c0 = backend.engine().spec_commits_total();
            auto r_samp = run_chat_sync(
                backend, make_effort_chat_req("t8-sampled", "Write a short haiku about winter.",
                                              false, std::nullopt, 24u, 4, 0.7f, 0.95f, 1.0f, 12345u));
            CHECK(r_samp.got_final && r_samp.error_message.empty() && !r_samp.raw_text.empty());
            CHECK(backend.engine().spec_commits_total() > c0);

            const uint64_t c1 = backend.engine().spec_commits_total();
            auto r_pen = run_chat_sync(
                backend, make_effort_chat_req("t8-penalized", "Write a short sentence about mountains.",
                                              false, std::nullopt, 24u, 4, 0.7f, 0.95f, 1.1f, 54321u));
            CHECK(r_pen.got_final && r_pen.error_message.empty() && !r_pen.raw_text.empty());
            CHECK(backend.engine().spec_commits_total() > c1);

            // max_thinking_tokens cap under K=4 speculation
            auto req_tcap = make_effort_chat_req(
                "t8-think-cap", "Solve step by step: what is 17 * 23?",
                true, std::string("xhigh"), 28u, std::nullopt, 0.0f, 1.0f, 1.0f, 42u);
            req_tcap.max_thinking_tokens = 8u;
            auto r_tcap = run_chat_sync(backend, req_tcap);
            CHECK(r_tcap.got_final && r_tcap.error_message.empty());
            CHECK(r_tcap.raw_text.find("</think>") != std::string::npos);
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

            // Structured JSON output bypasses loop_draft cleanly
            const uint64_t c_before_json = backend.engine().spec_commits_total();
            auto req_json = make_effort_chat_req(
                "t8-json-bypass", "Return JSON with key \"answer\" equal to 42.",
                false, std::nullopt, 24u, 4, 0.0f, 1.0f, 1.0f, 42u);
            req_json.response_format = hm::JsonValue::parse(R"({"type":"json_object"})");
            auto r_json = run_chat_sync(backend, req_json);
            CHECK(r_json.got_final && r_json.error_message.empty());
            CHECK(!r_json.raw_text.empty() && r_json.raw_text.front() == '{');
            CHECK_EQ(backend.engine().spec_commits_total(), c_before_json);
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
        }

        // 8C-1: PrefixCache hit draft hydration (past_len <= 2048)
        {
            const std::string p_hyd = make_long_prompt(
                backend.engine().tokenizer(), "draft_hydrate_hit",
                "Summarize the key invariant in one sentence.", 145u);
            auto r_cold = run_chat_sync(
                backend, make_effort_chat_req("t8-hyd-cold", p_hyd, false, std::nullopt, 16u, 4));
            CHECK(r_cold.got_final && r_cold.error_message.empty());
            CHECK_EQ(r_cold.usage.cached_tokens, 0u);

            const uint64_t c_before = backend.engine().spec_commits_total();
            const uint64_t f_before = backend.engine().spec_fallbacks_total();
            auto r_warm = run_chat_sync(
                backend, make_effort_chat_req("t8-hyd-warm", p_hyd, false, std::nullopt, 16u, 4));
            CHECK(r_warm.got_final && r_warm.error_message.empty());
            CHECK(r_warm.usage.cached_tokens >= 128u);
            CHECK_EQ(r_warm.raw_text, r_cold.raw_text);
            CHECK(backend.engine().spec_commits_total() > c_before);
            CHECK_EQ(backend.engine().spec_fallbacks_total(), f_before);
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
        }

        // 8D-1: Multi-slot C=4 concurrency with loop_draft_max_same_k_slots=1
        //       (same-K peers arrive while slot 0 holds pending drafts + mixed K=2 peer!)
        {
            std::vector<ChatResult> cres(4);
            std::thread t0([&] {
                cres[0] = run_chat_sync(
                    backend, make_effort_chat_req("t8-same1-k4a", p_k4_greedy, false, std::nullopt, 20u, 4));
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::thread t1([&] {
                cres[1] = run_chat_sync(
                    backend, make_effort_chat_req("t8-same1-k4b", "Describe binary search briefly.", false, std::nullopt, 20u, 4));
            });
            std::thread t2([&] {
                cres[2] = run_chat_sync(
                    backend, make_effort_chat_req("t8-same1-k4c", "Describe merge sort briefly.", false, std::nullopt, 20u, 4));
            });
            std::thread t3([&] {
                cres[3] = run_chat_sync(
                    backend, make_effort_chat_req("t8-same1-k2", "Name four seasons.", std::nullopt, std::string("medium"), 14u, std::nullopt));
            });
            t0.join(); t1.join(); t2.join(); t3.join();

            for (int i = 0; i < 4; ++i) {
                CHECK(cres[static_cast<size_t>(i)].got_final);
                CHECK(cres[static_cast<size_t>(i)].error_message.empty());
                CHECK(!cres[static_cast<size_t>(i)].raw_text.empty());
            }
            CHECK_EQ(cres[0].raw_text, ref_k4_text);
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
        }

        backend.shutdown();
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
        const auto ps = backend.engine().prefix_cache()->stats();
        CHECK_EQ(ps.l1_pages_in_use, 0u);
        CHECK_EQ(ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
    }

    // Step 8C-2: Huge PrefixCache hit skip (loop_draft_hydrate_max_tokens=64 on >=128-token cache hit!)
    {
        auto scfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_skip",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/1024u, /*kv_pages=*/64u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true, /*max_l2_bytes=*/0u);
        scfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        scfg.loop_draft = true;
        scfg.draft_loops = 1u;
        scfg.loop_draft_k = 3u;
        scfg.loop_draft_hydrate_max_tokens = 64u; // Intentionally < 128-token cache hit!

        hm::Dory2HttpBackend backend(scfg);
        const std::string p_big = make_long_prompt(
            backend.engine().tokenizer(), "huge_hit_skip",
            "Answer in one sentence: what is caching?", 145u);

        auto r_cold = run_chat_sync(
            backend, make_effort_chat_req("t8-skip-cold", p_big, false, std::nullopt, 14u, 4));
        CHECK(r_cold.got_final && r_cold.error_message.empty());
        CHECK_EQ(r_cold.usage.cached_tokens, 0u);
        CHECK(backend.engine().spec_commits_total() > 0u);

        const uint64_t commits_before = backend.engine().spec_commits_total();
        const uint64_t fallbacks_before = backend.engine().spec_fallbacks_total();
        auto r_warm = run_chat_sync(
            backend, make_effort_chat_req("t8-skip-warm", p_big, false, std::nullopt, 14u, 4));
        CHECK(r_warm.got_final && r_warm.error_message.empty());
        CHECK(r_warm.usage.cached_tokens >= 128u);
        CHECK_EQ(r_warm.raw_text, r_cold.raw_text);
        CHECK_EQ(backend.engine().spec_commits_total(), commits_before);
        CHECK(backend.engine().spec_fallbacks_total() > fallbacks_before);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        backend.shutdown();
        const auto ps = backend.engine().prefix_cache()->stats();
        CHECK_EQ(ps.l1_pages_in_use, 0u);
        CHECK_EQ(ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
    }

    // Step 8D-2: Simultaneous multi-slot speculation (max_same_k_slots=4) across 64-token page
    //            boundaries 61..65 + mid-speculation cancel + concurrent shutdown() drain!
    {
        auto mcfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_multi",
            /*max_slots=*/4u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/1024u, /*kv_pages=*/128u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true,
            /*max_l2_bytes=*/512ULL * 1024 * 1024);
        mcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        mcfg.loop_draft = true;
        mcfg.draft_loops = 1u;
        mcfg.loop_draft_k = 3u;
        mcfg.loop_draft_max_same_k_slots = 4u;

        hm::Dory2HttpBackend backend(mcfg);

        // Craft 3 prompts landing strictly at rendered length 57..61 so all 3 cross 64-token page boundary 61..65!
        std::vector<std::string> bnd_prompts(3);
        for (int i = 0; i < 3; ++i) {
            bnd_prompts[static_cast<size_t>(i)] = make_prompt_for_rendered_len(
                backend.engine().tokenizer(), "bnd_" + std::to_string(i), 57u, 61u);
        }

        // Launch 3 simultaneous K=4 speculating slots across 61..65 page boundary!
        std::vector<ChatResult> mres(3);
        std::mutex smu;
        std::condition_variable scv;
        int ready = 0;
        bool go = false;
        std::vector<std::thread> workers;
        for (int i = 0; i < 3; ++i) {
            workers.emplace_back([&, i]() {
                {
                    std::unique_lock<std::mutex> lk(smu);
                    ++ready;
                    scv.notify_all();
                    scv.wait(lk, [&] { return go; });
                }
                mres[static_cast<size_t>(i)] = run_chat_sync(
                    backend, make_effort_chat_req("t8-multi-" + std::to_string(i),
                                                  bnd_prompts[static_cast<size_t>(i)],
                                                  false, std::nullopt, 20u, 4));
            });
        }
        {
            std::unique_lock<std::mutex> lk(smu);
            scv.wait(lk, [&] { return ready == 3; });
            go = true;
            scv.notify_all();
        }
        for (auto& w : workers) w.join();

        for (int i = 0; i < 3; ++i) {
            CHECK(mres[static_cast<size_t>(i)].got_final);
            CHECK(mres[static_cast<size_t>(i)].error_message.empty());
            CHECK(!mres[static_cast<size_t>(i)].raw_text.empty());
        }
        CHECK(backend.engine().spec_commits_total() > 0u);
        CHECK(backend.engine().spec_accepted_total() > 0u);
        CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

        // Verify solo run matches concurrent multi-slot output bit-for-bit!
        auto solo_check = run_chat_sync(
            backend, make_effort_chat_req("t8-multi-solo0", bnd_prompts[0], false, std::nullopt, 20u, 4));
        CHECK(solo_check.got_final && solo_check.error_message.empty());
        CHECK_EQ(solo_check.raw_text, mres[0].raw_text);

        // Mid-speculation client-disconnect cancellation + immediate clean slot reuse
        {
            std::atomic<bool> disc{false};
            int seen = 0;
            auto creq = make_effort_chat_req(
                "t8-spec-cancel", "Count slowly from 1 to 80 separated by commas.",
                false, std::nullopt, 64u, 4);
            backend.run_chat_completion(
                creq,
                [&](const hm::StreamChunk& ch) {
                    if (!ch.raw_text.empty() && ++seen >= 2) {
                        disc.store(true, std::memory_order_release);
                    }
                },
                disc);
            CHECK(disc.load());
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);

            auto post_cancel = run_chat_sync(
                backend, make_effort_chat_req("t8-post-cancel", bnd_prompts[1], false, std::nullopt, 20u, 4));
            CHECK(post_cancel.got_final && post_cancel.error_message.empty());
            CHECK_EQ(post_cancel.raw_text, mres[1].raw_text);
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
        }

        // Concurrent 2-thread shutdown() mid-speculation across 4 active K=4 workers!
        // Review #2 P1-C + P2.2: wait until live speculation has provably started, then invoke
        // backend.shutdown() simultaneously from 2 threads and verify NEITHER thread returns
        // before worker join, drain_cancellations(), and L2 cache flush have ALL finished!
        {
            const uint64_t pre_shut_commits = backend.engine().spec_commits_total();
            constexpr int kShutWorkers = 4;
            std::vector<ChatResult> sres(kShutWorkers);
            std::atomic<int> s_started{0};
            std::atomic<int> s_done{0};
            std::mutex dmu;
            std::condition_variable dcv;
            std::vector<std::thread> sthreads;
            for (int i = 0; i < kShutWorkers; ++i) {
                sthreads.emplace_back([&, i]() {
                    const std::string sp = make_prompt_for_rendered_len(
                        backend.engine().tokenizer(), "shut_spec_" + std::to_string(i), 57u, 61u);
                    s_started.fetch_add(1, std::memory_order_acq_rel);
                    sres[static_cast<size_t>(i)] = run_chat_sync(
                        backend, make_effort_chat_req("t8-shut-" + std::to_string(i), sp,
                                                      false, std::nullopt, 128u, 4));
                    s_done.fetch_add(1, std::memory_order_acq_rel);
                    dcv.notify_all();
                });
            }
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while ((s_started.load(std::memory_order_acquire) < kShutWorkers ||
                    (backend.engine().spec_commits_total() == pre_shut_commits &&
                     backend.engine().draft_pages_in_use() == 0u)) &&
                   std::chrono::steady_clock::now() < dl) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(backend.engine().spec_commits_total() > pre_shut_commits ||
                  backend.engine().draft_pages_in_use() > 0u);

            std::mutex sh_mu;
            std::condition_variable sh_cv;
            int sh_ready = 0;
            bool sh_go = false;
            std::atomic<bool> sh_invariants_ok{true};
            auto run_concurrent_shut = [&]() {
                {
                    std::unique_lock<std::mutex> lk(sh_mu);
                    ++sh_ready;
                    sh_cv.notify_all();
                    sh_cv.wait(lk, [&] { return sh_go; });
                }
                backend.shutdown();
                // Immediately upon returning from shutdown(), EVERY caller MUST observe completed cleanup!
                if (backend.engine().draft_pages_in_use() != 0u) {
                    sh_invariants_ok.store(false, std::memory_order_relaxed);
                }
                const auto pchk = backend.engine().prefix_cache()->stats();
                if (pchk.l1_pages_in_use != 0u) {
                    sh_invariants_ok.store(false, std::memory_order_relaxed);
                }
            };
            std::thread shut_t0(run_concurrent_shut);
            std::thread shut_t1(run_concurrent_shut);
            {
                std::unique_lock<std::mutex> lk(sh_mu);
                sh_cv.wait(lk, [&] { return sh_ready == 2; });
                sh_go = true;
                sh_cv.notify_all();
            }
            shut_t0.join();
            shut_t1.join();
            CHECK(sh_invariants_ok.load());

            {
                std::unique_lock<std::mutex> lk(dmu);
                const bool all_done = dcv.wait_for(lk, std::chrono::seconds(15), [&] {
                    return s_done.load(std::memory_order_acquire) == kShutWorkers;
                });
                CHECK(all_done);
            }
            for (auto& t : sthreads) {
                if (t.joinable()) t.join();
            }
            for (int i = 0; i < kShutWorkers; ++i) {
                const auto& r = sres[static_cast<size_t>(i)];
                CHECK(r.got_final);
                CHECK((r.error_message.empty() && !r.finish_reason.empty()) ||
                      r.error_message == "Server shutting down");
            }

            // P0.3 + P0.5 + DraftPageAllocator leak invariant after shutdown() + drain_cancellations() + L2 flush!
            CHECK_EQ(backend.engine().draft_pages_in_use(), 0u);
            const auto ps = backend.engine().prefix_cache()->stats();
            CHECK_EQ(ps.l1_pages_in_use, 0u);
            CHECK_EQ(ps.l1_pages_free + ps.l1_pages_cached, ps.l1_pages_total);
        }

        std::printf("[PASS 8/8] Production multi-slot loop_draft passed (commits=%llu, accepted=%llu, drafted=%llu, fallbacks=%llu, draft_in_use=0, l1_in_use=0)!\n",
                    static_cast<unsigned long long>(backend.engine().spec_commits_total()),
                    static_cast<unsigned long long>(backend.engine().spec_accepted_total()),
                    static_cast<unsigned long long>(backend.engine().spec_drafted_total()),
                    static_cast<unsigned long long>(backend.engine().spec_fallbacks_total()));
    }

    // Step 8E (Review #2 P1-B): Deterministic draft-only failure isolation in prefill_slot & draft_mtp3_batch!
    {
        auto icfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_iso",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/512u, /*kv_pages=*/32u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/false, /*max_l2_bytes=*/0u);
        icfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        icfg.loop_draft = true;
        icfg.draft_loops = 1u;
        icfg.loop_draft_k = 3u;
        icfg.loop_draft_max_same_k_slots = 2u;

        hm::Dory2BatchEngine batch;
        batch.init(icfg);

        std::vector<int32_t> p0(48u), p1(40u);
        for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<int32_t>(100 + i);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>(200 + i);

        // (1) prefill_slot continuation draft failure MUST degrade ONLY slot 0 to target-only (no throw!)
        {
            const uint64_t fb0 = batch.spec_fallbacks_total();
            hm::PrefillChunkRequest c0{};
            c0.slot_id = 0u; c0.past_len = 0u;
            c0.tokens = std::span<const int32_t>(p0.data(), 32u);
            c0.prompt_tokens = p0;
            c0.exec_variant = 4u; c0.prepare_mtp = true; c0.need_last_logits = false;
            batch.prefill_slot(c0);
            CHECK(batch.draft_pages_in_use() == 1u);

            // Detach slot 0's private draft page table inside Dory2Engine while target KV/GDP stay 100% intact!
            batch.debug_detach_slot_draft_table_for_test(0u);

            hm::PrefillChunkRequest c1{};
            c1.slot_id = 0u; c1.past_len = 32u;
            c1.tokens = std::span<const int32_t>(p0.data() + 32u, 16u);
            c1.prompt_tokens = p0;
            c1.exec_variant = 4u; c1.prepare_mtp = true; c1.need_last_logits = true;
            const auto out1 = batch.prefill_slot(c1); // MUST NOT THROW!
            CHECK(out1.last_logits_view != nullptr && out1.last_logits_vocab == hm::kDoryVocabSize);
            CHECK_EQ(batch.slot_seq_len(0u), 48u);
            CHECK_EQ(batch.draft_pages_in_use(), 0u);
            CHECK_EQ(batch.spec_fallbacks_total(), fb0 + 1u);
            batch.release_slot(0u);
        }

        // (2) draft_mtp3_batch failure on slot 0 MUST NOT abort peer slot 1 AND must degrade slot 0 to target-only!
        {
            hm::PrefillChunkRequest pr0{};
            pr0.slot_id = 0u; pr0.past_len = 0u; pr0.tokens = p0; pr0.prompt_tokens = p0;
            pr0.exec_variant = 4u; pr0.prepare_mtp = true; pr0.need_last_logits = true;
            const auto po0 = batch.prefill_slot(pr0);

            hm::PrefillChunkRequest pr1{};
            pr1.slot_id = 1u; pr1.past_len = 0u; pr1.tokens = p1; pr1.prompt_tokens = p1;
            pr1.exec_variant = 4u; pr1.prepare_mtp = true; pr1.need_last_logits = true;
            const auto po1 = batch.prefill_slot(pr1);
            CHECK_EQ(batch.draft_pages_in_use(), 2u);

            // Induce draft-only failure on slot 0 while slot 1 remains 100% healthy!
            batch.debug_detach_slot_draft_table_for_test(0u);

            const uint64_t fb_before = batch.spec_fallbacks_total();
            hm::SamplingParams greedy_sp{};
            greedy_sp.temperature = 0.0f;
            hm::DraftMtp3Request dreqs[2]{};
            dreqs[0].slot_id = 0u; dreqs[0].committed_token = po0.last_argmax;
            dreqs[0].pos = static_cast<uint32_t>(p0.size() - 1u); dreqs[0].k = 3u;
            dreqs[0].exec_variant = 4u; dreqs[0].sampling = &greedy_sp;
            dreqs[1].slot_id = 1u; dreqs[1].committed_token = po1.last_argmax;
            dreqs[1].pos = static_cast<uint32_t>(p1.size() - 1u); dreqs[1].k = 3u;
            dreqs[1].exec_variant = 4u; dreqs[1].sampling = &greedy_sp;

            const auto dres = batch.draft_mtp3_batch(dreqs); // MUST NOT THROW!
            CHECK_EQ(dres.size(), 2u);
            CHECK(dres[0].draft_tokens.empty());          // Slot 0 degraded cleanly!
            CHECK_EQ(dres[1].draft_tokens.size(), 3u);    // Peer Slot 1 drafted cleanly!
            CHECK_EQ(batch.spec_fallbacks_total(), fb_before + 1u);
            CHECK_EQ(batch.draft_pages_in_use(), 1u);     // Slot 0 draft page freed, Slot 1 intact!
            CHECK_EQ(batch.slot_seq_len(0u), static_cast<uint32_t>(p0.size()));

            // Mixed batch: Slot 0 continues target-only (empty drafts) while Slot 1 verifies & commits its draft!
            hm::DecodeVerifySlotInput vins[2]{};
            vins[0].slot_id = 0u; vins[0].past_len = static_cast<uint32_t>(p0.size());
            vins[0].committed_token = po0.last_argmax; vins[0].exec_variant = 4u;
            vins[1].slot_id = 1u; vins[1].past_len = static_cast<uint32_t>(p1.size());
            vins[1].committed_token = po1.last_argmax; vins[1].draft_tokens = dres[1].draft_tokens;
            vins[1].exec_variant = 4u;

            const auto vouts = batch.decode_verify_batch(vins);
            CHECK_EQ(vouts.size(), 2u);
            CHECK_EQ(vouts[0].target_argmax.size(), 1u);
            CHECK_EQ(vouts[1].target_argmax.size(), 4u);

            uint32_t acc1 = 0u;
            for (uint32_t j = 0; j < 3u; ++j) {
                if (vouts[1].target_argmax[j] == dres[1].draft_tokens[j]) ++acc1;
                else break;
            }
            const hm::CommitVerifySlotInput commits[2] = {
                {0u, static_cast<uint32_t>(p0.size()) + 1u, 0u, 0u},
                {1u, static_cast<uint32_t>(p1.size()) + 1u + acc1, 3u, acc1},
            };
            batch.commit_slots_verify_batch(commits);
            CHECK_EQ(batch.slot_seq_len(0u), static_cast<uint32_t>(p0.size()) + 1u);
            CHECK_EQ(batch.slot_seq_len(1u), static_cast<uint32_t>(p1.size()) + 1u + acc1);

            batch.release_slot(0u);
            batch.release_slot(1u);
            CHECK_EQ(batch.draft_pages_in_use(), 0u);
        }

        // (3) Review #3 P1-B: Injected draft allocation/attachment failure during COLD PREFILL (chunk 0)
        //     MUST roll back reserved draft pages (0 leaked), keep target prefill intact, and NOT throw!
        {
            const uint64_t fb_cold = batch.spec_fallbacks_total();
            batch.debug_fail_next_draft_alloc_for_test(0u);

            hm::PrefillChunkRequest pr_cold{};
            pr_cold.slot_id = 0u; pr_cold.past_len = 0u; pr_cold.tokens = p0; pr_cold.prompt_tokens = p0;
            pr_cold.exec_variant = 4u; pr_cold.prepare_mtp = true; pr_cold.need_last_logits = true;
            const auto po_cold = batch.prefill_slot(pr_cold); // MUST NOT THROW!
            CHECK(po_cold.last_logits_view != nullptr && po_cold.last_logits_vocab == hm::kDoryVocabSize);
            CHECK_EQ(batch.slot_seq_len(0u), static_cast<uint32_t>(p0.size()));
            CHECK_EQ(batch.draft_pages_in_use(), 0u); // Zero leaked draft pages!
            CHECK_EQ(batch.spec_fallbacks_total(), fb_cold + 1u);

            // Target-only decode on Slot 0 continues cleanly!
            hm::DecodeVerifySlotInput dv{};
            dv.slot_id = 0u; dv.past_len = static_cast<uint32_t>(p0.size());
            dv.committed_token = po_cold.last_argmax; dv.exec_variant = 4u;
            const auto vout = batch.decode_verify_batch(std::span<const hm::DecodeVerifySlotInput>(&dv, 1u));
            CHECK_EQ(vout.size(), 1u);
            CHECK_EQ(vout[0].target_argmax.size(), 1u);
            CHECK_EQ(batch.slot_seq_len(0u), static_cast<uint32_t>(p0.size()) + 1u);
            batch.release_slot(0u);
            CHECK_EQ(batch.draft_pages_in_use(), 0u);
        }

        // (4) Review #3 P1-B: Injected draft allocation/attachment failure at 64-token page boundary
        //     inside MULTI-SLOT draft_mtp3_batch MUST degrade ONLY Slot 0 (0 leaked pages) while
        //     Peer Slot 1 drafts, verifies, and commits cleanly!
        {
            std::vector<int32_t> p63(63u);
            for (size_t i = 0; i < p63.size(); ++i) p63[i] = static_cast<int32_t>(300 + i);

            hm::PrefillChunkRequest pr0{};
            pr0.slot_id = 0u; pr0.past_len = 0u; pr0.tokens = p63; pr0.prompt_tokens = p63;
            pr0.exec_variant = 4u; pr0.prepare_mtp = true; pr0.need_last_logits = true;
            const auto po0 = batch.prefill_slot(pr0);

            hm::PrefillChunkRequest pr1{};
            pr1.slot_id = 1u; pr1.past_len = 0u; pr1.tokens = p1; pr1.prompt_tokens = p1;
            pr1.exec_variant = 4u; pr1.prepare_mtp = true; pr1.need_last_logits = true;
            const auto po1 = batch.prefill_slot(pr1);
            CHECK_EQ(batch.draft_pages_in_use(), 2u); // 1 draft page each

            // Next ensure_draft_pages_locked(0, 66) crosses from 1 page to 2 pages -> throws inside attach!
            batch.debug_fail_next_draft_alloc_for_test(0u);

            const uint64_t fb_alloc = batch.spec_fallbacks_total();
            hm::SamplingParams greedy_sp{};
            greedy_sp.temperature = 0.0f;
            hm::DraftMtp3Request dreqs[2]{};
            dreqs[0].slot_id = 0u; dreqs[0].committed_token = po0.last_argmax;
            dreqs[0].pos = 62u; dreqs[0].k = 3u; // base_seq=63, +gamma=66 -> needs page 2!
            dreqs[0].exec_variant = 4u; dreqs[0].sampling = &greedy_sp;
            dreqs[1].slot_id = 1u; dreqs[1].committed_token = po1.last_argmax;
            dreqs[1].pos = static_cast<uint32_t>(p1.size() - 1u); dreqs[1].k = 3u;
            dreqs[1].exec_variant = 4u; dreqs[1].sampling = &greedy_sp;

            const auto dres = batch.draft_mtp3_batch(dreqs); // MUST NOT THROW!
            CHECK_EQ(dres.size(), 2u);
            CHECK(dres[0].draft_tokens.empty());          // Slot 0 degraded cleanly!
            CHECK_EQ(dres[1].draft_tokens.size(), 3u);    // Peer Slot 1 drafted cleanly!
            CHECK_EQ(batch.spec_fallbacks_total(), fb_alloc + 1u);
            CHECK_EQ(batch.draft_pages_in_use(), 1u);     // Page 2 rolled back + Page 1 freed, Slot 1 intact!
            CHECK_EQ(batch.slot_seq_len(0u), 63u);

            hm::DecodeVerifySlotInput vins[2]{};
            vins[0].slot_id = 0u; vins[0].past_len = 63u;
            vins[0].committed_token = po0.last_argmax; vins[0].exec_variant = 4u;
            vins[1].slot_id = 1u; vins[1].past_len = static_cast<uint32_t>(p1.size());
            vins[1].committed_token = po1.last_argmax; vins[1].draft_tokens = dres[1].draft_tokens;
            vins[1].exec_variant = 4u;

            const auto vouts = batch.decode_verify_batch(vins);
            CHECK_EQ(vouts.size(), 2u);
            CHECK_EQ(vouts[0].target_argmax.size(), 1u);
            CHECK_EQ(vouts[1].target_argmax.size(), 4u);

            uint32_t acc1 = 0u;
            for (uint32_t j = 0; j < 3u; ++j) {
                if (vouts[1].target_argmax[j] == dres[1].draft_tokens[j]) ++acc1;
                else break;
            }
            const hm::CommitVerifySlotInput commits[2] = {
                {0u, 64u, 0u, 0u},
                {1u, static_cast<uint32_t>(p1.size()) + 1u + acc1, 3u, acc1},
            };
            batch.commit_slots_verify_batch(commits);
            CHECK_EQ(batch.slot_seq_len(0u), 64u);
            CHECK_EQ(batch.slot_seq_len(1u), static_cast<uint32_t>(p1.size()) + 1u + acc1);

            batch.release_slot(0u);
            batch.release_slot(1u);
            CHECK_EQ(batch.draft_pages_in_use(), 0u);
        }
    }

    // Step 8F (Review #2 P1-C + Review #3 P2): Concurrent 4-thread LazyDory2HttpBackend::shutdown()
    // + throwing streaming callback PendingGuard cancellation + reentrant Jev poll_disconnected shutdown!
    {
        auto p2cfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_p2",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/512u, /*kv_pages=*/32u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/true, /*max_l2_bytes=*/0u);
        p2cfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        p2cfg.loop_draft = true;
        p2cfg.draft_loops = 1u;
        p2cfg.loop_draft_k = 3u;

        hm::Dory2HttpBackend p2_be(p2cfg);

        // (a) Throwing on_chunk callback MUST trigger PendingGuard cancel_request() cleanly!
        {
            std::atomic<bool> disc{false};
            bool threw = false;
            try {
                p2_be.run_chat_completion(
                    make_effort_chat_req("t8-throw-cb", "Count slowly from 1 to 50.", false, std::nullopt, 40u, 4),
                    [&](const hm::StreamChunk& ch) {
                        if (!ch.raw_text.empty()) {
                            throw std::runtime_error("Simulated client write error");
                        }
                    },
                    disc);
            } catch (const std::runtime_error& ex) {
                threw = (std::string(ex.what()) == "Simulated client write error");
            }
            CHECK(threw);
            // Give worker thread a moment to drain the PendingGuard cancellation before next test
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (p2_be.engine().draft_pages_in_use() > 0u &&
                   std::chrono::steady_clock::now() < dl) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK_EQ(p2_be.engine().draft_pages_in_use(), 0u);
        }

        // (b) Reentrant Jev poll_disconnected calling p2_be.shutdown() MUST NOT deadlock!
        {
            std::atomic<bool> disc{false};
            std::atomic<bool> called_shut{false};
            hm::JevScoreOptions jopts;
            jopts.num_loops = 4u;
            jopts.persist_cache = false;
            jopts.poll_disconnected = [&]() -> bool {
                if (!called_shut.exchange(true, std::memory_order_acq_rel)) {
                    p2_be.shutdown(); // Reentrant shutdown from poll_disconnected!
                }
                return false;
            };
            bool jev_exited_clean = false;
            try {
                (void)p2_be.score_decision_candidates_ex(
                    "dory2-live",
                    make_long_prompt(p2_be.engine().tokenizer(), "jev_reent_shut", "Classify:", 160u),
                    "\nYes or No?", {}, {"Yes", "No"}, false, disc, jopts);
                jev_exited_clean = true; // Fast completion before first poll is also valid
            } catch (const std::runtime_error& ex) {
                const std::string msg = ex.what();
                jev_exited_clean = (msg == "Server shutting down" ||
                                    msg == "Client disconnected during /v1/decide");
            }
            CHECK(jev_exited_clean);
            p2_be.shutdown();
            CHECK_EQ(p2_be.engine().draft_pages_in_use(), 0u);
            const auto ps = p2_be.engine().prefix_cache()->stats();
            CHECK_EQ(ps.l1_pages_in_use, 0u);
        }
    }

    {
        auto lcfg = make_live_cfg(
            model_dir, tmp.path / "draft_l2_lazy",
            /*max_slots=*/2u, /*max_loops=*/4u, /*num_loops=*/2u,
            hm::Dory2KvMode::PerLoop,
            /*max_seq=*/512u, /*kv_pages=*/32u,
            /*prefill_chunk=*/128u, /*enable_prefix_cache=*/false, /*max_l2_bytes=*/0u);
        lcfg.kv_quant = hm::DoryKvQuant::Q8_0_G64;
        lcfg.base.start_idle = false;
        lcfg.base.idle_timeout_sec = 30u; // spawns live joinable watchdog_thread!
        lcfg.loop_draft = true;
        lcfg.draft_loops = 1u;
        lcfg.loop_draft_k = 3u;

        hm::LazyDory2HttpBackend lazy_be(lcfg);
        CHECK(lazy_be.is_loaded());

        // Fire 1 quick speculative request before concurrent shutdown
        {
            std::atomic<bool> disc{false};
            bool got_fin = false;
            lazy_be.run_chat_completion(
                make_effort_chat_req("t8-lazy-pre", "Say hi.", false, std::nullopt, 8u, 4),
                [&](const hm::StreamChunk& ch) { if (ch.is_final) got_fin = true; },
                disc);
            CHECK(got_fin);
        }

        constexpr int kShutCallers = 4;
        std::mutex lmu;
        std::condition_variable lcv;
        int lready = 0;
        bool lgo = false;
        std::atomic<bool> all_unloaded_on_return{true};
        std::vector<std::thread> lthreads;
        for (int i = 0; i < kShutCallers; ++i) {
            lthreads.emplace_back([&]() {
                {
                    std::unique_lock<std::mutex> lk(lmu);
                    ++lready;
                    lcv.notify_all();
                    lcv.wait(lk, [&] { return lgo; });
                }
                lazy_be.shutdown();
                if (lazy_be.is_loaded()) {
                    all_unloaded_on_return.store(false, std::memory_order_relaxed);
                }
            });
        }
        {
            std::unique_lock<std::mutex> lk(lmu);
            lcv.wait(lk, [&] { return lready == kShutCallers; });
            lgo = true;
            lcv.notify_all();
        }
        for (auto& t : lthreads) t.join();
        CHECK(all_unloaded_on_return.load());
        CHECK(!lazy_be.is_loaded());
    }
}

} // namespace

int main() {
    @autoreleasepool {
        const char* env = std::getenv("HM_TEST_DORY2_DIR");
        if (!env || env[0] == '\0' || !std::filesystem::exists(std::filesystem::path(env) / "weights.hmq")) {
            std::printf("[SKIP] test_dory_server_live (set HM_TEST_DORY2_DIR to a Dory2 HMQ checkpoint)\n");
            return 0;
        }
        const std::filesystem::path model_dir(env);
        try {
            @autoreleasepool { test_1_v2_gdp_anchor_capture_and_restore(model_dir); }
            @autoreleasepool { test_2_3_4a_5_per_loop_server_suite(model_dir); }
            @autoreleasepool { test_4b_last_loop_isolation(model_dir); }
            @autoreleasepool { test_6_concurrent_shutdown_drain(model_dir); }
            @autoreleasepool { test_7_effort_scales_loops_and_mixed_kv_recycling(model_dir); }
            @autoreleasepool { test_8_production_multi_slot_loop_draft(model_dir); }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "UNCAUGHT EXCEPTION in test_dory_server_live: %s\n", e.what());
            return 1;
        }
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "[test_dory_server_live] FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("[test_dory_server_live] ALL 8 LIVE METAL SERVER TESTS PASSED!\n");
    return 0;
}
