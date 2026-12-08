#include "hm/cache_admin.hpp"
#include "hm/config.hpp"
#include "hm/service.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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
        auto _va = (a);                                                                         \
        auto _vb = (b);                                                                         \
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
               ("hm_cache_admin_test_" + tag + "_" + std::to_string(static_cast<long>(::getpid())));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct TestL2IndexHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t kv_page_bytes;
    uint64_t next_tick;
    uint32_t next_segment_id;
    uint32_t num_segments;
    uint64_t num_kv_entries;
    uint64_t num_anchor_entries;
    uint64_t num_image_entries;
};
static_assert(sizeof(TestL2IndexHeader) == 64);

void write_bytes(const std::filesystem::path& p, size_t n, uint8_t fill = 0xAB) {
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::vector<uint8_t> buf(n, fill);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.flush();
}

void write_valid_index(
    const std::filesystem::path& dir,
    uint64_t page_bytes,
    uint32_t num_segments,
    uint64_t num_kv,
    uint64_t num_anchors,
    uint64_t num_images
) {
    TestL2IndexHeader hdr{};
    std::memcpy(hdr.magic, "HML2IDX1", 8);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.kv_page_bytes = page_bytes;
    hdr.next_tick = 42;
    hdr.next_segment_id = num_segments + 1;
    hdr.num_segments = num_segments;
    hdr.num_kv_entries = num_kv;
    hdr.num_anchor_entries = num_anchors;
    hdr.num_image_entries = num_images;

    std::vector<uint8_t> blob(sizeof(hdr) + 32, 0);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    std::ofstream ofs(dir / "index.bin", std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    ofs.flush();
}

void test_inspect_nonexistent() {
    TempDir td("nonexistent");
    const auto missing = td.path / "does_not_exist";
    const auto st = hm::inspect_l2_cache_dir(missing);
    CHECK(!st.exists);
    CHECK(!st.locked_by_active_process);
    CHECK_EQ(st.lock_holder_pid, -1);
    CHECK_EQ(st.total_bytes, 0ULL);
    CHECK_EQ(st.indexed_pages, 0ULL);
    CHECK(!st.has_valid_index);

    const auto clr = hm::clear_l2_cache_dir(missing);
    CHECK(clr.ok);
    CHECK(!clr.refused_locked);
    CHECK_EQ(clr.bytes_freed, 0ULL);
}

void test_inspect_and_index_header() {
    TempDir td("inspect");
    write_bytes(td.path / "segments" / "seg_000001.kvp", 8192);
    write_bytes(td.path / "segments" / "seg_000002.kvp", 4096);
    write_bytes(td.path / "anchors" / "aa11.gdn", 2048);
    write_bytes(td.path / "anchors" / "bb22.gdn", 1024);
    write_bytes(td.path / "images" / "cc33.emb", 512);
    write_valid_index(td.path, 394240, 2, 128, 2, 1);
    write_bytes(td.path / "meta.json", 64, ' ');

    const auto st = hm::inspect_l2_cache_dir(td.path);
    CHECK(st.exists);
    CHECK(!st.locked_by_active_process);
    CHECK_EQ(st.lock_holder_pid, -1);
    CHECK_EQ(st.segment_files, 2ULL);
    CHECK_EQ(st.segment_bytes, 12288ULL);
    CHECK_EQ(st.anchor_files, 2ULL);
    CHECK_EQ(st.anchor_bytes, 3072ULL);
    CHECK_EQ(st.image_files, 1ULL);
    CHECK_EQ(st.image_bytes, 512ULL);
    CHECK_EQ(st.total_bytes, 12288ULL + 3072ULL + 512ULL + 96ULL + 64ULL);

    CHECK(st.has_valid_index);
    CHECK_EQ(st.kv_page_bytes, 394240ULL);
    CHECK_EQ(st.indexed_segments, 2U);
    CHECK_EQ(st.indexed_pages, 128ULL);
    CHECK_EQ(st.indexed_anchors, 2ULL);
    CHECK_EQ(st.indexed_images, 1ULL);

    // Ensure inspect did NOT create .heavymetal.lock
    CHECK(!std::filesystem::exists(td.path / ".heavymetal.lock"));

    // Overwrite index.bin with bad magic and ensure parser safely ignores it
    write_bytes(td.path / "index.bin", 96, 0x00);
    const auto st2 = hm::inspect_l2_cache_dir(td.path);
    CHECK(!st2.has_valid_index);
    CHECK_EQ(st2.indexed_pages, 0ULL);
    CHECK_EQ(st2.segment_bytes, 12288ULL);
}

void test_lock_detection_and_clear() {
    TempDir td("lock_clear");
    write_bytes(td.path / "segments" / "seg_000001.kvp", 16384);
    write_bytes(td.path / "anchors" / "a1.gdn", 4096);
    write_bytes(td.path / "images" / "i1.emb", 1024);
    write_valid_index(td.path, 251904, 1, 64, 1, 1);
    write_bytes(td.path / "meta.json", 50, 'x');
    write_bytes(td.path / ".tmp_leftover", 200, 't');

    const uint64_t expected_clear_bytes = 16384 + 4096 + 1024 + 96 + 50 + 200;

    // 1. Stale lock file (no flock held) must NOT report locked
    const auto lock_path = td.path / ".heavymetal.lock";
    {
        std::ofstream ofs(lock_path, std::ios::trunc);
        ofs << "99999\n";
    }
    {
        const auto st = hm::inspect_l2_cache_dir(td.path);
        CHECK(!st.locked_by_active_process);
        CHECK_EQ(st.lock_holder_pid, -1);
    }

    // 2. Active flock held on lock file -> inspect detects lock + PID, clear refuses safely
    int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    CHECK(lock_fd >= 0);
    CHECK(::flock(lock_fd, LOCK_EX | LOCK_NB) == 0);
    const int fake_pid = static_cast<int>(::getpid());
    char pid_str[32];
    int n = std::snprintf(pid_str, sizeof(pid_str), "%d\n", fake_pid);
    CHECK(::ftruncate(lock_fd, 0) == 0);
    CHECK(::pwrite(lock_fd, pid_str, static_cast<size_t>(n), 0) == n);

    {
        const auto st = hm::inspect_l2_cache_dir(td.path);
        CHECK(st.locked_by_active_process);
        CHECK_EQ(st.lock_holder_pid, fake_pid);

        const auto clr_refused = hm::clear_l2_cache_dir(td.path, false);
        CHECK(!clr_refused.ok);
        CHECK(clr_refused.refused_locked);
        CHECK_EQ(clr_refused.bytes_freed, 0ULL);
        CHECK(std::filesystem::exists(td.path / "segments" / "seg_000001.kvp"));
        CHECK(std::filesystem::exists(td.path / "index.bin"));

        const auto prune_refused = hm::prune_l2_cache_dir(td.path, 1024, false);
        CHECK(!prune_refused.ok);
        CHECK(prune_refused.refused_locked);
        CHECK_EQ(prune_refused.bytes_freed, 0ULL);
    }

    // Release lock -> normal clear succeeds and frees exact bytes
    (void)::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);

    {
        const auto st = hm::inspect_l2_cache_dir(td.path);
        CHECK(!st.locked_by_active_process);

        const auto clr = hm::clear_l2_cache_dir(td.path, false);
        CHECK(clr.ok);
        CHECK(!clr.refused_locked);
        CHECK_EQ(clr.bytes_freed, expected_clear_bytes);
        CHECK(!std::filesystem::exists(td.path / "segments"));
        CHECK(!std::filesystem::exists(td.path / "anchors"));
        CHECK(!std::filesystem::exists(td.path / "images"));
        CHECK(!std::filesystem::exists(td.path / "index.bin"));
        CHECK(!std::filesystem::exists(td.path / "meta.json"));
        CHECK(!std::filesystem::exists(td.path / ".tmp_leftover"));
    }

    // 3. Force clear succeeds even while locked
    write_bytes(td.path / "segments" / "seg_000003.kvp", 2048);
    int lock_fd2 = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    CHECK(lock_fd2 >= 0);
    CHECK(::flock(lock_fd2, LOCK_EX | LOCK_NB) == 0);
    const auto clr_force = hm::clear_l2_cache_dir(td.path, true);
    CHECK(clr_force.ok);
    CHECK(!clr_force.refused_locked);
    CHECK_EQ(clr_force.bytes_freed, 2048ULL);
    CHECK(!std::filesystem::exists(td.path / "segments"));
    (void)::flock(lock_fd2, LOCK_UN);
    ::close(lock_fd2);
}

void test_prune_tmp_and_budget() {
    TempDir td("prune");
    const auto old_seg = td.path / "segments" / "seg_000001.kvp";
    const auto new_seg = td.path / "segments" / "seg_000002.kvp";
    const auto tmp_file = td.path / "segments" / ".tmp_partial";
    write_bytes(old_seg, 10000);
    write_bytes(new_seg, 10000);
    write_bytes(tmp_file, 500);
    write_valid_index(td.path, 394240, 2, 20, 0, 0);

    // Make old_seg clearly older than new_seg
    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(old_seg, now - std::chrono::hours(2));
    std::filesystem::last_write_time(new_seg, now);

    // First prune with target_max_bytes = 0 removes only .tmp files
    const auto p1 = hm::prune_l2_cache_dir(td.path, 0, false);
    CHECK(p1.ok);
    CHECK_EQ(p1.bytes_freed, 500ULL);
    CHECK_EQ(p1.files_removed, 1ULL);
    CHECK(!std::filesystem::exists(tmp_file));
    CHECK(std::filesystem::exists(old_seg));
    CHECK(std::filesystem::exists(new_seg));
    CHECK(std::filesystem::exists(td.path / "index.bin"));

    // Prune down to 12000 bytes -> evicts old_seg (10000) and invalidates index.bin (96), keeps new_seg
    const auto p2 = hm::prune_l2_cache_dir(td.path, 12000, false);
    CHECK(p2.ok);
    CHECK_EQ(p2.bytes_freed, 10000ULL + 96ULL);
    CHECK(!std::filesystem::exists(old_seg));
    CHECK(std::filesystem::exists(new_seg));
    CHECK(!std::filesystem::exists(td.path / "index.bin"));
}

void test_format_cache_stats_table() {
    TempDir td("table");
    const auto dir_qwen = td.path / "qwen4";
    const auto dir_edge = td.path / "edge0";
    const auto dir_missing = td.path / "missing";

    write_bytes(dir_qwen / "segments" / "seg_000001.kvp", 2ULL * 1024 * 1024);
    write_bytes(dir_qwen / "anchors" / "a1.gdn", 512ULL * 1024);
    write_valid_index(dir_qwen, 394240, 1, 256, 3, 1);

    write_bytes(dir_edge / "segments" / "seg_000001.kvp", 1024ULL * 1024);
    write_valid_index(dir_edge, 251904, 1, 80, 2, 0);

    // Lock qwen4 cache dir
    int lfd = ::open((dir_qwen / ".heavymetal.lock").c_str(), O_CREAT | O_RDWR, 0644);
    CHECK(lfd >= 0);
    CHECK(::flock(lfd, LOCK_EX | LOCK_NB) == 0);
    const char* pid_txt = "4242\n";
    CHECK(::pwrite(lfd, pid_txt, std::strlen(pid_txt), 0) == static_cast<ssize_t>(std::strlen(pid_txt)));

    hm::AppConfig app;
    app.cache_dir = td.path / "default_cache";
    app.max_l2_bytes = 64ULL * 1024 * 1024 * 1024;

    hm::ModelEntryConfig m1;
    m1.id = "qwen4-35b-a3b";
    m1.cache_dir = dir_qwen;
    m1.max_l2_bytes = 64ULL * 1024 * 1024 * 1024;

    hm::ModelEntryConfig m2;
    m2.id = "edge0-8b-a1b";
    m2.cache_dir = dir_edge;
    m2.max_l2_bytes = 16ULL * 1024 * 1024 * 1024;

    hm::ModelEntryConfig m3;
    m3.id = "future-model";
    m3.cache_dir = dir_missing;

    app.models = {m1, m2, m3};

    const std::string table = hm::format_cache_stats_table(app);
    CHECK(table.find("qwen4-35b-a3b") != std::string::npos);
    CHECK(table.find("edge0-8b-a1b") != std::string::npos);
    CHECK(table.find("future-model") != std::string::npos);
    CHECK(table.find("LOCKED (pid 4242)") != std::string::npos);
    CHECK(table.find("READY") != std::string::npos);
    CHECK(table.find("ABSENT") != std::string::npos);
    CHECK(table.find("256") != std::string::npos);
    CHECK(table.find("TOTAL") != std::string::npos);
    CHECK(table.find("MiB") != std::string::npos);

    (void)::flock(lfd, LOCK_UN);
    ::close(lfd);
}

void test_render_top_frame() {
    hm::AppConfig app;
    app.host = "127.0.0.1";
    app.port = 8080;
    app.max_loaded_memory_bytes = 96ULL * 1024 * 1024 * 1024;
    hm::ModelEntryConfig m1;
    m1.id = "qwen4-35b-a3b";
    hm::ModelEntryConfig m2;
    m2.id = "edge0-8b-a1b";
    app.models = {m1, m2};

    // 1. Live generating frame
    hm::LocalHttpResult health;
    health.connected = true;
    health.status_code = 200;
    health.body = R"({
        "status":"ok",
        "version":"0.2.0",
        "engine_loaded":true,
        "idle_timeout_sec":300,
        "idle_seconds":0.0,
        "gpu_allocated_bytes":47029891891,
        "rss_bytes":49177378816,
        "models":[
            {"id":"qwen4-35b-a3b","arch":"qwen4_moe","loaded":true,"active_slots":2,"queued":1,"idle_timeout_sec":300,"idle_seconds":0.0},
            {"id":"edge0-8b-a1b","arch":"bailing_moe_v3","loaded":false,"active_slots":0,"queued":0,"idle_timeout_sec":300,"idle_seconds":0.0}
        ]
    })";

    hm::LocalHttpResult metrics;
    metrics.connected = true;
    metrics.status_code = 200;
    metrics.body = R"({
        "active_slots":2,
        "queued":1,
        "tok_s":124.5,
        "prefill_tok_s":3850.2,
        "prefix_cache_hit_rate":0.875,
        "l1_pages_used":512,
        "l2_bytes":12884901888,
        "mtp_accept_rate":0.784,
        "uptime_sec":3725.0,
        "total_requests":42,
        "total_prompt_tokens":128400,
        "total_completion_tokens":19200,
        "engine_loaded":true,
        "gpu_allocated_bytes":47029891891,
        "rss_bytes":49177378816,
        "http_errors_4xx":0,
        "http_errors_5xx":0
    })";

    const std::string gen_frame = hm::render_top_frame(app, health, metrics);
    CHECK(gen_frame.find("HeavyMetal v0.2.0") != std::string::npos);
    CHECK(gen_frame.find("GENERATING") != std::string::npos);
    CHECK(gen_frame.find("43.80 GiB") != std::string::npos);
    CHECK(gen_frame.find("124.5 tok/s") != std::string::npos);
    CHECK(gen_frame.find("3850.2 tok/s") != std::string::npos);
    CHECK(gen_frame.find("87.5%") != std::string::npos);
    CHECK(gen_frame.find("78.4%") != std::string::npos);
    CHECK(gen_frame.find("1h 02m 05s") != std::string::npos);
    CHECK(gen_frame.find("qwen4-35b-a3b") != std::string::npos);
    CHECK(gen_frame.find("edge0-8b-a1b") != std::string::npos);
    CHECK(gen_frame.find("ACTIVE") != std::string::npos);
    CHECK(gen_frame.find("IDLE") != std::string::npos);
    CHECK(gen_frame.find("\x1b[") != std::string::npos);

    // 2. Offline frame
    hm::LocalHttpResult offline_h;
    offline_h.connected = false;
    offline_h.error = "Connection refused on 127.0.0.1:8080";
    hm::LocalHttpResult offline_m;
    offline_m.connected = false;

    const std::string off_frame = hm::render_top_frame(app, offline_h, offline_m);
    CHECK(off_frame.find("OFFLINE") != std::string::npos);
    CHECK(off_frame.find("Connection refused") != std::string::npos);
    CHECK(off_frame.find("qwen4-35b-a3b") != std::string::npos);

    // 3. Partial metrics failure (e.g. 401 unauthorized) + malformed JSON must never throw
    hm::LocalHttpResult loaded_idle_h;
    loaded_idle_h.connected = true;
    loaded_idle_h.status_code = 200;
    loaded_idle_h.body = R"({
        "status":"ok",
        "version":"0.2.0",
        "engine_loaded":true,
        "gpu_allocated_bytes":47029891891,
        "rss_bytes":49177378816,
        "models":[
            {"id":"qwen4-35b-a3b","arch":"qwen4_moe","loaded":true,"active_slots":0,"queued":0,"idle_timeout_sec":300,"idle_seconds":42.0}
        ]
    })";
    hm::LocalHttpResult unauth_m;
    unauth_m.connected = true;
    unauth_m.status_code = 401;
    unauth_m.body = "{not valid json";
    const std::string partial_frame = hm::render_top_frame(app, loaded_idle_h, unauth_m);
    CHECK(partial_frame.find("LOADED") != std::string::npos);
    CHECK(partial_frame.find("HTTP 401") != std::string::npos);

    // 4. Unloaded idle server
    hm::LocalHttpResult idle_h;
    idle_h.connected = true;
    idle_h.status_code = 200;
    idle_h.body = R"({"status":"ok","version":"0.2.0","engine_loaded":false,"gpu_allocated_bytes":0,"rss_bytes":104857600,"models":[]})";
    hm::LocalHttpResult idle_m;
    idle_m.connected = true;
    idle_m.status_code = 200;
    idle_m.body = R"({"active_slots":0,"queued":0,"tok_s":0.0,"prefill_tok_s":0.0,"prefix_cache_hit_rate":0.0,"mtp_accept_rate":0.0,"uptime_sec":12.0,"engine_loaded":false,"gpu_allocated_bytes":0,"rss_bytes":104857600})";
    const std::string idle_frame = hm::render_top_frame(app, idle_h, idle_m);
    CHECK(idle_frame.find("[IDLE]") != std::string::npos);
}

} // namespace

int main() {
    test_inspect_nonexistent();
    test_inspect_and_index_header();
    test_lock_detection_and_clear();
    test_prune_tmp_and_budget();
    test_format_cache_stats_table();
    test_render_top_frame();

    if (g_failures == 0) {
        std::printf("[PASS] test_cache_admin: all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_cache_admin: %d failure(s)\n", g_failures);
    return 1;
}
