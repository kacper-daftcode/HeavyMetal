#include "hm/prefix_cache.hpp"
#include "hm/json.hpp"
#include "hm/logging.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace hm {
namespace {

inline constexpr size_t kDiskBlockAlign = 4096;
inline constexpr size_t kMaxReadRunBytes = 4u * 1024u * 1024u;  // 4 MiB coalesced F_NOCACHE pread
inline constexpr size_t kMaxWriteBatchPages = 16;                // Up to ~6.4 MiB per F_NOCACHE pwrite
inline constexpr size_t kMaxCachedReadFds = 64;

inline constexpr char kKvPackMagic[8]  = {'H', 'M', 'K', 'V', 'P', 'G', '0', '1'};
inline constexpr char kGdnFileMagic[8] = {'H', 'M', 'G', 'D', 'N', 'A', '0', '1'};
inline constexpr char kImgFileMagic[8] = {'H', 'M', 'I', 'M', 'G', 'E', '0', '1'};
inline constexpr char kL2IndexMagic[8] = {'H', 'M', 'L', '2', 'I', 'D', 'X', '1'};

inline constexpr uint32_t kL2FormatVersion = 1;
inline constexpr uint32_t kFlagPinned = 1u << 0;

// -----------------------------------------------------------------------------
// On-disk binary structures (fixed-size, little-endian)
// -----------------------------------------------------------------------------

struct KvPackFooter {
    char magic[8];
    uint8_t page_hash[32];
    uint8_t parent_hash[32];
    uint32_t token_offset;
    uint32_t payload_bytes;
    uint64_t created_tick;
    uint32_t payload_crc32c;
    uint32_t flags;
    uint32_t reserved[8];
};
static_assert(sizeof(KvPackFooter) == 128);

struct GdnFileHeader {
    char magic[8];
    uint8_t anchor_hash[32];
    uint8_t page_hash[32];
    uint32_t seq_len;
    uint32_t flags;
    uint64_t payload_bytes;
    uint64_t created_tick;
    uint32_t payload_crc32c;
    uint32_t header_version;
    uint32_t reserved[6];
};
static_assert(sizeof(GdnFileHeader) == 128);

struct ImgFileHeader {
    char magic[8];
    uint8_t image_hash[32];
    uint64_t payload_bytes;
    uint64_t created_tick;
    uint32_t payload_crc32c;
    uint32_t header_version;
};
static_assert(sizeof(ImgFileHeader) == 64);

struct L2IndexHeader {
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
static_assert(sizeof(L2IndexHeader) == 64);

struct L2IndexSegmentRecord {
    uint32_t segment_id;
    uint32_t live_entries;
    uint64_t file_bytes;
    uint64_t live_bytes;
    uint64_t max_access_tick;
};
static_assert(sizeof(L2IndexSegmentRecord) == 32);

struct L2IndexKvRecord {
    uint8_t page_hash[32];
    uint8_t parent_hash[32];
    uint32_t token_offset;
    uint32_t segment_id;
    uint64_t file_offset;
    uint32_t payload_bytes;
    uint32_t slot_bytes;
    uint64_t last_access_tick;
    uint32_t crc32c;
    uint32_t flags;
};
static_assert(sizeof(L2IndexKvRecord) == 104);

struct L2IndexAnchorRecord {
    uint8_t anchor_hash[32];
    uint8_t page_hash[32];
    uint32_t seq_len;
    uint32_t flags;
    uint64_t payload_bytes;
    uint64_t file_bytes;
    uint64_t last_access_tick;
    uint32_t crc32c;
    uint32_t reserved;
};
static_assert(sizeof(L2IndexAnchorRecord) == 104);

struct L2IndexImageRecord {
    uint8_t image_hash[32];
    uint64_t payload_bytes;
    uint64_t file_bytes;
    uint64_t last_access_tick;
    uint32_t crc32c;
    uint32_t reserved;
};
static_assert(sizeof(L2IndexImageRecord) == 64);

// -----------------------------------------------------------------------------
// Fast CRC32C (ARMv8.1+ hardware __crc32cd, >20 GB/s/core on Apple Silicon)
// -----------------------------------------------------------------------------

uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
#if defined(__ARM_FEATURE_CRC32)
    while (len >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        crc = __crc32cd(crc, w);
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t w;
        std::memcpy(&w, p, 4);
        crc = __crc32cw(crc, w);
        p += 4;
        len -= 4;
    }
    if (len >= 2) {
        uint16_t w;
        std::memcpy(&w, p, 2);
        crc = __crc32ch(crc, w);
        p += 2;
        len -= 2;
    }
    if (len >= 1) {
        crc = __crc32cb(crc, *p);
    }
    return crc;
#else
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    for (size_t i = 0; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
#endif
}

uint32_t crc32c(const void* data, size_t len) noexcept {
    return ~crc32c_update(0xFFFFFFFFu, data, len);
}

// -----------------------------------------------------------------------------
// Page-aligned RAII buffer & SharedFd
// -----------------------------------------------------------------------------

class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t size, size_t alignment = kPageSize) { resize(size, alignment); }
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& o) noexcept
        : data_(o.data_), capacity_(o.capacity_) {
        o.data_ = nullptr;
        o.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            data_ = o.data_;
            capacity_ = o.capacity_;
            o.data_ = nullptr;
            o.capacity_ = 0;
        }
        return *this;
    }

    void ensure(size_t size, size_t alignment = kPageSize) {
        if (size <= capacity_ && data_ != nullptr) return;
        resize(size, alignment);
    }

    void resize(size_t size, size_t alignment = kPageSize) {
        reset();
        if (size == 0) return;
        const size_t alloc_size = align_up(size, alignment);
        void* p = nullptr;
        if (posix_memalign(&p, alignment, alloc_size) != 0 || p == nullptr) {
            throw std::bad_alloc();
        }
        data_ = static_cast<uint8_t*>(p);
        capacity_ = alloc_size;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            std::free(data_);
            data_ = nullptr;
            capacity_ = 0;
        }
    }

    uint8_t* data() noexcept { return data_; }
    const uint8_t* data() const noexcept { return data_; }
    size_t capacity() const noexcept { return capacity_; }

private:
    uint8_t* data_ = nullptr;
    size_t capacity_ = 0;
};

struct SharedFd {
    int fd = -1;
    explicit SharedFd(int f) noexcept : fd(f) {}
    ~SharedFd() {
        if (fd >= 0) ::close(fd);
    }
    SharedFd(const SharedFd&) = delete;
    SharedFd& operator=(const SharedFd&) = delete;
};

// -----------------------------------------------------------------------------
// POSIX F_NOCACHE I/O helpers
// -----------------------------------------------------------------------------

void configure_fd_nocache(int fd, bool enable_nocache) noexcept {
#ifdef __APPLE__
    if (enable_nocache && fd >= 0) {
        (void)::fcntl(fd, F_NOCACHE, 1);
        (void)::fcntl(fd, F_RDAHEAD, 0);
    }
#else
    (void)fd;
    (void)enable_nocache;
#endif
}

bool pread_full(int fd, void* dst, size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done,
                                  static_cast<off_t>(offset + done));
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool pwrite_full(int fd, const void* src, size_t len, uint64_t offset) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, p + done, len - done,
                                   static_cast<off_t>(offset + done));
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool atomic_write_bytes(const std::filesystem::path& target,
                        const void* data, size_t len,
                        bool nocache = false, bool do_fsync = false) noexcept {
    auto tmp = target;
    tmp += ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    if (nocache) configure_fd_nocache(fd, true);
    const bool ok = pwrite_full(fd, data, len, 0);
    bool sync_ok = true;
    if (ok && do_fsync) {
        sync_ok = (::fsync(fd) == 0);
    }
    ::close(fd);
    if (!ok || !sync_ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), target.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

std::filesystem::path expand_cache_dir(const std::filesystem::path& configured) {
    if (configured.empty()) {
        const char* home = std::getenv("HOME");
        if (home != nullptr && home[0] != '\0') {
            return std::filesystem::path(home) / ".cache" / "heavymetal" / "kv_l2";
        }
        return std::filesystem::temp_directory_path() / "heavymetal_kv_l2";
    }
    const std::string s = configured.string();
    if (s.size() >= 2 && s[0] == '~' && s[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home != nullptr && home[0] != '\0') {
            return std::filesystem::path(home) / s.substr(2);
        }
    }
    return configured;
}

std::string format_segment_filename(uint32_t seg_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "kv_seg_%08u.pack", seg_id);
    return std::string(buf);
}

bool parse_segment_filename(std::string_view name, uint32_t& out_id) noexcept {
    if (name.size() != 20) return false; // "kv_seg_00000000.pack"
    if (name.substr(0, 7) != "kv_seg_" || name.substr(15) != ".pack") return false;
    uint32_t val = 0;
    for (size_t i = 7; i < 15; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        val = val * 10u + static_cast<uint32_t>(name[i] - '0');
    }
    out_id = val;
    return true;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// -----------------------------------------------------------------------------
// Lightweight persistent thread pool for parallel F_NOCACHE preads
// -----------------------------------------------------------------------------

class ParallelIoPool {
public:
    explicit ParallelIoPool(uint32_t num_threads)
        : num_threads_(std::max<uint32_t>(1, num_threads)) {
        // Reserve one staging buffer per participating worker (0 = caller thread, 1..N-1 = pool threads).
        staging_.resize(num_threads_);
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (uint32_t tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid] { worker_loop(tid); });
            }
        }
    }

    ~ParallelIoPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ParallelIoPool(const ParallelIoPool&) = delete;
    ParallelIoPool& operator=(const ParallelIoPool&) = delete;

    // Run `task_count` independent I/O jobs passing (worker_id, task_index, worker_staging_buffer).
    void run(size_t task_count, const std::function<void(uint32_t, size_t, AlignedBuffer&)>& fn) {
        if (task_count == 0) return;
        if (task_count == 1 || num_threads_ == 1) {
            std::lock_guard<std::mutex> call_lk(call_mu_);
            for (size_t i = 0; i < task_count; ++i) {
                fn(0, i, staging_[0]);
            }
            return;
        }

        std::lock_guard<std::mutex> call_lk(call_mu_);
        const uint32_t active_workers =
            static_cast<uint32_t>(std::min<size_t>(num_threads_, task_count));
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_fn_ = &fn;
            task_count_ = task_count;
            next_task_.store(0, std::memory_order_relaxed);
            active_pool_workers_ = active_workers - 1;
            remaining_pool_workers_ = active_workers - 1;
            first_error_ = nullptr;
            ++epoch_;
        }
        cv_.notify_all();

        // Calling thread executes as worker 0 concurrently with pool workers 1..active-1.
        try {
            execute_worker_slice(0, fn);
        } catch (...) {
            next_task_.store(task_count_, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(mu_);
            if (!first_error_) {
                first_error_ = std::current_exception();
            }
        }

        // ALWAYS wait for every pool worker to exit execute_worker_slice before returning
        // or rethrowing so no worker can dereference the caller's stack lambda `fn`.
        std::exception_ptr err_to_rethrow = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&] { return remaining_pool_workers_ == 0; });
            current_fn_ = nullptr;
            err_to_rethrow = first_error_;
            first_error_ = nullptr;
        }
        if (err_to_rethrow) {
            std::rethrow_exception(err_to_rethrow);
        }
    }

    uint32_t num_threads() const noexcept { return num_threads_; }

private:
    void execute_worker_slice(uint32_t tid,
                              const std::function<void(uint32_t, size_t, AlignedBuffer&)>& fn) {
        auto& buf = staging_[tid];
        while (true) {
            const size_t idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= task_count_) break;
            fn(tid, idx, buf);
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            const std::function<void(uint32_t, size_t, AlignedBuffer&)>* fn = nullptr;
            bool participate = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                if (tid <= active_pool_workers_) {
                    fn = current_fn_;
                    participate = true;
                }
            }
            if (participate && fn != nullptr) {
                std::exception_ptr worker_err = nullptr;
                try {
                    execute_worker_slice(tid, *fn);
                } catch (...) {
                    worker_err = std::current_exception();
                    next_task_.store(task_count_, std::memory_order_relaxed);
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (worker_err && !first_error_) {
                    first_error_ = worker_err;
                }
                if (--remaining_pool_workers_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t num_threads_ = 1;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    size_t task_count_ = 0;
    std::atomic<size_t> next_task_{0};
    uint32_t active_pool_workers_ = 0;
    uint32_t remaining_pool_workers_ = 0;
    std::exception_ptr first_error_ = nullptr;
    const std::function<void(uint32_t, size_t, AlignedBuffer&)>* current_fn_ = nullptr;
    std::vector<AlignedBuffer> staging_;
    std::vector<std::thread> workers_;
};

} // namespace

// -----------------------------------------------------------------------------
// Domain BLAKE3 Key Derivations
// -----------------------------------------------------------------------------

Hash256 compute_page_hash(const Hash256& parent_hash,
                          std::span<const int32_t> page_tokens,
                          uint32_t token_offset,
                          std::span<const VisionSpan> vision_spans) noexcept {
    Blake3Hasher h;
    h.update(parent_hash.bytes.data(), parent_hash.bytes.size());

    // Hash the 64 token IDs in canonical little-endian order.
    const size_t n_tok = std::min<size_t>(page_tokens.size(), kKvPageTokens);
    uint8_t tok_bytes[kKvPageTokens * sizeof(int32_t)]{};
    for (size_t i = 0; i < n_tok; ++i) {
        const uint32_t u = static_cast<uint32_t>(page_tokens[i]);
        tok_bytes[i * 4 + 0] = static_cast<uint8_t>(u);
        tok_bytes[i * 4 + 1] = static_cast<uint8_t>(u >> 8);
        tok_bytes[i * 4 + 2] = static_cast<uint8_t>(u >> 16);
        tok_bytes[i * 4 + 3] = static_cast<uint8_t>(u >> 24);
    }
    h.update(tok_bytes, n_tok * sizeof(int32_t));

    // Mix any multimodal VisionSpans overlapping [token_offset, token_offset + kKvPageTokens).
    if (!vision_spans.empty()) {
        const uint64_t page_start = token_offset;
        const uint64_t page_end = page_start + kKvPageTokens;

        struct OverlapRec {
            uint32_t rel_start;
            uint32_t overlap_len;
            uint32_t image_token_offset;
            Hash256 image_hash;
        };
        std::array<OverlapRec, 16> stack_overlaps{};
        size_t stack_count = 0;
        std::vector<OverlapRec> heap_overlaps;

        for (const auto& sp : vision_spans) {
            if (sp.token_count == 0) continue;
            const uint64_t s0 = sp.token_start;
            const uint64_t s1 = s0 + sp.token_count;
            const uint64_t ov0 = std::max(page_start, s0);
            const uint64_t ov1 = std::min(page_end, s1);
            if (ov0 < ov1) {
                OverlapRec rec{
                    static_cast<uint32_t>(ov0 - page_start),
                    static_cast<uint32_t>(ov1 - ov0),
                    static_cast<uint32_t>(ov0 - s0),
                    sp.image_hash,
                };
                if (heap_overlaps.empty() && stack_count < stack_overlaps.size()) {
                    stack_overlaps[stack_count++] = rec;
                } else {
                    if (heap_overlaps.empty()) {
                        heap_overlaps.assign(stack_overlaps.begin(),
                                             stack_overlaps.begin() + stack_count);
                    }
                    heap_overlaps.push_back(rec);
                }
            }
        }

        auto feed_sorted = [&](OverlapRec* begin, OverlapRec* end) {
            if (begin == end) return;
            std::sort(begin, end, [](const OverlapRec& a, const OverlapRec& b) {
                if (a.rel_start != b.rel_start) return a.rel_start < b.rel_start;
                if (a.overlap_len != b.overlap_len) return a.overlap_len < b.overlap_len;
                if (a.image_token_offset != b.image_token_offset) {
                    return a.image_token_offset < b.image_token_offset;
                }
                return a.image_hash < b.image_hash;
            });
            h.update_u32_le(static_cast<uint32_t>(end - begin));
            for (const OverlapRec* it = begin; it != end; ++it) {
                h.update_u32_le(it->rel_start);
                h.update_u32_le(it->overlap_len);
                h.update_u32_le(it->image_token_offset);
                h.update(it->image_hash.bytes.data(), it->image_hash.bytes.size());
            }
        };

        if (!heap_overlaps.empty()) {
            feed_sorted(heap_overlaps.data(), heap_overlaps.data() + heap_overlaps.size());
        } else if (stack_count > 0) {
            feed_sorted(stack_overlaps.data(), stack_overlaps.data() + stack_count);
        }
    }

    return h.finalize();
}

Hash256 compute_gdn_anchor_key(const Hash256& page_hash, uint32_t seq_len) noexcept {
    Blake3Hasher h;
    h.update("GDN_ANCHOR");
    h.update(page_hash.bytes.data(), page_hash.bytes.size());
    h.update_u32_le(seq_len);
    return h.finalize();
}

Hash256 compute_image_hash(const void* image_bytes, size_t byte_len,
                           uint32_t width, uint32_t height) noexcept {
    Blake3Hasher h;
    if (byte_len > 0 && image_bytes != nullptr) {
        h.update(image_bytes, byte_len);
    }
    h.update_u32_le(width);
    h.update_u32_le(height);
    return h.finalize();
}

Hash256 compute_image_hash(std::span<const uint8_t> image_bytes,
                           uint32_t width, uint32_t height) noexcept {
    return compute_image_hash(image_bytes.data(), image_bytes.size(), width, height);
}

Hash256 compute_profile_root_hash(ModelProfile profile) noexcept {
    if (profile == ModelProfile::Full) {
        return Hash256::zero();
    }
    static const Hash256 kLiteRoot = []() {
        Blake3Hasher h;
        h.update("HM_PROFILE_LITE_V1");
        return h.finalize();
    }();
    return kLiteRoot;
}

Hash256 compute_dory2_root_hash(uint8_t num_loops,
                                uint8_t kv_mode,
                                uint8_t kv_quant) noexcept {
    Blake3Hasher h;
    static constexpr std::string_view kDomain = "HM_DORY2_PREFIX_V1";
    h.update(kDomain.data(), kDomain.size());
    const uint8_t payload[3] = {num_loops, kv_mode, kv_quant};
    h.update(payload, sizeof(payload));
    return h.finalize();
}

Hash256 compute_dory2_root_hash(uint8_t num_loops,
                                std::string_view kv_mode,
                                std::string_view kv_quant) noexcept {
    uint8_t mode_code = 0;
    bool mode_known = false;
    if (kv_mode.empty() || kv_mode == "per_loop" || kv_mode == "per-loop") {
        mode_code = 0;
        mode_known = true;
    } else if (kv_mode == "last_loop" || kv_mode == "last-loop") {
        mode_code = 1;
        mode_known = true;
    }

    uint8_t quant_code = 0;
    bool quant_known = false;
    if (kv_quant.empty() || kv_quant == "bf16" || kv_quant == "BF16") {
        quant_code = 0;
        quant_known = true;
    } else if (kv_quant == "q8_0" || kv_quant == "q8_0_g64" ||
               kv_quant == "Q8_0" || kv_quant == "Q8_0_G64") {
        quant_code = 1;
        quant_known = true;
    }

    if (mode_known && quant_known) {
        return compute_dory2_root_hash(num_loops, mode_code, quant_code);
    }

    Blake3Hasher h;
    static constexpr std::string_view kCustomDomain = "HM_DORY2_PREFIX_RAW_V1";
    h.update(kCustomDomain.data(), kCustomDomain.size());
    h.update(&num_loops, 1);
    h.update_u64_le(static_cast<uint64_t>(kv_mode.size()));
    if (!kv_mode.empty()) h.update(kv_mode.data(), kv_mode.size());
    h.update_u64_le(static_cast<uint64_t>(kv_quant.size()));
    if (!kv_quant.empty()) h.update(kv_quant.data(), kv_quant.size());
    return h.finalize();
}

Hash256 compute_nemochonk_root_hash(std::string_view model_id,
                                    uint8_t kv_quant_code) noexcept {
    Blake3Hasher h;
    static constexpr std::string_view kDomain = "HM_NEMOCHONK_PREFIX_V1";
    h.update(kDomain.data(), kDomain.size());
    h.update(&kv_quant_code, 1);
    h.update_u64_le(static_cast<uint64_t>(model_id.size()));
    if (!model_id.empty()) {
        h.update(model_id.data(), model_id.size());
    }
    return h.finalize();
}

Hash256 compute_nemochonk_root_hash(std::string_view model_id,
                                    std::string_view kv_quant) noexcept {
    uint8_t quant_code = 1;
    bool quant_known = false;
    if (kv_quant == "bf16" || kv_quant == "BF16") {
        quant_code = 0;
        quant_known = true;
    } else if (kv_quant.empty() || kv_quant == "q8_0" || kv_quant == "q8_0_g64" ||
               kv_quant == "Q8_0" || kv_quant == "Q8_0_G64") {
        quant_code = 1;
        quant_known = true;
    } else if (kv_quant == "trellis4b" || kv_quant == "trellis_kv_4b" ||
               kv_quant == "trellis" || kv_quant == "tkv4b" ||
               kv_quant == "TRELLIS4B" || kv_quant == "TRELLIS_KV_4B") {
        quant_code = 2;
        quant_known = true;
    }
    if (quant_known) {
        return compute_nemochonk_root_hash(model_id, quant_code);
    }
    Blake3Hasher h;
    static constexpr std::string_view kCustomDomain = "HM_NEMOCHONK_PREFIX_RAW_V1";
    h.update(kCustomDomain.data(), kCustomDomain.size());
    h.update_u64_le(static_cast<uint64_t>(model_id.size()));
    if (!model_id.empty()) h.update(model_id.data(), model_id.size());
    h.update_u64_le(static_cast<uint64_t>(kv_quant.size()));
    if (!kv_quant.empty()) h.update(kv_quant.data(), kv_quant.size());
    return h.finalize();
}

// -----------------------------------------------------------------------------
// MemoryKvPageStorage
// -----------------------------------------------------------------------------

MemoryKvPageStorage::MemoryKvPageStorage(uint32_t num_pages, size_t page_bytes)
    : num_pages_(num_pages),
      page_bytes_(page_bytes),
      page_stride_(align_up(page_bytes, kPageSize)) {
    if (num_pages_ == 0 || page_bytes_ == 0) {
        throw std::invalid_argument("MemoryKvPageStorage requires num_pages > 0 and page_bytes > 0");
    }
    const size_t total = static_cast<size_t>(num_pages_) * page_stride_;
    void* p = nullptr;
    if (posix_memalign(&p, kPageSize, total) != 0 || p == nullptr) {
        throw std::bad_alloc();
    }
    base_ = static_cast<uint8_t*>(p);
    std::memset(base_, 0, total);
}

MemoryKvPageStorage::~MemoryKvPageStorage() {
    if (base_ != nullptr) {
        std::free(base_);
        base_ = nullptr;
    }
}

void MemoryKvPageStorage::read_page_bytes(uint32_t page_id, void* dst, size_t byte_len) {
    if (page_id >= num_pages_ || byte_len > page_bytes_) {
        throw std::out_of_range("MemoryKvPageStorage::read_page_bytes out of range");
    }
    std::memcpy(dst, base_ + static_cast<size_t>(page_id) * page_stride_, byte_len);
}

void MemoryKvPageStorage::write_page_bytes(uint32_t page_id, const void* src, size_t byte_len) {
    if (page_id >= num_pages_ || byte_len > page_bytes_) {
        throw std::out_of_range("MemoryKvPageStorage::write_page_bytes out of range");
    }
    std::memcpy(base_ + static_cast<size_t>(page_id) * page_stride_, src, byte_len);
}

uint8_t* MemoryKvPageStorage::direct_page_ptr(uint32_t page_id) noexcept {
    if (page_id >= num_pages_) return nullptr;
    return base_ + static_cast<size_t>(page_id) * page_stride_;
}

const uint8_t* MemoryKvPageStorage::direct_page_ptr(uint32_t page_id) const noexcept {
    if (page_id >= num_pages_) return nullptr;
    return base_ + static_cast<size_t>(page_id) * page_stride_;
}

// -----------------------------------------------------------------------------
// GdnAnchorLayout
// -----------------------------------------------------------------------------

size_t GdnAnchorLayout::gdn_state_bytes() const noexcept {
    return static_cast<size_t>(num_gdn_layers) * num_value_heads * key_head_dim *
           value_head_dim * state_elem_bytes;
}

size_t GdnAnchorLayout::gdn_conv_bytes() const noexcept {
    return static_cast<size_t>(num_gdn_layers) * gdn_conv_dim * gdn_conv_state_len *
           sizeof(bf16_t);
}

size_t GdnAnchorLayout::ple_state_bytes() const noexcept {
    return static_cast<size_t>(ple_conv_dim) * ple_conv_state_len * sizeof(bf16_t) +
           2u * sizeof(int32_t); // last-2-tokens for 3-gram PLE
}

size_t GdnAnchorLayout::qsa_tail_bytes() const noexcept {
    return static_cast<size_t>(num_qsa_layers) * qsa_tail_bytes_per_layer;
}

size_t GdnAnchorLayout::total_bytes() const noexcept {
    return gdn_state_bytes() + gdn_conv_bytes() + ple_state_bytes() + qsa_tail_bytes();
}

// -----------------------------------------------------------------------------
// L2 Persistent NVMe Store (internal implementation)
// -----------------------------------------------------------------------------

struct L2KvEntry {
    Hash256 page_hash{};
    Hash256 parent_hash{};
    uint32_t token_offset = 0;
    uint32_t segment_id = 0;
    uint64_t file_offset = 0;
    uint32_t payload_bytes = 0;
    uint32_t slot_bytes = 0;
    uint64_t created_tick = 0;
    uint64_t last_access_tick = 0;
    uint32_t crc32c = 0;
    bool pinned = false;
};

struct L2AnchorEntry {
    Hash256 anchor_hash{};
    Hash256 page_hash{};
    uint32_t seq_len = 0;
    uint64_t payload_bytes = 0;
    uint64_t file_bytes = 0;
    uint64_t last_access_tick = 0;
    uint32_t crc32c = 0;
    bool pinned = false;
};

struct L2ImageEntry {
    Hash256 image_hash{};
    uint64_t payload_bytes = 0;
    uint64_t file_bytes = 0;
    uint64_t last_access_tick = 0;
    uint32_t crc32c = 0;
};

enum class PageSlotState : uint8_t {
    Free = 0,
    Allocated = 1,
    Committed = 2,
};

enum class RestoreFailReason : uint8_t {
    Ok = 0,
    Missing = 1, // ENOENT (e.g., concurrently evicted while mu_ was unlocked)
    Corrupt = 2, // I/O error, truncated data, magic/header mismatch, or CRC32C mismatch
};

struct L2SegmentInfo {
    uint32_t segment_id = 0;
    uint64_t file_bytes = 0;
    uint64_t live_bytes = 0;
    uint32_t live_entries = 0;
    uint32_t pinned_count = 0;
    uint64_t max_access_tick = 0;
    std::vector<Hash256> page_hashes;
};

struct PrefixCache::L2Store {
    enum class WriteKind : uint8_t {
        KvPage = 0,
        GdnAnchor = 1,
        ImageEmbedding = 2,
    };

    struct WriteTask {
        WriteKind kind = WriteKind::KvPage;
        uint32_t page_id = 0;
        Hash256 key_hash{};
        Hash256 parent_or_page_hash{};
        uint32_t token_offset_or_seq_len = 0;
        bool pinned = false;
        uint64_t tick = 0;
        std::shared_ptr<const std::vector<uint8_t>> blob;
    };

    struct RestoreKvTask {
        uint32_t match_idx = 0;
        uint32_t page_id = 0;
        L2KvEntry entry{};
    };

    PrefixCache& owner;
    bool enabled = false;

    // L1 per-page slot state & wait-epoch tracking (protected by owner.mu_).
    // Lives inside L2Store so it is always allocated per PrefixCache without ABI/header changes.
    std::vector<PageSlotState> page_slot_states;
    uint64_t l1_wait_epoch = 0;

    std::filesystem::path root_dir;
    std::filesystem::path segments_dir;
    std::filesystem::path anchors_dir;
    std::filesystem::path images_dir;
    size_t kv_slot_bytes = 0;
    uint64_t effective_segment_bytes = 0;

    // L2 metadata index (protected by owner.mu_)
    std::unordered_map<Hash256, L2KvEntry> pages;
    std::unordered_map<Hash256, L2AnchorEntry> anchors;
    std::unordered_map<Hash256, L2ImageEntry> images;
    std::unordered_map<uint32_t, L2SegmentInfo> segments;
    uint32_t next_segment_id = 0;
    uint64_t physical_bytes = 0;
    uint64_t anchor_physical_bytes = 0;
    // anchor_hash -> page_hash for anchor writes that are queued or in progress
    std::unordered_map<Hash256, Hash256> queued_anchors;

    // Telemetry counters (protected by owner.mu_)
    uint64_t evictions = 0;
    uint64_t pages_written = 0;
    uint64_t anchors_written = 0;
    uint64_t write_dropped = 0;
    uint64_t pages_restored = 0;
    uint64_t anchors_restored = 0;
    uint64_t corruption_events = 0;
    double index_load_ms = 0.0;

    // Writer state (only touched by the single background writer thread)
    uint32_t active_seg_id = UINT32_MAX;
    int active_seg_fd = -1;
    uint64_t active_seg_offset = 0;
    AlignedBuffer write_staging;
    std::atomic<bool> index_dirty{false};
    uint64_t writes_since_index_save = 0;

    // Bounded async write-through queue (protected by queue_mu_)
    std::mutex queue_mu;
    std::condition_variable writer_cv;
    std::condition_variable flush_cv;
    std::deque<WriteTask> queue;
    bool stop_writer = false;
    bool writer_busy = false;
    uint64_t flush_req_id = 0;
    uint64_t flush_done_id = 0;
    std::thread writer_thread;

    // Cached read fds with F_NOCACHE (leaf lock: fd_mu)
    std::mutex fd_mu;
    struct CachedFd {
        std::shared_ptr<SharedFd> fd;
        uint64_t last_use = 0;
    };
    std::unordered_map<uint32_t, CachedFd> read_fds;
    uint64_t fd_clock = 0;

    // Parallel F_NOCACHE pread worker pool (created only when L2 is enabled)
    std::unique_ptr<ParallelIoPool> io_pool;
    int lock_fd = -1;

    L2Store(PrefixCache& owner_ref, const PrefixCacheConfig& cfg)
        : owner(owner_ref),
          enabled(cfg.enable_l2),
          page_slot_states(cfg.max_l1_pages, PageSlotState::Free) {
        if (!enabled) return;

        root_dir = expand_cache_dir(cfg.cache_dir);
        std::filesystem::create_directories(root_dir);

        // Acquire exclusive non-blocking advisory lock so two HeavyMetal processes can never
        // corrupt segments or index.bin concurrently.
        if (cfg.lock_cache_dir) {
            const auto lock_path = root_dir / ".heavymetal.lock";
            lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
            if (lock_fd < 0) {
                const std::string err = std::strerror(errno);
                if (cfg.fail_on_lock_conflict) {
                    throw std::runtime_error("Cannot open L2 cache lock file " + lock_path.string() + ": " + err);
                }
                log_warn("prefix_cache", "Cannot open L2 lock file " + lock_path.string() + " (" + err + ") — running L1-only");
                enabled = false;
                return;
            }
            if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
                const int fl_err = errno;
                char pid_buf[64]{};
                ssize_t nr = ::pread(lock_fd, pid_buf, sizeof(pid_buf) - 1, 0);
                std::string holder = (nr > 0) ? std::string(pid_buf, static_cast<size_t>(nr)) : "unknown";
                while (!holder.empty() && (holder.back() == '\n' || holder.back() == '\r' || holder.back() == ' ')) {
                    holder.pop_back();
                }
                ::close(lock_fd);
                lock_fd = -1;
                const std::string msg = "L2 prefix cache directory " + root_dir.string() +
                                        " is locked by another process (pid=" + holder + ", err=" +
                                        std::strerror(fl_err) + ")";
                if (cfg.fail_on_lock_conflict) {
                    throw std::runtime_error(msg);
                }
                log_warn("prefix_cache", msg + " — degrading to L1-only for this instance");
                enabled = false;
                return;
            }
            char my_pid[32];
            int plen = std::snprintf(my_pid, sizeof(my_pid), "%d\n", static_cast<int>(::getpid()));
            if (plen > 0) {
                (void)::ftruncate(lock_fd, 0);
                (void)::pwrite(lock_fd, my_pid, static_cast<size_t>(plen), 0);
            }
        }

        segments_dir = root_dir / "segments";
        anchors_dir = root_dir / "anchors";
        images_dir = root_dir / "images";
        kv_slot_bytes = align_up(cfg.kv_page_bytes + sizeof(KvPackFooter), kDiskBlockAlign);
        io_pool = std::make_unique<ParallelIoPool>(cfg.l2_read_threads);

        const uint64_t min_seg = std::max<uint64_t>(4u * kv_slot_bytes, 4ULL * 1024 * 1024);
        const uint64_t budget_quarter = std::max<uint64_t>(min_seg, cfg.max_l2_bytes / 4);
        effective_segment_bytes = std::min<uint64_t>(cfg.l2_segment_bytes, budget_quarter);
        effective_segment_bytes = align_up(effective_segment_bytes, kDiskBlockAlign);

        std::filesystem::create_directories(segments_dir);
        std::filesystem::create_directories(anchors_dir);
        std::filesystem::create_directories(images_dir);

        load_and_recover_index();
        writer_thread = std::thread([this] { writer_loop(); });
    }

    ~L2Store() {
        if (enabled) {
            flush_and_stop();
            if (active_seg_fd >= 0) {
                ::close(active_seg_fd);
                active_seg_fd = -1;
            }
            std::lock_guard<std::mutex> lk(fd_mu);
            read_fds.clear();
        }
        if (lock_fd >= 0) {
            (void)::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
            lock_fd = -1;
        }
    }

    bool try_release_allocated_locked(uint32_t page_id) {
        if (page_id >= page_slot_states.size() ||
            page_slot_states[page_id] != PageSlotState::Allocated) {
            return false;
        }
        page_slot_states[page_id] = PageSlotState::Free;
        owner.free_page_ids_.push_back(page_id);
        return true;
    }

    bool set_page_pinned_locked(const Hash256& page_hash, bool pinned) {
        auto l2_it = pages.find(page_hash);
        if (l2_it == pages.end()) return false;
        if (l2_it->second.pinned != pinned) {
            l2_it->second.pinned = pinned;
            auto sit = segments.find(l2_it->second.segment_id);
            if (sit != segments.end()) {
                if (pinned) {
                    ++sit->second.pinned_count;
                } else if (sit->second.pinned_count > 0) {
                    --sit->second.pinned_count;
                }
            }
            index_dirty.store(true, std::memory_order_release);
        }
        return true;
    }

    // Drop a page from the index and its segment's live counts. The slot on disk becomes dead
    // space until the segment is retired. The stale hash left in page_hashes is harmless: segment
    // retirement only erases pages whose segment_id still matches.
    void erase_page_entry_locked(std::unordered_map<Hash256, L2KvEntry>::iterator it) {
        const L2KvEntry removed = it->second;
        pages.erase(it);
        auto sit = segments.find(removed.segment_id);
        if (sit != segments.end()) {
            auto& seg = sit->second;
            seg.live_bytes = (seg.live_bytes >= removed.slot_bytes)
                                 ? (seg.live_bytes - removed.slot_bytes)
                                 : 0;
            if (seg.live_entries > 0) --seg.live_entries;
            if (removed.pinned && seg.pinned_count > 0) --seg.pinned_count;
        }
        index_dirty.store(true, std::memory_order_release);
    }

    void prune_failed_kv_page_locked(const L2KvEntry& expected, RestoreFailReason reason) {
        auto it = pages.find(expected.page_hash);
        if (it == pages.end()) {
            // Entry was concurrently evicted while mu_ was unlocked: not corruption.
            return;
        }
        if (it->second.segment_id != expected.segment_id ||
            it->second.file_offset != expected.file_offset) {
            // Replaced by a newer copy while mu_ was unlocked.
            return;
        }
        if (reason != RestoreFailReason::Missing) {
            ++corruption_events;
        }
        erase_page_entry_locked(it);
    }

    void prune_failed_anchor_locked(const Hash256& anchor_hash,
                                    const L2AnchorEntry& expected,
                                    RestoreFailReason reason) {
        auto it = anchors.find(anchor_hash);
        if (it == anchors.end()) {
            // Entry was concurrently evicted while mu_ was unlocked: not corruption.
            return;
        }
        if (it->second.file_bytes != expected.file_bytes ||
            it->second.crc32c != expected.crc32c) {
            return;
        }
        if (reason != RestoreFailReason::Missing) {
            ++corruption_events;
        }
        physical_bytes = (physical_bytes >= it->second.file_bytes)
                             ? (physical_bytes - it->second.file_bytes)
                             : 0;
        anchor_physical_bytes = (anchor_physical_bytes >= it->second.file_bytes)
                                    ? (anchor_physical_bytes - it->second.file_bytes)
                                    : 0;
        anchors.erase(it);
        index_dirty.store(true, std::memory_order_release);
    }

    void prune_failed_image_locked(const Hash256& image_hash,
                                   const L2ImageEntry& expected,
                                   RestoreFailReason reason) {
        auto it = images.find(image_hash);
        if (it == images.end()) {
            // Entry was concurrently evicted while mu_ was unlocked: not corruption.
            return;
        }
        if (it->second.file_bytes != expected.file_bytes ||
            it->second.crc32c != expected.crc32c) {
            return;
        }
        if (reason != RestoreFailReason::Missing) {
            ++corruption_events;
        }
        physical_bytes = (physical_bytes >= it->second.file_bytes)
                             ? (physical_bytes - it->second.file_bytes)
                             : 0;
        images.erase(it);
        index_dirty.store(true, std::memory_order_release);
    }

    std::filesystem::path segment_path(uint32_t seg_id) const {
        return segments_dir / format_segment_filename(seg_id);
    }

    std::filesystem::path anchor_path(const Hash256& anchor_hash) const {
        return anchors_dir / (anchor_hash.to_hex() + ".gdn");
    }

    std::filesystem::path image_path(const Hash256& image_hash) const {
        return images_dir / (image_hash.to_hex() + ".emb");
    }

    std::shared_ptr<SharedFd> get_segment_read_fd(uint32_t seg_id, int* out_errno = nullptr) {
        {
            std::lock_guard<std::mutex> lk(fd_mu);
            auto it = read_fds.find(seg_id);
            if (it != read_fds.end()) {
                it->second.last_use = ++fd_clock;
                return it->second.fd;
            }
        }
        const auto p = segment_path(seg_id);
        const int raw = ::open(p.c_str(), O_RDONLY);
        if (raw < 0) {
            if (out_errno != nullptr) *out_errno = errno;
            return nullptr;
        }
        configure_fd_nocache(raw, owner.config_.use_f_nocache);
        auto shared = std::make_shared<SharedFd>(raw);

        std::lock_guard<std::mutex> lk(fd_mu);
        auto it = read_fds.find(seg_id);
        if (it != read_fds.end()) {
            it->second.last_use = ++fd_clock;
            return it->second.fd;
        }
        if (read_fds.size() >= kMaxCachedReadFds) {
            auto victim = read_fds.begin();
            for (auto cur = read_fds.begin(); cur != read_fds.end(); ++cur) {
                if (cur->second.last_use < victim->second.last_use) victim = cur;
            }
            read_fds.erase(victim);
        }
        read_fds.emplace(seg_id, CachedFd{shared, ++fd_clock});
        return shared;
    }

    void drop_segment_read_fd(uint32_t seg_id) {
        std::lock_guard<std::mutex> lk(fd_mu);
        read_fds.erase(seg_id);
    }

    bool enqueue_task_under_owner_lock(WriteTask task) {
        std::lock_guard<std::mutex> qlk(queue_mu);
        if (stop_writer) return false;
        if (queue.size() >= owner.config_.l2_write_queue_capacity) {
            if (owner.config_.drop_l2_writes_when_queue_full) {
                ++write_dropped;
                return false;
            }
        }
        queue.push_back(std::move(task));
        writer_cv.notify_one();
        return true;
    }

    void flush_only() {
        std::unique_lock<std::mutex> qlk(queue_mu);
        if (stop_writer) return;
        const uint64_t target = ++flush_req_id;
        writer_cv.notify_one();
        flush_cv.wait(qlk, [&] { return flush_done_id >= target || stop_writer; });
    }

    void flush_and_stop() {
        flush_only();
        {
            std::lock_guard<std::mutex> qlk(queue_mu);
            stop_writer = true;
        }
        writer_cv.notify_all();
        if (writer_thread.joinable()) {
            writer_thread.join();
        }
    }

    // -------------------------------------------------------------------------
    // Startup index load & crash recovery
    // -------------------------------------------------------------------------

    void cleanup_tmp_files(const std::filesystem::path& dir) {
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string name = ent.path().filename().string();
            if (name.starts_with(".tmp_") || name.ends_with(".tmp")) {
                std::filesystem::remove(ent.path(), ec);
            }
        }
    }

    void load_and_recover_index() {
        const auto t0 = std::chrono::steady_clock::now();

        cleanup_tmp_files(root_dir);
        cleanup_tmp_files(segments_dir);
        cleanup_tmp_files(anchors_dir);
        cleanup_tmp_files(images_dir);

        bool loaded_index = try_load_index_bin();

        // Track highest verified byte offset per segment from index.bin for fast tail recovery.
        std::unordered_map<uint32_t, uint64_t> indexed_seg_tail;
        for (const auto& [h, e] : pages) {
            const uint64_t end_off = e.file_offset + e.slot_bytes;
            auto& cur = indexed_seg_tail[e.segment_id];
            if (end_off > cur) cur = end_off;
        }

        // Scan segments directory for any unindexed tail records (crash recovery) or full rebuild.
        std::unordered_map<uint32_t, uint64_t> validated_tail;
        std::unordered_set<uint32_t> scan_io_errors;
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(segments_dir, ec)) {
            if (!ent.is_regular_file()) continue;
            uint32_t seg_id = 0;
            if (!parse_segment_filename(ent.path().filename().string(), seg_id)) continue;
            if (seg_id >= next_segment_id) next_segment_id = seg_id + 1;

            const uint64_t fsize = ent.file_size(ec);
            if (ec) {
                scan_io_errors.insert(seg_id);
                continue;
            }
            const uint64_t start_off = loaded_index ? indexed_seg_tail[seg_id] : 0;
            validated_tail[seg_id] = start_off;
            if (fsize >= kv_slot_bytes && start_off <= fsize - kv_slot_bytes) {
                const TailScanResult scan = recover_segment_tail(seg_id, ent.path(), start_off, fsize, loaded_index);
                validated_tail[seg_id] = scan.valid_tail;
                if (scan.io_error) scan_io_errors.insert(seg_id);
            }
            if (segments.find(seg_id) != segments.end()) {
                segments[seg_id].file_bytes = fsize;
            } else if (fsize == 0) {
                std::filesystem::remove(ent.path(), ec);
            }
        }

        // Scan anchors directory for any committed anchor files missing from index.bin.
        for (const auto& ent : std::filesystem::directory_iterator(anchors_dir, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string fname = ent.path().filename().string();
            if (fname.size() != 68 || !fname.ends_with(".gdn")) continue;
            Hash256 ahash{};
            if (!Hash256::from_hex(std::string_view(fname).substr(0, 64), ahash)) continue;
            if (anchors.find(ahash) != anchors.end()) continue;
            recover_anchor_file(ahash, ent.path());
        }

        // Scan images directory for any committed image files missing from index.bin.
        for (const auto& ent : std::filesystem::directory_iterator(images_dir, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string fname = ent.path().filename().string();
            if (fname.size() != 68 || !fname.ends_with(".emb")) continue;
            Hash256 ihash{};
            if (!Hash256::from_hex(std::string_view(fname).substr(0, 64), ihash)) continue;
            if (images.find(ihash) != images.end()) continue;
            recover_image_file(ihash, ent.path());
        }

        // Prune orphaned unanchored descendants left behind when an ancestor was superseded by a
        // newer payload in a shorter commit (prevents resurrection on full rebuild).
        prune_superseded_descendants();

        // Recompute exact physical_bytes and segment live statistics.
        recompute_segment_and_disk_stats();

        // Enforce L2 budget & anchor ratio cap on startup so bloated legacy anchor dirs self-heal cleanly.
        std::vector<std::filesystem::path> startup_unlinks;
        enforce_l2_budget_locked(startup_unlinks);
        for (const auto& p : startup_unlinks) {
            ::unlink(p.c_str());
        }
        if (!startup_unlinks.empty()) {
            persist_index_snapshot();
        }

        reopen_underfilled_segment(validated_tail, scan_io_errors);

        const auto t1 = std::chrono::steady_clock::now();
        index_load_ms = elapsed_ms(t0, t1);
    }

    // Continue appending to the newest underfilled segment instead of leaving one partial pack file
    // behind per restart. Only a segment whose indexed entries all use the current slot layout is
    // reopened. Any torn bytes after the last validated slot are cut off first.
    void reopen_underfilled_segment(const std::unordered_map<uint32_t, uint64_t>& validated_tail,
                                    const std::unordered_set<uint32_t>& scan_io_errors) {
        struct SegLayout {
            uint64_t indexed_end = 0;
            bool current_layout = true;
        };
        std::unordered_map<uint32_t, SegLayout> layouts;
        for (const auto& [h, e] : pages) {
            auto& l = layouts[e.segment_id];
            l.indexed_end = std::max<uint64_t>(l.indexed_end, e.file_offset + e.slot_bytes);
            if (e.slot_bytes != kv_slot_bytes || e.payload_bytes != owner.config_.kv_page_bytes ||
                e.file_offset % kv_slot_bytes != 0) {
                l.current_layout = false;
            }
        }

        uint32_t seg_id = UINT32_MAX;
        uint64_t safe_tail = 0;
        for (const auto& [id, seg] : segments) {
            if (seg_id != UINT32_MAX && id <= seg_id) continue;
            if (scan_io_errors.find(id) != scan_io_errors.end()) continue;
            if (seg.file_bytes >= effective_segment_bytes) continue;
            uint64_t tail = 0;
            const auto lit = layouts.find(id);
            if (lit != layouts.end()) {
                if (!lit->second.current_layout) continue;
                tail = lit->second.indexed_end;
                const auto vit = validated_tail.find(id);
                if (vit != validated_tail.end()) tail = std::max(tail, vit->second);
            } else if (seg.file_bytes != 0) {
                continue; // No indexed entries: the file may use another slot layout.
            }
            if (tail % kv_slot_bytes != 0 || tail > seg.file_bytes ||
                tail + kv_slot_bytes > effective_segment_bytes) {
                continue;
            }
            seg_id = id;
            safe_tail = tail;
        }
        if (seg_id == UINT32_MAX) return;

        const int fd = ::open(segment_path(seg_id).c_str(), O_RDWR);
        if (fd < 0) return;
        auto& seg = segments[seg_id];
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < safe_tail) {
            ::close(fd);
            return;
        }
        if (static_cast<uint64_t>(st.st_size) > safe_tail) {
            if (::ftruncate(fd, static_cast<off_t>(safe_tail)) != 0) {
                ::close(fd);
                return;
            }
            const uint64_t cut = seg.file_bytes - safe_tail;
            physical_bytes = (physical_bytes >= cut) ? (physical_bytes - cut) : 0;
            seg.file_bytes = safe_tail;
            try {
                persist_index_snapshot();
            } catch (...) {
                // The old index only references slots below safe_tail, so it is still valid.
            }
        }
        configure_fd_nocache(fd, owner.config_.use_f_nocache);
        active_seg_id = seg_id;
        active_seg_fd = fd;
        active_seg_offset = safe_tail;
    }

    bool try_load_index_bin() {
        const auto idx_path = root_dir / "index.bin";
        std::error_code ec;
        if (!std::filesystem::exists(idx_path, ec)) return false;

        const uint64_t fsize = std::filesystem::file_size(idx_path, ec);
        if (ec || fsize < sizeof(L2IndexHeader) + 32 ||
            fsize > std::numeric_limits<size_t>::max()) {
            return false;
        }

        const int fd = ::open(idx_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        std::vector<uint8_t> raw(static_cast<size_t>(fsize));
        const bool read_ok = pread_full(fd, raw.data(), raw.size(), 0);
        ::close(fd);
        if (!read_ok) return false;

        // Verify trailing 32-byte BLAKE3 checksum of index.bin.
        const size_t body_len = raw.size() - 32;
        const Hash256 computed = blake3(raw.data(), body_len);
        if (std::memcmp(computed.bytes.data(), raw.data() + body_len, 32) != 0) {
            ++corruption_events;
            return false;
        }

        L2IndexHeader hdr{};
        std::memcpy(&hdr, raw.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kL2IndexMagic, 8) != 0 || hdr.version != kL2FormatVersion) {
            return false;
        }

        auto safe_add_mul = [](size_t& acc, uint64_t count, size_t elem_size) noexcept -> bool {
            if (elem_size == 0) return true;
            if (count > std::numeric_limits<size_t>::max() / elem_size) return false;
            const size_t prod = static_cast<size_t>(count) * elem_size;
            if (prod > std::numeric_limits<size_t>::max() - acc) return false;
            acc += prod;
            return true;
        };
        size_t expected_bytes = sizeof(L2IndexHeader);
        if (!safe_add_mul(expected_bytes, hdr.num_segments, sizeof(L2IndexSegmentRecord)) ||
            !safe_add_mul(expected_bytes, hdr.num_kv_entries, sizeof(L2IndexKvRecord)) ||
            !safe_add_mul(expected_bytes, hdr.num_anchor_entries, sizeof(L2IndexAnchorRecord)) ||
            !safe_add_mul(expected_bytes, hdr.num_image_entries, sizeof(L2IndexImageRecord)) ||
            expected_bytes != body_len) {
            return false;
        }

        if (hdr.next_tick > owner.tick_) owner.tick_ = hdr.next_tick;
        next_segment_id = hdr.next_segment_id;

        size_t pos = sizeof(L2IndexHeader);

        // Read segment records and check actual file sizes on disk.
        std::unordered_map<uint32_t, uint64_t> seg_disk_sizes;
        for (uint32_t i = 0; i < hdr.num_segments; ++i) {
            L2IndexSegmentRecord r{};
            std::memcpy(&r, raw.data() + pos, sizeof(r));
            pos += sizeof(r);
            const auto sp = segment_path(r.segment_id);
            const uint64_t actual_sz = std::filesystem::file_size(sp, ec);
            if (ec) continue;
            seg_disk_sizes[r.segment_id] = actual_sz;
            segments[r.segment_id] = L2SegmentInfo{
                r.segment_id, actual_sz, 0, 0, 0, r.max_access_tick, {}
            };
            if (r.segment_id >= next_segment_id) next_segment_id = r.segment_id + 1;
        }

        // Read KV entries (skipping any whose payload_bytes/slot_bytes mismatch or out-of-bounds).
        const bool page_size_matches = (hdr.kv_page_bytes == owner.config_.kv_page_bytes);
        if (page_size_matches) {
            pages.reserve(static_cast<size_t>(hdr.num_kv_entries));
        }
        for (uint64_t i = 0; i < hdr.num_kv_entries; ++i) {
            L2IndexKvRecord r{};
            std::memcpy(&r, raw.data() + pos, sizeof(r));
            pos += sizeof(r);
            if (!page_size_matches ||
                r.payload_bytes != owner.config_.kv_page_bytes ||
                r.slot_bytes != kv_slot_bytes) {
                continue;
            }
            auto sit = seg_disk_sizes.find(r.segment_id);
            if (sit == seg_disk_sizes.end()) continue;
            if (r.slot_bytes > sit->second || r.file_offset > sit->second - r.slot_bytes) continue;

            L2KvEntry e{};
            std::memcpy(e.page_hash.bytes.data(), r.page_hash, 32);
            std::memcpy(e.parent_hash.bytes.data(), r.parent_hash, 32);
            e.token_offset = r.token_offset;
            e.segment_id = r.segment_id;
            e.file_offset = r.file_offset;
            e.payload_bytes = r.payload_bytes;
            e.slot_bytes = r.slot_bytes;
            e.last_access_tick = r.last_access_tick;
            e.crc32c = r.crc32c;
            e.pinned = (r.flags & kFlagPinned) != 0;
            pages[e.page_hash] = e;
        }

        // Read GDN anchor entries (verifying backing file exists and has expected size).
        anchors.reserve(static_cast<size_t>(hdr.num_anchor_entries));
        for (uint64_t i = 0; i < hdr.num_anchor_entries; ++i) {
            L2IndexAnchorRecord r{};
            std::memcpy(&r, raw.data() + pos, sizeof(r));
            pos += sizeof(r);
            L2AnchorEntry e{};
            std::memcpy(e.anchor_hash.bytes.data(), r.anchor_hash, 32);
            std::memcpy(e.page_hash.bytes.data(), r.page_hash, 32);
            e.seq_len = r.seq_len;
            e.payload_bytes = r.payload_bytes;
            e.file_bytes = r.file_bytes;
            e.last_access_tick = r.last_access_tick;
            e.crc32c = r.crc32c;
            e.pinned = (r.flags & kFlagPinned) != 0;

            const auto ap = anchor_path(e.anchor_hash);
            const uint64_t actual_sz = std::filesystem::file_size(ap, ec);
            if (ec || actual_sz < kDiskBlockAlign || e.payload_bytes > actual_sz - kDiskBlockAlign) {
                continue;
            }
            e.file_bytes = actual_sz;
            anchors[e.anchor_hash] = e;
        }

        // Read Image entries.
        images.reserve(static_cast<size_t>(hdr.num_image_entries));
        for (uint64_t i = 0; i < hdr.num_image_entries; ++i) {
            L2IndexImageRecord r{};
            std::memcpy(&r, raw.data() + pos, sizeof(r));
            pos += sizeof(r);
            L2ImageEntry e{};
            std::memcpy(e.image_hash.bytes.data(), r.image_hash, 32);
            e.payload_bytes = r.payload_bytes;
            e.file_bytes = r.file_bytes;
            e.last_access_tick = r.last_access_tick;
            e.crc32c = r.crc32c;
            const auto ip = image_path(e.image_hash);
            const uint64_t actual_sz = std::filesystem::file_size(ip, ec);
            if (ec || actual_sz < kDiskBlockAlign || e.payload_bytes > actual_sz - kDiskBlockAlign) {
                continue;
            }
            e.file_bytes = actual_sz;
            images[e.image_hash] = e;
        }

        return true;
    }

    struct TailScanResult {
        uint64_t valid_tail = 0;
        bool io_error = false;
    };

    // Index every valid slot from start_off on. Distinguishes transient I/O errors from torn tails
    // so an open/read error never triggers ftruncate on potentially valid unindexed records.
    TailScanResult recover_segment_tail(uint32_t seg_id, const std::filesystem::path& path,
                                        uint64_t start_off, uint64_t file_size, bool had_index) {
        TailScanResult res{start_off, false};
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            res.io_error = true;
            return res;
        }
        configure_fd_nocache(fd, owner.config_.use_f_nocache);

        AlignedBuffer slot_buf(kv_slot_bytes);
        uint64_t off = align_up(start_off, kDiskBlockAlign);
        while (file_size >= kv_slot_bytes && off <= file_size - kv_slot_bytes) {
            if (!pread_full(fd, slot_buf.data(), kv_slot_bytes, off)) {
                res.io_error = true;
                break;
            }
            KvPackFooter ftr{};
            std::memcpy(&ftr, slot_buf.data() + owner.config_.kv_page_bytes, sizeof(ftr));
            if (std::memcmp(ftr.magic, kKvPackMagic, 8) != 0 ||
                ftr.payload_bytes != owner.config_.kv_page_bytes) {
                break;
            }
            const uint32_t calc_crc = crc32c(slot_buf.data(), ftr.payload_bytes);
            if (calc_crc != ftr.payload_crc32c) break;

            L2KvEntry e{};
            std::memcpy(e.page_hash.bytes.data(), ftr.page_hash, 32);
            std::memcpy(e.parent_hash.bytes.data(), ftr.parent_hash, 32);
            e.token_offset = ftr.token_offset;
            e.segment_id = seg_id;
            e.file_offset = off;
            e.payload_bytes = ftr.payload_bytes;
            e.slot_bytes = static_cast<uint32_t>(kv_slot_bytes);
            e.created_tick = ftr.created_tick;
            e.last_access_tick = ftr.created_tick;
            e.crc32c = ftr.payload_crc32c;
            e.pinned = (ftr.flags & kFlagPinned) != 0;
            if (ftr.created_tick > owner.tick_) owner.tick_ = ftr.created_tick;

            // If index.bin already holds a newer replacement for our parent at a later
            // (segment_id, file_offset), this unindexed tail slot is a deleted orphan descendant.
            bool skip_deleted_descendant = false;
            if (had_index && e.token_offset > 0) {
                const auto pit = pages.find(e.parent_hash);
                if (pit != pages.end() &&
                    (pit->second.segment_id > seg_id ||
                     (pit->second.segment_id == seg_id && pit->second.file_offset > off))) {
                    skip_deleted_descendant = true;
                }
            }

            if (!skip_deleted_descendant) {
                // A page may have been superseded by a later write of the same hash. Segments are
                // scanned in arbitrary order, so keep whichever payload is newer.
                const auto existing = pages.find(e.page_hash);
                if (existing == pages.end()) {
                    pages.emplace(e.page_hash, e);
                } else {
                    const uint64_t existing_tick = existing->second.created_tick > 0
                                                       ? existing->second.created_tick
                                                       : existing->second.last_access_tick;
                    if (ftr.created_tick >= existing_tick) {
                        existing->second = e;
                    }
                }
            }

            if (segments.find(seg_id) == segments.end()) {
                segments[seg_id] = L2SegmentInfo{seg_id, file_size, 0, 0, 0, ftr.created_tick, {}};
            }
            index_dirty.store(true, std::memory_order_release);
            off += kv_slot_bytes;
        }
        ::close(fd);
        res.valid_tail = off;
        return res;
    }

    void prune_superseded_descendants() {
        std::unordered_set<Hash256> anchored_pages;
        for (const auto& [ah, a] : anchors) {
            Hash256 cur = a.page_hash;
            const uint32_t max_steps = a.seq_len / kKvPageTokens;
            for (uint32_t s = 0; s < max_steps; ++s) {
                const auto it = pages.find(cur);
                if (it == pages.end()) break;
                if (!anchored_pages.insert(cur).second) break;
                if (it->second.token_offset == 0) break;
                cur = it->second.parent_hash;
            }
        }

        std::vector<std::pair<uint32_t, Hash256>> order;
        order.reserve(pages.size());
        for (const auto& [h, e] : pages) {
            if (e.token_offset > 0) order.emplace_back(e.token_offset, h);
        }
        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        std::unordered_set<Hash256> pruned;
        for (const auto& [off, h] : order) {
            if (anchored_pages.find(h) != anchored_pages.end()) continue;
            const auto it = pages.find(h);
            if (it == pages.end()) continue;
            bool drop = false;
            if (pruned.find(it->second.parent_hash) != pruned.end()) {
                drop = true;
            } else {
                const auto pit = pages.find(it->second.parent_hash);
                if (pit != pages.end() && it->second.created_tick > 0 && pit->second.created_tick > 0 &&
                    pit->second.created_tick > it->second.created_tick) {
                    drop = true;
                }
            }
            if (drop) {
                pruned.insert(h);
                pages.erase(it);
                index_dirty.store(true, std::memory_order_release);
            }
        }
    }

    void recover_anchor_file(const Hash256& expected_hash, const std::filesystem::path& path) {
        std::error_code ec;
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        if (ec || fsize < kDiskBlockAlign) return;

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        GdnFileHeader hdr{};
        const bool ok = pread_full(fd, &hdr, sizeof(hdr), 0);
        ::close(fd);
        if (!ok || std::memcmp(hdr.magic, kGdnFileMagic, 8) != 0 ||
            hdr.header_version != kL2FormatVersion) {
            return;
        }
        if (hdr.payload_bytes > fsize - kDiskBlockAlign) return;

        Hash256 ah{};
        std::memcpy(ah.bytes.data(), hdr.anchor_hash, 32);
        if (ah != expected_hash) return;

        L2AnchorEntry e{};
        e.anchor_hash = ah;
        std::memcpy(e.page_hash.bytes.data(), hdr.page_hash, 32);
        e.seq_len = hdr.seq_len;
        e.payload_bytes = hdr.payload_bytes;
        e.file_bytes = fsize;
        e.last_access_tick = hdr.created_tick;
        e.crc32c = hdr.payload_crc32c;
        e.pinned = (hdr.flags & kFlagPinned) != 0;
        if (hdr.created_tick > owner.tick_) owner.tick_ = hdr.created_tick;
        anchors[e.anchor_hash] = e;
        index_dirty.store(true, std::memory_order_release);
    }

    void recover_image_file(const Hash256& expected_hash, const std::filesystem::path& path) {
        std::error_code ec;
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        if (ec || fsize < kDiskBlockAlign) return;

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        ImgFileHeader hdr{};
        const bool ok = pread_full(fd, &hdr, sizeof(hdr), 0);
        ::close(fd);
        if (!ok || std::memcmp(hdr.magic, kImgFileMagic, 8) != 0 ||
            hdr.header_version != kL2FormatVersion) {
            return;
        }
        if (hdr.payload_bytes > fsize - kDiskBlockAlign) return;

        Hash256 ih{};
        std::memcpy(ih.bytes.data(), hdr.image_hash, 32);
        if (ih != expected_hash) return;

        L2ImageEntry e{};
        e.image_hash = ih;
        e.payload_bytes = hdr.payload_bytes;
        e.file_bytes = fsize;
        e.last_access_tick = hdr.created_tick;
        e.crc32c = hdr.payload_crc32c;
        if (hdr.created_tick > owner.tick_) owner.tick_ = hdr.created_tick;
        images[e.image_hash] = e;
        index_dirty.store(true, std::memory_order_release);
    }

    void recompute_segment_and_disk_stats() {
        for (auto& [id, seg] : segments) {
            seg.live_bytes = 0;
            seg.live_entries = 0;
            seg.pinned_count = 0;
            seg.max_access_tick = 0;
            seg.page_hashes.clear();
        }
        for (const auto& [h, e] : pages) {
            auto it = segments.find(e.segment_id);
            if (it == segments.end()) continue;
            it->second.live_bytes += e.slot_bytes;
            it->second.live_entries += 1;
            if (e.pinned) {
                it->second.pinned_count += 1;
            }
            it->second.page_hashes.push_back(h);
            if (e.last_access_tick > it->second.max_access_tick) {
                it->second.max_access_tick = e.last_access_tick;
            }
        }
        physical_bytes = 0;
        anchor_physical_bytes = 0;
        for (const auto& [id, seg] : segments) physical_bytes += seg.file_bytes;
        for (const auto& [h, a] : anchors) {
            physical_bytes += a.file_bytes;
            anchor_physical_bytes += a.file_bytes;
        }
        for (const auto& [h, im] : images) physical_bytes += im.file_bytes;
    }

    // -------------------------------------------------------------------------
    // Atomic Index Snapshot & Persistence
    // -------------------------------------------------------------------------

    void persist_index_snapshot() {
        std::vector<L2IndexSegmentRecord> seg_recs;
        std::vector<L2IndexKvRecord> kv_recs;
        std::vector<L2IndexAnchorRecord> anc_recs;
        std::vector<L2IndexImageRecord> img_recs;
        L2IndexHeader hdr{};
        uint64_t bytes_used = 0;

        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            std::memcpy(hdr.magic, kL2IndexMagic, 8);
            hdr.version = kL2FormatVersion;
            hdr.flags = 0;
            hdr.kv_page_bytes = owner.config_.kv_page_bytes;
            hdr.next_tick = owner.tick_;
            hdr.next_segment_id = next_segment_id;
            hdr.num_segments = static_cast<uint32_t>(segments.size());
            hdr.num_kv_entries = pages.size();
            hdr.num_anchor_entries = anchors.size();
            hdr.num_image_entries = images.size();
            bytes_used = physical_bytes;

            seg_recs.reserve(segments.size());
            for (const auto& [id, s] : segments) {
                seg_recs.push_back(L2IndexSegmentRecord{
                    s.segment_id, s.live_entries, s.file_bytes, s.live_bytes, s.max_access_tick
                });
            }

            kv_recs.reserve(pages.size());
            for (const auto& [h, e] : pages) {
                L2IndexKvRecord r{};
                std::memcpy(r.page_hash, e.page_hash.bytes.data(), 32);
                std::memcpy(r.parent_hash, e.parent_hash.bytes.data(), 32);
                r.token_offset = e.token_offset;
                r.segment_id = e.segment_id;
                r.file_offset = e.file_offset;
                r.payload_bytes = e.payload_bytes;
                r.slot_bytes = e.slot_bytes;
                r.last_access_tick = e.last_access_tick;
                r.crc32c = e.crc32c;
                r.flags = e.pinned ? kFlagPinned : 0u;
                kv_recs.push_back(r);
            }

            anc_recs.reserve(anchors.size());
            for (const auto& [h, a] : anchors) {
                L2IndexAnchorRecord r{};
                std::memcpy(r.anchor_hash, a.anchor_hash.bytes.data(), 32);
                std::memcpy(r.page_hash, a.page_hash.bytes.data(), 32);
                r.seq_len = a.seq_len;
                r.flags = a.pinned ? kFlagPinned : 0u;
                r.payload_bytes = a.payload_bytes;
                r.file_bytes = a.file_bytes;
                r.last_access_tick = a.last_access_tick;
                r.crc32c = a.crc32c;
                anc_recs.push_back(r);
            }

            img_recs.reserve(images.size());
            for (const auto& [h, im] : images) {
                L2IndexImageRecord r{};
                std::memcpy(r.image_hash, im.image_hash.bytes.data(), 32);
                r.payload_bytes = im.payload_bytes;
                r.file_bytes = im.file_bytes;
                r.last_access_tick = im.last_access_tick;
                r.crc32c = im.crc32c;
                img_recs.push_back(r);
            }

            // Clear dirty flag under owner.mu_ BEFORE releasing lock for disk I/O so any
            // foreground pin/unpin/mutation occurring during flush is never lost.
            (void)index_dirty.exchange(false, std::memory_order_acq_rel);
            writes_since_index_save = 0;
        }

        bool index_written = false;
        try {
            const size_t body_bytes =
                sizeof(L2IndexHeader) +
                seg_recs.size() * sizeof(L2IndexSegmentRecord) +
                kv_recs.size() * sizeof(L2IndexKvRecord) +
                anc_recs.size() * sizeof(L2IndexAnchorRecord) +
                img_recs.size() * sizeof(L2IndexImageRecord);
            std::vector<uint8_t> buf(body_bytes + 32);

            size_t pos = 0;
            std::memcpy(buf.data() + pos, &hdr, sizeof(hdr));
            pos += sizeof(hdr);
            if (!seg_recs.empty()) {
                const size_t nb = seg_recs.size() * sizeof(L2IndexSegmentRecord);
                std::memcpy(buf.data() + pos, seg_recs.data(), nb);
                pos += nb;
            }
            if (!kv_recs.empty()) {
                const size_t nb = kv_recs.size() * sizeof(L2IndexKvRecord);
                std::memcpy(buf.data() + pos, kv_recs.data(), nb);
                pos += nb;
            }
            if (!anc_recs.empty()) {
                const size_t nb = anc_recs.size() * sizeof(L2IndexAnchorRecord);
                std::memcpy(buf.data() + pos, anc_recs.data(), nb);
                pos += nb;
            }
            if (!img_recs.empty()) {
                const size_t nb = img_recs.size() * sizeof(L2IndexImageRecord);
                std::memcpy(buf.data() + pos, img_recs.data(), nb);
                pos += nb;
            }

            const Hash256 digest = blake3(buf.data(), body_bytes);
            std::memcpy(buf.data() + body_bytes, digest.bytes.data(), 32);

            index_written =
                atomic_write_bytes(root_dir / "index.bin", buf.data(), buf.size(), false, false);

            // Emit lightweight human-readable metadata summary using hm::JsonValue.
            JsonValue meta = JsonValue::object();
            meta.set("format_version", static_cast<int64_t>(kL2FormatVersion));
            meta.set("kv_page_tokens", static_cast<int64_t>(kKvPageTokens));
            meta.set("kv_page_bytes", static_cast<int64_t>(hdr.kv_page_bytes));
            meta.set("kv_pages_indexed", static_cast<int64_t>(hdr.num_kv_entries));
            meta.set("gdn_anchors_indexed", static_cast<int64_t>(hdr.num_anchor_entries));
            meta.set("images_indexed", static_cast<int64_t>(hdr.num_image_entries));
            meta.set("segments_count", static_cast<int64_t>(hdr.num_segments));
            meta.set("l2_bytes_used", static_cast<int64_t>(bytes_used));
            const std::string meta_str = meta.dump(2);
            (void)atomic_write_bytes(root_dir / "meta.json", meta_str.data(), meta_str.size(),
                                     false, false);
        } catch (...) {
            index_dirty.store(true, std::memory_order_release);
            throw;
        }
        if (!index_written) {
            index_dirty.store(true, std::memory_order_release);
        }
    }

    // -------------------------------------------------------------------------
    // Background Async Write-Through Thread
    // -------------------------------------------------------------------------

    bool ensure_active_segment_open(size_t bytes_needed) {
        if (active_seg_fd >= 0 &&
            active_seg_offset + bytes_needed <= effective_segment_bytes) {
            return true;
        }
        if (active_seg_fd >= 0) {
            ::close(active_seg_fd);
            active_seg_fd = -1;
            active_seg_id = UINT32_MAX;
        }

        uint32_t new_id = 0;
        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            new_id = next_segment_id++;
        }
        const auto p = segment_path(new_id);
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        configure_fd_nocache(fd, owner.config_.use_f_nocache);
        try {
            std::lock_guard<std::mutex> lk(owner.mu_);
            segments[new_id] = L2SegmentInfo{new_id, 0, 0, 0, 0, 0, {}};
        } catch (...) {
            ::close(fd);
            throw;
        }
        active_seg_id = new_id;
        active_seg_fd = fd;
        active_seg_offset = 0;
        return true;
    }

    // Release the L1 ref held for each page of a finished (or failed) write batch.
    void release_written_pages_locked(const std::vector<WriteTask>& batch) {
        for (const auto& t : batch) {
            if (auto it = owner.l1_pages_.find(t.key_hash); it != owner.l1_pages_.end()) {
                it->second.l2_queued = false;
            }
            owner.release_page_hash_locked(t.key_hash);
            if (owner.inflight_l2_page_writes_ > 0) {
                --owner.inflight_l2_page_writes_;
            }
        }
    }

    void process_kv_batch(const std::vector<WriteTask>& batch) {
        if (batch.empty()) return;

        std::vector<L2KvEntry> committed_entries;
        try {
            // Filter out pages already present in L2 (avoid duplicate SSD writes).
            std::vector<const WriteTask*> to_write;
            to_write.reserve(batch.size());
            {
                std::lock_guard<std::mutex> lk(owner.mu_);
                for (const auto& t : batch) {
                    if (pages.find(t.key_hash) == pages.end()) {
                        to_write.push_back(&t);
                    }
                }
            }

            committed_entries.reserve(to_write.size());

            if (!to_write.empty() && owner.storage_ != nullptr) {
                const size_t total_bytes = to_write.size() * kv_slot_bytes;
                if (ensure_active_segment_open(total_bytes)) {
                    write_staging.ensure(total_bytes);
                    const size_t payload_bytes = owner.config_.kv_page_bytes;
                    const uint64_t base_offset = active_seg_offset;

                    for (size_t i = 0; i < to_write.size(); ++i) {
                        const WriteTask& t = *to_write[i];
                        uint8_t* slot = write_staging.data() + i * kv_slot_bytes;
                        if (const uint8_t* direct = owner.storage_->direct_page_ptr(t.page_id)) {
                            std::memcpy(slot, direct, payload_bytes);
                        } else {
                            owner.storage_->read_page_bytes(t.page_id, slot, payload_bytes);
                        }

                        const uint32_t c = crc32c(slot, payload_bytes);

                        KvPackFooter ftr{};
                        std::memcpy(ftr.magic, kKvPackMagic, 8);
                        std::memcpy(ftr.page_hash, t.key_hash.bytes.data(), 32);
                        std::memcpy(ftr.parent_hash, t.parent_or_page_hash.bytes.data(), 32);
                        ftr.token_offset = t.token_offset_or_seq_len;
                        ftr.payload_bytes = static_cast<uint32_t>(payload_bytes);
                        ftr.created_tick = t.tick;
                        ftr.payload_crc32c = c;
                        ftr.flags = t.pinned ? kFlagPinned : 0u;
                        std::memcpy(slot + payload_bytes, &ftr, sizeof(ftr));

                        const size_t tail_pad = kv_slot_bytes - (payload_bytes + sizeof(ftr));
                        if (tail_pad > 0) {
                            std::memset(slot + payload_bytes + sizeof(ftr), 0, tail_pad);
                        }

                        L2KvEntry e{};
                        e.page_hash = t.key_hash;
                        e.parent_hash = t.parent_or_page_hash;
                        e.token_offset = t.token_offset_or_seq_len;
                        e.segment_id = active_seg_id;
                        e.file_offset = base_offset + static_cast<uint64_t>(i) * kv_slot_bytes;
                        e.payload_bytes = static_cast<uint32_t>(payload_bytes);
                        e.slot_bytes = static_cast<uint32_t>(kv_slot_bytes);
                        e.last_access_tick = t.tick;
                        e.crc32c = c;
                        e.pinned = t.pinned;
                        committed_entries.push_back(e);
                    }

                    if (pwrite_full(active_seg_fd, write_staging.data(), total_bytes, base_offset)) {
                        active_seg_offset += total_bytes;
                    } else {
                        committed_entries.clear();
                    }
                }
            }
        } catch (...) {
            // Never allow an I/O or allocation failure to terminate writer_thread or leak L1 refs.
            committed_entries.clear();
        }

        // Update L2 index & release L1 write-through refs atomically.
        std::vector<std::filesystem::path> files_to_unlink;
        bool refs_released = false;
        try {
            std::lock_guard<std::mutex> lk(owner.mu_);
            if (!committed_entries.empty()) {
                auto& seg = segments[active_seg_id];
                const uint64_t added_bytes =
                    static_cast<uint64_t>(committed_entries.size()) * kv_slot_bytes;
                seg.file_bytes += added_bytes;
                physical_bytes += added_bytes;

                for (auto e : committed_entries) {
                    if (auto l1_it = owner.l1_pages_.find(e.page_hash);
                        l1_it != owner.l1_pages_.end()) {
                        e.pinned = l1_it->second.pinned;
                    }
                    auto [it, inserted] = pages.emplace(e.page_hash, e);
                    if (inserted) {
                        seg.live_bytes += e.slot_bytes;
                        seg.live_entries += 1;
                        if (e.pinned) {
                            seg.pinned_count += 1;
                        }
                        seg.page_hashes.push_back(e.page_hash);
                        if (e.last_access_tick > seg.max_access_tick) {
                            seg.max_access_tick = e.last_access_tick;
                        }
                        ++pages_written;
                    }
                }
                index_dirty.store(true, std::memory_order_release);
                writes_since_index_save += committed_entries.size();
            }

            release_written_pages_locked(batch);
            refs_released = true;

            enforce_l2_budget_locked(files_to_unlink);
        } catch (...) {
            if (!refs_released) {
                std::lock_guard<std::mutex> lk(owner.mu_);
                release_written_pages_locked(batch);
            }
        }
        owner.l1_page_released_cv_.notify_all();

        for (const auto& p : files_to_unlink) {
            ::unlink(p.c_str());
        }
    }

    void process_anchor_write(const WriteTask& t) {
        if (!t.blob) return;
        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            if (anchors.find(t.key_hash) != anchors.end()) return;
            // Verify the full KV page chain actually made it into L2 before publishing the anchor
            // (a prior KV write failure or segment eviction must not leave an un-restorable anchor).
            if (!owner.verify_l2_chain_locked(t.parent_or_page_hash, t.token_offset_or_seq_len)) {
                return;
            }
        }

        const size_t payload_bytes = t.blob->size();
        const size_t padded_payload = align_up(payload_bytes, kDiskBlockAlign);
        const size_t total_file_bytes = kDiskBlockAlign + padded_payload;
        const uint32_t c = crc32c(t.blob->data(), payload_bytes);

        GdnFileHeader hdr{};
        std::memcpy(hdr.magic, kGdnFileMagic, 8);
        std::memcpy(hdr.anchor_hash, t.key_hash.bytes.data(), 32);
        std::memcpy(hdr.page_hash, t.parent_or_page_hash.bytes.data(), 32);
        hdr.seq_len = t.token_offset_or_seq_len;
        hdr.flags = t.pinned ? kFlagPinned : 0u;
        hdr.payload_bytes = payload_bytes;
        hdr.created_tick = t.tick;
        hdr.payload_crc32c = c;
        hdr.header_version = kL2FormatVersion;

        const auto target = anchor_path(t.key_hash);
        const auto tmp = anchors_dir / (".tmp_" + t.key_hash.to_hex() + ".gdn");

        // Allocate staging buffers BEFORE ::open so allocation exceptions never leak fd.
        AlignedBuffer hdr_block(kDiskBlockAlign);
        std::memset(hdr_block.data(), 0, kDiskBlockAlign);
        std::memcpy(hdr_block.data(), &hdr, sizeof(hdr));
        const size_t chunk_cap = kMaxReadRunBytes;
        if (padded_payload > 0) {
            write_staging.ensure(std::min(padded_payload, chunk_cap));
        }

        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        configure_fd_nocache(fd, owner.config_.use_f_nocache);

        bool ok = pwrite_full(fd, hdr_block.data(), kDiskBlockAlign, 0);
        if (ok && padded_payload > 0) {
            // Write in 4 MiB aligned chunks to keep write_staging bounded even for 128 MiB anchors.
            size_t off = 0;
            while (ok && off < padded_payload) {
                const size_t this_chunk = std::min(chunk_cap, padded_payload - off);
                const size_t copy_len =
                    (off < payload_bytes) ? std::min(this_chunk, payload_bytes - off) : 0;
                if (copy_len > 0) {
                    std::memcpy(write_staging.data(), t.blob->data() + off, copy_len);
                }
                if (copy_len < this_chunk) {
                    std::memset(write_staging.data() + copy_len, 0, this_chunk - copy_len);
                }
                ok = pwrite_full(fd, write_staging.data(), this_chunk, kDiskBlockAlign + off);
                off += this_chunk;
            }
        }
        ::close(fd);

        if (!ok || ::rename(tmp.c_str(), target.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return;
        }

        std::vector<std::filesystem::path> files_to_unlink;
        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            if (!owner.verify_l2_chain_locked(t.parent_or_page_hash, t.token_offset_or_seq_len)) {
                files_to_unlink.push_back(target);
            } else {
                L2AnchorEntry e{};
                e.anchor_hash = t.key_hash;
                e.page_hash = t.parent_or_page_hash;
                e.seq_len = t.token_offset_or_seq_len;
                e.payload_bytes = payload_bytes;
                e.file_bytes = total_file_bytes;
                e.last_access_tick = t.tick;
                e.crc32c = c;
                e.pinned = t.pinned;
                if (auto l1_ait = owner.l1_anchors_.find(e.anchor_hash);
                    l1_ait != owner.l1_anchors_.end()) {
                    e.pinned = l1_ait->second.pinned;
                }
                auto [it, inserted] = anchors.emplace(e.anchor_hash, e);
                if (inserted) {
                    physical_bytes += total_file_bytes;
                    anchor_physical_bytes += total_file_bytes;
                    ++anchors_written;
                    index_dirty.store(true, std::memory_order_release);
                    ++writes_since_index_save;
                }
                enforce_l2_budget_locked(files_to_unlink);
            }
        }
        for (const auto& p : files_to_unlink) {
            ::unlink(p.c_str());
        }
    }

    void process_image_write(const WriteTask& t) {
        if (!t.blob) return;
        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            if (images.find(t.key_hash) != images.end()) return;
        }

        const size_t payload_bytes = t.blob->size();
        const size_t padded_payload = align_up(payload_bytes, kDiskBlockAlign);
        const size_t total_file_bytes = kDiskBlockAlign + padded_payload;
        const uint32_t c = crc32c(t.blob->data(), payload_bytes);

        ImgFileHeader hdr{};
        std::memcpy(hdr.magic, kImgFileMagic, 8);
        std::memcpy(hdr.image_hash, t.key_hash.bytes.data(), 32);
        hdr.payload_bytes = payload_bytes;
        hdr.created_tick = t.tick;
        hdr.payload_crc32c = c;
        hdr.header_version = kL2FormatVersion;

        const auto target = image_path(t.key_hash);
        const auto tmp = images_dir / (".tmp_" + t.key_hash.to_hex() + ".emb");

        AlignedBuffer buf(total_file_bytes);
        std::memset(buf.data(), 0, kDiskBlockAlign);
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        if (payload_bytes > 0) {
            std::memcpy(buf.data() + kDiskBlockAlign, t.blob->data(), payload_bytes);
        }
        if (padded_payload > payload_bytes) {
            std::memset(buf.data() + kDiskBlockAlign + payload_bytes, 0,
                        padded_payload - payload_bytes);
        }

        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        configure_fd_nocache(fd, owner.config_.use_f_nocache);
        const bool ok = pwrite_full(fd, buf.data(), total_file_bytes, 0);
        ::close(fd);

        if (!ok || ::rename(tmp.c_str(), target.c_str()) != 0) {
            ::unlink(tmp.c_str());
            return;
        }

        std::vector<std::filesystem::path> files_to_unlink;
        {
            std::lock_guard<std::mutex> lk(owner.mu_);
            L2ImageEntry e{};
            e.image_hash = t.key_hash;
            e.payload_bytes = payload_bytes;
            e.file_bytes = total_file_bytes;
            e.last_access_tick = t.tick;
            e.crc32c = c;
            auto [it, inserted] = images.emplace(e.image_hash, e);
            if (inserted) {
                physical_bytes += total_file_bytes;
                index_dirty.store(true, std::memory_order_release);
                ++writes_since_index_save;
            }
            enforce_l2_budget_locked(files_to_unlink);
        }
        for (const auto& p : files_to_unlink) {
            ::unlink(p.c_str());
        }
    }

    // Evict oldest L2 entries/segments to keep physical_bytes <= max_l2_bytes
    // and keep anchors within max_l2_anchor_ratio of max_l2_bytes.
    void enforce_l2_budget_locked(std::vector<std::filesystem::path>& files_to_unlink) {
        if (owner.config_.max_l2_anchor_ratio > 0.0 && owner.config_.max_l2_anchor_ratio < 1.0 &&
            owner.config_.max_l2_bytes > 0) {
            const uint64_t max_anchor_bytes = static_cast<uint64_t>(
                static_cast<double>(owner.config_.max_l2_bytes) * owner.config_.max_l2_anchor_ratio);
            while (anchor_physical_bytes > max_anchor_bytes) {
                uint64_t oldest_anc_tick = UINT64_MAX;
                Hash256 oldest_anc_key{};
                bool has_anc = false;
                for (const auto& [h, a] : anchors) {
                    if (!a.pinned && a.last_access_tick < oldest_anc_tick) {
                        oldest_anc_tick = a.last_access_tick;
                        oldest_anc_key = h;
                        has_anc = true;
                    }
                }
                if (!has_anc) break;
                auto it = anchors.find(oldest_anc_key);
                if (it == anchors.end()) break;
                const uint64_t fb = it->second.file_bytes;
                physical_bytes = (physical_bytes >= fb) ? (physical_bytes - fb) : 0;
                anchor_physical_bytes = (anchor_physical_bytes >= fb) ? (anchor_physical_bytes - fb) : 0;
                files_to_unlink.push_back(anchor_path(oldest_anc_key));
                anchors.erase(it);
                ++evictions;
                index_dirty.store(true, std::memory_order_release);
            }
        }

        while (physical_bytes > owner.config_.max_l2_bytes) {
            // Find oldest unpinned anchor, oldest image, and oldest sealed unpinned segment.
            uint64_t oldest_anc_tick = UINT64_MAX;
            Hash256 oldest_anc_key{};
            bool has_anc = false;
            for (const auto& [h, a] : anchors) {
                if (!a.pinned && a.last_access_tick < oldest_anc_tick) {
                    oldest_anc_tick = a.last_access_tick;
                    oldest_anc_key = h;
                    has_anc = true;
                }
            }

            uint64_t oldest_img_tick = UINT64_MAX;
            Hash256 oldest_img_key{};
            bool has_img = false;
            for (const auto& [h, im] : images) {
                if (im.last_access_tick < oldest_img_tick) {
                    oldest_img_tick = im.last_access_tick;
                    oldest_img_key = h;
                    has_img = true;
                }
            }

            uint64_t oldest_seg_tick = UINT64_MAX;
            uint32_t oldest_seg_id = UINT32_MAX;
            bool has_seg = false;
            for (const auto& [sid, seg] : segments) {
                if (sid == active_seg_id) continue; // Never retire currently open write segment
                if (seg.pinned_count > 0) continue; // Never evict segments holding pinned KV pages
                if (seg.max_access_tick < oldest_seg_tick) {
                    oldest_seg_tick = seg.max_access_tick;
                    oldest_seg_id = sid;
                    has_seg = true;
                }
            }

            if (!has_anc && !has_img && !has_seg) break;

            if (has_anc && (!has_seg || oldest_anc_tick <= oldest_seg_tick) &&
                (!has_img || oldest_anc_tick <= oldest_img_tick)) {
                auto it = anchors.find(oldest_anc_key);
                if (it != anchors.end()) {
                    const uint64_t fb = it->second.file_bytes;
                    physical_bytes = (physical_bytes >= fb) ? (physical_bytes - fb) : 0;
                    anchor_physical_bytes = (anchor_physical_bytes >= fb) ? (anchor_physical_bytes - fb) : 0;
                    files_to_unlink.push_back(anchor_path(oldest_anc_key));
                    anchors.erase(it);
                    ++evictions;
                    index_dirty.store(true, std::memory_order_release);
                }
            } else if (has_img && (!has_seg || oldest_img_tick <= oldest_seg_tick)) {
                auto it = images.find(oldest_img_key);
                if (it != images.end()) {
                    physical_bytes =
                        (physical_bytes >= it->second.file_bytes)
                            ? (physical_bytes - it->second.file_bytes)
                            : 0;
                    files_to_unlink.push_back(image_path(oldest_img_key));
                    images.erase(it);
                    ++evictions;
                    index_dirty.store(true, std::memory_order_release);
                }
            } else if (has_seg) {
                // Retire the oldest sealed unpinned segment in O(pages_in_segment).
                auto sit = segments.find(oldest_seg_id);
                if (sit != segments.end()) {
                    for (const Hash256& h : sit->second.page_hashes) {
                        auto pit = pages.find(h);
                        if (pit != pages.end() && pit->second.segment_id == oldest_seg_id) {
                            pages.erase(pit);
                            ++evictions;
                        }
                    }
                    physical_bytes =
                        (physical_bytes >= sit->second.file_bytes)
                            ? (physical_bytes - sit->second.file_bytes)
                            : 0;
                    drop_segment_read_fd(oldest_seg_id);
                    files_to_unlink.push_back(segment_path(oldest_seg_id));
                    segments.erase(sit);
                    index_dirty.store(true, std::memory_order_release);
                }
            } else {
                break;
            }
        }
    }

    void writer_loop() {
        std::vector<WriteTask> kv_batch;
        kv_batch.reserve(kMaxWriteBatchPages);

        while (true) {
            kv_batch.clear();
            std::optional<WriteTask> single_task;
            uint64_t pending_flush_req = 0;

            {
                std::unique_lock<std::mutex> qlk(queue_mu);
                writer_cv.wait(qlk, [&] {
                    return stop_writer || !queue.empty() || flush_done_id < flush_req_id;
                });

                if (!queue.empty()) {
                    writer_busy = true;
                    if (queue.front().kind == WriteKind::KvPage) {
                        while (!queue.empty() &&
                               queue.front().kind == WriteKind::KvPage &&
                               kv_batch.size() < kMaxWriteBatchPages) {
                            kv_batch.push_back(std::move(queue.front()));
                            queue.pop_front();
                        }
                    } else {
                        single_task = std::move(queue.front());
                        queue.pop_front();
                    }
                } else {
                    if (flush_done_id < flush_req_id) {
                        pending_flush_req = flush_req_id;
                        writer_busy = true;
                    } else if (stop_writer) {
                        break;
                    }
                }
            }

            try {
                if (!kv_batch.empty()) {
                    process_kv_batch(kv_batch);
                } else if (single_task.has_value()) {
                    if (single_task->kind == WriteKind::GdnAnchor) {
                        process_anchor_write(*single_task);
                    } else if (single_task->kind == WriteKind::ImageEmbedding) {
                        process_image_write(*single_task);
                    }
                }
            } catch (...) {
                // Keep writer_thread alive so flush_cv never deadlocks and server never terminates.
            }
            if (single_task.has_value() && single_task->kind == WriteKind::GdnAnchor) {
                std::lock_guard<std::mutex> lk(owner.mu_);
                queued_anchors.erase(single_task->key_hash);
            }

            bool need_index_save = false;
            {
                std::lock_guard<std::mutex> qlk(queue_mu);
                const bool dirty = index_dirty.load(std::memory_order_acquire);
                if (pending_flush_req > 0) {
                    need_index_save = dirty;
                } else if (queue.empty() && dirty && writes_since_index_save >= 64) {
                    need_index_save = true;
                }
            }

            if (need_index_save) {
                try {
                    persist_index_snapshot();
                } catch (...) {
                    // persist_index_snapshot already restored index_dirty = true.
                }
            }

            {
                std::unique_lock<std::mutex> qlk(queue_mu);
                writer_busy = false;
                if (pending_flush_req > 0 && flush_done_id < pending_flush_req) {
                    flush_done_id = pending_flush_req;
                    flush_cv.notify_all();
                }
                if (stop_writer && queue.empty()) {
                    if (index_dirty.load(std::memory_order_acquire)) {
                        qlk.unlock();
                        try {
                            persist_index_snapshot();
                        } catch (...) {
                        }
                        qlk.lock();
                    }
                    break;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Parallel Coalesced F_NOCACHE Cold Restore (KV pages + GDN anchor)
    // -------------------------------------------------------------------------

    bool restore_kv_pages(const std::vector<RestoreKvTask>& tasks,
                          std::vector<RestoreFailReason>& fail_reasons) {
        if (tasks.empty() || owner.storage_ == nullptr) return true;

        // Sort task indices by (segment_id, file_offset) to coalesce contiguous runs.
        std::vector<size_t> order(tasks.size());
        for (size_t i = 0; i < tasks.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& ea = tasks[a].entry;
            const auto& eb = tasks[b].entry;
            if (ea.segment_id != eb.segment_id) return ea.segment_id < eb.segment_id;
            return ea.file_offset < eb.file_offset;
        });

        struct CoalescedRun {
            uint32_t segment_id = 0;
            uint64_t start_offset = 0;
            size_t total_bytes = 0;
            size_t order_begin = 0;
            size_t order_end = 0;
        };

        const size_t max_run = std::max<size_t>(kMaxReadRunBytes, kv_slot_bytes);
        std::vector<CoalescedRun> runs;
        runs.reserve(tasks.size() / 8 + 1);

        size_t i = 0;
        while (i < order.size()) {
            const auto& first = tasks[order[i]].entry;
            CoalescedRun run{};
            run.segment_id = first.segment_id;
            run.start_offset = first.file_offset;
            run.total_bytes = first.slot_bytes;
            run.order_begin = i;
            size_t j = i + 1;
            while (j < order.size()) {
                const auto& next = tasks[order[j]].entry;
                if (next.segment_id != run.segment_id) break;
                if (next.file_offset != run.start_offset + run.total_bytes) break;
                if (run.total_bytes + next.slot_bytes > max_run) break;
                run.total_bytes += next.slot_bytes;
                ++j;
            }
            run.order_end = j;
            runs.push_back(run);
            i = j;
        }

        std::atomic<bool> any_error{false};
        const size_t expected_payload = owner.config_.kv_page_bytes;
        const bool verify_crc = owner.config_.verify_l2_checksums;

        io_pool->run(runs.size(), [&](uint32_t /*tid*/, size_t run_idx, AlignedBuffer& buf) {
            const auto& run = runs[run_idx];
            // Acquire FD lazily per run via the 64-entry LRU cache to prevent EMFILE on >256 segments.
            int open_err = 0;
            auto fd = get_segment_read_fd(run.segment_id, &open_err);
            if (!fd || fd->fd < 0) {
                any_error.store(true, std::memory_order_relaxed);
                const RestoreFailReason reason =
                    (open_err == ENOENT) ? RestoreFailReason::Missing : RestoreFailReason::Corrupt;
                for (size_t k = run.order_begin; k < run.order_end; ++k) {
                    fail_reasons[order[k]] = reason;
                }
                return;
            }

            buf.ensure(run.total_bytes);
            if (!pread_full(fd->fd, buf.data(), run.total_bytes, run.start_offset)) {
                any_error.store(true, std::memory_order_relaxed);
                for (size_t k = run.order_begin; k < run.order_end; ++k) {
                    fail_reasons[order[k]] = RestoreFailReason::Corrupt;
                }
                return;
            }

            for (size_t k = run.order_begin; k < run.order_end; ++k) {
                const size_t task_idx = order[k];
                const auto& task = tasks[task_idx];
                const uint64_t rel_off = task.entry.file_offset - run.start_offset;
                if (rel_off > run.total_bytes ||
                    expected_payload + sizeof(KvPackFooter) > run.total_bytes - rel_off) {
                    fail_reasons[task_idx] = RestoreFailReason::Corrupt;
                    any_error.store(true, std::memory_order_relaxed);
                    continue;
                }
                const uint8_t* slot = buf.data() + rel_off;

                KvPackFooter ftr{};
                std::memcpy(&ftr, slot + expected_payload, sizeof(ftr));
                bool valid = (std::memcmp(ftr.magic, kKvPackMagic, 8) == 0 &&
                              ftr.payload_bytes == expected_payload &&
                              std::memcmp(ftr.page_hash, task.entry.page_hash.bytes.data(), 32) == 0);
                if (valid && verify_crc) {
                    const uint32_t c = crc32c(slot, expected_payload);
                    if (c != ftr.payload_crc32c) valid = false;
                }
                if (!valid) {
                    fail_reasons[task_idx] = RestoreFailReason::Corrupt;
                    any_error.store(true, std::memory_order_relaxed);
                    continue;
                }

                if (uint8_t* direct = owner.storage_->direct_page_ptr(task.page_id)) {
                    std::memcpy(direct, slot, expected_payload);
                } else {
                    owner.storage_->write_page_bytes(task.page_id, slot, expected_payload);
                }
            }
        });

        return !any_error.load(std::memory_order_relaxed);
    }

    std::shared_ptr<const std::vector<uint8_t>> restore_anchor_blob(
        const L2AnchorEntry& entry, RestoreFailReason* out_reason = nullptr) {
        if (out_reason) *out_reason = RestoreFailReason::Ok;
        const auto p = anchor_path(entry.anchor_hash);
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            if (out_reason) {
                *out_reason =
                    (errno == ENOENT) ? RestoreFailReason::Missing : RestoreFailReason::Corrupt;
            }
            return nullptr;
        }
        configure_fd_nocache(fd, owner.config_.use_f_nocache);
        auto shared_fd = std::make_shared<SharedFd>(fd);

        AlignedBuffer hdr_buf(kDiskBlockAlign);
        if (!pread_full(shared_fd->fd, hdr_buf.data(), kDiskBlockAlign, 0)) {
            if (out_reason) *out_reason = RestoreFailReason::Corrupt;
            return nullptr;
        }
        GdnFileHeader hdr{};
        std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kGdnFileMagic, 8) != 0 ||
            hdr.header_version != kL2FormatVersion ||
            hdr.payload_bytes != entry.payload_bytes ||
            std::memcmp(hdr.anchor_hash, entry.anchor_hash.bytes.data(), 32) != 0) {
            if (out_reason) *out_reason = RestoreFailReason::Corrupt;
            return nullptr;
        }

        auto out = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(hdr.payload_bytes));
        if (hdr.payload_bytes == 0) {
            return out;
        }

        const size_t padded_payload = align_up(static_cast<size_t>(hdr.payload_bytes), kDiskBlockAlign);
        const size_t chunk_size = kMaxReadRunBytes;
        const size_t num_chunks = (padded_payload + chunk_size - 1) / chunk_size;

        std::atomic<bool> io_ok{true};
        io_pool->run(num_chunks, [&](uint32_t /*tid*/, size_t chunk_idx, AlignedBuffer& buf) {
            const size_t off = chunk_idx * chunk_size;
            const size_t read_len = std::min(chunk_size, padded_payload - off);
            buf.ensure(read_len);
            if (!pread_full(shared_fd->fd, buf.data(), read_len, kDiskBlockAlign + off)) {
                io_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (off < hdr.payload_bytes) {
                const size_t copy_len =
                    std::min<size_t>(read_len, static_cast<size_t>(hdr.payload_bytes) - off);
                std::memcpy(out->data() + off, buf.data(), copy_len);
            }
        });

        if (!io_ok.load(std::memory_order_relaxed)) {
            if (out_reason) *out_reason = RestoreFailReason::Corrupt;
            return nullptr;
        }

        if (owner.config_.verify_l2_checksums) {
            const uint32_t c = crc32c(out->data(), out->size());
            if (c != hdr.payload_crc32c) {
                if (out_reason) *out_reason = RestoreFailReason::Corrupt;
                return nullptr;
            }
        }
        return out;
    }

    std::shared_ptr<const std::vector<uint8_t>> restore_image_blob(
        const L2ImageEntry& entry, RestoreFailReason* out_reason = nullptr) {
        if (out_reason) *out_reason = RestoreFailReason::Ok;
        const auto p = image_path(entry.image_hash);
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            if (out_reason) {
                *out_reason =
                    (errno == ENOENT) ? RestoreFailReason::Missing : RestoreFailReason::Corrupt;
            }
            return nullptr;
        }
        configure_fd_nocache(fd, owner.config_.use_f_nocache);
        auto shared_fd = std::make_shared<SharedFd>(fd);

        const size_t total = kDiskBlockAlign + align_up(static_cast<size_t>(entry.payload_bytes), kDiskBlockAlign);
        AlignedBuffer buf(total);
        if (!pread_full(shared_fd->fd, buf.data(), total, 0)) {
            if (out_reason) *out_reason = RestoreFailReason::Corrupt;
            return nullptr;
        }

        ImgFileHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kImgFileMagic, 8) != 0 ||
            hdr.payload_bytes != entry.payload_bytes ||
            std::memcmp(hdr.image_hash, entry.image_hash.bytes.data(), 32) != 0) {
            if (out_reason) *out_reason = RestoreFailReason::Corrupt;
            return nullptr;
        }
        if (owner.config_.verify_l2_checksums) {
            const uint32_t c = crc32c(buf.data() + kDiskBlockAlign, static_cast<size_t>(hdr.payload_bytes));
            if (c != hdr.payload_crc32c) {
                if (out_reason) *out_reason = RestoreFailReason::Corrupt;
                return nullptr;
            }
        }
        auto out = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(hdr.payload_bytes));
        if (hdr.payload_bytes > 0) {
            std::memcpy(out->data(), buf.data() + kDiskBlockAlign, static_cast<size_t>(hdr.payload_bytes));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// PrefixCache Implementation
// -----------------------------------------------------------------------------

PrefixCache::PrefixCache(PrefixCacheConfig config, KvPageStorageAdapter* storage)
    : config_(std::move(config)), storage_(storage) {
    if (config_.max_l1_pages == 0) {
        throw std::invalid_argument("PrefixCacheConfig::max_l1_pages must be > 0");
    }
    if (config_.kv_page_bytes == 0) {
        throw std::invalid_argument("PrefixCacheConfig::kv_page_bytes must be > 0");
    }
    if (config_.anchor_interval > 0 && (config_.anchor_interval % kKvPageTokens) != 0) {
        throw std::invalid_argument("PrefixCacheConfig::anchor_interval must be a multiple of 64");
    }

    free_page_ids_.reserve(config_.max_l1_pages);
    for (uint32_t i = config_.max_l1_pages; i > 0; --i) {
        free_page_ids_.push_back(i - 1);
    }
    l1_id_to_hash_.resize(config_.max_l1_pages);
    l1_pages_.reserve(config_.max_l1_pages);

    if (!config_.namespace_fingerprint.empty()) {
        Blake3Hasher h;
        static constexpr std::string_view kDomain = "HM_KV_NS_V1:";
        h.update(kDomain.data(), kDomain.size());
        h.update(config_.namespace_fingerprint.data(), config_.namespace_fingerprint.size());
        namespace_hash_ = h.finalize();
        has_namespace_ = true;
    }

    // Always allocate L2Store so per-page PageSlotState tracking works even when enable_l2 == false
    // (when disabled, L2Store creates no directories, threads, or I/O pools).
    l2_ = std::make_unique<L2Store>(*this, config_);
}

Hash256 PrefixCache::apply_namespace(const Hash256& root_hash) const noexcept {
    if (!has_namespace_) return root_hash;
    Blake3Hasher h;
    static constexpr std::string_view kDomain = "HM_KV_NS_ROOT_V1:";
    h.update(kDomain.data(), kDomain.size());
    h.update(namespace_hash_.bytes.data(), namespace_hash_.bytes.size());
    h.update(root_hash.bytes.data(), root_hash.bytes.size());
    return h.finalize();
}

bool PrefixCache::l2_active() const noexcept {
    return l2_ != nullptr && l2_->enabled;
}

PrefixCache::~PrefixCache() {
    // Destroy L2Store first (flushes pending writes & joins background thread cleanly).
    l2_.reset();
}

void PrefixCache::insert_evictable_leaf_locked(const L1PageNode& node) {
    if (is_evictable_leaf(node)) {
        evictable_leaves_.emplace(node.last_access_tick, node.page_hash);
    }
}

void PrefixCache::erase_evictable_leaf_locked(const L1PageNode& node) {
    if (is_evictable_leaf(node)) {
        evictable_leaves_.erase({node.last_access_tick, node.page_hash});
    }
}

bool PrefixCache::evict_one_l1_page_locked() {
    if (evictable_leaves_.empty()) return false;

    const auto [tick_val, victim_hash] = *evictable_leaves_.begin();
    (void)tick_val;
    evictable_leaves_.erase(evictable_leaves_.begin());

    auto it = l1_pages_.find(victim_hash);
    if (it == l1_pages_.end()) return false;

    const uint32_t freed_id = it->second.page_id;
    const Hash256 parent_hash = it->second.parent_hash;

    l1_pages_.erase(it);
    if (freed_id < l1_id_to_hash_.size()) {
        l1_id_to_hash_[freed_id].reset();
    }
    l2_->page_slot_states[freed_id] = PageSlotState::Free;
    free_page_ids_.push_back(freed_id);
    ++l1_evictions_;

    // Decrement parent's child_count; if parent becomes an unpinned zero-ref leaf, mark evictable.
    if (!parent_hash.is_zero()) {
        auto pit = l1_pages_.find(parent_hash);
        if (pit != l1_pages_.end() && pit->second.child_count > 0) {
            --pit->second.child_count;
            insert_evictable_leaf_locked(pit->second);
        }
    }
    return true;
}

void PrefixCache::evict_l1_anchors_if_needed_locked() {
    // Two independent LRU pools: ephemeral (L1-only) anchors never push out persistent ones,
    // and a full persistent pool still leaves room for a few ephemeral prefixes.
    const size_t ephemeral_cap = std::min<uint32_t>(
        std::clamp<uint32_t>(config_.gdn_snapshot_budget / 4u, 2u, 8u), config_.gdn_snapshot_budget);
    size_t ephemeral = 0;
    for (const auto& [h, a] : l1_anchors_) {
        if (a.ephemeral) ++ephemeral;
    }
    size_t persistent = l1_anchors_.size() - ephemeral;

    for (auto it = evictable_anchors_.begin();
         it != evictable_anchors_.end() &&
         (ephemeral > ephemeral_cap || persistent > config_.gdn_snapshot_budget);) {
        const auto ait = l1_anchors_.find(it->second);
        const bool is_ephemeral = ait != l1_anchors_.end() && ait->second.ephemeral;
        size_t& count = is_ephemeral ? ephemeral : persistent;
        const size_t cap = is_ephemeral ? ephemeral_cap : config_.gdn_snapshot_budget;
        if (count <= cap) {
            ++it;
            continue;
        }
        l1_anchors_.erase(it->second);
        it = evictable_anchors_.erase(it);
        --count;
        ++l1_anchor_evictions_;
    }
}

// Queue one L1 page for L2, holding +1 ref_count until the write finishes.
// Returns false when nothing was queued.
bool PrefixCache::enqueue_l2_page_locked(L1PageNode& node, uint64_t tick) {
    if (!l2_->enabled || storage_ == nullptr || node.l2_queued ||
        l2_->pages.find(node.page_hash) != l2_->pages.end()) {
        return false;
    }
    L2Store::WriteTask task{};
    task.kind = L2Store::WriteKind::KvPage;
    task.page_id = node.page_id;
    task.key_hash = node.page_hash;
    task.parent_or_page_hash = node.parent_hash;
    task.token_offset_or_seq_len = node.token_offset;
    task.pinned = node.pinned;
    task.tick = tick;
    if (!l2_->enqueue_task_under_owner_lock(std::move(task))) return false;
    erase_evictable_leaf_locked(node);
    ++node.ref_count;
    node.l2_queued = true;
    ++inflight_l2_page_writes_;
    return true;
}

// Verify that every KV page of the chain ending at page_hash (with exact expected offsets
// decreasing by 64 down to 0) is indexed in L2. Bounded by seq_len / 64 so cycles cannot loop.
bool PrefixCache::verify_l2_chain_locked(const Hash256& page_hash, uint32_t seq_len) const {
    if (!l2_->enabled || seq_len == 0 || (seq_len % kKvPageTokens) != 0) return false;
    Hash256 cur = page_hash;
    uint32_t expected_off = seq_len - kKvPageTokens;
    while (true) {
        const auto l2_it = l2_->pages.find(cur);
        if (l2_it == l2_->pages.end() || l2_it->second.token_offset != expected_off) {
            return false;
        }
        if (expected_off == 0) return true;
        expected_off -= kKvPageTokens;
        cur = l2_it->second.parent_hash;
    }
}

// Make sure the whole page chain ending at page_hash is in L2 or queued for it. The walk goes all
// the way to the root and checks that every link's token_offset decreases by 64 down to 0 so
// malformed or cyclic chains are rejected cleanly.
bool PrefixCache::enqueue_l2_chain_locked(const Hash256& page_hash, uint32_t seq_len, uint64_t tick) {
    if (!l2_->enabled || seq_len == 0 || (seq_len % kKvPageTokens) != 0) return false;
    std::vector<L1PageNode*> missing;
    Hash256 cur = page_hash;
    uint32_t expected_off = seq_len - kKvPageTokens;
    while (true) {
        const auto l2_it = l2_->pages.find(cur);
        if (l2_it != l2_->pages.end()) {
            if (l2_it->second.token_offset != expected_off) return false;
            if (expected_off == 0) break;
            expected_off -= kKvPageTokens;
            cur = l2_it->second.parent_hash;
            continue;
        }
        const auto l1_it = l1_pages_.find(cur);
        if (l1_it == l1_pages_.end() || l1_it->second.token_offset != expected_off) return false;
        if (!l1_it->second.l2_queued) missing.push_back(&l1_it->second);
        if (expected_off == 0) break;
        expected_off -= kKvPageTokens;
        cur = l1_it->second.parent_hash;
    }
    for (auto it = missing.rbegin(); it != missing.rend(); ++it) {
        if (!enqueue_l2_page_locked(**it, tick)) return false;
    }
    return true;
}

bool PrefixCache::enqueue_l2_anchor_locked(const Hash256& anchor_hash,
                                           const Hash256& page_hash,
                                           uint32_t seq_len,
                                           std::shared_ptr<const std::vector<uint8_t>> state_blob,
                                           bool pin,
                                           uint64_t tick) {
    if (!l2_->enabled) return false;
    if (l2_->anchors.find(anchor_hash) != l2_->anchors.end()) {
        // Already persisted: verify/repair its L2 page chain in case an ancestor segment was evicted.
        return verify_l2_chain_locked(page_hash, seq_len) ||
               enqueue_l2_chain_locked(page_hash, seq_len, tick);
    }
    if (l2_->queued_anchors.find(anchor_hash) != l2_->queued_anchors.end()) {
        return enqueue_l2_chain_locked(page_hash, seq_len, tick);
    }
    if (!enqueue_l2_chain_locked(page_hash, seq_len, tick)) return false;

    L2Store::WriteTask task{};
    task.kind = L2Store::WriteKind::GdnAnchor;
    task.key_hash = anchor_hash;
    task.parent_or_page_hash = page_hash;
    task.token_offset_or_seq_len = seq_len;
    task.pinned = pin;
    task.tick = tick;
    task.blob = std::move(state_blob);
    const auto queued = l2_->queued_anchors.emplace(anchor_hash, page_hash).first;
    if (!l2_->enqueue_task_under_owner_lock(std::move(task))) {
        l2_->queued_anchors.erase(queued);
        return false;
    }
    return true;
}

// Collect root_page and all of its L1/L2 descendants into `subtree`. Returns false when any of them
// is pinned, referenced, being restored from L2, or carries a GDN anchor.
bool PrefixCache::collect_orphan_subtree_locked(const Hash256& root_page,
                                                uint32_t root_token_offset,
                                                std::unordered_set<Hash256>& subtree) const {
    auto in_use = [&](const Hash256& h) {
        const auto l1_it = l1_pages_.find(h);
        if (l1_it != l1_pages_.end() && (l1_it->second.ref_count > 0 || l1_it->second.pinned)) {
            return true;
        }
        const auto l2_it = l2_->pages.find(h);
        if (l2_it != l2_->pages.end() && l2_it->second.pinned) return true;
        return l2_inflight_promotions_.find(h) != l2_inflight_promotions_.end();
    };
    if (in_use(root_page)) return false;

    // Parents always precede children in token order, so one sorted pass finds every descendant.
    struct Candidate {
        uint32_t token_offset;
        Hash256 parent;
        Hash256 hash;
    };
    std::vector<Candidate> candidates;
    for (const auto& [h, n] : l1_pages_) {
        if (n.token_offset > root_token_offset) candidates.push_back({n.token_offset, n.parent_hash, h});
    }
    for (const auto& [h, e] : l2_->pages) {
        if (e.token_offset > root_token_offset) candidates.push_back({e.token_offset, e.parent_hash, h});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.token_offset < b.token_offset;
    });

    subtree.insert(root_page);
    for (const auto& c : candidates) {
        if (subtree.find(c.parent) == subtree.end()) continue;
        if (in_use(c.hash)) return false;
        subtree.insert(c.hash);
    }

    auto covers = [&](const Hash256& page_hash) { return subtree.find(page_hash) != subtree.end(); };
    for (const auto& [h, a] : l1_anchors_) {
        if (covers(a.page_hash)) return false;
        for (const Hash256& anc_page : a.ancestor_page_hashes) {
            if (covers(anc_page)) return false;
        }
    }
    for (const auto& [h, a] : l2_->anchors) {
        if (covers(a.page_hash)) return false;
    }
    for (const auto& [h, page_hash] : l2_->queued_anchors) {
        if (covers(page_hash)) return false;
    }
    return true;
}

std::vector<Hash256> PrefixCache::collect_ancestor_hashes_locked(const Hash256& leaf_page,
                                                                 uint32_t seq_len) const {
    std::vector<Hash256> ancestors;
    if (seq_len == 0 || (seq_len % kKvPageTokens) != 0) return ancestors;
    const uint32_t max_steps = seq_len / kKvPageTokens;
    ancestors.reserve(max_steps > 1 ? max_steps - 1 : 0);
    Hash256 cur = leaf_page;
    for (uint32_t step = 0; step < max_steps; ++step) {
        Hash256 parent{};
        uint32_t tok_off = 0;
        if (auto it = l1_pages_.find(cur); it != l1_pages_.end()) {
            parent = it->second.parent_hash;
            tok_off = it->second.token_offset;
        } else if (l2_->enabled) {
            if (auto l2_it = l2_->pages.find(cur); l2_it != l2_->pages.end()) {
                parent = l2_it->second.parent_hash;
                tok_off = l2_it->second.token_offset;
            } else {
                break;
            }
        } else {
            break;
        }
        if (tok_off == 0 || parent.is_zero()) break;
        ancestors.push_back(parent);
        cur = parent;
    }
    return ancestors;
}

// Remove a subtree approved by collect_orphan_subtree_locked() from L1 and L2.
void PrefixCache::remove_subtree_locked(const std::unordered_set<Hash256>& subtree) {
    for (const Hash256& h : subtree) {
        if (auto it = l1_pages_.find(h); it != l1_pages_.end()) {
            const uint32_t page_id = it->second.page_id;
            const Hash256 parent_hash = it->second.parent_hash;
            erase_evictable_leaf_locked(it->second);
            l1_pages_.erase(it);
            l1_id_to_hash_[page_id].reset();
            l2_->page_slot_states[page_id] = PageSlotState::Free;
            free_page_ids_.push_back(page_id);

            if (subtree.find(parent_hash) == subtree.end()) {
                auto pit = l1_pages_.find(parent_hash);
                if (pit != l1_pages_.end() && pit->second.child_count > 0) {
                    --pit->second.child_count;
                    insert_evictable_leaf_locked(pit->second);
                }
            }
        }
        if (auto it = l2_->pages.find(h); it != l2_->pages.end()) {
            l2_->erase_page_entry_locked(it);
        }
    }
}

// Keep entries served from L1 fresh in L2's eviction order. The index is only marked dirty once
// every 32 hits, because recency alone is not worth an index write.
void PrefixCache::refresh_l2_recency_locked(std::span<const Hash256> page_hashes,
                                            const Hash256& anchor_hash,
                                            uint64_t tick) {
    if (!l2_->enabled) return;
    bool touched = false;
    if (auto it = l2_->anchors.find(anchor_hash); it != l2_->anchors.end()) {
        it->second.last_access_tick = tick;
        touched = true;
    }
    for (const Hash256& ph : page_hashes) {
        auto it = l2_->pages.find(ph);
        if (it == l2_->pages.end()) continue;
        it->second.last_access_tick = tick;
        touched = true;
        auto sit = l2_->segments.find(it->second.segment_id);
        if (sit != l2_->segments.end()) {
            sit->second.max_access_tick = std::max(sit->second.max_access_tick, tick);
        }
    }
    if (touched && ++l1_hits_since_l2_dirty_ >= 32u) {
        l1_hits_since_l2_dirty_ = 0;
        l2_->index_dirty.store(true, std::memory_order_release);
    }
}

std::optional<uint32_t> PrefixCache::acquire_page_id_locked(std::unique_lock<std::mutex>& lk) {
    while (true) {
        if (!free_page_ids_.empty()) {
            const uint32_t id = free_page_ids_.back();
            free_page_ids_.pop_back();
            l2_->page_slot_states[id] = PageSlotState::Allocated;
            return id;
        }
        if (evict_one_l1_page_locked()) {
            const uint32_t id = free_page_ids_.back();
            free_page_ids_.pop_back();
            l2_->page_slot_states[id] = PageSlotState::Allocated;
            return id;
        }
        // If background L2 write-through is temporarily holding refs on unpinned pages, wait briefly.
        if (inflight_l2_page_writes_ > 0) {
            ++l2_->l1_wait_epoch;
            l1_page_released_cv_.wait(lk, [&] {
                return !free_page_ids_.empty() ||
                       !evictable_leaves_.empty() ||
                       inflight_l2_page_writes_ == 0;
            });
            continue;
        }
        return std::nullopt;
    }
}

void PrefixCache::release_page_hash_locked(const Hash256& page_hash) {
    auto it = l1_pages_.find(page_hash);
    if (it == l1_pages_.end()) return;
    if (it->second.ref_count > 0) {
        --it->second.ref_count;
        insert_evictable_leaf_locked(it->second);
    }
}

std::optional<uint32_t> PrefixCache::allocate_page() {
    std::unique_lock<std::mutex> lk(mu_);
    return acquire_page_id_locked(lk);
}

std::vector<uint32_t> PrefixCache::allocate_pages(uint32_t count) {
    std::vector<uint32_t> ids;
    if (count == 0) return ids;
    ids.reserve(count);

    std::unique_lock<std::mutex> lk(mu_);
    for (uint32_t i = 0; i < count; ++i) {
        auto id = acquire_page_id_locked(lk);
        if (!id.has_value()) {
            // Roll back partial allocation so no page_ids leak.
            bool freed_any = false;
            for (uint32_t acquired : ids) {
                if (l2_->try_release_allocated_locked(acquired)) {
                    freed_any = true;
                }
            }
            if (freed_any) l1_page_released_cv_.notify_all();
            return {};
        }
        ids.push_back(*id);
    }
    return ids;
}

void PrefixCache::free_uncommitted_page(uint32_t page_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (l2_->try_release_allocated_locked(page_id)) {
        l1_page_released_cv_.notify_one();
    }
}

void PrefixCache::free_uncommitted_pages(std::span<const uint32_t> page_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    bool freed_any = false;
    for (uint32_t page_id : page_ids) {
        if (l2_->try_release_allocated_locked(page_id)) {
            freed_any = true;
        }
    }
    if (freed_any) {
        l1_page_released_cv_.notify_all();
    }
}

void PrefixCache::release_page(uint32_t page_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (page_id >= l1_id_to_hash_.size() || !l1_id_to_hash_[page_id].has_value()) return;
    release_page_hash_locked(*l1_id_to_hash_[page_id]);
    l1_page_released_cv_.notify_one();
}

void PrefixCache::release_pages(std::span<const uint32_t> page_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t page_id : page_ids) {
        if (page_id < l1_id_to_hash_.size() && l1_id_to_hash_[page_id].has_value()) {
            release_page_hash_locked(*l1_id_to_hash_[page_id]);
        }
    }
    l1_page_released_cv_.notify_all();
}

CommitPagesResult PrefixCache::commit_pages(const Hash256& parent_hash,
                                            uint32_t start_token_offset,
                                            std::span<const int32_t> tokens,
                                            std::span<const uint32_t> page_ids,
                                            std::span<const VisionSpan> vision_spans,
                                            bool keep_ref,
                                            bool pin,
                                            bool verify_duplicates,
                                            bool write_l2) {
    const auto t0 = std::chrono::steady_clock::now();

    if ((start_token_offset % kKvPageTokens) != 0) {
        throw std::invalid_argument("commit_pages: start_token_offset must be a multiple of 64");
    }
    const size_t n_pages = page_ids.size();
    if (n_pages == 0) return {};
    if (tokens.size() < n_pages * kKvPageTokens) {
        throw std::invalid_argument("commit_pages: tokens.size() < page_ids.size() * 64");
    }

    // Compute all chained BLAKE3 page hashes lock-free before acquiring mutex.
    CommitPagesResult res;
    res.page_ids.resize(n_pages);
    res.page_hashes.resize(n_pages);

    const Hash256 effective_parent = (start_token_offset == 0) ? apply_namespace(parent_hash) : parent_hash;
    Hash256 prev = effective_parent;
    for (size_t i = 0; i < n_pages; ++i) {
        const uint32_t tok_off = start_token_offset + static_cast<uint32_t>(i) * kKvPageTokens;
        const auto slice = tokens.subspan(i * kKvPageTokens, kKvPageTokens);
        const Hash256 h = compute_page_hash(prev, slice, tok_off, vision_spans);
        res.page_hashes[i] = h;
        prev = h;
    }
    res.last_page_hash = prev;

    bool recycled_any = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Different prefill batches can select different MoE kernels for
        // identical prefix tokens. Never pair a newly computed recurrent
        // state with a different KV page from an earlier request. Check the
        // entire overlap before changing refcounts or queuing L2 writes.
        // Conflicting pages that no anchor, pin or reference depends on (e.g. left over
        // from decode or L1-only runs) cannot serve a prefix match, so replace them.
        std::unordered_set<Hash256> superseded;
        if (verify_duplicates && storage_) {
            std::vector<uint8_t> incoming, canonical;
            auto read = [&](uint32_t id, std::vector<uint8_t>& scratch) -> const uint8_t* {
                if (const auto* p = storage_->direct_page_ptr(id)) return p;
                scratch.resize(config_.kv_page_bytes);
                storage_->read_page_bytes(id, scratch.data(), scratch.size());
                return scratch.data();
            };
            for (size_t i = 0; i < n_pages; ++i) {
                const uint32_t pid = page_ids[i];
                if (pid >= config_.max_l1_pages) {
                    throw std::out_of_range("commit_pages: page_id out of range");
                }
                const auto& hash = res.page_hashes[i];
                if (superseded.find(hash) != superseded.end()) continue;
                bool conflict = false;
                if (const auto it = l1_pages_.find(hash); it != l1_pages_.end()) {
                    const uint32_t other = it->second.page_id;
                    conflict = pid != other && std::memcmp(read(pid, incoming), read(other, canonical),
                                                            config_.kv_page_bytes) != 0;
                } else if (l2_->enabled) {
                    const auto disk = l2_->pages.find(hash);
                    conflict = disk != l2_->pages.end() &&
                               crc32c(read(pid, incoming), config_.kv_page_bytes) != disk->second.crc32c;
                }
                if (conflict) {
                    const uint32_t tok_off = start_token_offset + static_cast<uint32_t>(i) * kKvPageTokens;
                    if (!collect_orphan_subtree_locked(hash, tok_off, superseded)) {
                        CommitPagesResult rejected{};
                        rejected.payload_conflict = true;
                        return rejected;
                    }
                }
            }
        }

        // Validate every input before the first mutation so a bad argument never leaves the
        // batch half committed.
        for (size_t i = 0; i < n_pages; ++i) {
            if (page_ids[i] >= config_.max_l1_pages) {
                throw std::out_of_range("commit_pages: page_id out of range");
            }
            const auto& hash = res.page_hashes[i];
            const bool deduplicates = l1_pages_.find(hash) != l1_pages_.end() &&
                                      superseded.find(hash) == superseded.end();
            if (!deduplicates && l2_->page_slot_states[page_ids[i]] != PageSlotState::Allocated) {
                throw std::invalid_argument("commit_pages: page_id is not in Allocated state");
            }
        }
        if (!superseded.empty()) {
            remove_subtree_locked(superseded);
            recycled_any = true;
        }

        Hash256 cur_parent = effective_parent;
        for (size_t i = 0; i < n_pages; ++i) {
            const uint32_t pid = page_ids[i];
            if (pid >= config_.max_l1_pages) {
                throw std::out_of_range("commit_pages: page_id out of range");
            }
            const uint32_t tok_off = start_token_offset + static_cast<uint32_t>(i) * kKvPageTokens;
            const Hash256& ph = res.page_hashes[i];
            const uint64_t now_tick = next_tick_locked();

            auto existing = l1_pages_.find(ph);
            if (existing != l1_pages_.end()) {
                // Concurrent deduplication: merge onto canonical L1 page and recycle duplicate pid.
                L1PageNode& node = existing->second;
                erase_evictable_leaf_locked(node);
                if (keep_ref) ++node.ref_count;
                if (pin) {
                    node.pinned = true;
                    if (l2_->enabled) {
                        l2_->set_page_pinned_locked(ph, true);
                    }
                }
                node.last_access_tick = now_tick;
                insert_evictable_leaf_locked(node);

                if (pid != node.page_id && l2_->try_release_allocated_locked(pid)) {
                    recycled_any = true;
                }
                res.page_ids[i] = node.page_id;
                ++res.deduplicated_count;
            } else {
                if (l2_->page_slot_states[pid] != PageSlotState::Allocated) {
                    throw std::invalid_argument("commit_pages: page_id is not in Allocated state");
                }
                L1PageNode node{};
                node.page_id = pid;
                node.page_hash = ph;
                node.parent_hash = cur_parent;
                node.token_offset = tok_off;
                node.ref_count = keep_ref ? 1 : 0;
                node.pinned = pin;
                node.last_access_tick = now_tick;
                node.child_count = 0;

                // Link to parent in L1 Radix tree (parent ceases to be a leaf).
                if (!cur_parent.is_zero()) {
                    auto pit = l1_pages_.find(cur_parent);
                    if (pit != l1_pages_.end()) {
                        erase_evictable_leaf_locked(pit->second);
                        ++pit->second.child_count;
                    }
                }

                auto [it, inserted] = l1_pages_.emplace(ph, node);
                (void)inserted;
                l1_id_to_hash_[pid] = ph;
                l2_->page_slot_states[pid] = PageSlotState::Committed;
                // Async zero-copy L2 write-through: temporarily hold +1 ref_count until written.
                if (write_l2 && enqueue_l2_page_locked(it->second, now_tick)) {
                    ++res.enqueued_l2_count;
                }
                insert_evictable_leaf_locked(it->second);
                res.page_ids[i] = pid;
            }

            cur_parent = ph;
        }
    }
    if (recycled_any) {
        l1_page_released_cv_.notify_all();
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.commit_ms = elapsed_ms(t0, t1);
    return res;
}

Hash256 PrefixCache::commit_page(const Hash256& parent_hash,
                                 uint32_t token_offset,
                                 std::span<const int32_t> page_tokens,
                                 uint32_t page_id,
                                 std::span<const VisionSpan> vision_spans,
                                 bool keep_ref,
                                 bool pin,
                                 bool write_l2) {
    const uint32_t ids[1] = {page_id};
    auto res = commit_pages(parent_hash, token_offset, page_tokens, ids, vision_spans, keep_ref, pin,
                            /*verify_duplicates=*/false, write_l2);
    return res.last_page_hash;
}

// -----------------------------------------------------------------------------
// GDN Recurrent State Anchors
// -----------------------------------------------------------------------------

bool PrefixCache::should_anchor(uint32_t seq_len, bool is_turn_or_tool_boundary) const noexcept {
    if (seq_len == 0 || (seq_len % kKvPageTokens) != 0) return false;
    if (is_turn_or_tool_boundary) {
        return seq_len >= config_.min_turn_anchor_seq_len;
    }
    return config_.anchor_interval > 0 && (seq_len % config_.anchor_interval) == 0;
}

bool PrefixCache::should_anchor_l1(uint32_t seq_len, bool is_turn_or_tool_boundary) const noexcept {
    return seq_len > 0 && (seq_len % kKvPageTokens) == 0 &&
           (is_turn_or_tool_boundary ||
            (config_.anchor_interval > 0 && (seq_len % config_.anchor_interval) == 0));
}

Hash256 PrefixCache::save_anchor(const Hash256& page_hash,
                                 uint32_t seq_len,
                                 std::shared_ptr<const std::vector<uint8_t>> state_blob,
                                 bool pin,
                                 bool write_l2) {
    if (seq_len == 0 || (seq_len % kKvPageTokens) != 0) {
        throw std::invalid_argument("save_anchor: seq_len must be > 0 and a multiple of 64");
    }
    if (!state_blob) {
        throw std::invalid_argument("save_anchor: state_blob must not be null");
    }

    const Hash256 ahash = compute_gdn_anchor_key(page_hash, seq_len);

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t now_tick = next_tick_locked();

    auto it = l1_anchors_.find(ahash);
    if (it != l1_anchors_.end()) {
        if (!it->second.pinned && it->second.ref_count == 0) {
            evictable_anchors_.erase({it->second.last_access_tick, ahash});
        }
        it->second.state_blob = state_blob;
        it->second.pinned = it->second.pinned || pin;
        it->second.ephemeral = it->second.ephemeral && !write_l2 && !pin;
        if (it->second.ancestor_page_hashes.empty()) {
            it->second.ancestor_page_hashes = collect_ancestor_hashes_locked(page_hash, seq_len);
        }
        it->second.last_access_tick = now_tick;
        if (!it->second.pinned && it->second.ref_count == 0) {
            evictable_anchors_.emplace(now_tick, ahash);
        }
        evict_l1_anchors_if_needed_locked();
    } else if (config_.gdn_snapshot_budget > 0 || pin) {
        GdnAnchor anc{};
        anc.anchor_hash = ahash;
        anc.page_hash = page_hash;
        anc.seq_len = seq_len;
        anc.state_blob = state_blob;
        anc.ref_count = 0;
        anc.pinned = pin;
        anc.ephemeral = !write_l2 && !pin;
        anc.ancestor_page_hashes = collect_ancestor_hashes_locked(page_hash, seq_len);
        anc.last_access_tick = now_tick;
        l1_anchors_.emplace(ahash, anc);
        if (!pin) {
            evictable_anchors_.emplace(now_tick, ahash);
        }
        evict_l1_anchors_if_needed_locked();
    }

    if (write_l2) {
        enqueue_l2_anchor_locked(ahash, page_hash, seq_len, std::move(state_blob), pin, now_tick);
    }

    return ahash;
}

void PrefixCache::promote_prefix_to_l2(const Hash256& page_hash, uint32_t seq_len) {
    if (!should_anchor(seq_len, /*is_turn_or_tool_boundary=*/true)) return;
    const Hash256 ahash = compute_gdn_anchor_key(page_hash, seq_len);

    std::lock_guard<std::mutex> lk(mu_);
    auto it = l1_anchors_.find(ahash);
    if (it == l1_anchors_.end()) return;
    const bool ok = enqueue_l2_anchor_locked(ahash, page_hash, seq_len, it->second.state_blob,
                                             it->second.pinned, next_tick_locked());
    if (ok && it->second.ephemeral) {
        it->second.ephemeral = false;
        evict_l1_anchors_if_needed_locked();
    }
}

Hash256 PrefixCache::save_anchor(const Hash256& page_hash,
                                 uint32_t seq_len,
                                 std::vector<uint8_t>&& state_blob,
                                 bool pin,
                                 bool write_l2) {
    auto shared = std::make_shared<const std::vector<uint8_t>>(std::move(state_blob));
    return save_anchor(page_hash, seq_len, std::move(shared), pin, write_l2);
}

Hash256 PrefixCache::save_anchor(const Hash256& page_hash,
                                 uint32_t seq_len,
                                 std::span<const uint8_t> state_blob,
                                 bool pin,
                                 bool write_l2) {
    auto vec = std::make_shared<std::vector<uint8_t>>(state_blob.begin(), state_blob.end());
    return save_anchor(page_hash, seq_len,
                       std::shared_ptr<const std::vector<uint8_t>>(std::move(vec)), pin, write_l2);
}

std::shared_ptr<const std::vector<uint8_t>> PrefixCache::get_anchor(const Hash256& anchor_hash) {
    L2AnchorEntry l2_entry{};
    bool found_l2 = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = l1_anchors_.find(anchor_hash);
        if (it != l1_anchors_.end()) {
            const uint64_t now_tick = next_tick_locked();
            if (!it->second.pinned && it->second.ref_count == 0) {
                evictable_anchors_.erase({it->second.last_access_tick, anchor_hash});
                it->second.last_access_tick = now_tick;
                evictable_anchors_.emplace(now_tick, anchor_hash);
            } else {
                it->second.last_access_tick = now_tick;
            }
            refresh_l2_recency_locked(std::span<const Hash256>(&it->second.page_hash, 1),
                                      anchor_hash, now_tick);
            return it->second.state_blob;
        }
        if (l2_->enabled) {
            auto l2_it = l2_->anchors.find(anchor_hash);
            if (l2_it != l2_->anchors.end()) {
                l2_entry = l2_it->second;
                found_l2 = true;
            }
        }
    }

    if (!found_l2 || !l2_->enabled) return nullptr;

    RestoreFailReason anc_fail_reason = RestoreFailReason::Ok;
    auto blob = l2_->restore_anchor_blob(l2_entry, &anc_fail_reason);
    std::lock_guard<std::mutex> lk(mu_);
    if (!blob) {
        l2_->prune_failed_anchor_locked(anchor_hash, l2_entry, anc_fail_reason);
        return nullptr;
    }

    const uint64_t now_tick = next_tick_locked();
    ++l2_->anchors_restored;
    auto l2_it = l2_->anchors.find(anchor_hash);
    if (l2_it != l2_->anchors.end()) {
        l2_it->second.last_access_tick = now_tick;
    }

    if (config_.gdn_snapshot_budget > 0 && l1_anchors_.find(anchor_hash) == l1_anchors_.end()) {
        GdnAnchor anc{};
        anc.anchor_hash = l2_entry.anchor_hash;
        anc.page_hash = l2_entry.page_hash;
        anc.seq_len = l2_entry.seq_len;
        anc.state_blob = blob;
        anc.pinned = l2_entry.pinned;
        anc.ancestor_page_hashes = collect_ancestor_hashes_locked(l2_entry.page_hash, l2_entry.seq_len);
        anc.last_access_tick = now_tick;
        l1_anchors_.emplace(anchor_hash, anc);
        if (!anc.pinned) {
            evictable_anchors_.emplace(now_tick, anchor_hash);
        }
        evict_l1_anchors_if_needed_locked();
    }

    return blob;
}

bool PrefixCache::has_anchor(const Hash256& anchor_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (l1_anchors_.find(anchor_hash) != l1_anchors_.end()) return true;
    if (l2_->enabled && l2_->anchors.find(anchor_hash) != l2_->anchors.end()) return true;
    return false;
}

bool PrefixCache::pin_anchor(const Hash256& anchor_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    bool found = false;
    auto it = l1_anchors_.find(anchor_hash);
    if (it != l1_anchors_.end()) {
        if (!it->second.pinned && it->second.ref_count == 0) {
            evictable_anchors_.erase({it->second.last_access_tick, anchor_hash});
        }
        const bool was_ephemeral = it->second.ephemeral;
        it->second.pinned = true;
        it->second.ephemeral = false;
        if (was_ephemeral) {
            evict_l1_anchors_if_needed_locked();
        }
        found = true;
    }
    if (l2_->enabled) {
        auto l2_it = l2_->anchors.find(anchor_hash);
        if (l2_it != l2_->anchors.end()) {
            if (!l2_it->second.pinned) {
                l2_it->second.pinned = true;
                l2_->index_dirty.store(true, std::memory_order_release);
            }
            found = true;
        }
    }
    return found;
}

bool PrefixCache::unpin_anchor(const Hash256& anchor_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    bool found = false;
    auto it = l1_anchors_.find(anchor_hash);
    if (it != l1_anchors_.end()) {
        if (it->second.pinned) {
            it->second.pinned = false;
            if (it->second.ref_count == 0) {
                evictable_anchors_.emplace(it->second.last_access_tick, anchor_hash);
            }
            evict_l1_anchors_if_needed_locked();
        }
        found = true;
    }
    if (l2_->enabled) {
        auto l2_it = l2_->anchors.find(anchor_hash);
        if (l2_it != l2_->anchors.end()) {
            if (l2_it->second.pinned) {
                l2_it->second.pinned = false;
                l2_->index_dirty.store(true, std::memory_order_release);
            }
            found = true;
        }
    }
    return found;
}

// -----------------------------------------------------------------------------
// Prefix Match with Hybrid GDN Anchor Rollback & Transparent L2 -> L1 Promotion
// -----------------------------------------------------------------------------

PrefixMatchResult PrefixCache::match_prefix(std::span<const int32_t> tokens,
                                            std::span<const VisionSpan> vision_spans,
                                            const Hash256& root_hash) {
    const uint32_t num_full_pages = static_cast<uint32_t>(tokens.size() / kKvPageTokens);
    if (num_full_pages == 0) return {};

    // Precompute chained page hashes lock-free.
    std::vector<Hash256> chain_hashes(num_full_pages);
    Hash256 prev = apply_namespace(root_hash);
    for (uint32_t p = 0; p < num_full_pages; ++p) {
        const auto slice = tokens.subspan(static_cast<size_t>(p) * kKvPageTokens, kKvPageTokens);
        prev = compute_page_hash(prev, slice, p * kKvPageTokens, vision_spans);
        chain_hashes[p] = prev;
    }

    struct AnchorCandidate {
        uint32_t page_idx = 0;
        Hash256 anchor_hash{};
    };

    // Candidate anchors discovered in L1 or L2 along the longest KV prefix match.
    uint32_t raw_kv_pages = 0;
    std::vector<AnchorCandidate> candidates;

    // Loop trying candidates from longest valid GDN anchor downward (rollback on L1 capacity or L2 error).
    size_t attempt_limit = SIZE_MAX;

    while (true) {
        std::vector<uint32_t> resolved_page_ids;
        std::vector<Hash256> tentative_l1_refs;
        std::vector<Hash256> my_inflight_keys;
        std::vector<L2Store::RestoreKvTask> l2_kv_tasks;
        std::shared_ptr<const std::vector<uint8_t>> l1_anchor_blob;
        std::optional<L2AnchorEntry> l2_anchor_loc;
        Hash256 target_anchor_hash{};
        uint32_t target_pages = 0;
        uint32_t l1_hits = 0;
        bool anchor_from_l1 = false;
        bool waited_for_inflight = false;

        {
            std::unique_lock<std::mutex> lk(mu_);

            // Walk Radix chain to find longest KV match in (L1 union L2).
            raw_kv_pages = 0;
            candidates.clear();
            for (uint32_t p = 0; p < num_full_pages; ++p) {
                const Hash256& ph = chain_hashes[p];
                const bool in_l1 = (l1_pages_.find(ph) != l1_pages_.end());
                const bool in_l2 = (l2_->enabled && storage_ != nullptr &&
                                    l2_->pages.find(ph) != l2_->pages.end());
                if (!in_l1 && !in_l2) break;
                raw_kv_pages = p + 1;

                const uint32_t seq_len = (p + 1) * kKvPageTokens;
                const Hash256 ah = compute_gdn_anchor_key(ph, seq_len);
                const bool anc_l1 = (l1_anchors_.find(ah) != l1_anchors_.end());
                const bool anc_l2 = (l2_->enabled && l2_->anchors.find(ah) != l2_->anchors.end());
                if (anc_l1 || anc_l2) {
                    candidates.push_back(AnchorCandidate{p, ah});
                }
            }

            if (raw_kv_pages == 0 || candidates.empty()) {
                PrefixMatchResult empty_res{};
                empty_res.kv_matched_tokens = raw_kv_pages * kKvPageTokens;
                return empty_res;
            }

            // Pick the longest candidate anchor within `attempt_limit`.
            size_t chosen_idx = candidates.size();
            for (size_t idx = candidates.size(); idx > 0; --idx) {
                if (candidates[idx - 1].page_idx < attempt_limit) {
                    chosen_idx = idx - 1;
                    break;
                }
            }
            if (chosen_idx == candidates.size()) {
                PrefixMatchResult empty_res{};
                empty_res.kv_matched_tokens = raw_kv_pages * kKvPageTokens;
                return empty_res;
            }

            const AnchorCandidate cand = candidates[chosen_idx];
            target_pages = cand.page_idx + 1;
            target_anchor_hash = cand.anchor_hash;

            // Singleflight coalescing: if another thread is already promoting any page or the
            // anchor needed by this prefix from L2 -> L1, wait before reserving any resources
            // so concurrent agents (C=1..8) share one NVMe read and zero duplicate L1 pages!
            auto any_inflight = [&]() {
                if (l2_inflight_promotions_.find(target_anchor_hash) != l2_inflight_promotions_.end()) {
                    return true;
                }
                for (uint32_t p = 0; p < target_pages; ++p) {
                    if (l2_inflight_promotions_.find(chain_hashes[p]) != l2_inflight_promotions_.end()) {
                        return true;
                    }
                }
                return false;
            };
            if (!l2_inflight_promotions_.empty() && any_inflight()) {
                l2_promotion_cv_.wait(lk, [&] { return !any_inflight(); });
                waited_for_inflight = true;
            }

            if (!waited_for_inflight) {
                resolved_page_ids.assign(target_pages, UINT32_MAX);

                // Step A: Atomically increment ref_count on all already-resident L1 pages in [0..target_pages-1]
                // so L1 eviction while reserving slots for L2 promotions cannot touch them.
                std::vector<uint32_t> missing_l2_indices;
                for (uint32_t p = 0; p < target_pages; ++p) {
                    const Hash256& ph = chain_hashes[p];
                    auto it = l1_pages_.find(ph);
                    if (it != l1_pages_.end()) {
                        L1PageNode& node = it->second;
                        erase_evictable_leaf_locked(node);
                        ++node.ref_count;
                        node.last_access_tick = next_tick_locked();
                        resolved_page_ids[p] = node.page_id;
                        tentative_l1_refs.push_back(ph);
                        ++l1_hits;
                    } else {
                        missing_l2_indices.push_back(p);
                    }
                }

                // Step B: Reserve L1 page_ids for any pages that must be promoted from L2 -> L1.
                bool reservation_ok = true;
                bool unlocked_during_reserve = false;
                bool retry_for_inflight = false;
                std::vector<uint32_t> reserved_pids;
                reserved_pids.reserve(missing_l2_indices.size());

                for (uint32_t p : missing_l2_indices) {
                    if (!l2_->enabled) {
                        reservation_ok = false;
                        break;
                    }
                    auto l2_it = l2_->pages.find(chain_hashes[p]);
                    if (l2_it == l2_->pages.end()) {
                        reservation_ok = false;
                        break;
                    }
                    // Copy L2KvEntry by value BEFORE acquire_page_id_locked(lk), which may
                    // unlock mu_ inside l1_page_released_cv_.wait() and invalidate iterators!
                    L2KvEntry entry = l2_it->second;
                    const uint64_t wait_epoch_before = l2_->l1_wait_epoch;
                    auto pid = acquire_page_id_locked(lk);
                    if (!pid.has_value()) {
                        reservation_ok = false;
                        break;
                    }
                    if (l2_->l1_wait_epoch != wait_epoch_before) {
                        unlocked_during_reserve = true;
                        // Re-check if another thread promoted this page to L1 while mu_ was unlocked.
                        auto l1_it = l1_pages_.find(chain_hashes[p]);
                        if (l1_it != l1_pages_.end()) {
                            l2_->try_release_allocated_locked(*pid);
                            l1_page_released_cv_.notify_one();
                            L1PageNode& node = l1_it->second;
                            erase_evictable_leaf_locked(node);
                            ++node.ref_count;
                            node.last_access_tick = next_tick_locked();
                            resolved_page_ids[p] = node.page_id;
                            tentative_l1_refs.push_back(chain_hashes[p]);
                            ++l1_hits;
                            continue;
                        }
                        // Re-verify L2 entry is still present and refresh its metadata.
                        auto recheck_it = l2_->pages.find(chain_hashes[p]);
                        if (recheck_it == l2_->pages.end()) {
                            l2_->try_release_allocated_locked(*pid);
                            l1_page_released_cv_.notify_one();
                            reservation_ok = false;
                            break;
                        }
                        entry = recheck_it->second;
                    }
                    reserved_pids.push_back(*pid);
                    resolved_page_ids[p] = *pid;
                    l2_kv_tasks.push_back(L2Store::RestoreKvTask{p, *pid, entry});
                }

                // If mu_ was unlocked during Step B, verify earlier tasks remain valid in L2
                // and check whether another thread started singleflight promotion of our keys.
                if (reservation_ok && unlocked_during_reserve) {
                    if (!l2_inflight_promotions_.empty() && any_inflight()) {
                        retry_for_inflight = true;
                        reservation_ok = false;
                    } else {
                        for (auto& task : l2_kv_tasks) {
                            auto recheck_it = l2_->pages.find(task.entry.page_hash);
                            if (recheck_it == l2_->pages.end()) {
                                reservation_ok = false;
                                break;
                            }
                            task.entry = recheck_it->second;
                        }
                    }
                }

                // Step C: Resolve GDN anchor in L1 or locate it in L2.
                if (reservation_ok) {
                    auto ait = l1_anchors_.find(target_anchor_hash);
                    if (ait != l1_anchors_.end()) {
                        const uint64_t now_tick = next_tick_locked();
                        if (!ait->second.pinned && ait->second.ref_count == 0) {
                            evictable_anchors_.erase({ait->second.last_access_tick, target_anchor_hash});
                            ait->second.last_access_tick = now_tick;
                            evictable_anchors_.emplace(now_tick, target_anchor_hash);
                        } else {
                            ait->second.last_access_tick = now_tick;
                        }
                        l1_anchor_blob = ait->second.state_blob;
                        anchor_from_l1 = true;
                    } else if (l2_->enabled) {
                        auto l2_ait = l2_->anchors.find(target_anchor_hash);
                        if (l2_ait != l2_->anchors.end()) {
                            l2_anchor_loc = l2_ait->second;
                        } else {
                            reservation_ok = false;
                        }
                    } else {
                        reservation_ok = false;
                    }
                }

                if (!reservation_ok) {
                    // Roll back tentative refs and reserved page_ids, then retry or try shorter anchor.
                    for (const Hash256& h : tentative_l1_refs) {
                        release_page_hash_locked(h);
                    }
                    for (uint32_t pid : reserved_pids) {
                        l2_->try_release_allocated_locked(pid);
                    }
                    l1_page_released_cv_.notify_all();
                    if (!retry_for_inflight) {
                        attempt_limit = cand.page_idx;
                    }
                    continue;
                }

                // Fast path: 100% L1 hit (zero disk I/O)!
                if (l2_kv_tasks.empty() && anchor_from_l1) {
                    refresh_l2_recency_locked(std::span<const Hash256>(chain_hashes).first(target_pages),
                                              target_anchor_hash, next_tick_locked());
                    PrefixMatchResult res{};
                    res.matched_tokens = target_pages * kKvPageTokens;
                    res.kv_page_ids = std::move(resolved_page_ids);
                    res.anchor_hash = target_anchor_hash;
                    res.hit_l1 = true;
                    res.hit_l2 = false;
                    res.restore_ms = 0.0;
                    res.kv_matched_tokens = raw_kv_pages * kKvPageTokens;
                    res.l1_pages_hit = l1_hits;
                    res.l2_pages_promoted = 0;
                    res.matched_page_hash = chain_hashes[target_pages - 1];
                    res.anchor_state = std::move(l1_anchor_blob);
                    return res;
                }

                // Register singleflight promotion keys before dropping mu_.
                my_inflight_keys.reserve(l2_kv_tasks.size() + (anchor_from_l1 ? 0 : 1));
                for (const auto& t : l2_kv_tasks) {
                    l2_inflight_promotions_.insert(t.entry.page_hash);
                    my_inflight_keys.push_back(t.entry.page_hash);
                }
                if (!anchor_from_l1) {
                    l2_inflight_promotions_.insert(target_anchor_hash);
                    my_inflight_keys.push_back(target_anchor_hash);
                }
            }
        } // Unlock mu_ before performing parallel F_NOCACHE NVMe reads!

        if (waited_for_inflight) {
            continue;
        }

        const auto t_restore0 = std::chrono::steady_clock::now();

        std::vector<RestoreFailReason> failed_kv(l2_kv_tasks.size(), RestoreFailReason::Ok);
        bool kv_ok = false;
        std::shared_ptr<const std::vector<uint8_t>> restored_anchor = l1_anchor_blob;
        bool anc_ok = anchor_from_l1;
        RestoreFailReason anc_fail_reason = RestoreFailReason::Ok;
        try {
            kv_ok = l2_->restore_kv_pages(l2_kv_tasks, failed_kv);
            if (!anc_ok && l2_anchor_loc.has_value()) {
                restored_anchor = l2_->restore_anchor_blob(*l2_anchor_loc, &anc_fail_reason);
                anc_ok = (restored_anchor != nullptr);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& t : l2_kv_tasks) l2_->try_release_allocated_locked(t.page_id);
            for (const Hash256& h : tentative_l1_refs) release_page_hash_locked(h);
            for (const Hash256& k : my_inflight_keys) l2_inflight_promotions_.erase(k);
            l1_page_released_cv_.notify_all();
            l2_promotion_cv_.notify_all();
            throw;
        }

        const auto t_restore1 = std::chrono::steady_clock::now();
        const double restore_elapsed_ms = elapsed_ms(t_restore0, t_restore1);

        // Re-acquire mu_ to finalize L2 -> L1 promotion or roll back on error.
        std::lock_guard<std::mutex> lk(mu_);

        if (!kv_ok || !anc_ok) {
            // Prune corrupted L2 entries (accounting-safe) and release all tentative refs & reserved page_ids.
            for (size_t i = 0; i < l2_kv_tasks.size(); ++i) {
                l2_->try_release_allocated_locked(l2_kv_tasks[i].page_id);
                if (failed_kv[i] != RestoreFailReason::Ok) {
                    l2_->prune_failed_kv_page_locked(l2_kv_tasks[i].entry, failed_kv[i]);
                }
            }
            if (!anc_ok && l2_anchor_loc.has_value()) {
                l2_->prune_failed_anchor_locked(l2_anchor_loc->anchor_hash,
                                                *l2_anchor_loc, anc_fail_reason);
            }
            for (const Hash256& h : tentative_l1_refs) {
                release_page_hash_locked(h);
            }
            for (const Hash256& k : my_inflight_keys) {
                l2_inflight_promotions_.erase(k);
            }
            l1_page_released_cv_.notify_all();
            l2_promotion_cv_.notify_all();
            attempt_limit = target_pages - 1;
            continue;
        }

        // Insert promoted L2 KV pages into L1 in ascending token_offset order so parent links stay exact.
        uint32_t promoted_count = 0;
        bool recycled_any_promoted = false;
        for (const auto& task : l2_kv_tasks) {
            const uint64_t now_tick = next_tick_locked();
            const Hash256& ph = task.entry.page_hash;
            auto existing = l1_pages_.find(ph);
            if (existing != l1_pages_.end()) {
                // Another thread promoted the same page concurrently: dedup!
                L1PageNode& node = existing->second;
                erase_evictable_leaf_locked(node);
                ++node.ref_count;
                node.last_access_tick = now_tick;
                resolved_page_ids[task.match_idx] = node.page_id;
                if (l2_->try_release_allocated_locked(task.page_id)) {
                    recycled_any_promoted = true;
                }
            } else {
                L1PageNode node{};
                node.page_id = task.page_id;
                node.page_hash = ph;
                node.parent_hash = task.entry.parent_hash;
                node.token_offset = task.entry.token_offset;
                node.ref_count = 1; // Active ref for this match_prefix caller
                node.pinned = task.entry.pinned;
                node.last_access_tick = now_tick;
                node.child_count = 0;

                if (!node.parent_hash.is_zero()) {
                    auto pit = l1_pages_.find(node.parent_hash);
                    if (pit != l1_pages_.end()) {
                        erase_evictable_leaf_locked(pit->second);
                        ++pit->second.child_count;
                    }
                }
                l1_pages_.emplace(ph, node);
                l1_id_to_hash_[task.page_id] = ph;
                l2_->page_slot_states[task.page_id] = PageSlotState::Committed;
                resolved_page_ids[task.match_idx] = task.page_id;
            }

            // Update L2 LRU timestamp on promoted entry & segment.
            auto l2_it = l2_->pages.find(ph);
            if (l2_it != l2_->pages.end()) {
                l2_it->second.last_access_tick = now_tick;
                auto sit = l2_->segments.find(l2_it->second.segment_id);
                if (sit != l2_->segments.end() && now_tick > sit->second.max_access_tick) {
                    sit->second.max_access_tick = now_tick;
                }
            }
            ++promoted_count;
            ++l2_->pages_restored;
        }
        if (recycled_any_promoted) {
            l1_page_released_cv_.notify_all();
        }

        // Insert promoted GDN anchor into L1 RAM cache.
        if (!anchor_from_l1 && l2_anchor_loc.has_value()) {
            const uint64_t now_tick = next_tick_locked();
            ++l2_->anchors_restored;
            auto l2_ait = l2_->anchors.find(target_anchor_hash);
            if (l2_ait != l2_->anchors.end()) {
                l2_ait->second.last_access_tick = now_tick;
            }
            if ((config_.gdn_snapshot_budget > 0 || l2_anchor_loc->pinned) &&
                l1_anchors_.find(target_anchor_hash) == l1_anchors_.end()) {
                GdnAnchor anc{};
                anc.anchor_hash = target_anchor_hash;
                anc.page_hash = l2_anchor_loc->page_hash;
                anc.seq_len = l2_anchor_loc->seq_len;
                anc.state_blob = restored_anchor;
                anc.pinned = l2_anchor_loc->pinned;
                anc.ancestor_page_hashes = collect_ancestor_hashes_locked(
                    l2_anchor_loc->page_hash, l2_anchor_loc->seq_len);
                anc.last_access_tick = now_tick;
                l1_anchors_.emplace(target_anchor_hash, anc);
                if (!anc.pinned) {
                    evictable_anchors_.emplace(now_tick, target_anchor_hash);
                }
                evict_l1_anchors_if_needed_locked();
            }
        }

        // Pages and anchors served from L1 on this mixed hit must stay fresh in L2 as well.
        if (l1_hits > 0 || anchor_from_l1) {
            refresh_l2_recency_locked(std::span<const Hash256>(chain_hashes).first(target_pages),
                                      target_anchor_hash, next_tick_locked());
        }

        // Clear singleflight keys and wake any coalesced waiters now that L1 is populated!
        for (const Hash256& k : my_inflight_keys) {
            l2_inflight_promotions_.erase(k);
        }
        l2_promotion_cv_.notify_all();

        PrefixMatchResult res{};
        res.matched_tokens = target_pages * kKvPageTokens;
        res.kv_page_ids = std::move(resolved_page_ids);
        res.anchor_hash = target_anchor_hash;
        res.hit_l1 = (l1_hits > 0 || anchor_from_l1);
        res.hit_l2 = (promoted_count > 0 || !anchor_from_l1);
        res.restore_ms = restore_elapsed_ms;
        res.kv_matched_tokens = raw_kv_pages * kKvPageTokens;
        res.l1_pages_hit = l1_hits;
        res.l2_pages_promoted = promoted_count;
        res.matched_page_hash = chain_hashes[target_pages - 1];
        res.anchor_state = std::move(restored_anchor);
        return res;
    }
}

// -----------------------------------------------------------------------------
// Pinning / Unpinning Pages & Prefixes
// -----------------------------------------------------------------------------

bool PrefixCache::pin_page(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    bool found = false;
    auto it = l1_pages_.find(page_hash);
    if (it != l1_pages_.end()) {
        erase_evictable_leaf_locked(it->second);
        it->second.pinned = true;
        found = true;
    }
    if (l2_->enabled && l2_->set_page_pinned_locked(page_hash, true)) {
        found = true;
    }
    return found;
}

bool PrefixCache::unpin_page(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    bool found = false;
    auto it = l1_pages_.find(page_hash);
    if (it != l1_pages_.end()) {
        it->second.pinned = false;
        insert_evictable_leaf_locked(it->second);
        found = true;
    }
    if (l2_->enabled && l2_->set_page_pinned_locked(page_hash, false)) {
        found = true;
    }
    return found;
}

uint32_t PrefixCache::pin_prefix(std::span<const int32_t> tokens,
                                 std::span<const VisionSpan> vision_spans,
                                 const Hash256& root_hash) {
    const uint32_t num_pages = static_cast<uint32_t>(tokens.size() / kKvPageTokens);
    if (num_pages == 0) return 0;

    std::vector<Hash256> hashes(num_pages);
    Hash256 prev = apply_namespace(root_hash);
    for (uint32_t p = 0; p < num_pages; ++p) {
        prev = compute_page_hash(prev, tokens.subspan(static_cast<size_t>(p) * kKvPageTokens, kKvPageTokens),
                                 p * kKvPageTokens, vision_spans);
        hashes[p] = prev;
    }

    uint32_t pinned_count = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t p = 0; p < num_pages; ++p) {
        const Hash256& ph = hashes[p];
        auto it = l1_pages_.find(ph);
        if (it != l1_pages_.end()) {
            erase_evictable_leaf_locked(it->second);
            it->second.pinned = true;
            ++pinned_count;
        }
        if (l2_->enabled) {
            (void)l2_->set_page_pinned_locked(ph, true);
        }
        const Hash256 ah = compute_gdn_anchor_key(ph, (p + 1) * kKvPageTokens);
        auto ait = l1_anchors_.find(ah);
        if (ait != l1_anchors_.end()) {
            if (!ait->second.pinned && ait->second.ref_count == 0) {
                evictable_anchors_.erase({ait->second.last_access_tick, ah});
            }
            ait->second.pinned = true;
            ait->second.ephemeral = false;
        }
        if (l2_->enabled) {
            auto l2_ait = l2_->anchors.find(ah);
            if (l2_ait != l2_->anchors.end() && !l2_ait->second.pinned) {
                l2_ait->second.pinned = true;
                l2_->index_dirty.store(true, std::memory_order_release);
            }
        }
    }
    evict_l1_anchors_if_needed_locked();
    return pinned_count;
}

uint32_t PrefixCache::unpin_prefix(std::span<const int32_t> tokens,
                                   std::span<const VisionSpan> vision_spans,
                                   const Hash256& root_hash) {
    const uint32_t num_pages = static_cast<uint32_t>(tokens.size() / kKvPageTokens);
    if (num_pages == 0) return 0;

    std::vector<Hash256> hashes(num_pages);
    Hash256 prev = apply_namespace(root_hash);
    for (uint32_t p = 0; p < num_pages; ++p) {
        prev = compute_page_hash(prev, tokens.subspan(static_cast<size_t>(p) * kKvPageTokens, kKvPageTokens),
                                 p * kKvPageTokens, vision_spans);
        hashes[p] = prev;
    }

    uint32_t unpinned_count = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t p = 0; p < num_pages; ++p) {
        const Hash256& ph = hashes[p];
        auto it = l1_pages_.find(ph);
        if (it != l1_pages_.end()) {
            if (it->second.pinned) {
                it->second.pinned = false;
                insert_evictable_leaf_locked(it->second);
            }
            ++unpinned_count;
        }
        if (l2_->enabled) {
            (void)l2_->set_page_pinned_locked(ph, false);
        }
        const Hash256 ah = compute_gdn_anchor_key(ph, (p + 1) * kKvPageTokens);
        auto ait = l1_anchors_.find(ah);
        if (ait != l1_anchors_.end()) {
            if (ait->second.pinned) {
                ait->second.pinned = false;
                if (ait->second.ref_count == 0) {
                    evictable_anchors_.emplace(ait->second.last_access_tick, ah);
                }
            }
        }
        if (l2_->enabled) {
            auto l2_ait = l2_->anchors.find(ah);
            if (l2_ait != l2_->anchors.end() && l2_ait->second.pinned) {
                l2_ait->second.pinned = false;
                l2_->index_dirty.store(true, std::memory_order_release);
            }
        }
    }
    evict_l1_anchors_if_needed_locked();
    return unpinned_count;
}

// -----------------------------------------------------------------------------
// Content-Addressed Vision Image Embedding Cache
// -----------------------------------------------------------------------------

void PrefixCache::put_image_embedding(const Hash256& image_hash,
                                      std::shared_ptr<const std::vector<uint8_t>> embedding_blob) {
    if (!embedding_blob) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t now_tick = next_tick_locked();

    auto it = l1_images_.find(image_hash);
    if (it != l1_images_.end()) {
        l1_image_lru_.erase({it->second.last_access_tick, image_hash});
        it->second.data = embedding_blob;
        it->second.last_access_tick = now_tick;
        l1_image_lru_.emplace(now_tick, image_hash);
    } else if (config_.image_cache_budget > 0) {
        while (l1_images_.size() >= config_.image_cache_budget && !l1_image_lru_.empty()) {
            const auto [t, victim] = *l1_image_lru_.begin();
            (void)t;
            l1_image_lru_.erase(l1_image_lru_.begin());
            l1_images_.erase(victim);
        }
        l1_images_.emplace(image_hash, L1ImageEntry{image_hash, embedding_blob, now_tick});
        l1_image_lru_.emplace(now_tick, image_hash);
    }

    if (l2_->enabled && l2_->images.find(image_hash) == l2_->images.end()) {
        L2Store::WriteTask task{};
        task.kind = L2Store::WriteKind::ImageEmbedding;
        task.key_hash = image_hash;
        task.tick = now_tick;
        task.blob = std::move(embedding_blob);
        (void)l2_->enqueue_task_under_owner_lock(std::move(task));
    }
}

std::shared_ptr<const std::vector<uint8_t>> PrefixCache::get_image_embedding(
    const Hash256& image_hash) {
    L2ImageEntry l2_entry{};
    bool found_l2 = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = l1_images_.find(image_hash);
        if (it != l1_images_.end()) {
            const uint64_t now_tick = next_tick_locked();
            l1_image_lru_.erase({it->second.last_access_tick, image_hash});
            it->second.last_access_tick = now_tick;
            l1_image_lru_.emplace(now_tick, image_hash);
            return it->second.data;
        }
        if (l2_->enabled) {
            auto l2_it = l2_->images.find(image_hash);
            if (l2_it != l2_->images.end()) {
                l2_entry = l2_it->second;
                found_l2 = true;
            }
        }
    }

    if (!found_l2 || !l2_->enabled) return nullptr;
    RestoreFailReason img_fail_reason = RestoreFailReason::Ok;
    auto blob = l2_->restore_image_blob(l2_entry, &img_fail_reason);
    std::lock_guard<std::mutex> lk(mu_);
    if (!blob) {
        l2_->prune_failed_image_locked(image_hash, l2_entry, img_fail_reason);
        return nullptr;
    }

    const uint64_t now_tick = next_tick_locked();
    auto l2_it = l2_->images.find(image_hash);
    if (l2_it != l2_->images.end()) l2_it->second.last_access_tick = now_tick;

    if (config_.image_cache_budget > 0 && l1_images_.find(image_hash) == l1_images_.end()) {
        while (l1_images_.size() >= config_.image_cache_budget && !l1_image_lru_.empty()) {
            const auto [t, victim] = *l1_image_lru_.begin();
            (void)t;
            l1_image_lru_.erase(l1_image_lru_.begin());
            l1_images_.erase(victim);
        }
        l1_images_.emplace(image_hash, L1ImageEntry{image_hash, blob, now_tick});
        l1_image_lru_.emplace(now_tick, image_hash);
    }
    return blob;
}

// -----------------------------------------------------------------------------
// Durability, Inspection & Diagnostics
// -----------------------------------------------------------------------------

void PrefixCache::flush() {
    if (l2_->enabled) l2_->flush_only();
}

void PrefixCache::clear_l1() {
    std::lock_guard<std::mutex> lk(mu_);
    while (evict_one_l1_page_locked()) {
        // Evict leaves iteratively until all unpinned zero-ref subtrees are cleared.
    }
    while (!evictable_anchors_.empty()) {
        const auto [t, ah] = *evictable_anchors_.begin();
        (void)t;
        evictable_anchors_.erase(evictable_anchors_.begin());
        l1_anchors_.erase(ah);
        ++l1_anchor_evictions_;
    }
    l1_images_.clear();
    l1_image_lru_.clear();
}

std::optional<KvPageInfo> PrefixCache::inspect_page(const Hash256& page_hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = l1_pages_.find(page_hash);
    if (it == l1_pages_.end()) return std::nullopt;
    const auto& n = it->second;
    return KvPageInfo{
        n.page_id, n.page_hash, n.parent_hash, n.token_offset,
        n.ref_count, n.pinned, n.last_access_tick, n.child_count
    };
}

std::optional<KvPageInfo> PrefixCache::inspect_page_by_id(uint32_t page_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (page_id >= l1_id_to_hash_.size() || !l1_id_to_hash_[page_id].has_value()) {
        return std::nullopt;
    }
    auto it = l1_pages_.find(*l1_id_to_hash_[page_id]);
    if (it == l1_pages_.end()) return std::nullopt;
    const auto& n = it->second;
    return KvPageInfo{
        n.page_id, n.page_hash, n.parent_hash, n.token_offset,
        n.ref_count, n.pinned, n.last_access_tick, n.child_count
    };
}

size_t PrefixCache::count_permanently_occupied_pages(std::span<const uint32_t> held_page_ids) const {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t total = config_.max_l1_pages;
    std::vector<uint8_t> occupied(total, 0);
    size_t count = 0;

    auto mark_with_ancestors = [&](uint32_t page_id) {
        if (page_id >= total || occupied[page_id]) return;
        occupied[page_id] = 1;
        ++count;
        if (page_id >= l1_id_to_hash_.size() || !l1_id_to_hash_[page_id].has_value()) return;
        auto it = l1_pages_.find(*l1_id_to_hash_[page_id]);
        while (it != l1_pages_.end() && !it->second.parent_hash.is_zero()) {
            auto pit = l1_pages_.find(it->second.parent_hash);
            if (pit == l1_pages_.end()) break;
            const uint32_t pid = pit->second.page_id;
            if (pid >= total || occupied[pid]) break;
            occupied[pid] = 1;
            ++count;
            it = pit;
        }
    };

    for (uint32_t id : held_page_ids) {
        mark_with_ancestors(id);
    }
    for (const auto& [h, node] : l1_pages_) {
        (void)h;
        if (node.pinned) {
            mark_with_ancestors(node.page_id);
        }
    }
    return count;
}

PrefixCacheStats PrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheStats s{};
    s.l1_pages_total = config_.max_l1_pages;
    s.l1_pages_free = static_cast<uint32_t>(free_page_ids_.size());
    s.l1_pages_cached = static_cast<uint32_t>(l1_pages_.size());
    for (const auto& [h, n] : l1_pages_) {
        if (n.pinned) ++s.l1_pages_pinned;
        if (n.ref_count > 0) ++s.l1_pages_in_use;
    }
    s.l1_anchors_cached = static_cast<uint32_t>(l1_anchors_.size());
    for (const auto& [h, a] : l1_anchors_) {
        if (a.pinned) ++s.l1_anchors_pinned;
    }
    s.l1_evictions = l1_evictions_;
    s.l1_anchor_evictions = l1_anchor_evictions_;

    if (l2_->enabled) {
        s.l2_pages_indexed = l2_->pages.size();
        s.l2_anchors_indexed = l2_->anchors.size();
        s.l2_bytes_used = l2_->physical_bytes;
        s.l2_bytes_budget = config_.max_l2_bytes;
        s.l2_evictions = l2_->evictions;
        s.l2_pages_written = l2_->pages_written;
        s.l2_anchors_written = l2_->anchors_written;
        s.l2_write_dropped = l2_->write_dropped;
        s.l2_pages_restored = l2_->pages_restored;
        s.l2_anchors_restored = l2_->anchors_restored;
        s.l2_corruption_events = l2_->corruption_events;
        s.index_load_ms = l2_->index_load_ms;
    }
    return s;
}

} // namespace hm
