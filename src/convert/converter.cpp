#include "hm/converter.hpp"
#include "hm/model_spec.hpp"
#include "hm/quant_spec.hpp"
#include "hm/safetensors.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace hm {
namespace {

void pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        ssize_t r = ::pwrite(fd, p + written, nbytes - written, static_cast<off_t>(offset + written));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("pwrite returned 0 bytes (unexpected short write)");
        }
        written += static_cast<size_t>(r);
    }
}

int open_output_file(const std::filesystem::path& path, uint64_t total_size) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to create output file: " + path.string());
    }
    // Bypass macOS Unified Buffer Cache during bulk multi-GB writes to keep RAM clean
    ::fcntl(fd, F_NOCACHE, 1);
    if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed on: " + path.string());
    }
    return fd;
}

struct WorkChunk {
    size_t plan_idx = 0;
    size_t src_sub_idx = 0;      // Index into item.src_names (for fused tensors)
    size_t src_tensor_id = 0;    // Unique ID per source tensor for deferred page-cache release
    size_t row_begin = 0;        // Row slice within that source tensor
    size_t row_count = 0;
    uint64_t dst_row_offset = 0; // Starting row index in the destination tensor
};

} // namespace

ConvertStats convert_qwen4_checkpoint(const ConvertOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    ConvertStats stats;

    if (!std::filesystem::exists(opts.src_dir / "config.json")) {
        throw std::runtime_error("Missing config.json in source dir: " + opts.src_dir.string());
    }
    std::filesystem::create_directories(opts.dst_dir);

    Qwen4Config cfg = parse_qwen4_config_file(opts.src_dir / "config.json");
    if (opts.no_mtp) cfg.mtp_num_hidden_layers = 0;
    if (opts.no_vision) cfg.vision_depth = 0;

    SafetensorsReader reader;
    reader.open(opts.src_dir);
    stats.source_tensor_count = reader.metadata().size();

    auto plan = build_qwen4_conversion_plan(
        cfg, reader.metadata(), opts.mode, opts.head_bf16,
        opts.ple_4b, opts.cpu_embed, opts.no_mtp, opts.no_vision
    );
    stats.output_tensor_count = plan.size();

    // Lay out exact aligned offsets for weights.hmq, ple.bin, and optional embed.bin
    uint64_t weights_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    uint64_t ple_cursor = 0;
    uint64_t embed_cursor = 0;

    HmqManifest manifest;
    manifest.format_version = kHmqFormatVersion;
    manifest.model_type = "qwen4_moe";
    manifest.quant_mode = opts.mode;
    manifest.group_size = kGroupSize;
    manifest.head_bf16 = opts.head_bf16;
    manifest.config = cfg;
    manifest.tensors.reserve(plan.size());

    int ple_plan_idx = -1;
    int embed_plan_idx = -1;
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        uint64_t data_bytes = 0;
        uint64_t sb_bytes = 0;
        compute_tensor_storage_bytes(item.dst_dtype, item.dst_shape, data_bytes, sb_bytes);

        HmqTensorEntry entry;
        entry.name = item.dst_name;
        entry.role = item.role;
        entry.file = item.dst_file;
        entry.dtype = item.dst_dtype;
        entry.shape = item.dst_shape;
        entry.data_bytes = data_bytes;
        entry.sb_bytes = sb_bytes;
        entry.group_size = (item.dst_dtype == DType::AFFINE4_G128)
                               ? 128u
                               : (entry.is_quantized() ? kGroupSize : 0u);
        entry.rht_seed = item.rht_seed;
        entry.splits = item.splits;

        if (item.dst_file == "ple.bin") {
            ple_plan_idx = static_cast<int>(i);
            entry.data_offset = ple_cursor;
            ple_cursor = align_up(ple_cursor + data_bytes, kPageSize);
        } else if (item.dst_file == "embed.bin") {
            embed_plan_idx = static_cast<int>(i);
            entry.data_offset = embed_cursor;
            embed_cursor = align_up(embed_cursor + data_bytes, kPageSize);
        } else {
            weights_cursor = align_up(weights_cursor, kTensorAlign);
            entry.data_offset = weights_cursor;
            weights_cursor += data_bytes;
            if (sb_bytes > 0) {
                weights_cursor = align_up(weights_cursor, kTensorAlign);
                entry.sb_offset = weights_cursor;
                weights_cursor += sb_bytes;
            }
        }
        manifest.tensors.push_back(std::move(entry));
    }

    const uint64_t total_weights_bytes = align_up(weights_cursor, kPageSize);
    const uint64_t total_ple_bytes = align_up(ple_cursor, kPageSize);
    const uint64_t total_embed_bytes = align_up(embed_cursor, kPageSize);
    manifest.weights_file_bytes = total_weights_bytes;
    manifest.ple_file_bytes = total_ple_bytes;
    manifest.embed_file_bytes = total_embed_bytes;
    stats.weights_bytes = total_weights_bytes;
    stats.ple_bytes = total_ple_bytes;
    stats.embed_bytes = total_embed_bytes;

    const int nthreads = (opts.num_threads > 0)
                             ? opts.num_threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    if (opts.verbose) {
        std::printf("[HeavyMetal] Converting Qwen4-35B-A3B (%s%s%s%s%s%s) using %d CPU threads\n",
                    quant_mode_name(opts.mode).data(),
                    opts.head_bf16 ? ", head=bf16" : ", head=8b",
                    opts.ple_4b ? ", ple=4b" : ", ple=bf16",
                    opts.cpu_embed ? ", embed=cpu_mmap" : "",
                    opts.no_mtp ? ", no-mtp" : "",
                    opts.no_vision ? ", no-vision" : "",
                    nthreads);
        std::printf("  Source tensors : %zu across %zu safetensors shards\n",
                    stats.source_tensor_count, reader.shard_count());
        std::printf("  Output tensors : %zu (Shared-X fused)\n", stats.output_tensor_count);
        std::printf("  weights.hmq    : %.2f GiB (%llu B, 16 KiB page-aligned)\n",
                    static_cast<double>(total_weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_weights_bytes));
        std::printf("  ple.bin        : %.2f GiB (%llu B, %s)\n",
                    static_cast<double>(total_ple_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_ple_bytes),
                    opts.ple_4b ? "4-bit g=128 CPU mmap" : "lossless BF16");
        if (total_embed_bytes > 0) {
            std::printf("  embed.bin      : %.2f GiB (%llu B, lossless BF16 CPU mmap)\n",
                        static_cast<double>(total_embed_bytes) / (1024.0 * 1024.0 * 1024.0),
                        static_cast<unsigned long long>(total_embed_bytes));
        }
        std::fflush(stdout);
    }

    // Build parallel work queue for weights.hmq
    std::vector<WorkChunk> chunks;
    chunks.reserve(4096);
    std::vector<uint32_t> src_tensor_chunk_counts;
    src_tensor_chunk_counts.reserve(plan.size() * 2);
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto& item = plan[i];
        if (item.dst_file != "weights.hmq") continue;

        if (item.src_names.size() > 1) {
            // Shared-X vertical concatenation along axis 0
            uint64_t dst_row = 0;
            for (size_t s = 0; s < item.src_names.size(); ++s) {
                const auto& sm = reader.metadata().at(item.src_names[s]);
                const size_t nrows = static_cast<size_t>(sm.shape[0]);
                const size_t tid = src_tensor_chunk_counts.size();
                src_tensor_chunk_counts.push_back(1);
                chunks.push_back({i, s, tid, 0, nrows, dst_row});
                dst_row += nrows;
            }
        } else {
            const auto& entry = manifest.tensors[i];
            const size_t tid = src_tensor_chunk_counts.size();
            if (entry.is_quantized()) {
                const size_t K = static_cast<size_t>(entry.shape.back());
                const size_t total_rows = static_cast<size_t>(entry.numel() / static_cast<int64_t>(K));
                // Split large tensors (MoE experts & lm_head) into ~16-expert / 8192-row work units
                size_t chunk_rows = total_rows;
                if (entry.shape.size() == 3 && entry.shape[0] == 256) {
                    // 16 experts per work chunk
                    chunk_rows = static_cast<size_t>(16 * entry.shape[1]);
                } else if (total_rows > 16384) {
                    chunk_rows = 8192;
                }
                uint32_t nchunks = 0;
                for (size_t r0 = 0; r0 < total_rows; r0 += chunk_rows) {
                    size_t rc = std::min(chunk_rows, total_rows - r0);
                    chunks.push_back({i, 0, tid, r0, rc, r0});
                    ++nchunks;
                }
                src_tensor_chunk_counts.push_back(nchunks);
            } else {
                // Non-quantized single tensor copied directly
                src_tensor_chunk_counts.push_back(1);
                chunks.push_back({i, 0, tid, 0, 0, 0});
            }
        }
    }

    auto remaining_src_chunks =
        std::make_unique<std::atomic<uint32_t>[]>(src_tensor_chunk_counts.size());
    for (size_t i = 0; i < src_tensor_chunk_counts.size(); ++i) {
        remaining_src_chunks[i].store(src_tensor_chunk_counts[i], std::memory_order_relaxed);
    }

    // Write weights.hmq in parallel
    const auto t_w0 = std::chrono::steady_clock::now();
    const auto weights_path = opts.dst_dir / "weights.hmq";
    int wfd = open_output_file(weights_path, total_weights_bytes);

    std::atomic<size_t> next_chunk{0};
    std::atomic<size_t> done_chunks{0};
    std::atomic<bool> has_err{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;

    auto worker_fn = [&]() {
        std::vector<uint8_t> q_buf;
        std::vector<AffineScaleBias> sb_buf;
        std::vector<bf16_t> sc_bf16_buf;

        while (true) {
            if (has_err.load(std::memory_order_acquire)) return;
            const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (ci >= chunks.size()) break;

            try {
                const auto& ch = chunks[ci];
                const auto& item = plan[ch.plan_idx];
                const auto& entry = manifest.tensors[ch.plan_idx];
                const std::string& src_name = item.src_names[ch.src_sub_idx];
                const TensorView tv = reader.get_tensor(src_name);

                if (entry.is_quantized()) {
                    if (tv.dtype != DType::BF16) {
                        throw std::runtime_error("Expected BF16 source tensor for quantization: " +
                                                 src_name + " (got " +
                                                 std::string(dtype_name(tv.dtype)) + ")");
                    }
                    const size_t K = static_cast<size_t>(entry.shape.back());
                    const size_t groups_per_row = K / kGroupSize;
                    if ((ch.row_begin + ch.row_count) * K * sizeof(bf16_t) > tv.nbytes) {
                        throw std::runtime_error("Source tensor byte size too small for slice: " +
                                                 src_name);
                    }
                    const bf16_t* src_bf16 = reinterpret_cast<const bf16_t*>(tv.data) + ch.row_begin * K;
                    const size_t out_sb_count = ch.row_count * groups_per_row;

                    if (entry.dtype == DType::RHT_LM3_G64 || entry.dtype == DType::RHT_LM2_G64) {
                        const size_t grp_bytes = (entry.dtype == DType::RHT_LM3_G64)
                                                     ? kRhtLm3GroupBytes
                                                     : kAffine2GroupBytes;
                        const size_t out_q_bytes = ch.row_count * groups_per_row * grp_bytes;
                        q_buf.resize(out_q_bytes);
                        sc_bf16_buf.resize(out_sb_count);
                        if (entry.dtype == DType::RHT_LM3_G64) {
                            quantize_rows_rht_lm3(src_bf16, ch.row_count, K, entry.rht_seed, q_buf.data(), sc_bf16_buf.data());
                        } else {
                            quantize_rows_rht_lm2(src_bf16, ch.row_count, K, entry.rht_seed, q_buf.data(), sc_bf16_buf.data());
                        }
                        const uint64_t q_off = entry.data_offset + ch.dst_row_offset * groups_per_row * grp_bytes;
                        const uint64_t sb_off = entry.sb_offset + ch.dst_row_offset * groups_per_row * sizeof(bf16_t);
                        pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                        pwrite_all(wfd, sc_bf16_buf.data(), out_sb_count * sizeof(bf16_t), sb_off);
                    } else {
                        const size_t grp_bytes = (entry.dtype == DType::AFFINE6_G64)
                                                     ? kAffine6GroupBytes
                                                     : kAffine8GroupBytes;
                        const size_t out_q_bytes = ch.row_count * groups_per_row * grp_bytes;
                        q_buf.resize(out_q_bytes);
                        sb_buf.resize(out_sb_count);
                        if (entry.dtype == DType::AFFINE6_G64) {
                            quantize_rows_affine6(src_bf16, ch.row_count, K, q_buf.data(), sb_buf.data());
                        } else {
                            quantize_rows_affine8(src_bf16, ch.row_count, K, q_buf.data(), sb_buf.data());
                        }
                        const uint64_t q_off = entry.data_offset + ch.dst_row_offset * groups_per_row * grp_bytes;
                        const uint64_t sb_off = entry.sb_offset + ch.dst_row_offset * groups_per_row * sizeof(AffineScaleBias);
                        pwrite_all(wfd, q_buf.data(), out_q_bytes, q_off);
                        pwrite_all(wfd, sb_buf.data(), out_sb_count * sizeof(AffineScaleBias), sb_off);
                    }
                } else {
                    if (item.src_names.size() > 1) {
                        // Fused BF16 along axis 0
                        if (tv.dtype != DType::BF16) {
                            throw std::runtime_error("Expected BF16 source tensor for fused copy: " +
                                                     src_name + " (got " +
                                                     std::string(dtype_name(tv.dtype)) + ")");
                        }
                        const size_t K = static_cast<size_t>(entry.shape.back());
                        const uint64_t dst_off = entry.data_offset + ch.dst_row_offset * K * 2;
                        pwrite_all(wfd, tv.data, tv.nbytes, dst_off);
                    } else {
                        if (tv.dtype != entry.dtype) {
                            throw std::runtime_error("DType mismatch on raw copy for: " + entry.name);
                        }
                        if (tv.nbytes != entry.data_bytes) {
                            throw std::runtime_error("Byte size mismatch on raw copy for: " + entry.name);
                        }
                        pwrite_all(wfd, tv.data, tv.nbytes, entry.data_offset);
                    }
                }

                // Drop source tensor pages from OS page cache once its final chunk finishes.
                if (remaining_src_chunks[ch.src_tensor_id].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    reader.release_tensor_pages(src_name);
                }

                const size_t d = done_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opts.verbose && (d % 200 == 0 || d == chunks.size())) {
                    std::printf("\r  weights.hmq progress: %zu / %zu chunks (%.0f%%)",
                                d, chunks.size(), 100.0 * static_cast<double>(d) / static_cast<double>(chunks.size()));
                    std::fflush(stdout);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
                has_err.store(true, std::memory_order_release);
                return;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();
    if (opts.verbose) std::printf("\n");

    if (first_err) {
        ::close(wfd);
        std::rethrow_exception(first_err);
    }

    // Write 64-byte HMQ header at offset 0
    HmqFileHeader hdr{};
    std::memcpy(hdr.magic, kHmqMagic, sizeof(hdr.magic));
    hdr.version = kHmqFormatVersion;
    hdr.group_size = kGroupSize;
    hdr.quant_mode = static_cast<uint32_t>(opts.mode);
    hdr.tensor_align = static_cast<uint32_t>(kTensorAlign);
    hdr.tensor_count = manifest.tensors.size();
    hdr.payload_bytes = total_weights_bytes;
    try {
        pwrite_all(wfd, &hdr, sizeof(hdr), 0);
    } catch (...) {
        ::close(wfd);
        throw;
    }
    ::close(wfd);

    const auto t_w1 = std::chrono::steady_clock::now();
    stats.elapsed_weights_sec = std::chrono::duration<double>(t_w1 - t_w0).count();
    if (opts.verbose) {
        std::printf("  weights.hmq written in %.2f s (%.2f GB/s out)\n",
                    stats.elapsed_weights_sec,
                    static_cast<double>(total_weights_bytes) / 1e9 / std::max(1e-6, stats.elapsed_weights_sec));
        std::fflush(stdout);
    }

    // Write optional CPU-mmap embed.bin (lossless BF16 token embeddings kept out of GPU RAM)
    if (embed_plan_idx >= 0 && total_embed_bytes > 0) {
        const auto& emb_item = plan[static_cast<size_t>(embed_plan_idx)];
        const auto embed_path = opts.dst_dir / "embed.bin";
        int efd = open_output_file(embed_path, total_embed_bytes);
        try {
            const TensorView tv = reader.get_tensor(emb_item.src_names[0]);
            constexpr size_t kCopyBlock = 16 * 1024 * 1024;
            size_t pos = 0;
            while (pos < tv.nbytes) {
                size_t n = std::min(kCopyBlock, tv.nbytes - pos);
                pwrite_all(efd, tv.data + pos, n, pos);
                pos += n;
            }
            reader.release_tensor_pages(emb_item.src_names[0]);
        } catch (...) {
            ::close(efd);
            throw;
        }
        ::close(efd);
    }

    // Write ple.bin (128 shards: lossless BF16 or 4-bit AFFINE4_G128 68 B/row)
    const auto t_p0 = std::chrono::steady_clock::now();
    const auto ple_path = opts.dst_dir / "ple.bin";
    bool reuse_ple = false;
    if (opts.skip_ple && std::filesystem::exists(ple_path)) {
        if (std::filesystem::file_size(ple_path) == total_ple_bytes) {
            reuse_ple = true;
            if (opts.verbose) {
                std::printf("  ple.bin reused existing file (%llu B)\n",
                            static_cast<unsigned long long>(total_ple_bytes));
            }
        }
    }

    if (!reuse_ple && ple_plan_idx >= 0) {
        const auto& ple_item = plan[static_cast<size_t>(ple_plan_idx)];
        const bool is_ple_q4 = (ple_item.dst_dtype == DType::AFFINE4_G128);
        int pfd = open_output_file(ple_path, total_ple_bytes);

        // Precompute shard byte offsets in ple.bin
        std::vector<uint64_t> shard_offsets(ple_item.src_names.size(), 0);
        uint64_t cur = 0;
        for (size_t s = 0; s < ple_item.src_names.size(); ++s) {
            shard_offsets[s] = cur;
            const auto& tv = reader.get_tensor(ple_item.src_names[s]);
            if (is_ple_q4) {
                const uint64_t rows_s = tv.nbytes / (128u * sizeof(bf16_t));
                cur += rows_s * kPleQ4RowBytes;
            } else {
                cur += tv.nbytes;
            }
        }

        const int io_threads = is_ple_q4 ? std::min(12, nthreads) : std::min(4, nthreads);
        std::atomic<size_t> next_shard{0};
        std::atomic<size_t> done_shards{0};
        first_err = nullptr;
        has_err.store(false, std::memory_order_relaxed);

        auto ple_worker = [&]() {
            constexpr size_t kCopyBlock = 16 * 1024 * 1024; // 16 MiB
            std::vector<uint8_t> q4_buf;
            while (true) {
                if (has_err.load(std::memory_order_acquire)) return;
                size_t si = next_shard.fetch_add(1, std::memory_order_relaxed);
                if (si >= ple_item.src_names.size()) break;
                try {
                    const std::string& sname = ple_item.src_names[si];
                    const TensorView tv = reader.get_tensor(sname);
                    uint64_t off = shard_offsets[si];
                    if (is_ple_q4) {
                        const size_t nrows = tv.nbytes / (128u * sizeof(bf16_t));
                        const bf16_t* src_bf = reinterpret_cast<const bf16_t*>(tv.data);
                        constexpr size_t kRowChunk = 65536u;
                        q4_buf.resize(std::min(nrows, kRowChunk) * kPleQ4RowBytes);
                        for (size_t r0 = 0; r0 < nrows; r0 += kRowChunk) {
                            const size_t rc = std::min(kRowChunk, nrows - r0);
                            for (size_t r = 0; r < rc; ++r) {
                                quantize_affine4_row128(
                                    src_bf + (r0 + r) * 128u,
                                    q4_buf.data() + r * kPleQ4RowBytes
                                );
                            }
                            pwrite_all(pfd, q4_buf.data(), rc * kPleQ4RowBytes, off + r0 * kPleQ4RowBytes);
                        }
                    } else {
                        size_t pos = 0;
                        while (pos < tv.nbytes) {
                            size_t n = std::min(kCopyBlock, tv.nbytes - pos);
                            pwrite_all(pfd, tv.data + pos, n, off + pos);
                            pos += n;
                        }
                    }
                    // Drop source shard from page cache right after copying
                    reader.release_tensor_pages(sname);
                    size_t d = done_shards.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (opts.verbose && (d % 16 == 0 || d == ple_item.src_names.size())) {
                        std::printf("\r  ple.bin progress: %zu / %zu shards (%.0f%%)",
                                    d, ple_item.src_names.size(),
                                    100.0 * static_cast<double>(d) / static_cast<double>(ple_item.src_names.size()));
                        std::fflush(stdout);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                    has_err.store(true, std::memory_order_release);
                    return;
                }
            }
        };

        std::vector<std::thread> io_pool;
        for (int t = 0; t < io_threads; ++t) io_pool.emplace_back(ple_worker);
        for (auto& th : io_pool) th.join();
        if (opts.verbose) std::printf("\n");
        ::close(pfd);
        if (first_err) std::rethrow_exception(first_err);
    }

    const auto t_p1 = std::chrono::steady_clock::now();
    stats.elapsed_ple_sec = std::chrono::duration<double>(t_p1 - t_p0).count();
    if (opts.verbose && !reuse_ple) {
        std::printf("  ple.bin written in %.2f s (%.2f GB/s out)\n",
                    stats.elapsed_ple_sec,
                    static_cast<double>(total_ple_bytes) / 1e9 / std::max(1e-6, stats.elapsed_ple_sec));
    }

    // Copy small metadata & tokenizer files so the destination directory is self-contained
    static const char* kAuxFiles[] = {
        "config.json",
        "generation_config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
    };
    for (const char* f : kAuxFiles) {
        auto src_f = opts.src_dir / f;
        if (std::filesystem::exists(src_f)) {
            std::filesystem::copy_file(src_f, opts.dst_dir / f,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    manifest.save_to_file(opts.dst_dir / "manifest.json");

    const auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_total_sec = std::chrono::duration<double>(t_end - t_start).count();
    if (opts.verbose) {
        std::printf("[HeavyMetal] Done in %.2f s -> %s\n",
                    stats.elapsed_total_sec, opts.dst_dir.c_str());
    }
    return stats;
}

ConvertStats repack_hmq_v1_to_v2(const RepackV2Options& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    ConvertStats stats;

    const auto src_manifest_path = opts.src_hmq_dir / "manifest.json";
    const auto src_weights_path = opts.src_hmq_dir / "weights.hmq";
    if (!std::filesystem::exists(src_manifest_path) || !std::filesystem::exists(src_weights_path)) {
        throw std::runtime_error("Source HMQ v1 directory missing manifest.json or weights.hmq: " +
                                 opts.src_hmq_dir.string());
    }
    std::filesystem::create_directories(opts.dst_hmq_dir);

    const HmqManifest v1 = HmqManifest::load_from_file(src_manifest_path);
    if (v1.format_version != kHmqFormatVersion) {
        throw std::runtime_error("repack_hmq_v1_to_v2 requires HMQ v1 source (got version " +
                                 std::to_string(v1.format_version) + ")");
    }
    stats.source_tensor_count = v1.tensors.size();
    stats.output_tensor_count = v1.tensors.size();

    // Read-only mmap of source weights.hmq
    int sfd = ::open(src_weights_path.c_str(), O_RDONLY);
    if (sfd < 0) {
        throw std::runtime_error("Cannot open source weights.hmq: " + src_weights_path.string());
    }
    struct stat st{};
    if (::fstat(sfd, &st) != 0) {
        ::close(sfd);
        throw std::runtime_error("fstat failed on source weights.hmq");
    }
    const size_t src_size = static_cast<size_t>(st.st_size);
    void* src_map = ::mmap(nullptr, src_size, PROT_READ, MAP_PRIVATE, sfd, 0);
    if (src_map == MAP_FAILED) {
        ::close(sfd);
        throw std::runtime_error("mmap failed on source weights.hmq");
    }
    ::madvise(src_map, src_size, MADV_SEQUENTIAL);

    struct MmapGuard {
        void* p;
        size_t n;
        int fd;
        ~MmapGuard() {
            if (p && p != MAP_FAILED) ::munmap(p, n);
            if (fd >= 0) ::close(fd);
        }
    } src_guard{src_map, src_size, sfd};

    const auto* src_hdr = static_cast<const HmqFileHeader*>(src_map);
    if (std::memcmp(src_hdr->magic, kHmqMagic, sizeof(kHmqMagic)) != 0 ||
        src_hdr->version != kHmqFormatVersion) {
        throw std::runtime_error("Invalid HMQ v1 binary header in " + src_weights_path.string());
    }

    // Build HMQ v2 manifest layout:
    //   weights_base.hmq : BF16/norm/embed/micro_bf16/vision + W_base(hi4, 32 B/grp) + W_sb(4 B/grp)
    //   weights_delta.hmq: W_delta(lo2 16 B/grp for 6b; lo4 32 B/grp for 8b)
    uint64_t base_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);
    uint64_t delta_cursor = align_up(sizeof(HmqFileHeader), kTensorAlign);

    HmqManifest v2 = v1;
    v2.format_version = kHmqFormatVersionV2;
    v2.tensors.clear();
    v2.tensors.reserve(v1.tensors.size());

    for (const auto& e1 : v1.tensors) {
        HmqTensorEntry e2 = e1;
        // CPU-only tables have offsets relative to their own backing file.
        if (e1.file == "ple.bin" || e1.file == "embed.bin") {
            v2.tensors.push_back(std::move(e2));
            continue;
        }
        e2.file = "weights_base.hmq";
        // The 8-bit MoE kernels consume contiguous bytes. Only dense 8-bit
        // projections and 6-bit experts have progressive Metal implementations.
        if (e1.dtype == DType::AFFINE6_G64 ||
            (e1.dtype == DType::AFFINE8_G64 && !e1.is_routed_expert())) {
            const uint64_t K = static_cast<uint64_t>(e1.shape.back());
            const uint64_t rows = static_cast<uint64_t>(e1.numel()) / K;
            const uint64_t groups = rows * (K / kGroupSize);
            const bool is_6b = (e1.dtype == DType::AFFINE6_G64);

            e2.dtype = is_6b ? DType::AFFINE6_PROG_G64 : DType::AFFINE8_PROG_G64;
            e2.data_bytes = groups * kAffine4GroupBytes; // 32 B/group hi4
            e2.sb_bytes = groups * sizeof(AffineScaleBias);
            e2.group_size = kGroupSize;

            base_cursor = align_up(base_cursor, kTensorAlign);
            e2.data_offset = base_cursor;
            base_cursor += e2.data_bytes;

            base_cursor = align_up(base_cursor, kTensorAlign);
            e2.sb_offset = base_cursor;
            base_cursor += e2.sb_bytes;

            e2.delta_file = "weights_delta.hmq";
            e2.delta_bytes = groups * (is_6b ? kAffine2GroupBytes : kAffine4GroupBytes);
            delta_cursor = align_up(delta_cursor, kTensorAlign);
            e2.delta_offset = delta_cursor;
            delta_cursor += e2.delta_bytes;
        } else {
            base_cursor = align_up(base_cursor, kTensorAlign);
            e2.data_offset = base_cursor;
            base_cursor += e2.data_bytes;
            e2.sb_offset = 0;
            if (e2.sb_bytes > 0) {
                base_cursor = align_up(base_cursor, kTensorAlign);
                e2.sb_offset = base_cursor;
                base_cursor += e2.sb_bytes;
            }
            e2.delta_file.clear();
            e2.delta_offset = 0;
            e2.delta_bytes = 0;
        }
        v2.tensors.push_back(std::move(e2));
    }

    const uint64_t total_base_bytes = align_up(base_cursor, kPageSize);
    const uint64_t total_delta_bytes = align_up(delta_cursor, kPageSize);
    v2.weights_file_bytes = total_base_bytes;
    v2.delta_file_bytes = total_delta_bytes;
    stats.weights_bytes = total_base_bytes;
    stats.delta_bytes = total_delta_bytes;
    stats.ple_bytes = v2.ple_file_bytes;
    stats.embed_bytes = v2.embed_file_bytes;

    const int nthreads = (opts.num_threads > 0)
                             ? opts.num_threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    if (opts.verbose) {
        std::printf("[HeavyMetal] Repacking HMQ v1 -> HMQ v2 (lossless progressive MSB-first) using %d CPU threads\n",
                    nthreads);
        std::printf("  Source          : %s (%.2f GiB)\n",
                    opts.src_hmq_dir.c_str(),
                    static_cast<double>(v1.weights_file_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::printf("  weights_base.hmq: %.2f GiB (%llu B, Lite + shared base)\n",
                    static_cast<double>(total_base_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_base_bytes));
        std::printf("  weights_delta.hmq: %.2f GiB (%llu B, Full refinement)\n",
                    static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(total_delta_bytes));
        std::fflush(stdout);
    }

    struct RepackChunk {
        size_t tensor_idx = 0;
        uint64_t group_begin = 0;
        uint64_t group_count = 0;
    };
    std::vector<RepackChunk> chunks;
    chunks.reserve(4096);

    for (size_t i = 0; i < v1.tensors.size(); ++i) {
        const auto& e1 = v1.tensors[i];
        if (e1.file == "ple.bin" || e1.file == "embed.bin") continue;
        if (v2.tensors[i].is_progressive()) {
            const uint64_t K = static_cast<uint64_t>(e1.shape.back());
            const uint64_t rows = static_cast<uint64_t>(e1.numel()) / K;
            const uint64_t groups = rows * (K / kGroupSize);
            constexpr uint64_t kGroupsPerChunk = 262144; // ~12-16 MiB per chunk
            for (uint64_t g0 = 0; g0 < groups; g0 += kGroupsPerChunk) {
                uint64_t gc = std::min(kGroupsPerChunk, groups - g0);
                chunks.push_back({i, g0, gc});
            }
        } else {
            chunks.push_back({i, 0, 0});
        }
    }

    const auto t_w0 = std::chrono::steady_clock::now();
    int base_fd = open_output_file(opts.dst_hmq_dir / "weights_base.hmq", total_base_bytes);
    int delta_fd = open_output_file(opts.dst_hmq_dir / "weights_delta.hmq", total_delta_bytes);

    std::atomic<size_t> next_chunk{0};
    std::atomic<size_t> done_chunks{0};
    std::atomic<bool> has_err{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;
    const auto* src_bytes = static_cast<const uint8_t*>(src_map);

    auto worker_fn = [&]() {
        std::vector<uint8_t> base_buf;
        std::vector<uint8_t> delta_buf;
        while (true) {
            if (has_err.load(std::memory_order_acquire)) return;
            const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (ci >= chunks.size()) break;
            try {
                const auto& ch = chunks[ci];
                const auto& e1 = v1.tensors[ch.tensor_idx];
                const auto& e2 = v2.tensors[ch.tensor_idx];
                if (e2.dtype == DType::AFFINE6_PROG_G64) {
                    const size_t base_nbytes = static_cast<size_t>(ch.group_count * kAffine4GroupBytes);
                    const size_t delta_nbytes = static_cast<size_t>(ch.group_count * kAffine2GroupBytes);
                    const size_t sb_nbytes = static_cast<size_t>(ch.group_count * sizeof(AffineScaleBias));
                    base_buf.resize(base_nbytes);
                    delta_buf.resize(delta_nbytes);

                    const uint8_t* s_ptr = src_bytes + e1.data_offset + ch.group_begin * kAffine6GroupBytes;
                    for (uint64_t g = 0; g < ch.group_count; ++g) {
                        repack_affine6_v1_to_prog_group(
                            s_ptr + g * kAffine6GroupBytes,
                            base_buf.data() + g * kAffine4GroupBytes,
                            delta_buf.data() + g * kAffine2GroupBytes);
                    }
                    pwrite_all(base_fd, base_buf.data(), base_nbytes,
                               e2.data_offset + ch.group_begin * kAffine4GroupBytes);
                    pwrite_all(base_fd,
                               src_bytes + e1.sb_offset + ch.group_begin * sizeof(AffineScaleBias),
                               sb_nbytes,
                               e2.sb_offset + ch.group_begin * sizeof(AffineScaleBias));
                    pwrite_all(delta_fd, delta_buf.data(), delta_nbytes,
                               e2.delta_offset + ch.group_begin * kAffine2GroupBytes);
                } else if (e2.dtype == DType::AFFINE8_PROG_G64) {
                    const size_t base_nbytes = static_cast<size_t>(ch.group_count * kAffine4GroupBytes);
                    const size_t delta_nbytes = static_cast<size_t>(ch.group_count * kAffine4GroupBytes);
                    const size_t sb_nbytes = static_cast<size_t>(ch.group_count * sizeof(AffineScaleBias));
                    base_buf.resize(base_nbytes);
                    delta_buf.resize(delta_nbytes);

                    const uint8_t* s_ptr = src_bytes + e1.data_offset + ch.group_begin * kAffine8GroupBytes;
                    for (uint64_t g = 0; g < ch.group_count; ++g) {
                        repack_affine8_v1_to_prog_group(
                            s_ptr + g * kAffine8GroupBytes,
                            base_buf.data() + g * kAffine4GroupBytes,
                            delta_buf.data() + g * kAffine4GroupBytes);
                    }
                    pwrite_all(base_fd, base_buf.data(), base_nbytes,
                               e2.data_offset + ch.group_begin * kAffine4GroupBytes);
                    pwrite_all(base_fd,
                               src_bytes + e1.sb_offset + ch.group_begin * sizeof(AffineScaleBias),
                               sb_nbytes,
                               e2.sb_offset + ch.group_begin * sizeof(AffineScaleBias));
                    pwrite_all(delta_fd, delta_buf.data(), delta_nbytes,
                               e2.delta_offset + ch.group_begin * kAffine4GroupBytes);
                } else {
                    pwrite_all(base_fd, src_bytes + e1.data_offset, static_cast<size_t>(e1.data_bytes),
                               e2.data_offset);
                    if (e2.sb_bytes > 0) {
                        pwrite_all(base_fd, src_bytes + e1.sb_offset, static_cast<size_t>(e1.sb_bytes),
                                   e2.sb_offset);
                    }
                }

                const size_t d = done_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opts.verbose && (d % 50 == 0 || d == chunks.size())) {
                    std::printf("\r  repack progress: %zu / %zu chunks (%.0f%%)",
                                d, chunks.size(),
                                100.0 * static_cast<double>(d) / static_cast<double>(chunks.size()));
                    std::fflush(stdout);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
                has_err.store(true, std::memory_order_release);
                return;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_fn);
    for (auto& th : pool) th.join();
    if (opts.verbose) std::printf("\n");

    if (first_err) {
        ::close(base_fd);
        ::close(delta_fd);
        std::rethrow_exception(first_err);
    }

    auto write_v2_hdr = [&](int fd, uint64_t payload_bytes) {
        HmqFileHeader hdr{};
        std::memcpy(hdr.magic, kHmqMagicV2, sizeof(hdr.magic));
        hdr.version = kHmqFormatVersionV2;
        hdr.group_size = kGroupSize;
        hdr.quant_mode = static_cast<uint32_t>(v2.quant_mode);
        hdr.tensor_align = static_cast<uint32_t>(kTensorAlign);
        hdr.tensor_count = v2.tensors.size();
        hdr.payload_bytes = payload_bytes;
        pwrite_all(fd, &hdr, sizeof(hdr), 0);
    };
    try {
        write_v2_hdr(base_fd, total_base_bytes);
        write_v2_hdr(delta_fd, total_delta_bytes);
    } catch (...) {
        ::close(base_fd);
        ::close(delta_fd);
        throw;
    }
    ::close(base_fd);
    ::close(delta_fd);

    const auto t_w1 = std::chrono::steady_clock::now();
    stats.elapsed_weights_sec = std::chrono::duration<double>(t_w1 - t_w0).count();

    // Link or copy ple.bin (unchanged 38 GiB BF16 table)
    const auto src_ple = opts.src_hmq_dir / "ple.bin";
    const auto dst_ple = opts.dst_hmq_dir / "ple.bin";
    if (std::filesystem::exists(src_ple)) {
        if (opts.symlink_ple) {
            std::error_code ec;
            std::filesystem::remove(dst_ple, ec);
            std::filesystem::create_symlink(std::filesystem::canonical(src_ple), dst_ple);
        } else {
            std::filesystem::copy_file(src_ple, dst_ple,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    if (v1.embed_file_bytes > 0) {
        std::filesystem::copy_file(opts.src_hmq_dir / "embed.bin", opts.dst_hmq_dir / "embed.bin",
                                   std::filesystem::copy_options::overwrite_existing);
    }

    // Copy small metadata & tokenizer files so dst_dir is self-contained
    static const char* kAuxFiles[] = {
        "config.json",
        "generation_config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
    };
    for (const char* f : kAuxFiles) {
        auto src_f = opts.src_hmq_dir / f;
        if (std::filesystem::exists(src_f)) {
            std::filesystem::copy_file(src_f, opts.dst_hmq_dir / f,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    v2.save_to_file(opts.dst_hmq_dir / "manifest.json");

    const auto t_end = std::chrono::steady_clock::now();
    stats.elapsed_total_sec = std::chrono::duration<double>(t_end - t_start).count();
    if (opts.verbose) {
        std::printf("[HeavyMetal] Repack HMQ v2 done in %.2f s (%.2f GB/s out) -> %s\n",
                    stats.elapsed_total_sec,
                    static_cast<double>(total_base_bytes + total_delta_bytes) / 1e9 /
                        std::max(1e-6, stats.elapsed_weights_sec),
                    opts.dst_hmq_dir.c_str());
    }
    return stats;
}

} // namespace hm
