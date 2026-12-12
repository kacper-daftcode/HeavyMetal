#pragma once

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <unistd.h>

// Keep parallel benchmark processes and their L2 locks independent. Only
// remove the directory created by this instance, after the engine closes.
struct BenchmarkCacheDir {
    std::filesystem::path path;

    BenchmarkCacheDir() {
        std::string pattern = (std::filesystem::temp_directory_path() / "hm_bench.XXXXXX").string();
        if (!::mkdtemp(pattern.data())) {
            throw std::system_error(errno, std::generic_category(), "mkdtemp");
        }
        path = pattern;
    }

    BenchmarkCacheDir(const BenchmarkCacheDir&) = delete;
    BenchmarkCacheDir& operator=(const BenchmarkCacheDir&) = delete;

    ~BenchmarkCacheDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};
