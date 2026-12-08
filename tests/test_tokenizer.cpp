#include "hm/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model_dir;
    if (const char* env_dir = std::getenv("HM_TEST_QWEN4_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }
    bool encode_stdin_lines = false;
    bool allow_special = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--encode-lines") encode_stdin_lines = true;
        else if (a == "--no-special") allow_special = false;
    }

    if (!std::filesystem::exists(std::filesystem::path(model_dir) / "tiktoken.model")) {
        std::fprintf(stderr, "[test_tokenizer] tiktoken.model not found in %s, skipping.\n", model_dir.c_str());
        return 0;
    }

    hm::Qwen4Tokenizer tok;
    tok.load(model_dir);

    if (encode_stdin_lines) {
        std::string line;
        while (std::getline(std::cin, line)) {
            // Unescape \n and \r from test harness
            std::string text;
            for (size_t i = 0; i < line.size(); ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    if (line[i + 1] == 'n') { text.push_back('\n'); ++i; continue; }
                    if (line[i + 1] == 'r') { text.push_back('\r'); ++i; continue; }
                    if (line[i + 1] == 't') { text.push_back('\t'); ++i; continue; }
                    if (line[i + 1] == '\\') { text.push_back('\\'); ++i; continue; }
                }
                text.push_back(line[i]);
            }
            auto ids = tok.encode(text, allow_special);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) std::putchar(',');
                std::printf("%d", ids[i]);
            }
            std::putchar('\n');
        }
        return 0;
    }

    std::printf("[test_tokenizer] Loaded %d tokens (%d base + %d special) in %.2f ms\n",
                tok.vocab_size(), tok.num_base_tokens(),
                tok.vocab_size() - tok.num_base_tokens(), tok.last_load_ms());

    if (tok.vocab_size() != hm::Qwen4Tokenizer::kExpectedVocabSize) {
        std::fprintf(stderr, "Unexpected vocab size: %d\n", tok.vocab_size());
        return 1;
    }

    // Roundtrip tests across Polish, code, JSON, contractions, CJK, emoji, whitespace, specials
    const std::vector<std::string> samples = {
        "Zażółć gęślą jaźń! HeavyMetal na Apple M5 Max (128 GB) — 200 tok/s.",
        "<|im_start|>system\nYou are HeavyMetal.<|im_end|>\n<|im_start|>user\nIt's DON'T we're I'VE they'll he'd 1234567890\r\n  \t  <|im_end|>",
        "template<typename T> inline void f(const T* x) { return x[0] + 42; }\n\n   // end",
        "日本語テスト 🚀🔥 café naive résumé — «guillemets»",
        std::string(200, 'A') + std::string(150, ' '),
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, true);
        std::string dec = tok.decode(ids, false);
        if (dec != s) {
            std::fprintf(stderr, "Roundtrip mismatch!\n  in : [%s]\n  out: [%s]\n", s.c_str(), dec.c_str());
            return 1;
        }
    }

    // Throughput benchmark (~1 MiB of mixed code + Polish + JSON)
    std::string big;
    big.reserve(1024 * 1024);
    while (big.size() < 1024 * 1024) {
        for (const auto& s : samples) big += s + "\n";
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto ids = tok.encode(big, true);
    const auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[test_tokenizer] Throughput: %.1f MB/s (%.2f M tok/s, %zu tokens from %zu bytes in %.2f ms)\n",
                (static_cast<double>(big.size()) / (1024.0 * 1024.0)) / sec,
                (static_cast<double>(ids.size()) / 1e6) / sec,
                ids.size(), big.size(), sec * 1000.0);
    std::printf("[test_tokenizer] ALL PASSED\n");
    return 0;
}
