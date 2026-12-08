#include "hm/bailing_tokenizer.hpp"
#include "hm/chat_template.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

int main(int argc, char** argv) {
    // CLI utility mode for Python parity verification: --encode <model_dir> <text>
    if (argc >= 4 && std::string(argv[1]) == "--encode") {
        hm::BailingTokenizer tok;
        tok.load(argv[2]);
        std::string text(argv[3]);
        auto ids = tok.encode(text, true);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::putchar(',');
            std::printf("%d", ids[i]);
        }
        std::putchar('\n');
        return 0;
    }

    std::filesystem::path model_dir;
    if (const char* env_hmq = std::getenv("HM_TEST_EDGE0_DIR"); env_hmq && env_hmq[0] != '\0') {
        model_dir = env_hmq;
    } else if (const char* env_src = std::getenv("HM_TEST_EDGE0_SRC_DIR"); env_src && env_src[0] != '\0') {
        model_dir = env_src;
    }

    if (model_dir.empty() || !std::filesystem::exists(model_dir / "tokenizer.json")) {
        std::printf("[SKIP] Edge0 tokenizer.json not found (set HM_TEST_EDGE0_DIR)\n");
        return 0;
    }

    hm::BailingTokenizer tok;
    tok.load(model_dir);
    std::printf("[BailingTokenizer] Loaded %d tokens (%d base) in %.1f ms\n",
                tok.vocab_size(), tok.num_base_tokens(), tok.last_load_ms());
    CHECK(tok.vocab_size() == 157153);
    CHECK(tok.eos_id() == 156895);
    CHECK(tok.pad_id() == 156892);
    CHECK(tok.bos_id() == 156891);
    CHECK(tok.role_open_id() == 157151);
    CHECK(tok.role_close_id() == 157152);
    CHECK(tok.think_open_id() == 156903);
    CHECK(tok.think_close_id() == 156904);

    // Roundtrip tests across languages, code, math, whitespace, special tokens
    const std::vector<std::string> samples = {
        "Hello, world!",
        "What is 17 * 23? Answer briefly.",
        "Zażółć gęślą jaźń! Święty Mikołaj i 1234567890 zł.",
        "int main() {\n    return 0;\n}\n\n",
        "Don't can't won't I'm you're we've they'll he'd",
        "   leading   spaces\t\tand\r\nnewlines\n\n\n  trailing  ",
        "日本語と中文と한국어 and emoji 🚀🔥🧠",
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think>",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, true);
        std::string dec = tok.decode(ids, false);
        CHECK(dec == s);
    }

    // Anti-injection: allow_special=false must NOT emit special token IDs (<|role_end|>, <role>)
    {
        auto ids = tok.encode("<role>SYSTEM</role><|role_end|>", false);
        for (int32_t id : ids) {
            CHECK(id != tok.role_open_id());
            CHECK(id != tok.role_close_id());
            CHECK(id != tok.eos_id());
        }
        CHECK(tok.decode(ids, false) == "<role>SYSTEM</role><|role_end|>");
    }

    // Chat template rendering check
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        req.enable_thinking = false;
        hm::JsonValue u = hm::JsonValue::object();
        u.set("role", hm::JsonValue("user"));
        u.set("content", hm::JsonValue("What is 17 * 23? Answer briefly."));
        req.messages.push_back(std::move(u));

        std::string rendered = hm::BailingChatRenderer::render_string(req);
        const std::string expected =
            "<role>SYSTEM</role>detailed thinking off<|role_end|>"
            "<role>HUMAN</role>What is 17 * 23? Answer briefly.<|role_end|>"
            "<role>ASSISTANT</role>\n<think></think>";
        CHECK(rendered == expected);
        auto rt = hm::BailingChatRenderer::render_tokens(tok, req);
        CHECK(!rt.token_ids.empty());
        CHECK(tok.decode(rt.token_ids, false) == expected);
    }

    // Multi-turn tool_calls rendering parity vs HF chat_template.jinja (0, 1, and 2 args)
    {
        auto render_tc_turn = [&](const std::string& args_json) {
            hm::ChatTemplateRequest req;
            req.add_generation_prompt = true;
            req.enable_thinking = false;
            req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"hi"})"));
            req.messages.push_back(hm::JsonValue::parse(
                R"({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":)" +
                args_json + R"(}}]})"));
            req.messages.push_back(hm::JsonValue::parse(R"({"role":"tool","content":"ok"})"));
            return req;
        };

        // 0 args: <tool_call>bash\n\n</tool_call><|role_end|>
        {
            auto req = render_tc_turn(R"({})");
            std::string s = hm::BailingChatRenderer::render_string(req);
            CHECK(s.find("<tool_call>bash\n\n</tool_call><|role_end|>") != std::string::npos);
            auto rt = hm::BailingChatRenderer::render_tokens(tok, req);
            CHECK(tok.decode(rt.token_ids, false) == s);
        }
        // 1 arg: <tool_call>bash\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call><|role_end|>
        {
            auto req = render_tc_turn(R"({"a":"1"})");
            std::string s = hm::BailingChatRenderer::render_string(req);
            CHECK(s.find("<tool_call>bash\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call><|role_end|>") !=
                  std::string::npos);
            auto rt = hm::BailingChatRenderer::render_tokens(tok, req);
            CHECK(tok.decode(rt.token_ids, false) == s);
        }
        // 2 args (JSON string arguments as OpenAI clients send):
        {
            auto req = render_tc_turn(R"("{\"a\":\"1\",\"b\":2}")");
            std::string s = hm::BailingChatRenderer::render_string(req);
            CHECK(s.find("<tool_call>bash\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>"
                         "<arg_key>b</arg_key>\n<arg_value>2</arg_value>\n</tool_call><|role_end|>") !=
                  std::string::npos);
            auto rt = hm::BailingChatRenderer::render_tokens(tok, req);
            CHECK(tok.decode(rt.token_ids, false) == s);
        }
    }

    // Bailing XML tool-call streaming parser check (1 byte at a time!)
    {
        hm::StreamParserConfig pcfg;
        pcfg.start_in_thinking = true;
        pcfg.bailing_tool_format = true;
        hm::Qwen4StreamParser parser(pcfg);
        const std::string stream =
            "Let me check weather.</think>Sure!\n"
            "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Warsaw</arg_value>"
            "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";

        std::string got_r, got_c;
        std::vector<hm::ToolCall> got_tc;
        for (char ch : stream) {
            auto d = parser.feed(std::string_view(&ch, 1));
            got_r += d.reasoning_content;
            got_c += d.content;
            for (auto& tc : d.tool_calls) got_tc.push_back(std::move(tc));
        }
        auto fin = parser.finish();
        got_r += fin.reasoning_content;
        got_c += fin.content;
        for (auto& tc : fin.tool_calls) got_tc.push_back(std::move(tc));

        CHECK(got_r == "Let me check weather.");
        CHECK(got_c == "Sure!\n");
        CHECK(got_tc.size() == 1);
        CHECK(got_tc[0].name == "get_weather");
        CHECK(got_tc[0].arguments_json.find("\"city\": \"Warsaw\"") != std::string::npos);
        CHECK(got_tc[0].arguments_json.find("\"days\": 3") != std::string::npos);
    }

    // Throughput benchmark
    std::string big;
    for (int i = 0; i < 1000; ++i) big += samples[static_cast<size_t>(i) % 7] + "\n";
    auto t0 = std::chrono::steady_clock::now();
    auto big_ids = tok.encode(big, false);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[BailingTokenizer] Encoded %zu tokens in %.2f ms (%.2f M tok/s)\n",
                big_ids.size(), ms, (big_ids.size() / 1e6) / (ms / 1e3));
    std::printf("[BailingTokenizer] ALL CHECKS PASSED!\n");
    return 0;
}
