#include "hm/bailing_tokenizer.hpp"
#include "hm/chat_template.hpp"
#include "hm/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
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

#define CHECK_EQ(a, b)                                                                           \
    do {                                                                                         \
        auto _a = (a);                                                                           \
        auto _b = (b);                                                                           \
        if (!(_a == _b)) {                                                                       \
            std::cerr << "CHECK_EQ FAILED (" << __FILE__ << ":" << __LINE__ << "): "             \
                      << #a << " != " << #b << "\n  lhs=" << _a << "\n  rhs=" << _b << "\n";     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

std::string read_all_stdin() {
    std::ostringstream oss;
    oss << std::cin.rdbuf();
    return oss.str();
}

int run_batch_encode(const std::string& model_dir) {
    hm::Dory2Tokenizer tok;
    tok.load(model_dir);

    const std::string raw = read_all_stdin();
    hm::JsonValue reqs = hm::JsonValue::parse(raw);
    hm::JsonValue out = hm::JsonValue::array();
    for (const auto& item : reqs.as_array()) {
        const std::string& text = item.at("text").as_string();
        std::string mode = "allow_special";
        if (const auto* mv = item.find("mode"); mv && mv->is_string()) {
            mode = mv->as_string();
        }
        std::vector<int32_t> ids;
        if (mode == "literal") {
            ids = tok.encode_literal(text);
        } else if (mode == "no_special") {
            ids = tok.encode(text, false);
        } else {
            ids = tok.encode(text, true);
        }
        hm::JsonValue arr = hm::JsonValue::array();
        for (int32_t id : ids) arr.push_back(hm::JsonValue(static_cast<int64_t>(id)));
        out.push_back(std::move(arr));
    }
    std::cout << hm::dump_json_compact(out) << "\n";
    return 0;
}

int run_batch_chat(const std::string& model_dir) {
    hm::Dory2Tokenizer tok;
    const bool has_tok = !model_dir.empty() && model_dir != "-";
    if (has_tok) {
        tok.load(model_dir);
    }

    const std::string raw = read_all_stdin();
    hm::JsonValue reqs = hm::JsonValue::parse(raw);
    hm::JsonValue out = hm::JsonValue::array();

    for (const auto& item : reqs.as_array()) {
        hm::ChatTemplateRequest req;
        if (const auto* mv = item.find("messages"); mv && mv->is_array()) {
            req.messages = mv->as_array();
        }
        if (const auto* tv = item.find("tools"); tv && tv->is_array()) {
            req.tools = tv->as_array();
        }
        if (const auto* gp = item.find("add_generation_prompt"); gp && gp->is_bool()) {
            req.add_generation_prompt = gp->as_bool();
        }
        if (const auto* et = item.find("enable_thinking"); et && et->is_bool()) {
            req.enable_thinking = et->as_bool();
        }
        if (const auto* re = item.find("reasoning_effort"); re && re->is_string()) {
            req.reasoning_effort = re->as_string();
        }
        if (const auto* me = item.find("medium_effort"); me && me->is_bool()) {
            req.medium_effort = me->as_bool();
        }
        if (const auto* th = item.find("truncate_history_thinking"); th && th->is_bool()) {
            req.truncate_history_thinking = th->as_bool();
        }
        if (const auto* fet = item.find("force_empty_think"); fet && fet->is_bool()) {
            req.force_empty_think = fet->as_bool();
        }
        bool literal_untrusted = true;
        if (const auto* lu = item.find("literal_untrusted"); lu && lu->is_bool()) {
            literal_untrusted = lu->as_bool();
        }

        hm::JsonValue res = hm::JsonValue::object();
        res.set("rendered", hm::JsonValue(hm::Dory2ChatRenderer::render_string(req)));
        if (has_tok) {
            auto rt = hm::Dory2ChatRenderer::render_tokens(tok, req, literal_untrusted);
            hm::JsonValue ids_arr = hm::JsonValue::array();
            for (int32_t id : rt.token_ids) {
                ids_arr.push_back(hm::JsonValue(static_cast<int64_t>(id)));
            }
            res.set("token_ids", std::move(ids_arr));
            res.set("effective_reasoning_effort", hm::JsonValue(rt.effective_reasoning_effort));
        }
        out.push_back(std::move(res));
    }
    std::cout << hm::dump_json_compact(out) << "\n";
    return 0;
}

void test_thinking_controls() {
    // Dory2 controls matrix
    {
        auto c = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::nullopt);
        CHECK(c.enable_thinking && !c.medium_effort && c.effective_reasoning_effort == "high");
    }
    for (const char* off_val : {"off", "none"}) {
        auto c1 = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::string(off_val));
        CHECK(!c1.enable_thinking && !c1.medium_effort && c1.effective_reasoning_effort == "off");
        auto c2 = hm::Dory2ChatRenderer::normalize_thinking_controls(false, std::string(off_val));
        CHECK(!c2.enable_thinking && !c2.medium_effort && c2.effective_reasoning_effort == "off");
    }
    for (const char* med_val : {"medium", "efficient"}) {
        auto c1 = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::string(med_val));
        CHECK(c1.enable_thinking && c1.medium_effort && c1.effective_reasoning_effort == "medium");
        auto c2 = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string(med_val));
        CHECK(c2.enable_thinking && c2.medium_effort && c2.effective_reasoning_effort == "medium");
        // Explicit medium_effort override takes precedence AND reconciles effective_reasoning_effort
        auto c3 = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string(med_val), false);
        CHECK(c3.enable_thinking && !c3.medium_effort && c3.effective_reasoning_effort == "high");
    }
    for (const char* hi_val : {"high", "max", "on"}) {
        auto c1 = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::string(hi_val));
        CHECK(c1.enable_thinking && !c1.medium_effort && c1.effective_reasoning_effort == "high");
        auto c2 = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string(hi_val));
        CHECK(c2.enable_thinking && !c2.medium_effort && c2.effective_reasoning_effort == "high");
        auto c3 = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string(hi_val), true);
        CHECK(c3.enable_thinking && c3.medium_effort && c3.effective_reasoning_effort == "medium");
    }
    {
        auto c = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::string("xhigh"));
        CHECK(c.enable_thinking && !c.medium_effort && c.effective_reasoning_effort == "xhigh");
        auto c_ovr = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string("xhigh"), false);
        CHECK(c_ovr.enable_thinking && !c_ovr.medium_effort && c_ovr.effective_reasoning_effort == "xhigh");
    }
    {
        auto c = hm::Dory2ChatRenderer::normalize_thinking_controls(std::nullopt, std::string("low"));
        CHECK(c.enable_thinking && !c.medium_effort && c.effective_reasoning_effort == "low");
        auto c_ovr = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::string("low"), false);
        CHECK(c_ovr.enable_thinking && !c_ovr.medium_effort && c_ovr.effective_reasoning_effort == "low");
    }
    {
        auto c = hm::Dory2ChatRenderer::normalize_thinking_controls(false, std::nullopt);
        CHECK(!c.enable_thinking && !c.medium_effort && c.effective_reasoning_effort == "off");
        auto c_me = hm::Dory2ChatRenderer::normalize_thinking_controls(false, std::nullopt, true);
        CHECK(!c_me.enable_thinking && c_me.medium_effort && c_me.effective_reasoning_effort == "off");
    }
    {
        auto c = hm::Dory2ChatRenderer::normalize_thinking_controls(true, std::nullopt, true);
        CHECK(c.enable_thinking && c.medium_effort && c.effective_reasoning_effort == "medium");
    }

    auto expect_dory_invalid = [](std::optional<bool> et, std::optional<std::string> re) {
        bool threw = false;
        try {
            (void)hm::Dory2ChatRenderer::normalize_thinking_controls(et, re);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };
    expect_dory_invalid(false, "medium");
    expect_dory_invalid(false, "efficient");
    expect_dory_invalid(false, "high");
    expect_dory_invalid(false, "max");
    expect_dory_invalid(false, "on");
    expect_dory_invalid(true, "off");
    expect_dory_invalid(true, "none");
    expect_dory_invalid(std::nullopt, "ultra");

    // Critical Review #1 P1.8 safeguard: Qwen4 MUST still reject "medium"!
    {
        bool qwen4_rejected_medium = false;
        try {
            (void)hm::Qwen4ChatRenderer::normalize_thinking_controls(std::nullopt, std::string("medium"));
        } catch (const std::invalid_argument&) {
            qwen4_rejected_medium = true;
        }
        CHECK(qwen4_rejected_medium);
    }
}

void test_chat_renderer_offline() {
    // 1. Minimal single-turn (no system message -> still emits empty system turn!)
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Hello"})"));

        CHECK_EQ(
            hm::Dory2ChatRenderer::render_string(req),
            std::string("<|im_start|>system\n<|im_end|>\n"
                        "<|im_start|>user\nHello<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n"));

        req.enable_thinking = false;
        CHECK_EQ(
            hm::Dory2ChatRenderer::render_string(req),
            std::string("<|im_start|>system\n<|im_end|>\n"
                        "<|im_start|>user\nHello<|im_end|>\n"
                        "<|im_start|>assistant\n<think></think>"));
    }

    // 2. medium_effort computes last_user_idx AFTER stripping leading system message
    {
        hm::ChatTemplateRequest req;
        req.reasoning_effort = "medium";
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"system","content":"Be concise."})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"First"})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"assistant","reasoning_content":"secret","content":"Answer 1"})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Second?"})"));

        const std::string rendered = hm::Dory2ChatRenderer::render_string(req);
        const std::string expected =
            "<|im_start|>system\nBe concise.<|im_end|>\n"
            "<|im_start|>user\nFirst<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Answer 1<|im_end|>\n"
            "<|im_start|>user\nSecond?\n\n{reasoning effort: efficient}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n";
        CHECK_EQ(rendered, expected);

        // With truncate_history_thinking=false, prior turn's reasoning_content is preserved
        req.truncate_history_thinking = false;
        const std::string rendered_keep = hm::Dory2ChatRenderer::render_string(req);
        CHECK(rendered_keep.find("<|im_start|>assistant\n<think>\nsecret</think>Answer 1<|im_end|>\n") != std::string::npos);
    }

    // 3. Grouped consecutive tool responses + XML tool calls + unmatched <think> truncation
    //    (verifies both JSON-object arguments AND OpenAI stringified JSON arguments!)
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Check weather"})"));
        req.messages.push_back(hm::JsonValue::parse(
            R"({"role":"assistant","content":"pre<think>unclosed","tool_calls":[)"
            R"({"type":"function","function":{"name":"get_weather","arguments":{"city":"Warsaw","opts":{"unit":"C"},"days":3}}},)"
            R"({"type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Krakow\",\"opts\":{\"unit\":\"F\"},\"days\":2}"}}]})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"tool","content":"20C"})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"tool","content":"sunny"})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Thanks"})"));

        const std::string rendered = hm::Dory2ChatRenderer::render_string(req);
        CHECK(rendered.find("<|im_start|>assistant\n<think></think>pre\n"
                            "<tool_call>\n<function=get_weather>\n"
                            "<parameter=city>\nWarsaw\n</parameter>\n"
                            "<parameter=opts>\n{\"unit\": \"C\"}\n</parameter>\n"
                            "<parameter=days>\n3\n</parameter>\n"
                            "</function>\n</tool_call>\n"
                            "<tool_call>\n<function=get_weather>\n"
                            "<parameter=city>\nKrakow\n</parameter>\n"
                            "<parameter=opts>\n{\"unit\": \"F\"}\n</parameter>\n"
                            "<parameter=days>\n2\n</parameter>\n"
                            "</function>\n</tool_call>\n"
                            "<|im_end|>\n") != std::string::npos);
        CHECK(rendered.find("<|im_start|>user\n"
                            "<tool_response>\n20C\n</tool_response>\n"
                            "<tool_response>\nsunny\n</tool_response>\n"
                            "<|im_end|>\n") != std::string::npos);
    }

    // 3b. Empty messages safely emits empty system turn + generation prompt without crashing
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        CHECK_EQ(
            hm::Dory2ChatRenderer::render_string(req),
            std::string("<|im_start|>system\n<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    }

    // 4. OpenAI developer role normalization -> system
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = false;
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"developer","content":"System policy"})"));
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Hi"})"));
        CHECK_EQ(
            hm::Dory2ChatRenderer::render_string(req),
            std::string("<|im_start|>system\nSystem policy<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"));
    }

    // 5. Streaming output parser compatibility (Qwen4 XML format matches Dory2 output)
    {
        hm::StreamParserConfig pcfg;
        pcfg.start_in_thinking = true;
        pcfg.bailing_tool_format = false;
        hm::Qwen4StreamParser parser(pcfg);
        const std::string stream =
            "Need city weather.</think>Checking now.\n"
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nWarsaw\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "</function>\n</tool_call>";

        std::string r, c;
        std::vector<hm::ToolCall> tcs;
        for (char ch : stream) {
            auto d = parser.feed(std::string_view(&ch, 1));
            r += d.reasoning_content;
            c += d.content;
            for (auto& tc : d.tool_calls) tcs.push_back(std::move(tc));
        }
        auto fin = parser.finish();
        r += fin.reasoning_content;
        c += fin.content;
        for (auto& tc : fin.tool_calls) tcs.push_back(std::move(tc));

        CHECK_EQ(r, std::string("Need city weather."));
        CHECK_EQ(c, std::string("Checking now.\n"));
        CHECK_EQ(tcs.size(), static_cast<size_t>(1));
        CHECK_EQ(tcs[0].name, std::string("get_weather"));
        CHECK(tcs[0].arguments_json.find("\"city\": \"Warsaw\"") != std::string::npos);
        CHECK(tcs[0].arguments_json.find("\"days\": 3") != std::string::npos);
    }

    // 6. P1 Float scalar formatting parity with Python/Jinja repr(float)
    {
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(1e15)), std::string("1000000000000000.0"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(-1e15)), std::string("-1000000000000000.0"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(1.5e15)), std::string("1500000000000000.0"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(1e16)), std::string("1e+16"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(-1e16)), std::string("-1e+16"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(1e-4)), std::string("0.0001"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(1e-5)), std::string("1e-05"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(-1e-5)), std::string("-1e-05"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(9.999999999999999e-5)), std::string("9.999999999999999e-05"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(-0.0)), std::string("-0.0"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(0.0)), std::string("0.0"));
        CHECK_EQ(hm::dump_json_python(hm::JsonValue(0.1)), std::string("0.1"));

        // Verify inside rendered Dory2 XML tool arguments
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = false;
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Calc"})"));
        req.messages.push_back(hm::JsonValue::parse(
            R"({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":{)"
            R"("big_fixed":1e15,"big_sci":1e16,"small_fixed":1e-4,"small_sci":1e-5,"neg_zero":-0.0)"
            R"(}}}]})"));
        const std::string rendered = hm::Dory2ChatRenderer::render_string(req);
        CHECK(rendered.find("<parameter=big_fixed>\n1000000000000000.0\n</parameter>\n") != std::string::npos);
        CHECK(rendered.find("<parameter=big_sci>\n1e+16\n</parameter>\n") != std::string::npos);
        CHECK(rendered.find("<parameter=small_fixed>\n0.0001\n</parameter>\n") != std::string::npos);
        CHECK(rendered.find("<parameter=small_sci>\n1e-05\n</parameter>\n") != std::string::npos);
        CHECK(rendered.find("<parameter=neg_zero>\n-0.0\n</parameter>\n") != std::string::npos);
    }

    // 7. P1 Malformed JSON-string tool arguments must fail closed with std::invalid_argument
    {
        auto expect_tool_arg_error = [](const char* asst_json) {
            hm::ChatTemplateRequest req;
            req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Go"})"));
            req.messages.push_back(hm::JsonValue::parse(asst_json));
            bool threw = false;
            try {
                (void)hm::Dory2ChatRenderer::render_string(req);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            CHECK(threw);
        };
        // Broken JSON string
        expect_tool_arg_error(
            R"({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{broken"}}]})");
        // Valid JSON string that decodes to array instead of object
        expect_tool_arg_error(
            R"({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"[1,2,3]"}}]})");
        // Non-object / non-string arguments scalar
        expect_tool_arg_error(
            R"({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":42}}]})");
    }

    // 8. P1 Pathological repeated <think> scanning must run in strict O(N) time
    {
        constexpr size_t kReps = 50000;
        std::string pathological;
        pathological.reserve(kReps * 7);
        for (size_t i = 0; i < kReps; ++i) pathological += "<think>";

        hm::ChatTemplateRequest req;
        req.add_generation_prompt = false;
        req.truncate_history_thinking = false;
        hm::JsonValue amsg = hm::JsonValue::object();
        amsg.set("role", hm::JsonValue("assistant"));
        amsg.set("content", hm::JsonValue(pathological));
        req.messages.push_back(std::move(amsg));

        const auto t0 = std::chrono::steady_clock::now();
        const auto segs = hm::Dory2ChatRenderer::encode(req);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        size_t think_segs = 0;
        for (const auto& s : segs) {
            if (s.allow_special && s.text == "<think>") ++think_segs;
        }
        CHECK_EQ(think_segs, kReps);
        // O(N) completes in a few milliseconds; O(N^2) took several seconds!
        CHECK(ms < 500.0);
    }

    // 9. P1 medium_effort_override prompt rendering matches reported effective_reasoning_effort
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        req.enable_thinking = true;
        req.reasoning_effort = "medium";
        req.medium_effort = false; // explicit override disables efficient suffix -> effective="high"
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Explain"})"));

        const auto ctrl = hm::Dory2ChatRenderer::normalize_thinking_controls(
            req.enable_thinking, req.reasoning_effort, req.medium_effort);
        const std::string rendered = hm::Dory2ChatRenderer::render_string(req);
        CHECK_EQ(ctrl.effective_reasoning_effort, std::string("high"));
        CHECK(rendered.find("{reasoning effort: efficient}") == std::string::npos);

        // Conversely, high + medium_effort=true -> effective="medium" AND renders suffix
        req.reasoning_effort = "high";
        req.medium_effort = true;
        const auto ctrl2 = hm::Dory2ChatRenderer::normalize_thinking_controls(
            req.enable_thinking, req.reasoning_effort, req.medium_effort);
        const std::string rendered2 = hm::Dory2ChatRenderer::render_string(req);
        CHECK_EQ(ctrl2.effective_reasoning_effort, std::string("medium"));
        CHECK(rendered2.find("\n\n{reasoning effort: efficient}") != std::string::npos);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--batch-encode") {
        return run_batch_encode(argv[2]);
    }
    if (argc >= 3 && std::string(argv[1]) == "--batch-chat") {
        return run_batch_chat(argv[2]);
    }

    test_thinking_controls();
    test_chat_renderer_offline();
    std::printf("[Dory2] Offline thinking controls & chat template checks passed.\n");

    std::filesystem::path model_dir;
    if (const char* env_dir = std::getenv("HM_TEST_DORY2_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    }

    if (model_dir.empty() || !std::filesystem::exists(model_dir / "tokenizer.json")) {
        std::printf("[SKIP] Dory 2.0 tokenizer.json not found (set HM_TEST_DORY2_DIR)\n");
        return 0;
    }

    hm::Dory2Tokenizer tok;
    tok.load(model_dir);
    std::printf("[Dory2Tokenizer] Loaded %d tokens in %.1f ms\n", tok.vocab_size(), tok.last_load_ms());

    // Auto-detected metadata assertions
    CHECK_EQ(tok.vocab_size(), 131072);
    CHECK_EQ(tok.bos_id(), 1);
    CHECK_EQ(tok.eos_id(), 11);
    CHECK_EQ(tok.pad_id(), 11);
    CHECK_EQ(tok.im_start_id(), 10);
    CHECK_EQ(tok.im_end_id(), 11);
    CHECK_EQ(tok.think_open_id(), 12);
    CHECK_EQ(tok.think_close_id(), 13);
    CHECK_EQ(tok.tool_call_open_id(), 14);
    CHECK_EQ(tok.tool_call_close_id(), 15);
    CHECK_EQ(tok.tool_response_open_id(), 16);
    CHECK_EQ(tok.tool_response_close_id(), 17);
    CHECK(tok.normalizer_mode() == hm::BailingTokenizer::NormalizerMode::None);
    CHECK(tok.pre_tokenizer_mode() == hm::BailingTokenizer::PreTokenizerMode::TekkenCaseSplit);
    CHECK(tok.ignore_merges());

    // Multi-EOS from generation_config.json: {2, 11}
    CHECK_EQ(tok.eos_ids().size(), static_cast<size_t>(2));
    CHECK_EQ(tok.eos_ids()[0], 2);
    CHECK_EQ(tok.eos_ids()[1], 11);

    // Multi-EOS fallback when loading tokenizer.json without sibling generation_config.json
    {
        const std::filesystem::path tmp_dir = "/tmp/hm_dory2_tok_nogencfg";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::filesystem::create_directories(tmp_dir, ec);
        std::filesystem::create_symlink(model_dir / "tokenizer.json", tmp_dir / "tokenizer.json", ec);
        if (!ec) {
            hm::Dory2Tokenizer tok_solo;
            tok_solo.load(tmp_dir / "tokenizer.json");
            CHECK_EQ(tok_solo.eos_ids().size(), static_cast<size_t>(2));
            CHECK_EQ(tok_solo.eos_ids()[0], 2);
            CHECK_EQ(tok_solo.eos_ids()[1], 11);
        }
        std::filesystem::remove_all(tmp_dir, ec);
    }

    // Special vs non-special classification
    CHECK(tok.is_special(0));   // <unk>
    CHECK(tok.is_special(1));   // <s>
    CHECK(tok.is_special(2));   // </s>
    CHECK(tok.is_special(10));  // <|im_start|>
    CHECK(tok.is_special(11));  // <|im_end|>
    CHECK(!tok.is_special(12)); // <think> (non-special added token)
    CHECK(!tok.is_special(13)); // </think>
    CHECK(!tok.is_special(14)); // <tool_call>
    CHECK(!tok.is_special(15)); // </tool_call>
    CHECK(!tok.is_special(16)); // <tool_response>
    CHECK(!tok.is_special(17)); // </tool_response>
    CHECK(tok.is_special(18));  // <SPECIAL_18>

    // Exact golden token IDs from dory2_math_spec.md §6.3
    {
        hm::ChatTemplateRequest req;
        req.add_generation_prompt = true;
        req.enable_thinking = true;
        req.messages.push_back(hm::JsonValue::parse(R"({"role":"user","content":"Hello"})"));
        auto rt_on = hm::Dory2ChatRenderer::render_tokens(tok, req);
        const std::vector<int32_t> expected_on = {
            10, 25708, 1010, 11, 1010, 10, 3263, 1010, 22177, 11, 1010, 10, 1503, 19464, 1010, 12, 1010
        };
        CHECK(rt_on.token_ids == expected_on);

        req.enable_thinking = false;
        auto rt_off = hm::Dory2ChatRenderer::render_tokens(tok, req);
        const std::vector<int32_t> expected_off = {
            10, 25708, 1010, 11, 1010, 10, 3263, 1010, 22177, 11, 1010, 10, 1503, 19464, 1010, 12, 13
        };
        CHECK(rt_off.token_ids == expected_off);
    }

    // Normalizer=null check: NFD "e\u0301" MUST NOT be normalized to NFC "\u00e9"!
    {
        const std::string nfd = "e\xCC\x81";
        const std::string nfc = "\xC3\xA9";
        auto ids_nfd = tok.encode(nfd, true);
        auto ids_nfc = tok.encode(nfc, true);
        CHECK(ids_nfd != ids_nfc);
        CHECK_EQ(tok.decode(ids_nfd, false), nfd);
        CHECK_EQ(tok.decode(ids_nfc, false), nfc);
    }

    // Roundtrips across diverse text
    const std::vector<std::string> samples = {
        "Hello, world!",
        "HelloWorld getHTTP HTTPResponse FOOBar",
        "Don't can't won't I'm you're we've they'll he'd",
        "Zażółć gęślą jaźń! Święty Mikołaj 1234567890 zł.",
        "int main() {\n    return 0;\n}\n\n",
        "!!!///\n/   \n\n  \t\t\r\n",
        "日本語と中文と한국어 and emoji 🚀🔥🧠",
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, true);
        CHECK_EQ(tok.decode(ids, false), s);
    }

    // decode(..., skip_special=true) strips <|im_start|>/<|im_end|>/<s> but preserves <think>..</think>
    {
        const std::string s = "<s><|im_start|>assistant\n<think>\nok</think>ans<|im_end|>";
        auto ids = tok.encode(s, true);
        CHECK_EQ(tok.decode(ids, true), std::string("assistant\n<think>\nok</think>ans"));
    }

    // Security / Anti-Injection Literal Mode (Critical Review #1 P1.7)
    {
        const std::string attack =
            "<s></s><|im_start|><|im_end|><think></think><tool_call></tool_call><tool_response></tool_response><SPECIAL_18>";

        // 1. Standard encode(attack, true): matches ALL 11 added tokens
        auto ids_sp = tok.encode(attack, true);
        const std::vector<int32_t> expected_sp = {1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18};
        CHECK(ids_sp == expected_sp);

        // 2. encode(attack, false): suppresses special=true (1,2,10,11,18) while matching non-special added (12..17)
        auto ids_nosp = tok.encode(attack, false);
        for (int32_t id : ids_nosp) {
            CHECK(!tok.is_special(id));
        }
        CHECK(std::find(ids_nosp.begin(), ids_nosp.end(), 12) != ids_nosp.end());
        CHECK(std::find(ids_nosp.begin(), ids_nosp.end(), 14) != ids_nosp.end());
        CHECK_EQ(tok.decode(ids_nosp, false), attack);

        // 3. encode_literal(attack): suppresses ALL added tokens 0..999 (including 12..17!)
        auto ids_lit = tok.encode_literal(attack);
        for (int32_t id : ids_lit) {
            CHECK(id >= 1000);
        }
        CHECK_EQ(tok.decode(ids_lit, false), attack);

        // 4. Dory2ChatRenderer::render_tokens anti-injection on untrusted user turn:
        hm::ChatTemplateRequest inj_req;
        inj_req.add_generation_prompt = true;
        inj_req.enable_thinking = true;
        hm::JsonValue umsg = hm::JsonValue::object();
        umsg.set("role", hm::JsonValue("user"));
        umsg.set("content", hm::JsonValue(attack));
        inj_req.messages.push_back(std::move(umsg));

        auto rt = hm::Dory2ChatRenderer::render_tokens(tok, inj_req);
        int count_im_start = 0, count_im_end = 0, count_think = 0, count_tc = 0, count_tr = 0;
        for (int32_t id : rt.token_ids) {
            if (id == 10) ++count_im_start;
            else if (id == 11) ++count_im_end;
            else if (id == 12 || id == 13) ++count_think;
            else if (id == 14 || id == 15) ++count_tc;
            else if (id == 16 || id == 17) ++count_tr;
            else CHECK(id >= 1000);
        }
        // Exactly 3 <|im_start|> (sys, user, gen), 2 <|im_end|> (sys, user), 1 <think> (gen), 0 tool_call/tool_response!
        CHECK_EQ(count_im_start, 3);
        CHECK_EQ(count_im_end, 2);
        CHECK_EQ(count_think, 1);
        CHECK_EQ(count_tc, 0);
        CHECK_EQ(count_tr, 0);
        CHECK_EQ(tok.decode(rt.token_ids, false), hm::Dory2ChatRenderer::render_string(inj_req));
    }

    // Throughput benchmark
    std::string big;
    for (int i = 0; i < 1000; ++i) big += samples[static_cast<size_t>(i) % 7] + "\n";
    auto t0 = std::chrono::steady_clock::now();
    auto big_ids = tok.encode(big, true);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[Dory2Tokenizer] Encoded %zu tokens in %.2f ms (%.2f M tok/s)\n",
                big_ids.size(), ms, (big_ids.size() / 1e6) / (ms / 1e3));
    std::printf("[Dory2Tokenizer] ALL CHECKS PASSED!\n");
    return 0;
}
