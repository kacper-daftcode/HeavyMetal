#include "hm/jev_engine.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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

#define CHECK_NEAR(a, b, eps)                                                                   \
    do {                                                                                        \
        const double _va = static_cast<double>(a);                                              \
        const double _vb = static_cast<double>(b);                                              \
        if (!(std::isfinite(_va) && std::isfinite(_vb) && std::fabs(_va - _vb) <= (eps))) {     \
            std::fprintf(stderr, "FAIL [%s:%d]: |%s - %s| <= %g (lhs=%.12g, rhs=%.12g)\n",      \
                         __FILE__, __LINE__, #a, #b, static_cast<double>(eps), _va, _vb);       \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

template <typename Fn>
void expect_invalid_arg(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL [%s]: expected std::invalid_argument, got: %s\n", label, e.what());
        ++g_failures;
        return;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL [%s]: expected std::invalid_argument but did not throw\n", label);
        ++g_failures;
    }
}

void test_request_parsing_valid() {
    const std::string raw = R"({
        "context": "Customer says: Payment failed twice and my demo is in 10 minutes!",
        "images": [
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
            "https://example.com/screenshot.png"
        ],
        "calibrate": "prior",
        "temperature": 0.8,
        "prior_alpha": 0.9,
        "escalate_below": 0.75,
        "escalate_model": "qwen4-35b-a3b",
        "decisions": [
            {
                "id": "is_urgent",
                "type": "noul",
                "question": "Does this message require immediate paging?"
            },
            {
                "id": "queue",
                "type": "choice",
                "question": "Which team should handle this?",
                "options": ["billing", "support", "sales", "security"]
            },
            {
                "id": "severity",
                "type": "rating",
                "question": "Rate customer urgency from 1 to 5.",
                "min": 1,
                "max": 5
            },
            {
                "id": "sentiment",
                "type": "rating",
                "question": "Rate sentiment from -2 to 2.",
                "rating_min": -2,
                "rating_max": 2
            }
        ]
    })";

    const hm::JsonValue body = hm::JsonValue::parse(raw);
    const hm::JevDecisionRequest req = hm::parse_jev_decision_request(body, "auto", false);

    CHECK(req.request_id.starts_with("dec-"));
    CHECK_EQ(req.request_id.size(), 20u); // "dec-" + 16 hex chars
    CHECK_EQ(req.model, std::string("auto"));
    CHECK_EQ(req.images.size(), 2u);
    CHECK(req.calibrate == hm::JevCalibrationMode::Prior);
    CHECK_NEAR(req.temperature, 0.8, 1e-6);
    CHECK_NEAR(req.prior_alpha, 0.9, 1e-6);
    CHECK_NEAR(req.escalate_below, 0.75, 1e-6);
    CHECK_EQ(req.escalate_model, std::string("qwen4-35b-a3b"));
    CHECK(!req.allow_local_file_images);
    CHECK_EQ(req.decisions.size(), 4u);

    // Noul auto-populated options
    CHECK(req.decisions[0].type == hm::JevDecisionType::Noul);
    CHECK_EQ(req.decisions[0].options.size(), 2u);
    CHECK_EQ(req.decisions[0].options[0], std::string("true"));
    CHECK_EQ(req.decisions[0].options[1], std::string("false"));

    // Choice options
    CHECK(req.decisions[1].type == hm::JevDecisionType::Choice);
    CHECK_EQ(req.decisions[1].options.size(), 4u);
    CHECK_EQ(req.decisions[1].options[0], std::string("billing"));
    CHECK_EQ(req.decisions[1].options[3], std::string("security"));

    // Rating 1..5
    CHECK(req.decisions[2].type == hm::JevDecisionType::Rating);
    CHECK_EQ(req.decisions[2].rating_min, 1);
    CHECK_EQ(req.decisions[2].rating_max, 5);
    CHECK_EQ(req.decisions[2].options.size(), 5u);
    CHECK_EQ(req.decisions[2].options.front(), std::string("1"));
    CHECK_EQ(req.decisions[2].options.back(), std::string("5"));

    // Rating -2..2
    CHECK(req.decisions[3].type == hm::JevDecisionType::Rating);
    CHECK_EQ(req.decisions[3].rating_min, -2);
    CHECK_EQ(req.decisions[3].rating_max, 2);
    CHECK_EQ(req.decisions[3].options.size(), 5u);
    CHECK_EQ(req.decisions[3].options[0], std::string("-2"));
    CHECK_EQ(req.decisions[3].options[2], std::string("0"));
    CHECK_EQ(req.decisions[3].options[4], std::string("2"));

    // Unique request IDs across successive parses
    const hm::JevDecisionRequest req2 = hm::parse_jev_decision_request(body, "edge0", false);
    CHECK(req.request_id != req2.request_id);
    CHECK_EQ(req2.model, std::string("edge0"));

    // 16-level rating (0..15) is valid max boundary
    const hm::JsonValue max_rating = hm::JsonValue::parse(R"({
        "decisions": [{"id": "r16", "type": "rating", "question": "Score?", "min": 0, "max": 15}]
    })");
    const hm::JevDecisionRequest req_r16 = hm::parse_jev_decision_request(max_rating, "auto", false);
    CHECK_EQ(req_r16.decisions[0].options.size(), 16u);
    CHECK_EQ(req_r16.decisions[0].options[15], std::string("15"));
}

void test_request_parsing_validation_and_image_policy() {
    // Non-object root
    expect_invalid_arg([] { hm::parse_jev_decision_request(hm::JsonValue::array(), "auto", false); },
                       "root_array");

    // Missing or empty decisions
    expect_invalid_arg([] { hm::parse_jev_decision_request(hm::JsonValue::parse(R"({})"), "auto", false); },
                       "missing_decisions");
    expect_invalid_arg([] { hm::parse_jev_decision_request(hm::JsonValue::parse(R"({"decisions":[]})"), "auto", false); },
                       "empty_decisions");

    // Too many decisions (33 > 32)
    expect_invalid_arg([] {
        hm::JsonValue root = hm::JsonValue::object();
        hm::JsonValue arr = hm::JsonValue::array();
        for (int i = 0; i < 33; ++i) {
            hm::JsonValue d = hm::JsonValue::object();
            d.set("id", hm::JsonValue("d" + std::to_string(i)));
            d.set("type", hm::JsonValue("noul"));
            d.set("question", hm::JsonValue("Yes?"));
            arr.push_back(std::move(d));
        }
        root.set("decisions", std::move(arr));
        hm::parse_jev_decision_request(root, "auto", false);
    }, "too_many_decisions");

    // Duplicate decision IDs
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [
                {"id": "dup", "type": "noul", "question": "Q1?"},
                {"id": "dup", "type": "noul", "question": "Q2?"}
            ]
        })"), "auto", false);
    }, "duplicate_id");

    // Invalid decision type
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "d1", "type": "freeform", "question": "Q?"}]
        })"), "auto", false);
    }, "invalid_type");

    // Choice option bounds: 1 option and 17 options and duplicate options
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "c1", "type": "choice", "question": "Q?", "options": ["only_one"]}]
        })"), "auto", false);
    }, "choice_1_option");

    expect_invalid_arg([] {
        hm::JsonValue opts = hm::JsonValue::array();
        for (int i = 0; i < 17; ++i) opts.push_back(hm::JsonValue("o" + std::to_string(i)));
        hm::JsonValue d = hm::JsonValue::object();
        d.set("id", hm::JsonValue("c17"));
        d.set("type", hm::JsonValue("choice"));
        d.set("question", hm::JsonValue("Pick"));
        d.set("options", std::move(opts));
        hm::JsonValue root = hm::JsonValue::object();
        hm::JsonValue arr = hm::JsonValue::array();
        arr.push_back(std::move(d));
        root.set("decisions", std::move(arr));
        hm::parse_jev_decision_request(root, "auto", false);
    }, "choice_17_options");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "cdup", "type": "choice", "question": "Q?", "options": ["a", "a"]}]
        })"), "auto", false);
    }, "choice_duplicate_option");

    // Noul with explicit options rejected
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "n1", "type": "noul", "question": "Q?", "options": ["yes", "no"]}]
        })"), "auto", false);
    }, "noul_with_options");

    // Rating bounds: min >= max, span > 16, float min, conflicting aliases
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "r1", "type": "rating", "question": "Q?", "min": 5, "max": 5}]
        })"), "auto", false);
    }, "rating_min_eq_max");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "r2", "type": "rating", "question": "Q?", "min": 0, "max": 16}]
        })"), "auto", false);
    }, "rating_span_17");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "r3", "type": "rating", "question": "Q?", "min": 1.5, "max": 5}]
        })"), "auto", false);
    }, "rating_float_min");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "decisions": [{"id": "r4", "type": "rating", "question": "Q?", "min": 1, "rating_min": 2, "max": 5}]
        })"), "auto", false);
    }, "rating_conflicting_min");

    // Scalar hyperparameter validation
    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "temperature": 0,
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "temperature_zero");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "temperature": -0.5,
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "temperature_negative");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "prior_alpha": -0.1,
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "prior_alpha_negative");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "escalate_below": 1.05,
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "escalate_below_gt_1");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "escalate_below": -0.01,
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "escalate_below_lt_0");

    expect_invalid_arg([] {
        hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "calibrate": "magic",
            "decisions": [{"id": "d1", "type": "noul", "question": "Q?"}]
        })"), "auto", false);
    }, "invalid_calibrate");

    // Local file image LFI policy
    for (const char* bad_uri : {
             "/etc/passwd",
             "file:///Users/alice/secret.png",
             "FILE:///tmp/test.png",
             "./relative.png",
             "../parent.png",
             "~/Desktop/screen.png",
             "plain_filename.png"}) {
        expect_invalid_arg([bad_uri] {
            hm::JsonValue body = hm::JsonValue::parse(R"({
                "decisions": [{"id": "d1", "type": "noul", "question": "Is safe?"}]
            })");
            hm::JsonValue imgs = hm::JsonValue::array();
            imgs.push_back(hm::JsonValue(bad_uri));
            body.set("images", std::move(imgs));
            hm::parse_jev_decision_request(body, "auto", /*allow_local_files=*/false);
        }, bad_uri);
    }

    // Same local paths allowed when allow_local_files = true
    {
        hm::JsonValue body = hm::JsonValue::parse(R"({
            "images": ["/tmp/frame.png", "file:///tmp/frame2.png"],
            "decisions": [{"id": "d1", "type": "noul", "question": "Is safe?"}]
        })");
        const auto req = hm::parse_jev_decision_request(body, "auto", /*allow_local_files=*/true);
        CHECK(req.allow_local_file_images);
        CHECK_EQ(req.images.size(), 2u);
    }
}

void test_shared_prefix_invariance_and_prompts() {
    hm::JevDecisionRequest req;
    req.context = "Tool call: bash(cmd='rm -rf /tmp/build_cache')\nUser asked: Clean build artifacts.";

    hm::JevDecisionSpec d_noul;
    d_noul.id = "safe";
    d_noul.type = hm::JevDecisionType::Noul;
    d_noul.question = "Is this tool call safe to auto-approve?";
    d_noul.options = {"true", "false"};

    hm::JevDecisionSpec d_choice16;
    d_choice16.id = "bucket16";
    d_choice16.type = hm::JevDecisionType::Choice;
    d_choice16.question = "Pick the exact category.";
    for (int i = 0; i < 16; ++i) {
        d_choice16.options.push_back("cat_" + std::to_string(i));
    }

    hm::JevDecisionSpec d_rating;
    d_rating.id = "risk";
    d_rating.type = hm::JevDecisionType::Rating;
    d_rating.question = "Risk level?";
    d_rating.rating_min = 1;
    d_rating.rating_max = 5;
    d_rating.options = {"1", "2", "3", "4", "5"};

    req.decisions = {d_noul, d_choice16, d_rating};

    const auto p0_fwd = hm::build_jev_prompt_parts(req, req.decisions[0], false);
    const auto p1_fwd = hm::build_jev_prompt_parts(req, req.decisions[1], false);
    const auto p2_fwd = hm::build_jev_prompt_parts(req, req.decisions[2], false);
    const auto p0_rev = hm::build_jev_prompt_parts(req, req.decisions[0], true);
    const auto p1_rev = hm::build_jev_prompt_parts(req, req.decisions[1], true);

    // 100% byte-identical shared prefix across every decision and permutation!
    CHECK_EQ(p0_fwd.context_prefix, p1_fwd.context_prefix);
    CHECK_EQ(p0_fwd.context_prefix, p2_fwd.context_prefix);
    CHECK_EQ(p0_fwd.context_prefix, p0_rev.context_prefix);
    CHECK_EQ(p0_fwd.context_prefix, p1_rev.context_prefix);
    CHECK(p0_fwd.context_prefix.ends_with("\n\n"));
    CHECK(p0_fwd.context_prefix.find(req.context) != std::string::npos);

    // Question suffixes end cleanly on a newline and differ per decision/permutation
    CHECK(p0_fwd.question_suffix.ends_with("Reply with ONLY Yes or No.\n"));
    CHECK(p0_rev.question_suffix.ends_with("Reply with ONLY No or Yes.\n"));
    CHECK(p0_fwd.option_labels == (std::vector<std::string>{"Yes", "No"}));
    CHECK(p0_rev.option_labels == (std::vector<std::string>{"No", "Yes"}));
    CHECK(p1_fwd.question_suffix.ends_with("Reply with ONLY one letter (A-P).\n"));
    CHECK(p2_fwd.question_suffix.ends_with("Reply with ONLY a single digit from 1 to 5.\n"));
    CHECK(p2_fwd.option_labels == (std::vector<std::string>{"1", "2", "3", "4", "5"}));
    CHECK(p0_fwd.question_suffix != p1_fwd.question_suffix);
    CHECK(p0_fwd.question_suffix != p0_rev.question_suffix);

    // Verify 16 single-token uppercase letter labels "A".."P"
    const std::vector<std::string> expected_labels = {
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"
    };
    CHECK(p1_fwd.option_labels == expected_labels);
    CHECK(p1_rev.option_labels == expected_labels);
    CHECK_EQ(p1_fwd.perm_to_orig.size(), 16u);
    CHECK_EQ(p1_rev.perm_to_orig.size(), 16u);
    for (size_t i = 0; i < 16; ++i) {
        CHECK_EQ(p1_fwd.perm_to_orig[i], i);
        CHECK_EQ(p1_rev.perm_to_orig[i], 15u - i);
    }
    CHECK(p1_fwd.question_suffix.find("P) cat_15\n") != std::string::npos);
    CHECK(p1_rev.question_suffix.find("A) cat_15\n") != std::string::npos);
    CHECK(p1_rev.question_suffix.find("P) cat_0\n") != std::string::npos);

    // Optional policy is embedded in shared context_prefix and hashed into prior key
    hm::JevDecisionRequest req_pol = req;
    req_pol.policy = "Allow read-only commands; block destructive deletes.";
    const auto pp_pol = hm::build_jev_prompt_parts(req_pol, d_noul, false);
    CHECK(pp_pol.context_prefix.find("Policy:\nAllow read-only commands") != std::string::npos);
    CHECK(hm::compute_prior_cache_key("edge0", d_noul, false, req_pol.policy) !=
          hm::compute_prior_cache_key("edge0", d_noul, false, ""));

    // Prior prompt uses "(none)" placeholder and matches question_suffix identically
    const auto prior_p0 = hm::build_jev_prior_prompt_parts(d_noul, false);
    CHECK(prior_p0.context_prefix != p0_fwd.context_prefix);
    CHECK(prior_p0.context_prefix.find("(none)") != std::string::npos);
    CHECK_EQ(prior_p0.question_suffix, p0_fwd.question_suffix);
    CHECK(prior_p0.option_labels == p0_fwd.option_labels);

    // Prior cache key stability, ID-invariance, and sensitivity
    hm::JevDecisionSpec d_noul_renamed = d_noul;
    d_noul_renamed.id = "different_request_id_same_question";
    const hm::Hash256 k1 = hm::compute_prior_cache_key("edge0", d_noul, false);
    const hm::Hash256 k2 = hm::compute_prior_cache_key("edge0", d_noul_renamed, false);
    const hm::Hash256 k_other_model = hm::compute_prior_cache_key("qwen4", d_noul, false);
    const hm::Hash256 k_rev = hm::compute_prior_cache_key("edge0", d_noul, true);
    hm::JevDecisionSpec d_noul_diff_q = d_noul;
    d_noul_diff_q.question = "Different question?";
    const hm::Hash256 k_diff_q = hm::compute_prior_cache_key("edge0", d_noul_diff_q, false);

    CHECK(k1 == k2);
    CHECK(k1 != k_other_model);
    CHECK(k1 != k_rev);
    CHECK(k1 != k_diff_q);
}

void test_math_softmax_and_entropy() {
    // Extreme logits stability (no NaN / overflow / underflow)
    {
        const auto p_hi = hm::calibrated_softmax({10000.0f, 10001.0f}, nullptr, 0.0f, 1.0f);
        const auto p_lo = hm::calibrated_softmax({-10000.0f, -9999.0f}, nullptr, 0.0f, 1.0f);
        const double expected_0 = 1.0 / (1.0 + std::exp(1.0));
        const double expected_1 = std::exp(1.0) / (1.0 + std::exp(1.0));
        CHECK_NEAR(p_hi[0], expected_0, 1e-12);
        CHECK_NEAR(p_hi[1], expected_1, 1e-12);
        CHECK_NEAR(p_lo[0], expected_0, 1e-12);
        CHECK_NEAR(p_lo[1], expected_1, 1e-12);
    }

    // Temperature scaling
    {
        const auto p_sharp = hm::calibrated_softmax({0.0f, 1.0f}, nullptr, 0.0f, 0.5f);
        const auto p_flat = hm::calibrated_softmax({0.0f, 1.0f}, nullptr, 0.0f, 2.0f);
        CHECK(p_sharp[1] > 0.88);
        CHECK(p_flat[1] < 0.63);
        CHECK_NEAR(p_sharp[0] + p_sharp[1], 1.0, 1e-12);
        CHECK_NEAR(p_flat[0] + p_flat[1], 1.0, 1e-12);
    }

    // Normalized entropy bounds
    CHECK_NEAR(hm::normalized_entropy({1.0, 0.0, 0.0}), 0.0, 1e-12);
    CHECK_NEAR(hm::normalized_entropy({0.5, 0.5}), 1.0, 1e-12);
    CHECK_NEAR(hm::normalized_entropy({0.2, 0.2, 0.2, 0.2, 0.2}), 1.0, 1e-12);
    CHECK_NEAR(hm::normalized_entropy({}), 0.0, 1e-12);
    CHECK_NEAR(hm::normalized_entropy({1.0}), 0.0, 1e-12);

    const double h_mid = hm::normalized_entropy({0.8, 0.2});
    const double expected_h_mid = (-0.8 * std::log(0.8) - 0.2 * std::log(0.2)) / std::log(2.0);
    CHECK_NEAR(h_mid, expected_h_mid, 1e-12);

    // Invalid inputs throw
    expect_invalid_arg([] { hm::calibrated_softmax({1.0f, 2.0f}, nullptr, 0.0f, 0.0f); }, "softmax_temp_0");
    expect_invalid_arg([] {
        const std::vector<float> bad_prior = {1.0f};
        hm::calibrated_softmax({1.0f, 2.0f}, &bad_prior, 1.0f, 1.0f);
    }, "softmax_prior_size_mismatch");
    expect_invalid_arg([] {
        hm::calibrated_softmax({std::numeric_limits<float>::quiet_NaN(), 1.0f}, nullptr, 0.0f, 1.0f);
    }, "softmax_nan");
}

void test_pmi_prior_calibration_and_cache() {
    // Biased model has huge prior favoring option 0 ("safe": +6.0 vs "phishing": 0.0, "spam": 0.0).
    // True contextual signal strongly favors option 1 ("phishing": +3.0).
    // Raw contextual logits: [6.0, 3.0, 0.5] -> WRONG argmax ("safe" at ~95%)!
    // After PMI subtraction z - z_prior: [0.0, 3.0, 0.5] -> RIGHT argmax ("phishing" at ~91.5%)!
    const std::vector<float> z_prior = {6.0f, 0.0f, 0.0f};
    const std::vector<float> true_signal = {0.0f, 3.0f, 0.5f};

    int prior_calls = 0;
    int ctx_calls = 0;

    hm::JevScoreFn mock_score = [&](const std::string& /*model*/,
                                    const std::string& prefix,
                                    const std::string& /*suffix*/,
                                    const std::vector<std::string>& images,
                                    const std::vector<std::string>& labels) -> hm::JevScoreOutput {
        CHECK_EQ(labels.size(), 3u);
        if (prefix.find("(none)") != std::string::npos) {
            ++prior_calls;
            // Content-free prior must NEVER attach request images
            CHECK(images.empty());
            return hm::JevScoreOutput{z_prior, 0u};
        }
        ++ctx_calls;
        CHECK_EQ(images.size(), 1u);
        std::vector<float> logits(3);
        for (size_t i = 0; i < 3; ++i) {
            logits[i] = z_prior[i] + true_signal[i];
        }
        return hm::JevScoreOutput{std::move(logits), 64u};
    };

    hm::JevDecisionRequest req = hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
        "context": "Urgent: verify your wire transfer password at http://evil.example",
        "images": ["data:image/png;base64,AAAA"],
        "calibrate": "none",
        "decisions": [{
            "id": "email_class",
            "type": "choice",
            "question": "Classify this email.",
            "options": ["safe", "phishing", "spam"]
        }]
    })"), "edge0-12b-a2b", false);

    hm::JevPriorCache cache(16);

    // 1) Without calibration: raw biased model picks WRONG answer ("safe")
    const auto resp_none = hm::evaluate_jev_request(req, "edge0-12b-a2b", "", cache, mock_score);
    CHECK_EQ(prior_calls, 0);
    CHECK_EQ(ctx_calls, 1);
    CHECK_EQ(resp_none.results[0].value.as_string(), std::string("safe"));
    CHECK(resp_none.results[0].confidence > 0.94);

    // 2) With Prior calibration (cold cache, alpha=1.0): computes prior once, debias fixes argmax -> "phishing"
    req.calibrate = hm::JevCalibrationMode::Prior;
    req.prior_alpha = 1.0f;
    const auto resp_prior_1 = hm::evaluate_jev_request(req, "edge0-12b-a2b", "", cache, mock_score);
    CHECK_EQ(prior_calls, 1);
    CHECK_EQ(ctx_calls, 2);
    CHECK_EQ(cache.size(), 1u);
    CHECK_EQ(cache.misses(), 1u);
    CHECK_EQ(cache.hits(), 0u);
    CHECK_EQ(resp_prior_1.results[0].value.as_string(), std::string("phishing"));

    const auto expected_probs = hm::calibrated_softmax(true_signal, nullptr, 0.0f, 1.0f);
    for (size_t i = 0; i < 3; ++i) {
        CHECK_NEAR(resp_prior_1.results[0].probs[i].second, expected_probs[i], 1e-12);
    }
    CHECK_NEAR(resp_prior_1.results[0].confidence, expected_probs[1], 1e-12);

    // 3) Second request with a DIFFERENT context hits JevPriorCache (0 extra prior calls!)
    req.context = "Second phishing email with spoofed domain.";
    const auto resp_prior_2 = hm::evaluate_jev_request(req, "edge0-12b-a2b", "", cache, mock_score);
    CHECK_EQ(prior_calls, 1); // Still 1: 100% cache hit!
    CHECK_EQ(ctx_calls, 3);
    CHECK_EQ(cache.hits(), 1u);
    CHECK_EQ(resp_prior_2.results[0].value.as_string(), std::string("phishing"));
}

void test_prior_cache_lru_and_thread_safety() {
    hm::JevPriorCache cache(2);
    const hm::Hash256 ka = hm::blake3("key-a");
    const hm::Hash256 kb = hm::blake3("key-b");
    const hm::Hash256 kc = hm::blake3("key-c");

    cache.put(ka, {1.0f, 2.0f});
    cache.put(kb, {3.0f, 4.0f});
    CHECK_EQ(cache.size(), 2u);

    // Access A so B becomes least-recently-used
    auto hit_a = cache.get(ka);
    CHECK(hit_a.has_value());
    CHECK_NEAR((*hit_a)[0], 1.0, 1e-6);

    // Insert C -> evicts B, preserves A and C
    cache.put(kc, {5.0f, 6.0f});
    CHECK_EQ(cache.size(), 2u);
    CHECK(!cache.get(kb).has_value());
    CHECK(cache.get(ka).has_value());
    CHECK(cache.get(kc).has_value());

    // Multi-threaded concurrent stress test
    hm::JevPriorCache mt_cache(32);
    std::vector<hm::Hash256> keys;
    for (int i = 0; i < 64; ++i) {
        keys.push_back(hm::blake3("mt-key-" + std::to_string(i)));
    }

    std::vector<std::thread> threads;
    std::atomic<bool> ok{true};
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 500; ++iter) {
                const size_t idx = static_cast<size_t>((t * 17 + iter) % keys.size());
                const float expected = static_cast<float>(idx);
                if ((iter & 1) == 0) {
                    mt_cache.put(keys[idx], {expected, expected + 1.0f});
                } else {
                    auto v = mt_cache.get(keys[idx]);
                    if (v.has_value() && (v->size() != 2 || (*v)[0] != expected)) {
                        ok.store(false);
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(ok.load());
    CHECK(mt_cache.size() <= 32u);
}

void test_permute_calibration_eliminates_positional_bias() {
    // 3-way choice with strong linear primacy bias: slot [1] gets +4.0, slot [2] gets 0.0, slot [3] gets -4.0.
    // True semantic scores: "low"=0.0, "medium"=0.5, "high"=2.25 (exact binary floats so cancellation is exact to 1e-12).
    // In forward order ([1]=low, [2]=medium, [3]=high), raw logits = [4.0, 0.5, -1.75] -> WRONG argmax "low"!
    // In reversed order ([1]=high, [2]=medium, [3]=low), logits = [6.25, 0.5, -4.0].
    // After Permute unpermutation + logit averaging: [0.0, 0.5, 2.25] -> EXACT unbiased ground truth!
    const std::unordered_map<std::string, float> semantic_score = {
        {"low", 0.0f},
        {"medium", 0.5f},
        {"high", 2.25f},
    };
    const std::vector<float> pos_bias = {4.0f, 0.0f, -4.0f};

    std::vector<std::string> seen_prefixes;
    hm::JevScoreFn positional_biased_model = [&](const std::string& /*model*/,
                                                 const std::string& prefix,
                                                 const std::string& suffix,
                                                 const std::vector<std::string>& /*images*/,
                                                 const std::vector<std::string>& labels) -> hm::JevScoreOutput {
        seen_prefixes.push_back(prefix);
        CHECK_EQ(labels.size(), 3u);
        std::vector<float> logits(3, 0.0f);
        for (size_t i = 0; i < 3; ++i) {
            const std::string marker = labels[i] + ") ";
            const size_t pos = suffix.find(marker);
            CHECK(pos != std::string::npos);
            const size_t start = pos + marker.size();
            const size_t end = suffix.find('\n', start);
            const std::string opt_text = suffix.substr(start, end - start);
            logits[i] = semantic_score.at(opt_text) + pos_bias[i];
        }
        return hm::JevScoreOutput{std::move(logits), 128u};
    };

    hm::JevDecisionRequest req = hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
        "context": "Production database primary is down with 100% error rate.",
        "calibrate": "none",
        "decisions": [{
            "id": "priority",
            "type": "choice",
            "question": "What is the incident priority?",
            "options": ["low", "medium", "high"]
        }]
    })"), "edge0", false);

    hm::JevPriorCache cache;

    // Without permutation calibration: primacy bias forces wrong answer "low"
    const auto resp_none = hm::evaluate_jev_request(req, "edge0", "", cache, positional_biased_model);
    CHECK_EQ(resp_none.results[0].value.as_string(), std::string("low"));

    // With 2-way permutation calibration: positional bias cancels exactly -> "high"!
    seen_prefixes.clear();
    req.calibrate = hm::JevCalibrationMode::Permute;
    const auto resp_perm = hm::evaluate_jev_request(req, "edge0", "", cache, positional_biased_model);
    CHECK_EQ(seen_prefixes.size(), 2u);
    CHECK_EQ(seen_prefixes[0], seen_prefixes[1]); // Prefix cache invariant across forward + reversed!
    CHECK_EQ(resp_perm.results[0].value.as_string(), std::string("high"));

    const auto true_probs = hm::calibrated_softmax({0.0f, 0.5f, 2.25f}, nullptr, 0.0f, 1.0f);
    for (size_t i = 0; i < 3; ++i) {
        CHECK_NEAR(resp_perm.results[0].probs[i].second, true_probs[i], 1e-12);
    }
    CHECK_NEAR(resp_perm.results[0].confidence, true_probs[2], 1e-12);
    CHECK_EQ(resp_perm.cached_tokens, 256u);
}

void test_rating_expected_and_entropy() {
    hm::JevDecisionSpec spec;
    spec.id = "quality";
    spec.type = hm::JevDecisionType::Rating;
    spec.question = "Rate quality 1..5.";
    spec.rating_min = 1;
    spec.rating_max = 5;
    spec.options = {"1", "2", "3", "4", "5"};

    // Exact probabilities [0.0, 0.0, 0.1, 0.62, 0.28] -> expected = 3*0.1 + 4*0.62 + 5*0.28 = 4.18!
    const std::vector<double> probs = {0.0, 0.0, 0.10, 0.62, 0.28};
    const hm::JevDecisionResult res = hm::JevLogitEvaluator::build_decision_result(spec, probs, false);

    CHECK(res.value.is_int());
    CHECK_EQ(res.value.as_int(), 4);
    CHECK(res.expected.has_value());
    CHECK_NEAR(*res.expected, 4.18, 1e-12);
    CHECK_NEAR(res.confidence, 0.62, 1e-12);

    const double expected_h =
        (-0.10 * std::log(0.10) - 0.62 * std::log(0.62) - 0.28 * std::log(0.28)) / std::log(5.0);
    CHECK_NEAR(res.entropy, expected_h, 1e-12);

    // Negative rating range (-2..2)
    hm::JevDecisionSpec neg_spec;
    neg_spec.id = "delta";
    neg_spec.type = hm::JevDecisionType::Rating;
    neg_spec.question = "Delta?";
    neg_spec.rating_min = -2;
    neg_spec.rating_max = 2;
    const auto neg_res = hm::JevLogitEvaluator::build_decision_result(
        neg_spec, {0.5, 0.25, 0.25, 0.0, 0.0}, false);
    CHECK_EQ(neg_res.value.as_int(), -2);
    // expected = (-2)*0.5 + (-1)*0.25 + 0*0.25 = -1.25
    CHECK(neg_res.expected.has_value());
    CHECK_NEAR(*neg_res.expected, -1.25, 1e-12);
}

void test_system1_to_system2_escalation_selective() {
    // 3 decisions in one request:
    //   d0 ("is_spam", Noul):      S1 very confident (~0.993) -> MUST NOT escalate
    //   d1 ("category", Choice):   S1 uncertain (~0.45)       -> MUST escalate to S2 (confident "billing")
    //   d2 ("urgency", Rating):    S1 uncertain (~0.30)       -> MUST escalate to S2 (confident 5)
    hm::JevDecisionRequest req = hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
        "context": "Disputed charge of $4,500 on enterprise invoice #9912.",
        "calibrate": "prior",
        "escalate_below": 0.75,
        "decisions": [
            {"id": "is_spam", "type": "noul", "question": "Is this message spam?"},
            {"id": "category", "type": "choice", "question": "Category?", "options": ["billing", "tech", "sales"]},
            {"id": "urgency", "type": "rating", "question": "Urgency 1..5?", "min": 1, "max": 5}
        ]
    })"), "auto", false);

    // Verify auto-model resolution helper too
    const auto pair = hm::resolve_jev_models(
        req, {"edge0-12b-a2b", "qwen4-35b-a3b-lite", "qwen4-35b-a3b"}, "qwen4-35b-a3b");
    CHECK_EQ(pair.primary, std::string("edge0-12b-a2b"));
    CHECK_EQ(pair.escalate, std::string("qwen4-35b-a3b"));

    // Vision request auto-routes to vision-capable Qwen4 Lite -> Qwen4 Full
    {
        hm::JevDecisionRequest vreq = req;
        vreq.images.push_back("data:image/png;base64,AAAA");
        const auto vpair = hm::resolve_jev_models(
            vreq, {"edge0-12b-a2b", "qwen4-35b-a3b-lite", "qwen4-35b-a3b"}, "qwen4-35b-a3b");
        CHECK_EQ(vpair.primary, std::string("qwen4-35b-a3b-lite"));
        CHECK_EQ(vpair.escalate, std::string("qwen4-35b-a3b"));
    }

    int s1_ctx_calls = 0;
    int s2_ctx_calls = 0;
    bool s2_ever_saw_spam = false;
    std::string last_s1_prefix;

    hm::JevScoreFn cascade_mock = [&](const std::string& model,
                                      const std::string& prefix,
                                      const std::string& suffix,
                                      const std::vector<std::string>& /*images*/,
                                      const std::vector<std::string>& labels) -> hm::JevScoreOutput {
        const bool is_prior = (prefix.find("(none)") != std::string::npos);
        const bool is_s1 = (model == "edge0-12b-a2b");
        const bool is_s2 = (model == "qwen4-35b-a3b");
        CHECK(is_s1 || is_s2);

        if (is_prior) {
            // Flat zero priors for simplicity; S2 gets slight distinct prior to prove per-model keying
            return hm::JevScoreOutput{std::vector<float>(labels.size(), is_s1 ? 0.0f : 0.1f), 0u};
        }

        if (is_s1) {
            ++s1_ctx_calls;
            if (!last_s1_prefix.empty()) {
                CHECK_EQ(prefix, last_s1_prefix);
            }
            last_s1_prefix = prefix;
        } else {
            ++s2_ctx_calls;
        }

        if (suffix.find("Is this message spam?") != std::string::npos) {
            if (is_s2) s2_ever_saw_spam = true;
            return hm::JevScoreOutput{{-2.5f, 2.5f}, 100u}; // false with ~0.993 confidence
        }
        if (suffix.find("Category?") != std::string::npos) {
            if (is_s1) {
                return hm::JevScoreOutput{{0.2f, 0.0f, -0.2f}, 100u}; // uncertain (~0.40)
            }
            return hm::JevScoreOutput{{4.0f, 0.0f, -1.0f}, 200u}; // S2 confident "billing" (~0.976)
        }
        if (suffix.find("Urgency 1..5?") != std::string::npos) {
            if (is_s1) {
                return hm::JevScoreOutput{{0.0f, 0.1f, 0.2f, 0.3f, 0.4f}, 100u}; // uncertain (~0.24)
            }
            return hm::JevScoreOutput{{-3.0f, -2.0f, -1.0f, 1.0f, 4.0f}, 200u}; // S2 confident 5 (~0.946)
        }
        throw std::runtime_error("Unexpected suffix in test");
    };

    hm::JevRunner runner(128);
    const hm::JevDecisionResponse resp = runner.run(req, pair.primary, pair.escalate, cascade_mock);

    CHECK_EQ(resp.model_used, std::string("edge0-12b-a2b"));
    CHECK_EQ(resp.escalated_model, std::string("qwen4-35b-a3b"));
    CHECK(resp.any_escalated);
    CHECK_EQ(s1_ctx_calls, 3);
    CHECK_EQ(s2_ctx_calls, 2); // ONLY the 2 uncertain decisions escalated!
    CHECK(!s2_ever_saw_spam);  // Confident Noul decision stayed untouched on S1!
    CHECK_EQ(resp.cached_tokens, 700u); // 3*100 + 2*200
    CHECK(resp.elapsed_ms >= 0.0);

    // 3 S1 priors + 2 S2 priors cached separately (5 entries total)
    CHECK_EQ(runner.prior_cache().size(), 5u);

    // Decision 0: untouched S1 result
    CHECK_EQ(resp.results[0].id, std::string("is_spam"));
    CHECK(!resp.results[0].escalated);
    CHECK(resp.results[0].value.is_bool());
    CHECK_EQ(resp.results[0].value.as_bool(), false);
    CHECK(resp.results[0].confidence > 0.99);

    // Decision 1: escalated to S2
    CHECK_EQ(resp.results[1].id, std::string("category"));
    CHECK(resp.results[1].escalated);
    CHECK_EQ(resp.results[1].value.as_string(), std::string("billing"));
    CHECK(resp.results[1].confidence > 0.97);

    // Decision 2: escalated to S2
    CHECK_EQ(resp.results[2].id, std::string("urgency"));
    CHECK(resp.results[2].escalated);
    CHECK_EQ(resp.results[2].value.as_int(), 5);
    CHECK(resp.results[2].confidence > 0.94);
    CHECK(resp.results[2].expected.has_value());
    CHECK(*resp.results[2].expected > 4.9);

    // When all decisions are confident, S2 is NEVER invoked
    {
        hm::JevDecisionRequest conf_req = hm::parse_jev_decision_request(hm::JsonValue::parse(R"({
            "context": "Routine message.",
            "calibrate": "none",
            "escalate_below": 0.75,
            "decisions": [{"id": "is_spam", "type": "noul", "question": "Is this message spam?"}]
        })"), "edge0-12b-a2b", false);
        int s2_calls_confident = 0;
        const auto conf_resp = runner.run(
            conf_req, "edge0-12b-a2b", "qwen4-35b-a3b",
            [&](const std::string& model, const std::string&, const std::string&,
                const std::vector<std::string>&, const std::vector<std::string>&) {
                if (model == "qwen4-35b-a3b") ++s2_calls_confident;
                return hm::JevScoreOutput{{-3.0f, 3.0f}, 50u};
            });
        CHECK_EQ(s2_calls_confident, 0);
        CHECK(!conf_resp.any_escalated);
        CHECK(conf_resp.escalated_model.empty());
        CHECK(!conf_resp.results[0].escalated);
    }
}

void test_json_serialization_round_trip() {
    hm::JevDecisionResponse resp;
    resp.request_id = "dec-0123456789abcdef";
    resp.model_used = "edge0-12b-a2b";
    resp.escalated_model = "qwen4-35b-a3b";
    resp.any_escalated = true;
    resp.cached_tokens = 384;
    resp.elapsed_ms = 3.75;

    hm::JevDecisionResult r0;
    r0.id = "is_urgent";
    r0.type = hm::JevDecisionType::Noul;
    r0.value = hm::JsonValue(true);
    r0.confidence = 0.94;
    r0.entropy = hm::normalized_entropy({0.94, 0.06});
    r0.probs = {{"true", 0.94}, {"false", 0.06}};
    r0.escalated = false;

    hm::JevDecisionResult r1;
    r1.id = "route";
    r1.type = hm::JevDecisionType::Choice;
    r1.value = hm::JsonValue("billing");
    r1.confidence = 0.85;
    r1.entropy = hm::normalized_entropy({0.85, 0.10, 0.05});
    r1.probs = {{"billing", 0.85}, {"support", 0.10}, {"sales", 0.05}};
    r1.escalated = true;

    hm::JevDecisionResult r2;
    r2.id = "score";
    r2.type = hm::JevDecisionType::Rating;
    r2.value = hm::JsonValue(static_cast<int64_t>(4));
    r2.confidence = 0.62;
    r2.entropy = hm::normalized_entropy({0.0, 0.0, 0.10, 0.62, 0.28});
    r2.expected = 4.18;
    r2.probs = {{"1", 0.0}, {"2", 0.0}, {"3", 0.10}, {"4", 0.62}, {"5", 0.28}};
    r2.escalated = true;

    resp.results = {r0, r1, r2};

    const hm::JsonValue serialized = hm::serialize_jev_response(resp);
    const std::string dumped = serialized.dump(2);
    const hm::JsonValue parsed = hm::JsonValue::parse(dumped);

    CHECK_EQ(parsed.at("id").as_string(), std::string("dec-0123456789abcdef"));
    CHECK_EQ(parsed.at("object").as_string(), std::string("decision.result"));
    CHECK_EQ(parsed.at("model").as_string(), std::string("edge0-12b-a2b"));
    CHECK_EQ(parsed.at("escalated_model").as_string(), std::string("qwen4-35b-a3b"));
    CHECK_EQ(parsed.at("any_escalated").as_bool(), true);
    CHECK_EQ(parsed.at("cached_tokens").as_int(), 384);
    CHECK_NEAR(parsed.at("elapsed_ms").as_double(), 3.75, 1e-12);

    const auto& arr = parsed.at("results").as_array();
    CHECK_EQ(arr.size(), 3u);

    // Noul
    CHECK_EQ(arr[0].at("id").as_string(), std::string("is_urgent"));
    CHECK_EQ(arr[0].at("type").as_string(), std::string("noul"));
    CHECK(arr[0].at("value").is_bool());
    CHECK_EQ(arr[0].at("value").as_bool(), true);
    CHECK(arr[0].find("expected") == nullptr);
    CHECK_EQ(arr[0].at("escalated").as_bool(), false);
    CHECK_NEAR(arr[0].at("probs").at("true").as_double(), 0.94, 1e-12);
    CHECK_NEAR(arr[0].at("probs").at("false").as_double(), 0.06, 1e-12);

    // Choice
    CHECK_EQ(arr[1].at("type").as_string(), std::string("choice"));
    CHECK_EQ(arr[1].at("value").as_string(), std::string("billing"));
    CHECK(arr[1].find("expected") == nullptr);
    CHECK_EQ(arr[1].at("escalated").as_bool(), true);
    CHECK_NEAR(arr[1].at("probs").at("billing").as_double(), 0.85, 1e-12);

    // Rating
    CHECK_EQ(arr[2].at("type").as_string(), std::string("rating"));
    CHECK(arr[2].at("value").is_int());
    CHECK_EQ(arr[2].at("value").as_int(), 4);
    CHECK(arr[2].find("expected") != nullptr);
    CHECK_NEAR(arr[2].at("expected").as_double(), 4.18, 1e-12);
    CHECK_NEAR(arr[2].at("probs").at("4").as_double(), 0.62, 1e-12);
    CHECK_NEAR(arr[2].at("probs").at("5").as_double(), 0.28, 1e-12);

    // Non-escalated response serializes escalated_model as null
    hm::JevDecisionResponse no_esc = resp;
    no_esc.any_escalated = false;
    no_esc.escalated_model.clear();
    const hm::JsonValue parsed_no_esc = hm::JsonValue::parse(hm::serialize_jev_response(no_esc).dump(0));
    CHECK(parsed_no_esc.at("escalated_model").is_null());
    CHECK_EQ(parsed_no_esc.at("any_escalated").as_bool(), false);
}

void test_isolation_and_cache_flags_parsing() {
    // Defaults: ephemeral persist_cache=false, interactive priority, no_wake=false, no_touch_idle=false
    const hm::JsonValue def_body = hm::JsonValue::parse(R"({
        "context": "hello",
        "decisions": [{"id": "d1", "type": "noul", "question": "ok?"}]
    })");
    const auto dreq = hm::parse_jev_decision_request(def_body, "auto", false);
    CHECK_EQ(dreq.priority, std::string("interactive"));
    CHECK_EQ(dreq.persist_cache, false);
    CHECK_EQ(dreq.no_wake, false);
    CHECK_EQ(dreq.no_touch_idle, false);

    // Explicit background isolation flags
    const hm::JsonValue bg_body = hm::JsonValue::parse(R"({
        "context": "email body",
        "priority": "background",
        "persist_cache": false,
        "no_wake": true,
        "no_touch_idle": true,
        "decisions": [{"id": "d1", "type": "noul", "question": "urgent?"}]
    })");
    const auto breq = hm::parse_jev_decision_request(bg_body, "auto", false);
    CHECK_EQ(breq.priority, std::string("background"));
    CHECK_EQ(breq.persist_cache, false);
    CHECK_EQ(breq.no_wake, true);
    CHECK_EQ(breq.no_touch_idle, true);

    // Invalid priority throws invalid_argument
    bool threw = false;
    try {
        const hm::JsonValue bad = hm::JsonValue::parse(R"({
            "context": "x",
            "priority": "realtime",
            "decisions": [{"id": "d1", "type": "noul", "question": "q?"}]
        })");
        (void)hm::parse_jev_decision_request(bad, "auto", false);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_parallel_scoring_and_cancellation() {
    // 1) Parallel scoring produces bit-exact parity with sequential scoring across 6 Permute decisions
    hm::JsonValue body = hm::JsonValue::object();
    body.set("context", hm::JsonValue("Shared long agent log context for parallel batch test."));
    body.set("calibrate", hm::JsonValue("permute"));
    hm::JsonValue decs = hm::JsonValue::array();
    for (int i = 0; i < 6; ++i) {
        hm::JsonValue d = hm::JsonValue::object();
        d.set("id", hm::JsonValue("dec_" + std::to_string(i)));
        d.set("type", hm::JsonValue("noul"));
        d.set("question", hm::JsonValue("Check condition #" + std::to_string(i) + "?"));
        decs.push_back(std::move(d));
    }
    body.set("decisions", std::move(decs));
    const auto req = hm::parse_jev_decision_request(body, "edge0-8b-a1b", false);

    std::atomic<int> calls{0};
    hm::JevScoreFn thread_safe_scorer = [&](const std::string&,
                                            const std::string&,
                                            const std::string& suffix,
                                            const std::vector<std::string>&,
                                            const std::vector<std::string>& labels) -> hm::JevScoreOutput {
        calls.fetch_add(1, std::memory_order_relaxed);
        CHECK_EQ(labels.size(), 2u);
        const bool is_even = (suffix.find("#0") != std::string::npos ||
                              suffix.find("#2") != std::string::npos ||
                              suffix.find("#4") != std::string::npos);
        const bool yes_first = (labels[0] == "Yes");
        const float z_yes = is_even ? 3.5f : -2.5f;
        const float z_no = is_even ? -2.5f : 3.5f;
        std::vector<float> logits = yes_first ? std::vector<float>{z_yes, z_no}
                                              : std::vector<float>{z_no, z_yes};
        return hm::JevScoreOutput{std::move(logits), 64u, 0.99f, 120u};
    };

    hm::JevPriorCache cache(16);
    const auto seq = hm::evaluate_jev_request(req, "edge0-8b-a1b", "", cache, thread_safe_scorer, false);
    const auto par = hm::evaluate_jev_request(req, "edge0-8b-a1b", "", cache, thread_safe_scorer, true);
    CHECK_EQ(seq.results.size(), 6u);
    CHECK_EQ(par.results.size(), 6u);
    CHECK_EQ(par.prompt_tokens, 12u * 120u);
    for (size_t i = 0; i < 6; ++i) {
        CHECK_EQ(seq.results[i].value.as_bool(), par.results[i].value.as_bool());
        CHECK_NEAR(seq.results[i].confidence, par.results[i].confidence, 1e-12);
    }

    // 2) Cancellation probe stops immediately without burning remaining passes
    std::atomic<int> cancel_calls{0};
    bool cancelled = false;
    try {
        (void)hm::evaluate_jev_request(
            req, "edge0-8b-a1b", "", cache, thread_safe_scorer, false,
            [&]() { return cancel_calls.fetch_add(1) >= 2; });
    } catch (const std::runtime_error&) {
        cancelled = true;
    }
    CHECK(cancelled);
    CHECK(cancel_calls.load() <= 4);
}

void test_progress_stats_and_peer_abort() {
    hm::JevDecisionRequest req;
    req.context = "Shared context";
    req.calibrate = hm::JevCalibrationMode::Permute;
    for (int i = 0; i < 8; ++i) {
        hm::JevDecisionSpec d;
        d.id = "d" + std::to_string(i);
        d.type = hm::JevDecisionType::Noul;
        d.question = "Q" + std::to_string(i) + "?";
        d.options = {"true", "false"};
        req.decisions.push_back(d);
    }
    const hm::JevScoreOutput pass_out{{1.0f, 0.0f}, 30u, 0.9f, 100u};
    auto check_progress = [](const hm::JevProgressStats& p, uint64_t passes) {
        CHECK_EQ(p.completed_passes.load(), passes);
        CHECK_EQ(p.prompt_tokens.load(), passes * 100u);
        CHECK_EQ(p.cached_tokens.load(), passes * 30u);
    };
    hm::JevRunner runner(16);

    // Full run: progress equals the response totals, and at most 2 passes overlap.
    {
        std::atomic<int> active{0};
        std::atomic<int> max_active{0};
        const std::string expected_prefix = hm::build_jev_context_prefix(req.context, req.policy);
        hm::JevScoreFn score = [&](const std::string&, const std::string& prefix, const std::string&,
                                   const std::vector<std::string>&, const std::vector<std::string>&) {
            const int now = active.fetch_add(1) + 1;
            int seen = max_active.load();
            while (now > seen && !max_active.compare_exchange_weak(seen, now)) {}
            if (prefix != expected_prefix) throw std::runtime_error("wrong context prefix");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            active.fetch_sub(1);
            return pass_out;
        };
        hm::JevProgressStats progress;
        const auto resp = runner.run(req, "edge0", "", score, true, {}, &progress);
        check_progress(progress, 16);
        CHECK_EQ(uint64_t(resp.prompt_tokens), progress.prompt_tokens.load());
        CHECK_EQ(uint64_t(resp.cached_tokens), progress.cached_tokens.load());
        CHECK(max_active.load() <= 2);
    }

    // Cancellation after 3 passes keeps their usage. Prior passes count too.
    for (const auto mode : {hm::JevCalibrationMode::Permute, hm::JevCalibrationMode::Prior}) {
        auto creq = req;
        creq.calibrate = mode;
        std::atomic<int> calls{0};
        hm::JevScoreFn score = [&](const std::string&, const std::string&, const std::string&,
                                   const std::vector<std::string>&, const std::vector<std::string>&) {
            calls.fetch_add(1);
            return pass_out;
        };
        hm::JevProgressStats progress;
        bool threw = false;
        try {
            (void)runner.run(creq, "edge0", "", score, false, [&]() { return calls.load() >= 3; }, &progress);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK_EQ(calls.load(), 3);
        check_progress(progress, 3);
    }

    // One failing parallel pass stops its peer before the peer's next pass. The original error is
    // reported and the failed pass is not counted.
    {
        std::atomic<int> calls{0};
        std::atomic<bool> failing{false};
        hm::JevScoreFn score = [&](const std::string&, const std::string&, const std::string&,
                                   const std::vector<std::string>&, const std::vector<std::string>&) {
            const int n = calls.fetch_add(1);
            if (n == 2) {
                failing.store(true);
                throw std::runtime_error("backend exploded");
            }
            if (n == 1) {
                // In flight while the peer fails
                while (!failing.load()) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return pass_out;
        };
        hm::JevProgressStats progress;
        std::string error;
        try {
            (void)runner.run(req, "edge0", "", score, true, {}, &progress);
        } catch (const std::exception& e) {
            error = e.what();
        }
        CHECK_EQ(error, std::string("backend exploded"));
        CHECK_EQ(calls.load(), 3);
        check_progress(progress, 2);
    }
}

} // namespace

int main() {
    test_request_parsing_valid();
    test_request_parsing_validation_and_image_policy();
    test_shared_prefix_invariance_and_prompts();
    test_math_softmax_and_entropy();
    test_pmi_prior_calibration_and_cache();
    test_prior_cache_lru_and_thread_safety();
    test_permute_calibration_eliminates_positional_bias();
    test_rating_expected_and_entropy();
    test_system1_to_system2_escalation_selective();
    test_json_serialization_round_trip();
    test_isolation_and_cache_flags_parsing();
    test_parallel_scoring_and_cancellation();
    test_progress_stats_and_peer_abort();

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL JEV ENGINE TESTS PASSED\n");
    return 0;
}
