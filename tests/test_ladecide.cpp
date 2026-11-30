/*
 * test_ladecide.cpp - Unit tests for Calibration, Scorer, and Decider.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */

#include "../libladecide/include/ladecide.h"
#include "../libladecide/include/ladecide_laya.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond "\n";    \
            return false;                                                                \
        }                                                                                \
    } while (0)

static bool test_calibration_monotonic_and_nan_safe() {
    laya::Calibration cal(-1.5, 0.2);
    const float p_low = cal.calibrate(-3.0f);
    const float p_mid = cal.calibrate(0.0f);
    const float p_high = cal.calibrate(3.0f);

    CHECK(p_low >= 0.0f && p_low <= 1.0f);
    CHECK(p_mid >= 0.0f && p_mid <= 1.0f);
    CHECK(p_high >= 0.0f && p_high <= 1.0f);
    CHECK(p_low < p_mid && p_mid < p_high);

    // Non-finite logits must fail closed to 1.0 (highest risk)
    CHECK(cal.calibrate(std::numeric_limits<float>::quiet_NaN()) == 1.0f);
    CHECK(!cal.set_parameters(std::numeric_limits<double>::quiet_NaN(), 0.0));

    // Fit on separable synthetic logits
    laya::Calibration fitted(0.0, 0.0);
    std::vector<float> logits = {-2.0f, -1.0f, 1.0f, 2.0f};
    std::vector<int> labels = {0, 0, 1, 1};
    CHECK(fitted.fit(logits, labels, 100, 0.2));
    CHECK(fitted.calibrate(-2.0f) < fitted.calibrate(2.0f));

    // Reject invalid fit inputs
    CHECK(!fitted.fit({std::numeric_limits<float>::quiet_NaN()}, {1}, 10, 0.1));
    CHECK(!fitted.fit(logits, labels, 0, 0.1));
    CHECK(!fitted.fit(logits, labels, 10, -0.1));
    return true;
}

static bool test_scorer_fail_closed_and_explicit_test_mode() {
    laya::Scorer scorer;
    CHECK(!scorer.is_loaded());

    // Default load_model MUST fail closed when model/worker is missing
    CHECK(!scorer.load_model("nonexistent_model.onnx"));
    CHECK(!scorer.is_loaded());

    // Explicit synthetic mode allowed only when opted in
    CHECK(scorer.load_model("test_model.onnx", /*allow_synthetic_fallback=*/true));
    CHECK(scorer.is_loaded());

    float low = 0.0f;
    float high = 0.0f;
    CHECK(scorer.try_score_logit({0.1f, 0.1f, 0.1f}, low));
    CHECK(scorer.try_score_logit({0.9f, 0.9f, 0.9f}, high));
    CHECK(low < high);
    CHECK(low == scorer.score_logit({0.1f, 0.1f, 0.1f}));

    // Empty or NaN features fail closed
    float dummy = 0.0f;
    CHECK(!scorer.try_score_logit({}, dummy));
    CHECK(!scorer.try_score_logit({std::numeric_limits<float>::quiet_NaN()}, dummy));
    return true;
}

static bool test_decider_threshold_gate_and_validation() {
    laya::Decider decider(0.5f);
    // Unloaded model must deny
    auto uninit = decider.evaluate({0.1f, 0.1f});
    CHECK(!uninit.allowed);
    CHECK(uninit.risk_score == 1.0f);
    CHECK(uninit.reason == "MODEL_NOT_LOADED");

    // Default load_model fails closed on missing model
    CHECK(!decider.load_model("missing_laya.onnx"));

    // Reject invalid threshold
    CHECK(!decider.set_threshold(std::numeric_limits<float>::quiet_NaN()));
    CHECK(!decider.set_threshold(-0.1f));
    CHECK(!decider.set_threshold(1.1f));

    CHECK(decider.load_model("laya.onnx", /*allow_synthetic_fallback=*/true));
    auto empty = decider.evaluate({});
    CHECK(!empty.allowed);
    CHECK(empty.risk_score == 1.0f);
    CHECK(empty.reason == "INVALID_FEATURES");

    auto nan_res = decider.evaluate({0.1f, std::numeric_limits<float>::quiet_NaN()});
    CHECK(!nan_res.allowed);
    CHECK(nan_res.reason == "NON_FINITE_FEATURE");

    auto safe = decider.evaluate({0.05f, 0.10f, 0.05f});
    CHECK(safe.allowed);
    CHECK(safe.risk_score < 0.5f);

    auto risky = decider.evaluate({0.95f, 0.90f, 0.95f});
    CHECK(!risky.allowed);
    CHECK(risky.risk_score >= 0.5f);
    return true;
}

static bool test_laya_tokenizer_sequence_and_calibration() {
    // Multi-qtype calibration bucket selection & temperature-scaled softmax
    laya::LayaConfig cfg;
    CHECK(std::abs(laya::MultiQTypeCalibration::select_temperature(cfg, "noul", 2) - 1.9833995) < 1e-4);
    CHECK(std::abs(laya::MultiQTypeCalibration::select_temperature(cfg, "choice", 4) - 1.7601518) < 1e-4);
    CHECK(std::abs(laya::MultiQTypeCalibration::select_temperature(cfg, "choice", 8) - 1.0000158) < 1e-4);
    CHECK(std::abs(laya::MultiQTypeCalibration::select_temperature(cfg, "choice", 12) - 0.1005828) < 1e-4);
    CHECK(std::abs(laya::MultiQTypeCalibration::select_temperature(cfg, "score", 3) - 1.2514300) < 1e-4);

    const auto probs = laya::MultiQTypeCalibration::softmax_with_temperature({2.0f, -1.0f}, cfg.temp_noul_2);
    CHECK(probs.size() == 2);
    CHECK(std::abs((probs[0] + probs[1]) - 1.0f) < 1e-4f);
    CHECK(probs[0] > probs[1]);

    // Write tiny fixture tokenizer.json and verify BpeTokenizer + SequenceBuilder
    const std::string tok_path = "/tmp/test_ladecide_tokenizer.json";
    {
        std::ofstream ofs(tok_path);
        ofs << R"({
          "added_tokens": [
            {"id": 50281, "content": "[CLS]"},
            {"id": 50282, "content": "[SEP]"},
            {"id": 50283, "content": "[PAD]"},
            {"id": 50284, "content": "[MASK]"},
            {"id": 0, "content": "[UNK]"}
          ],
          "model": {
            "type": "BPE",
            "vocab": {
              "False": 10, "ĠFalse": 11, "True": 12, "ĠTrue": 13,
              "n": 14, "o": 15, "u": 16, "l": 17, "a": 18, "b": 19,
              "no": 20, "ul": 21, "noul": 22
            },
            "merges": [["n","o"], ["u","l"], ["no","ul"]]
          }
        })";
    }
    laya::BpeTokenizer tok;
    CHECK(tok.load_from_file(tok_path));
    const auto noul_ids = tok.encode("noul");
    CHECK(noul_ids.size() == 1 && noul_ids[0] == 22);

    // State longer than max_len must truncate BEFORE markers so marker_pos remains valid
    std::string long_state(200, 'a');
    auto seq = laya::SequenceBuilder::build_noul(tok, "noul", long_state, 64);
    CHECK(seq.valid);
    CHECK(seq.input_ids.size() <= 64);
    CHECK(seq.marker_pos.size() == 2);
    for (int64_t mp : seq.marker_pos) {
        CHECK(mp >= 0 && static_cast<std::size_t>(mp) < seq.input_ids.size());
        CHECK(seq.input_ids[static_cast<std::size_t>(mp)] == tok.mask_id());
    }
    CHECK(laya::SequenceBuilder::pad_to_bucket(seq, 50283) == 64);
    CHECK(seq.input_ids.size() == 64);
    std::remove(tok_path.c_str());

    // Verify WordPiece tokenizer mode
    const std::string wp_path = "/tmp/test_ladecide_wp.json";
    {
        std::ofstream ofs(wp_path);
        ofs << R"({
          "added_tokens": [{"id": 101, "content": "[CLS]"}, {"id": 102, "content": "[SEP]"}, {"id": 103, "content": "[MASK]"}, {"id": 100, "content": "[UNK]"}],
          "model": {
            "type": "WordPiece",
            "vocab": {"play": 10, "##ing": 11, "[UNK]": 100}
          }
        })";
    }
    laya::BpeTokenizer wptok;
    CHECK(wptok.load_from_file(wp_path));
    const auto wp_ids = wptok.encode("playing");
    CHECK(wp_ids.size() == 2 && wp_ids[0] == 10 && wp_ids[1] == 11);
    std::remove(wp_path.c_str());
    return true;
}

int main() {
    if (!test_calibration_monotonic_and_nan_safe()) return 1;
    if (!test_scorer_fail_closed_and_explicit_test_mode()) return 1;
    if (!test_decider_threshold_gate_and_validation()) return 1;
    if (!test_laya_tokenizer_sequence_and_calibration()) return 1;
    std::cout << "[test_ladecide] ALL PASSED (4/4)\n";
    return 0;
}
