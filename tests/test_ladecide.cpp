/*
 * test_ladecide.cpp - Unit tests for Calibration, Scorer, and Decider.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */

#include "decision_adapter.h"
#include "decision_ir.h"
#include "decision_runtime.h"
#include "http_server.h"
#include "ladecide.h"
#include "ladecide_laya.h"
#include "tokenizer.h"
#include "../libladecide/src/http_client.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <thread>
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

bool test_manifest_spdx_gate_and_autodetect() {
    const auto families = laya::AdapterFactoryRegistry::instance().registered_families();
    CHECK(families.size() >= 6);
    CHECK(laya::AdapterFactoryRegistry::instance().create("pointer_head") != nullptr);
    CHECK(laya::AdapterFactoryRegistry::instance().create("causal_logit") != nullptr);
    CHECK(laya::AdapterFactoryRegistry::instance().create("remote_systemone") != nullptr);
    CHECK(laya::AdapterFactoryRegistry::instance().create("hf_seq_cls") != nullptr);

    // SPDX Licence Gate must block LFM-Open-1.0 by default
    const std::string man_path = "/tmp/test_decision_manifest.yaml";
    {
        std::ofstream ofs(man_path);
        ofs << "allow_restricted_licenses: false\n"
            << "models:\n"
            << "  - id: kev-9b\n"
            << "    family_adapter: pointer_head\n"
            << "    tokenizer: bytelevel_bpe\n"
            << "    backend: ort_c_worker\n"
            << "    license: MIT\n"
            << "    min_ram_mb: 10240\n"
            << "    fallback_chain: [kev-9b, rule-emergency]\n"
            << "  - id: lfm3-1.7b\n"
            << "    family_adapter: causal_logit\n"
            << "    license: LFM-Open-1.0\n"
            << "  - id: rule-emergency\n"
            << "    family_adapter: tabular_float\n"
            << "    backend: rule_fallback\n"
            << "    license: Apache-2.0\n";
    }
    laya::ModelRegistry reg;
    std::string err;
    CHECK(reg.load_manifest_yaml(man_path, err));
    laya::ModelManifestEntry out;
    CHECK(reg.resolve("kev-9b", out));
    CHECK(out.min_ram_mb == 10240);
    CHECK(out.fallback_chain.size() == 2);
    CHECK(!reg.resolve("lfm3-1.7b", out)); // Blocked!

    // With explicit opt-in, restricted license succeeds
    laya::LicensePolicy optin;
    optin.allow_restricted_licenses = true;
    laya::ModelRegistry reg_optin(optin);
    CHECK(reg_optin.load_manifest_yaml(man_path, err));
    CHECK(reg_optin.resolve("lfm3-1.7b", out));
    std::remove(man_path.c_str());

    // ModelAutoDetector on synthetic bundle dir
    const std::string bdir = "/tmp/test_autodetect_bundle";
    std::error_code fs_ec;
    std::filesystem::remove_all(bdir, fs_ec);
    std::filesystem::create_directories(bdir, fs_ec);
    {
        std::ofstream(bdir + "/config.json") << R"({"architectures":["XLMRobertaForMaskedLM"],"temperature_by_options":{"noul:2":1.98}})";
        std::ofstream(bdir + "/tokenizer.json") << R"({"model":{"type":"Unigram","vocab":[["<unk>",0],["<s>",-1],["</s>",-2]]}})";
        std::ofstream(bdir + "/model.onnx") << "ONNX_PLACEHOLDER";
    }
    laya::ModelManifestEntry detected;
    CHECK(laya::ModelAutoDetector::detect(bdir, detected, err));
    CHECK(detected.family_adapter == "laya_masked");
    CHECK(detected.tokenizer == "unigram_sp");
    CHECK(detected.backend == "ort_c_worker");
    std::filesystem::remove_all(bdir, fs_ec);
    return true;
}

bool test_unigram_viterbi_and_expected_score() {
    // Expected score math for ordinal rubric levels [0, 1, 2]
    const std::vector<float> probs = {0.1f, 0.2f, 0.7f};
    const double exp_score = laya::MultiQTypeCalibration::expected_score(probs, 0.0);
    CHECK(std::abs(exp_score - 1.6) < 1e-4);

    // JSON object state flattening & criteria prompt expansion
    const std::string flat = laya::flatten_json_state(R"({"sensor":{"imu0":9.5},"mode":"ACTIVE"})");
    CHECK(flat.find("sensor.imu0: 9.5") != std::string::npos);
    CHECK(flat.find("mode: ACTIVE") != std::string::npos);

    laya::DecisionQuestion dq;
    dq.type = laya::QuestionType::Choice;
    dq.options = {"stop", "slow"};
    dq.criteria = {{"stop", "brake immediately"}, {"slow", "reduce speed"}};
    const auto prompts = laya::format_option_prompts(dq);
    CHECK(prompts.size() == 2 && prompts[0] == "stop (brake immediately)");

    // Unigram Viterbi tokenizer (SentencePiece '▁' + CJK + <0xNN> byte fallback)
    const std::string uni_path = "/tmp/test_unigram_tok.json";
    {
        std::ofstream ofs(uni_path);
        ofs << R"({
          "added_tokens": [
            {"id": 0, "content": "<s>"},
            {"id": 2, "content": "</s>"},
            {"id": 3, "content": "<unk>"},
            {"id": 250001, "content": "<mask>"}
          ],
          "model": {
            "type": "Unigram",
            "unk_id": 3,
            "vocab": [
              ["<unk>", -10.0],
              ["▁", -5.0],
              ["▁hello", -1.2],
              ["▁hel", -3.0],
              ["lo", -3.0],
              ["▁world", -1.1],
              ["安全", -1.5],
              ["<0xF0>", -2.0],
              ["<0x9F>", -2.0],
              ["<0x98>", -2.0],
              ["<0x80>", -2.0]
            ]
          }
        })";
    }
    laya::UnigramSentencePieceTokenizer uni;
    CHECK(uni.load_from_file(uni_path));
    // "hello world" -> prefers "▁hello" (id=2, -1.2) + "▁world" (id=5, -1.1) over "▁hel"+"lo" (-6.0)
    const auto u_ids = uni.encode("hello world");
    CHECK(u_ids.size() == 2 && u_ids[0] == 2 && u_ids[1] == 5);
    // CJK "安全" + 4-byte emoji U+1F600 (<0xF0><0x9F><0x98><0x80>)
    const auto cjk_ids = uni.encode("安全😀");
    CHECK(cjk_ids.size() >= 6); // ▁, 安全, 4 byte fallback tokens
    std::remove(uni_path.c_str());
    return true;
}

bool test_adapter_variants_pointer_head_causal_remote_seqcls() {
    // 1. PointerHeadAdapter (Kev-4B / Kev-9B synthetic hidden state projection)
    auto ptr_adapter = laya::AdapterFactoryRegistry::instance().create("pointer_head");
    CHECK(ptr_adapter != nullptr);
    laya::ModelManifestEntry kev_entry;
    kev_entry.id = "kev-9b";
    kev_entry.family_adapter = "pointer_head";
    kev_entry.pointer_scale = 2.0;
    std::string err;
    CHECK(ptr_adapter->initialize(kev_entry, nullptr, err));

    laya::DecisionRequestIR req;
    req.model = "kev-9b";
    req.state_text = "Motor torque=9.5 exceeds limit 5.0";
    laya::DecisionQuestion q;
    q.key = "action";
    q.type = laya::QuestionType::Choice;
    q.instructions = "Select action";
    q.options = {"continue", "emergency_stop"};
    req.questions.push_back(q);

    laya::EncodedInput enc;
    CHECK(ptr_adapter->encode(req, enc, err));
    CHECK(std::holds_alternative<laya::PromptLogitSpec>(enc));

    laya::RawBackendOutput ptr_raw;
    ptr_raw.ok = true;
    ptr_raw.hidden_states = {{-1.0f, 2.5f}}; // index 1 higher -> emergency_stop wins
    laya::DecisionResponseIR ptr_resp;
    CHECK(ptr_adapter->decode(req, ptr_raw, ptr_resp, err));
    CHECK(ptr_resp.ok && !ptr_resp.abstained);
    CHECK(ptr_resp.answers["action"].best_label == "emergency_stop");
    CHECK(ptr_resp.answers["action"].probabilities["emergency_stop"] > 0.9f);

    // 2. SeqClassifierAdapter ([B, T] 2-tensor batching)
    const std::string bpe_path = "/tmp/test_seqcls_tok.json";
    {
        std::ofstream ofs(bpe_path);
        ofs << R"({"added_tokens":[{"id":0,"content":"[CLS]"},{"id":1,"content":"[SEP]"},{"id":2,"content":"[PAD]"}],
                   "model":{"type":"WordPiece","vocab":{"safe":10,"brake":11,"stop":12,"[UNK]":3}}})";
    }
    auto tok = laya::load_tokenizer_auto("wordpiece", bpe_path);
    CHECK(tok && tok->is_loaded());
    auto seq_adapter = laya::AdapterFactoryRegistry::instance().create("hf_seq_cls");
    laya::ModelManifestEntry cls_entry;
    cls_entry.id = "promptguard";
    cls_entry.labels = {"SAFE", "UNSAFE"};
    CHECK(seq_adapter->initialize(cls_entry, tok, err));
    laya::DecisionRequestIR req2 = req;
    laya::DecisionQuestion q2 = q;
    q2.key = "q2";
    q2.instructions = "brake";
    req2.questions.push_back(q2);
    CHECK(seq_adapter->encode(req2, enc, err));
    const auto* tb = std::get_if<laya::TensorBatch>(&enc);
    CHECK(tb != nullptr && tb->batch_size == 2 && tb->inputs.size() == 2);
    CHECK(tb->inputs[0].name == "input_ids" && tb->inputs[0].shape[0] == 2);
    std::remove(bpe_path.c_str());

    // 3. RemoteSystemOneAdapter (Mammoth-1 27B mock JSON codec)
    auto rem = laya::AdapterFactoryRegistry::instance().create("remote_systemone");
    laya::ModelManifestEntry rem_entry;
    rem_entry.id = "mammoth-1-27b";
    rem_entry.endpoint_url = "http://127.0.0.1:8090/v1/systemone";
    CHECK(rem->initialize(rem_entry, nullptr, err));
    CHECK(rem->encode(req, enc, err));
    laya::RawBackendOutput rem_raw;
    rem_raw.ok = true;
    rem_raw.raw_json_response = R"({"answers":{"action":{"choice":"emergency_stop","noul":true,"confidence":0.97,"expected_score":0.0}}})";
    laya::DecisionResponseIR rem_resp;
    CHECK(rem->decode(req, rem_raw, rem_resp, err));
    CHECK(rem_resp.ok && rem_resp.answers["action"].best_label == "emergency_stop");
    return true;
}

class MockSlowAndFastBackend final : public laya::IRuntimeBackend {
public:
    MockSlowAndFastBackend(int sleep_ms, float logit1) : sleep_ms_(sleep_ms), logit1_(logit1) {}
    std::string backend_id() const override { return "mock"; }
    bool initialize(const laya::ModelManifestEntry&, std::string&) override { return true; }
    bool is_ready() const noexcept override { return true; }
    bool execute(const laya::EncodedInput& input, laya::RawBackendOutput& out, std::string&) override {
        if (sleep_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
        out.ok = true;
        out.item_logits.clear();
        if (const auto* sp = std::get_if<laya::PromptLogitSpec>(&input)) {
            for (const auto& opts : sp->option_labels) {
                std::vector<float> logits(std::max<std::size_t>(2, opts.size()), -1.0f);
                logits.back() = logit1_;
                out.item_logits.push_back(std::move(logits));
            }
        } else {
            out.item_logits = {{-1.0f, logit1_}};
        }
        return true;
    }
private:
    int sleep_ms_;
    float logit1_;
};

bool test_http_server_and_microbatch_fallback() {
    laya::DecisionRuntime rt;
    laya::MicroBatchConfig cfg;
    cfg.batch_wait_ms = 2;
    cfg.max_batch_questions = 4;
    cfg.max_queue_depth = 8;
    cfg.p99_budget_us = 1000; // 1ms tight budget -> 10ms primary triggers tier swap!
    rt.configure(cfg);

    const std::string man = "/tmp/test_rt_manifest.yaml";
    {
        std::ofstream ofs(man);
        ofs << "models:\n"
            << "  - id: primary-slow\n"
            << "    aliases: [laya-latest]\n"
            << "    family_adapter: causal_logit\n"
            << "    backend: rule_fallback\n"
            << "    license: Apache-2.0\n"
            << "    fallback_chain: [primary-slow, fast-fallback]\n"
            << "  - id: fast-fallback\n"
            << "    family_adapter: causal_logit\n"
            << "    backend: rule_fallback\n"
            << "    license: Apache-2.0\n"
            << "  - id: lfm3-blocked\n"
            << "    family_adapter: causal_logit\n"
            << "    backend: rule_fallback\n"
            << "    license: LFM-Open-1.0\n";
    }
    std::string err;
    CHECK(rt.load_manifest(man, err));
    std::remove(man.c_str());

    auto a_primary = std::shared_ptr<laya::IDecisionModelAdapter>(laya::AdapterFactoryRegistry::instance().create("causal_logit").release());
    auto a_fast = std::shared_ptr<laya::IDecisionModelAdapter>(laya::AdapterFactoryRegistry::instance().create("causal_logit").release());
    laya::ModelManifestEntry dummy;
    CHECK(a_primary->initialize(dummy, nullptr, err));
    CHECK(a_fast->initialize(dummy, nullptr, err));
    rt.bind_custom_backend("primary-slow", a_primary, std::make_shared<MockSlowAndFastBackend>(8, 2.0f));
    rt.bind_custom_backend("fast-fallback", a_fast, std::make_shared<MockSlowAndFastBackend>(0, 3.0f));
    rt.start_batcher();

    laya::DecisionHttpServer srv(rt);
    CHECK(srv.start(0, "127.0.0.1"));
    const std::string base_url = "http://127.0.0.1:" + std::to_string(srv.bound_port());

    const std::string sys_req = R"({
      "model": "laya-latest",
      "state": {"telemetry": {"torque": 9.5}},
      "questions": {
        "is_safe": {"type": "noul", "instructions": "Is torque safe?"},
        "severity": {"type": "score", "instructions": "Severity 0..2", "criteria": ["low", "med", "high"]}
      }
    })";

    // Loopback real TCP socket test on /v1/systemone + 3 slow calls trigger fallback_chain swap
    for (int i = 0; i < 4; ++i) {
        const auto hresp = laya::http_post_json(base_url + "/v1/systemone", sys_req, 5000);
        CHECK(hresp.ok && hresp.status_code == 200);
        CHECK(hresp.body.find("\"is_safe\"") != std::string::npos);
        CHECK(hresp.body.find("\"severity\"") != std::string::npos);
    }
    CHECK(rt.current_tier_index() == 1); // Cascaded to fast-fallback!

    // Also verify /v1/decisions route + oversize 413 guard + deadline abstention
    const auto d_rep = srv.handle_http_request("POST", "/v1/decisions",
                                               R"({"model":"fast-fallback","input":"ping","questions":[{"key":"k","type":"noul","instructions":"Safe?"}]})");
    CHECK(d_rep.status_code == 200);
    std::string huge_body(laya::DecisionHttpServer::kMaxBodyBytes + 10, ' ');
    CHECK(srv.handle_http_request("POST", "/v1/systemone", huge_body).status_code == 413);

    laya::DecisionRequestIR dl_req;
    dl_req.model = "primary-slow";
    dl_req.state_text = "x";
    laya::DecisionQuestion dlq;
    dlq.key = "dl";
    dlq.instructions = "tight deadline?";
    dl_req.questions.push_back(dlq);
    dl_req.deadline_us = 100; // 100 us tight deadline against 8ms backend (force no tier advance on direct check)
    rt.configure({0, 4, 8, true, 1000});
    laya::DecisionRuntime dl_rt;
    dl_rt.bind_custom_backend("slow", a_primary, std::make_shared<MockSlowAndFastBackend>(5, 1.0f));
    dl_req.model = "slow";
    const auto dl_resp = dl_rt.evaluate(dl_req);
    CHECK(!dl_resp.ok && dl_resp.abstained && dl_resp.reason == "DEADLINE_EXCEEDED_ABSTAIN");

    srv.stop();
    rt.stop_batcher();
    return true;
}

int main() {
    if (!test_calibration_monotonic_and_nan_safe()) return 1;
    if (!test_scorer_fail_closed_and_explicit_test_mode()) return 1;
    if (!test_decider_threshold_gate_and_validation()) return 1;
    if (!test_laya_tokenizer_sequence_and_calibration()) return 1;
    if (!test_manifest_spdx_gate_and_autodetect()) return 1;
    if (!test_unigram_viterbi_and_expected_score()) return 1;
    if (!test_adapter_variants_pointer_head_causal_remote_seqcls()) return 1;
    if (!test_http_server_and_microbatch_fallback()) return 1;
    std::cout << "[test_ladecide] ALL PASSED (8/8)\n";
    return 0;
}
