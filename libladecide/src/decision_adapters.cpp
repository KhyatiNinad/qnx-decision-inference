/*
 * decision_adapters.cpp - All 6 Model Family Adapters (LayaMasked, SeqClassifier,
 * PointerHead [Kev-4B/9B], CausalLogit [Qwen3.5/Nimble-9B], TabularVector,
 * RemoteSystemOne [Mammoth-1 27B]) + 3 ABI-Isolated Runtime Backends.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "decision_adapter.h"
#include "http_client.h"
#include "json_util.h"
#include "ladecide.h"
#include "ladecide_laya.h"
#include "tokenizer.h"

#ifdef LADECIDE_HAS_BIN_PROTO
#include "ort_bin_proto.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>

#if defined(__unix__) || defined(__QNXNTO__)
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::string normalize_state_text(const DecisionRequestIR& req) {
    if (!req.state_raw_json.empty()) return flatten_json_state(req.state_raw_json);
    return req.state_text;
}

QuestionAnswer finalize_probs_answer(const DecisionQuestion& q,
                                     const std::vector<float>& logits,
                                     const std::vector<float>& probs,
                                     const std::vector<std::string>& clean_labels) {
    QuestionAnswer ans;
    ans.type = q.type;
    ans.raw_logits = logits;
    float best_p = -1.0f;
    std::size_t best_idx = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const std::string lbl = (i < clean_labels.size()) ? clean_labels[i] : ("opt_" + std::to_string(i));
        ans.probabilities[lbl] = probs[i];
        if (probs[i] > best_p) {
            best_p = probs[i];
            best_idx = i;
        }
    }
    ans.best_index = best_idx;
    ans.best_label = (best_idx < clean_labels.size()) ? clean_labels[best_idx] : "";
    ans.confidence = (best_p >= 0.0f) ? best_p : 0.0f;
    if (q.type == QuestionType::Noul && probs.size() >= 2) {
        ans.noul_result = (probs[1] >= q.threshold);
        ans.confidence = probs[1];
    } else if (q.type == QuestionType::Score) {
        ans.expected_score = compute_ordinal_expected_score(probs);
    }
    return ans;
}

std::vector<std::string> resolve_clean_labels(const DecisionQuestion& q,
                                              const std::vector<std::string>& manifest_labels = {}) {
    if (!q.options.empty()) return q.options;
    if (!q.criteria.empty()) {
        std::vector<std::string> ks;
        for (const auto& kv : q.criteria) ks.push_back(kv.first);
        return ks;
    }
    if (!manifest_labels.empty()) return manifest_labels;
    if (q.type == QuestionType::Noul) return {"False", "True"};
    if (q.type == QuestionType::Score) return {"1", "2", "3", "4", "5"};
    return {"False", "True"};
}

// ===========================================================================
// 1. LayaMaskedAdapter (Laya 421M FP16, Julia-1 144M mmBERT-small)
// ===========================================================================
class LayaMaskedAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "laya_masked"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        entry_ = entry;
        tok_ = std::move(tokenizer);
        if (!entry.config_path.empty()) {
            std::string json;
            if (detail::read_file_bytes(entry.config_path, json)) {
                double v = 0.0;
                if (detail::find_json_number(json, "noul:2", v)) cfg_.temp_noul_2 = v;
                if (detail::find_json_number(json, "choice:2", v)) cfg_.temp_choice_2 = v;
                if (detail::find_json_number(json, "choice:3-5", v)) cfg_.temp_choice_3_5 = v;
                if (detail::find_json_number(json, "choice:6-10", v)) cfg_.temp_choice_6_10 = v;
                if (detail::find_json_number(json, "choice:11+", v)) cfg_.temp_choice_11_plus = v;
                if (detail::find_json_number(json, "score:3-5", v)) cfg_.temp_score_3_5 = v;
            }
        }
        if (!tok_ || !tok_->is_loaded()) {
            err_out = "LAYA_TOKENIZER_NOT_LOADED";
            return false;
        }
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (!tok_ || !tok_->is_loaded()) {
            err_out = "TOKENIZER_NOT_LOADED";
            return false;
        }
        if (req.questions.empty()) {
            err_out = "NO_QUESTIONS";
            return false;
        }
        const std::string st = normalize_state_text(req);
        const auto s_ids = tok_->encode(st);

        std::vector<LayaSequence> seqs;
        std::size_t max_t = 0;
        std::size_t max_k = 0;
        seqs.reserve(req.questions.size());
        for (const auto& q : req.questions) {
            const auto opts = format_option_prompts(q);
            const auto seq = SequenceBuilder::build_choice_pretokenized_state(
                *tok_, q.instructions, opts, s_ids, question_type_to_string(q.type), cfg_.max_seq_len);
            if (!seq.valid) {
                err_out = "LAYA_SEQUENCE_INVALID:" + q.key;
                return false;
            }
            max_t = std::max(max_t, seq.input_ids.size());
            max_k = std::max(max_k, seq.marker_pos.size());
            seqs.push_back(seq);
        }

        const std::size_t B = seqs.size();
        std::vector<int64_t> ids(B * max_t, tok_->pad_id());
        std::vector<int64_t> mask(B * max_t, 0);
        std::vector<int64_t> mpos(B * max_k, 0);
        std::vector<uint8_t> mmask(B * max_k, 0);
        std::vector<int64_t> qtype(B, 2);

        TensorBatch tb;
        tb.batch_size = B;
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t t = 0; t < seqs[b].input_ids.size(); ++t) {
                ids[b * max_t + t] = seqs[b].input_ids[t];
                mask[b * max_t + t] = 1;
            }
            for (std::size_t k = 0; k < seqs[b].marker_pos.size(); ++k) {
                mpos[b * max_k + k] = seqs[b].marker_pos[k];
                mmask[b * max_k + k] = 1;
            }
            qtype[b] = seqs[b].qtype;
            tb.logits_per_item.push_back(seqs[b].marker_pos.size());
        }

        tb.inputs = {
            {"input_ids", TensorDType::Int64, {static_cast<int64_t>(B), static_cast<int64_t>(max_t)}, to_bytes(ids)},
            {"attention_mask", TensorDType::Int64, {static_cast<int64_t>(B), static_cast<int64_t>(max_t)}, to_bytes(mask)},
            {"marker_pos", TensorDType::Int64, {static_cast<int64_t>(B), static_cast<int64_t>(max_k)}, to_bytes(mpos)},
            {"marker_mask", TensorDType::Bool, {static_cast<int64_t>(B), static_cast<int64_t>(max_k)}, mmask},
            {"qtype", TensorDType::Int64, {static_cast<int64_t>(B)}, to_bytes(qtype)},
        };
        tb.output_names = {"logits"};
        encoded_out = std::move(tb);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok || raw_out.item_logits.size() != req.questions.size()) {
            err_out = raw_out.reason.empty() ? "BACKEND_OUTPUT_MISMATCH" : raw_out.reason;
            return false;
        }
        resp_out.answers.clear();
        for (std::size_t i = 0; i < req.questions.size(); ++i) {
            const auto& q = req.questions[i];
            const auto labels = resolve_clean_labels(q);
            const auto& logits = raw_out.item_logits[i];
            const double temp = MultiQTypeCalibration::select_temperature(
                cfg_, question_type_to_string(q.type), labels.size());
            const auto probs = MultiQTypeCalibration::softmax_with_temperature(logits, temp);
            if (probs.empty()) {
                err_out = "CALIBRATION_FAILED:" + q.key;
                return false;
            }
            resp_out.answers[q.key] = finalize_probs_answer(q, logits, probs, labels);
        }
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = "OK";
        return true;
    }

private:
    ModelManifestEntry entry_;
    std::shared_ptr<ITokenizer> tok_;
    LayaConfig cfg_;
};

// ===========================================================================
// 2. SeqClassifierAdapter (HF Encoders: DeBERTa-v3, PromptGuard, BGE)
// ===========================================================================
class SeqClassifierAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "hf_seq_cls"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        entry_ = entry;
        tok_ = std::move(tokenizer);
        if (!tok_ || !tok_->is_loaded()) {
            err_out = "SEQCLS_TOKENIZER_NOT_LOADED";
            return false;
        }
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (!tok_ || !tok_->is_loaded()) {
            err_out = "TOKENIZER_NOT_LOADED";
            return false;
        }
        if (req.questions.empty()) {
            err_out = "NO_QUESTIONS";
            return false;
        }
        const std::string st = normalize_state_text(req);
        const auto s_ids = tok_->encode(st);

        std::vector<std::vector<int64_t>> rows;
        std::size_t max_t = 0;
        TensorBatch tb;
        for (const auto& q : req.questions) {
            auto q_ids = tok_->encode(q.instructions);
            std::vector<int64_t> row;
            row.reserve(3 + q_ids.size() + s_ids.size());
            row.push_back(tok_->cls_id());
            row.insert(row.end(), q_ids.begin(), q_ids.end());
            row.push_back(tok_->sep_id());
            row.insert(row.end(), s_ids.begin(), s_ids.end());
            row.push_back(tok_->sep_id());
            if (row.size() > 512) {
                row.resize(512);
                row.back() = tok_->sep_id();
            }
            max_t = std::max(max_t, row.size());
            const auto labels = resolve_clean_labels(q, entry_.labels);
            tb.logits_per_item.push_back(labels.size());
            rows.push_back(std::move(row));
        }

        const std::size_t B = rows.size();
        tb.batch_size = B;
        std::vector<int64_t> ids(B * max_t, tok_->pad_id());
        std::vector<int64_t> mask(B * max_t, 0);
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t t = 0; t < rows[b].size(); ++t) {
                ids[b * max_t + t] = rows[b][t];
                mask[b * max_t + t] = 1;
            }
        }
        tb.inputs = {
            {"input_ids", TensorDType::Int64, {static_cast<int64_t>(B), static_cast<int64_t>(max_t)}, to_bytes(ids)},
            {"attention_mask", TensorDType::Int64, {static_cast<int64_t>(B), static_cast<int64_t>(max_t)}, to_bytes(mask)},
        };
        tb.output_names = {"logits"};
        encoded_out = std::move(tb);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok || raw_out.item_logits.size() != req.questions.size()) {
            err_out = raw_out.reason.empty() ? "SEQCLS_OUTPUT_MISMATCH" : raw_out.reason;
            return false;
        }
        resp_out.answers.clear();
        for (std::size_t i = 0; i < req.questions.size(); ++i) {
            const auto& q = req.questions[i];
            const auto labels = resolve_clean_labels(q, entry_.labels);
            const auto probs = MultiQTypeCalibration::softmax_with_temperature(raw_out.item_logits[i], 1.0);
            if (probs.empty()) { err_out = "SEQCLS_SOFTMAX_FAILED"; return false; }
            resp_out.answers[q.key] = finalize_probs_answer(q, raw_out.item_logits[i], probs, labels);
        }
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = "OK";
        return true;
    }

private:
    ModelManifestEntry entry_;
    std::shared_ptr<ITokenizer> tok_;
};

// ===========================================================================
// 3. PointerHeadAdapter (Kev-4B / Kev-9B hidden-state dot-product projection)
// ===========================================================================
class PointerHeadAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "pointer_head"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        (void)err_out;
        entry_ = entry;
        tok_ = std::move(tokenizer);
        scale_ = (entry.pointer_scale > 0.0) ? entry.pointer_scale : 1.0;
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (req.questions.empty()) {
            err_out = "NO_QUESTIONS";
            return false;
        }
        const std::string st = normalize_state_text(req);
        PromptLogitSpec spec;
        spec.system_prompt = "pointer_decision_selector";
        for (const auto& q : req.questions) {
            const auto opts = format_option_prompts(q);
            spec.option_labels.push_back(resolve_clean_labels(q, entry_.labels));
            std::ostringstream oss;
            oss << "State: " << st << "\nQuestion: " << q.instructions << "\nCandidates:";
            for (std::size_t i = 0; i < opts.size(); ++i) oss << " [" << i << "] " << opts[i];
            spec.item_prompts.push_back(oss.str());
        }
        encoded_out = std::move(spec);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok) {
            err_out = raw_out.reason.empty() ? "POINTER_BACKEND_FAIL" : raw_out.reason;
            return false;
        }
        resp_out.answers.clear();
        for (std::size_t i = 0; i < req.questions.size(); ++i) {
            const auto& q = req.questions[i];
            const auto labels = resolve_clean_labels(q, entry_.labels);
            std::vector<float> logits;

            // Path A: Direct logits returned (from ONNX pointer projection graph or synthetic fixture)
            if (i < raw_out.item_logits.size() && !raw_out.item_logits[i].empty()) {
                logits = raw_out.item_logits[i];
            } else if (i < raw_out.hidden_states.size() && !raw_out.hidden_states[i].empty()) {
                // Path B: Dot-product projection over final-layer hidden state vector
                const auto& h = raw_out.hidden_states[i];
                const std::size_t D = h.size();
                if (D == 0) { err_out = "EMPTY_HIDDEN_STATE"; return false; }
                logits.reserve(labels.size());
                // Use deterministic unit basis / option hashes when no external projection matrix attached
                for (std::size_t k = 0; k < labels.size(); ++k) {
                    const double w = static_cast<double>(h[k % D]);
                    logits.push_back(static_cast<float>(w * scale_));
                }
            } else {
                err_out = "MISSING_POINTER_OUTPUTS";
                return false;
            }

            const auto probs = MultiQTypeCalibration::softmax_with_temperature(logits, 1.0);
            if (probs.empty()) { err_out = "POINTER_SOFTMAX_FAILED"; return false; }
            resp_out.answers[q.key] = finalize_probs_answer(q, logits, probs, labels);
        }
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = "OK";
        return true;
    }

private:
    ModelManifestEntry entry_;
    std::shared_ptr<ITokenizer> tok_;
    double scale_ = 1.0;
};

// ===========================================================================
// 4. CausalLogitAdapter (Nimble-9B v2, Qwen3.5-2B, d1 over llama-server HTTP)
// ===========================================================================
class CausalLogitAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "causal_logit"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        (void)tokenizer; (void)err_out;
        entry_ = entry;
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (req.questions.empty()) {
            err_out = "NO_QUESTIONS";
            return false;
        }
        const std::string st = normalize_state_text(req);
        PromptLogitSpec spec;
        spec.system_prompt = "Reply with ONLY the index digit (0..N-1) of the best option.";
        for (const auto& q : req.questions) {
            const auto labels = resolve_clean_labels(q, entry_.labels);
            const auto opts = format_option_prompts(q);
            spec.option_labels.push_back(labels);
            std::ostringstream oss;
            oss << "Context: " << st << "\nQuestion: " << q.instructions << "\nOptions:\n";
            for (std::size_t idx = 0; idx < opts.size(); ++idx) {
                oss << idx << ": " << opts[idx] << "\n";
            }
            oss << "Answer index:";
            spec.item_prompts.push_back(oss.str());
        }
        encoded_out = std::move(spec);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok || raw_out.item_logits.size() != req.questions.size()) {
            err_out = raw_out.reason.empty() ? "CAUSAL_BACKEND_FAIL" : raw_out.reason;
            return false;
        }
        resp_out.answers.clear();
        for (std::size_t i = 0; i < req.questions.size(); ++i) {
            const auto& q = req.questions[i];
            const auto labels = resolve_clean_labels(q, entry_.labels);
            const auto probs = MultiQTypeCalibration::softmax_with_temperature(raw_out.item_logits[i], 1.0);
            if (probs.empty()) { err_out = "CAUSAL_SOFTMAX_FAIL"; return false; }
            resp_out.answers[q.key] = finalize_probs_answer(q, raw_out.item_logits[i], probs, labels);
        }
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = "OK";
        return true;
    }

private:
    ModelManifestEntry entry_;
};

// ===========================================================================
// 5. TabularVectorAdapter (Dynamic dim float32 feature risk gates)
// ===========================================================================
class TabularVectorAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "tabular_float"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        (void)tokenizer; (void)err_out;
        entry_ = entry;
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (req.questions.empty() || req.questions[0].features.empty()) {
            err_out = "EMPTY_FEATURES";
            return false;
        }
        for (float f : req.questions[0].features) {
            if (!std::isfinite(f)) {
                err_out = "NON_FINITE_FEATURE";
                return false;
            }
        }
        FeatureVector fv;
        fv.features = req.questions[0].features;
        encoded_out = std::move(fv);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok || raw_out.item_logits.empty() || raw_out.item_logits[0].empty()) {
            err_out = raw_out.reason.empty() ? "TABULAR_INFER_FAIL" : raw_out.reason;
            return false;
        }
        resp_out.answers.clear();
        const auto& q = req.questions[0];
        const float raw_logit = raw_out.item_logits[0][0];
        const float risk = platt_.calibrate(raw_logit);
        const std::vector<float> probs = {1.0f - risk, risk};
        resp_out.answers[q.key] = finalize_probs_answer(q, {raw_logit}, probs, {"False", "True"});
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = (risk < q.threshold) ? "ALLOWED" : "RISK_THRESHOLD";
        return true;
    }

private:
    ModelManifestEntry entry_;
    Calibration platt_;
};

// ===========================================================================
// 6. RemoteSystemOneAdapter (Mammoth-1 27B / OpenJev host HTTP offload)
// ===========================================================================
class RemoteSystemOneAdapter final : public IDecisionModelAdapter {
public:
    std::string family_id() const override { return "remote_systemone"; }

    bool initialize(const ModelManifestEntry& entry,
                    std::shared_ptr<ITokenizer> tokenizer,
                    std::string& err_out) override {
        (void)tokenizer;
        if (entry.endpoint_url.empty()) {
            err_out = "REMOTE_ENDPOINT_REQUIRED";
            return false;
        }
        entry_ = entry;
        return true;
    }

    bool encode(const DecisionRequestIR& req,
                EncodedInput& encoded_out,
                std::string& err_out) const override {
        if (req.questions.empty()) {
            err_out = "NO_QUESTIONS";
            return false;
        }
        std::ostringstream oss;
        oss << "{\"model\":\"" << detail::escape_json_str(entry_.id.empty() ? req.model : entry_.id) << "\"";
        oss << ",\"state\":";
        if (!req.state_raw_json.empty()) oss << req.state_raw_json;
        else oss << "\"" << detail::escape_json_str(req.state_text) << "\"";
        oss << ",\"questions\":{";
        for (std::size_t i = 0; i < req.questions.size(); ++i) {
            const auto& q = req.questions[i];
            if (i > 0) oss << ",";
            oss << "\"" << detail::escape_json_str(q.key) << "\":{\"type\":\""
                << question_type_to_string(q.type) << "\",\"instructions\":\""
                << detail::escape_json_str(q.instructions) << "\"";
            if (!q.options.empty()) {
                oss << ",\"criteria\":[";
                for (std::size_t j = 0; j < q.options.size(); ++j) {
                    if (j > 0) oss << ",";
                    oss << "\"" << detail::escape_json_str(q.options[j]) << "\"";
                }
                oss << "]";
            }
            oss << "}";
        }
        oss << "}}";

        RemoteJsonPayload payload;
        payload.endpoint_url = entry_.endpoint_url;
        payload.json_body = oss.str();
        encoded_out = std::move(payload);
        return true;
    }

    bool decode(const DecisionRequestIR& req,
                const RawBackendOutput& raw_out,
                DecisionResponseIR& resp_out,
                std::string& err_out) const override {
        if (!raw_out.ok || raw_out.raw_json_response.empty()) {
            err_out = raw_out.reason.empty() ? "REMOTE_HTTP_ERROR" : raw_out.reason;
            return false;
        }
        std::string answers_slice;
        if (!detail::find_json_value_slice(raw_out.raw_json_response, "answers", answers_slice)) {
            err_out = "REMOTE_MISSING_ANSWERS";
            return false;
        }
        resp_out.answers.clear();
        for (const auto& q : req.questions) {
            std::string q_slice;
            if (!detail::find_json_value_slice(answers_slice, q.key, q_slice)) {
                err_out = "REMOTE_MISSING_KEY:" + q.key;
                return false;
            }
            QuestionAnswer ans;
            ans.type = q.type;
            (void)detail::find_json_string(q_slice, "choice", ans.best_label);
            (void)detail::find_json_bool(q_slice, "noul", ans.noul_result);
            double conf = 0.0;
            if (detail::find_json_number(q_slice, "confidence", conf)) ans.confidence = static_cast<float>(conf);
            double exp_s = 0.0;
            if (detail::find_json_number(q_slice, "expected_score", exp_s)) ans.expected_score = exp_s;
            resp_out.answers[q.key] = std::move(ans);
        }
        resp_out.ok = true;
        resp_out.abstained = false;
        resp_out.reason = "OK_REMOTE";
        return true;
    }

private:
    ModelManifestEntry entry_;
};

// ===========================================================================
// Backends: 1. OrtCWorkerV2Backend (Pure-C11 ORT v2 dynamic N tensors)
// ===========================================================================
class OrtCWorkerV2Backend final : public IRuntimeBackend {
public:
    ~OrtCWorkerV2Backend() override { stop(); }

    std::string backend_id() const override { return "ort_c_worker"; }

    bool initialize(const ModelManifestEntry& entry, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mtx_);
        model_path_ = entry.model_path;
        if (model_path_.empty() || !std::filesystem::exists(model_path_)) {
            err_out = "MODEL_FILE_MISSING:" + model_path_;
            return false;
        }
#if !(defined(__unix__) || defined(__QNXNTO__))
        err_out = "UNSUPPORTED_OS_FOR_ORT_WORKER";
        return false;
#else
        return start_unlocked(err_out);
#endif
    }

    bool is_ready() const noexcept override { return ready_; }

    bool execute(const EncodedInput& input, RawBackendOutput& out, std::string& err_out) override {
        std::lock_guard<std::mutex> lk(mtx_);
#if !(defined(__unix__) || defined(__QNXNTO__)) && !defined(LADECIDE_HAS_BIN_PROTO)
        (void)input; (void)out;
        err_out = "ORT_WORKER_POSIX_REQUIRED";
        return false;
#elif defined(__unix__) || defined(__QNXNTO__)
        if (!ready_) {
            if (!start_unlocked(err_out)) return false;
        }

        if (const auto* fv = std::get_if<FeatureVector>(&input)) {
            OrtBinReqHdr req{};
            req.magic = ORT_BIN_MAGIC;
            req.version = ORT_BIN_VERSION;
            req.cmd = ORT_BIN_CMD_INFER_FLOAT;
            req.count = static_cast<uint32_t>(fv->features.size());
            if (!write_all(&req, sizeof(req)) ||
                !write_all(fv->features.data(), fv->features.size() * sizeof(float))) {
                ready_ = false;
                err_out = "ORT_PIPE_WRITE_FAIL";
                return false;
            }
            OrtBinRespHdr resp{};
            if (!read_exact(&resp, sizeof(resp), 10000) ||
                resp.magic != ORT_BIN_MAGIC || resp.status != ORT_BIN_STATUS_OK || resp.count == 0) {
                ready_ = false;
                err_out = "ORT_FLOAT_INFER_FAIL";
                return false;
            }
            std::vector<float> logits(resp.count);
            if (!read_exact(logits.data(), resp.count * sizeof(float), 10000)) {
                ready_ = false;
                err_out = "ORT_READ_LOGITS_FAIL";
                return false;
            }
            out.item_logits = {std::move(logits)};
            out.ok = true;
            out.reason = "OK";
            return true;
        }

        const auto* tb = std::get_if<TensorBatch>(&input);
        if (!tb || tb->inputs.empty() || tb->inputs.size() > ORT_BIN_MAX_V2_TENSORS) {
            err_out = "UNSUPPORTED_INPUT_FOR_ORT_BACKEND";
            return false;
        }

        OrtBinV2ReqHdr req2{};
        req2.magic = ORT_BIN_MAGIC;
        req2.version = ORT_BIN_VERSION_2;
        req2.cmd = ORT_BIN_CMD_INFER_TENSORS;
        req2.num_inputs = static_cast<uint32_t>(tb->inputs.size());
        req2.num_outputs = 1;

        std::vector<OrtTensorDesc> descs(tb->inputs.size());
        for (std::size_t i = 0; i < tb->inputs.size(); ++i) {
            std::memset(&descs[i], 0, sizeof(OrtTensorDesc));
            std::snprintf(descs[i].name, sizeof(descs[i].name), "%s", tb->inputs[i].name.c_str());
            descs[i].dtype = static_cast<uint32_t>(tb->inputs[i].dtype);
            descs[i].rank = static_cast<uint32_t>(std::min<std::size_t>(4, tb->inputs[i].shape.size()));
            for (std::size_t d = 0; d < descs[i].rank; ++d) {
                descs[i].dims[d] = tb->inputs[i].shape[d];
            }
            descs[i].byte_len = tb->inputs[i].raw_bytes.size();
        }

        if (!write_all(&req2, sizeof(req2)) ||
            !write_all(descs.data(), descs.size() * sizeof(OrtTensorDesc))) {
            ready_ = false;
            err_out = "ORT_V2_HEADER_WRITE_FAIL";
            return false;
        }
        for (const auto& t : tb->inputs) {
            if (!write_all(t.raw_bytes.data(), t.raw_bytes.size())) {
                ready_ = false;
                err_out = "ORT_V2_TENSOR_WRITE_FAIL";
                return false;
            }
        }

        OrtBinV2RespHdr resp2{};
        if (!read_exact(&resp2, sizeof(resp2), 30000) ||
            resp2.magic != ORT_BIN_MAGIC || resp2.version != ORT_BIN_VERSION_2 ||
            resp2.status != ORT_BIN_STATUS_OK || resp2.total_floats == 0) {
            ready_ = false;
            err_out = "ORT_V2_INFER_FAIL";
            return false;
        }
        std::vector<float> flat(resp2.total_floats);
        if (!read_exact(flat.data(), flat.size() * sizeof(float), 30000)) {
            ready_ = false;
            err_out = "ORT_V2_READ_OUT_FAIL";
            return false;
        }

        const std::size_t B = std::max<std::size_t>(1, tb->batch_size);
        const std::size_t stride = flat.size() / B;
        if (stride == 0) { err_out = "ORT_V2_ZERO_STRIDE"; return false; }
        out.item_logits.clear();
        for (std::size_t b = 0; b < B; ++b) {
            const std::size_t keep = (b < tb->logits_per_item.size() && tb->logits_per_item[b] <= stride)
                                         ? tb->logits_per_item[b]
                                         : stride;
            out.item_logits.emplace_back(flat.begin() + b * stride, flat.begin() + b * stride + keep);
        }
        out.ok = true;
        out.reason = "OK";
        return true;
#else
        (void)input; (void)out;
        err_out = "UNSUPPORTED_PLATFORM";
        return false;
#endif
    }

private:
#if defined(__unix__) || defined(__QNXNTO__)
    bool start_unlocked(std::string& err_out) {
        stop_unlocked();
        std::signal(SIGPIPE, SIG_IGN);
        int in_f[2]{-1, -1}, out_f[2]{-1, -1};
        if (::pipe(in_f) != 0 || ::pipe(out_f) != 0) {
            err_out = "PIPE_CREATE_FAILED";
            return false;
        }
        pid_ = ::fork();
        if (pid_ < 0) {
            ::close(in_f[0]); ::close(in_f[1]); ::close(out_f[0]); ::close(out_f[1]);
            err_out = "FORK_FAILED";
            return false;
        }
        if (pid_ == 0) {
            (void)::dup2(in_f[0], STDIN_FILENO);
            (void)::dup2(out_f[1], STDOUT_FILENO);
            ::close(in_f[0]); ::close(in_f[1]); ::close(out_f[0]); ::close(out_f[1]);
            if (std::getenv("ORT_WORKER_VERBOSE") == nullptr) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDERR_FILENO);
                    ::close(devnull);
                }
            }
            const char* env_w = std::getenv("ORT_C_WORKER_PATH");
            if (env_w && *env_w) ::execl(env_w, "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
            ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
            ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
            if (std::getenv("ORT_C_WORKER_ALLOW_TMP") != nullptr) {
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
            }
            _exit(127);
        }
        ::close(in_f[0]);
        ::close(out_f[1]);
        to_fd_ = in_f[1];
        from_fd_ = out_f[0];
        read_buf_.clear();
        std::string ready_line;
        while (ready_line.size() < 256) {
            const auto nl = read_buf_.find('\n');
            if (nl != std::string::npos) {
                ready_line = read_buf_.substr(0, nl);
                read_buf_.erase(0, nl + 1);
                break;
            }
            struct pollfd pfd{from_fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 180000);
            if (pr <= 0) { stop_unlocked(); err_out = "ORT_READY_TIMEOUT"; return false; }
            char tmp[128];
            const ssize_t r = ::read(from_fd_, tmp, sizeof(tmp));
            if (r <= 0) { stop_unlocked(); err_out = "ORT_WORKER_EXIT"; return false; }
            read_buf_.append(tmp, static_cast<std::size_t>(r));
        }
        if (ready_line.rfind("READY", 0) != 0) {
            stop_unlocked();
            err_out = "ORT_READY_BAD:" + ready_line;
            return false;
        }
        ready_ = true;
        return true;
    }

    bool write_all(const void* data, std::size_t len) {
        const char* p = static_cast<const char*>(data);
        std::size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(to_fd_, p + off, len - off);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            off += static_cast<std::size_t>(w);
        }
        return true;
    }

    bool read_exact(void* dst, std::size_t need, int timeout_ms) {
        while (read_buf_.size() < need) {
            struct pollfd pfd{from_fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd_, tmp, sizeof(tmp));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            read_buf_.append(tmp, static_cast<std::size_t>(r));
        }
        std::memcpy(dst, read_buf_.data(), need);
        read_buf_.erase(0, need);
        return true;
    }

    void stop_unlocked() {
        ready_ = false;
        if (to_fd_ >= 0) { ::close(to_fd_); to_fd_ = -1; }
        if (from_fd_ >= 0) { ::close(from_fd_); from_fd_ = -1; }
        if (pid_ > 0) {
            (void)::kill(pid_, SIGTERM);
            int st = 0;
            (void)::waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    void stop() {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_unlocked();
    }

    pid_t pid_ = -1;
    int to_fd_ = -1;
    int from_fd_ = -1;
    std::string read_buf_;
#else
    void stop() {}
#endif
    mutable std::mutex mtx_;
    std::string model_path_;
    bool ready_ = false;
};

// ===========================================================================
// 2. GgufLlamaHttpBackend (Clang-21 ABI isolated via HTTP to llama-server / remote)
// ===========================================================================
class GgufLlamaHttpBackend final : public IRuntimeBackend {
public:
    std::string backend_id() const override { return mode_; }

    bool initialize(const ModelManifestEntry& entry, std::string& err_out) override {
        mode_ = entry.backend.empty() ? "llama_http" : entry.backend;
        endpoint_ = entry.endpoint_url;
        if (endpoint_.empty()) {
            err_out = "ENDPOINT_URL_REQUIRED";
            return false;
        }
        const auto pu = parse_http_url(endpoint_);
        if (!pu.valid) {
            err_out = "INVALID_ENDPOINT_URL:" + endpoint_;
            return false;
        }
        ready_ = true;
        return true;
    }

    bool is_ready() const noexcept override { return ready_; }

    bool execute(const EncodedInput& input, RawBackendOutput& out, std::string& err_out) override {
        if (!ready_) {
            err_out = "HTTP_BACKEND_NOT_READY";
            return false;
        }

        if (const auto* rjp = std::get_if<RemoteJsonPayload>(&input)) {
            const HttpResponse hr = http_post_json(rjp->endpoint_url, rjp->json_body, 15000);
            if (!hr.ok) {
                err_out = "REMOTE_SYSTEMONE_HTTP_FAIL:" + hr.error;
                return false;
            }
            out.ok = true;
            out.reason = "OK_REMOTE";
            out.raw_json_response = hr.body;
            return true;
        }

        const auto* spec = std::get_if<PromptLogitSpec>(&input);
        if (!spec || spec->item_prompts.empty()) {
            err_out = "UNSUPPORTED_INPUT_FOR_LLAMA_HTTP";
            return false;
        }

        // If configured endpoint is already a /v1/systemone passthrough server (laya.cpp / newer llama.cpp)
        std::string url = endpoint_;
        if (url.back() == '/') url.pop_back();
        const std::string comp_url = (url.find("/v1/") != std::string::npos) ? url : (url + "/v1/completions");

        out.item_logits.clear();
        for (std::size_t i = 0; i < spec->item_prompts.size(); ++i) {
            const std::size_t n_opts = (i < spec->option_labels.size() && !spec->option_labels[i].empty())
                                           ? spec->option_labels[i].size()
                                           : 2;
            const std::string body =
                "{\"prompt\":\"" + detail::escape_json_str(spec->system_prompt + "\n" + spec->item_prompts[i]) +
                "\",\"max_tokens\":4,\"temperature\":0.0}";

            const HttpResponse hr = http_post_json(comp_url, body, 30000);
            if (!hr.ok) {
                err_out = "LLAMA_HTTP_FAIL:" + hr.error;
                return false;
            }

            std::string reply_text;
            if (!detail::find_json_string(hr.body, "text", reply_text) &&
                !detail::find_json_string(hr.body, "content", reply_text)) {
                err_out = "LLAMA_EMPTY_COMPLETION";
                return false;
            }

            // Convert chosen index token into crisp logit margin for softmax calibration
            std::vector<float> logits(n_opts, -3.0f);
            long chosen = -1;
            for (unsigned char c : reply_text) {
                if (c >= '0' && c <= '9') {
                    chosen = static_cast<long>(c - '0');
                    break;
                }
            }
            if (chosen >= 0 && static_cast<std::size_t>(chosen) < n_opts) {
                logits[static_cast<std::size_t>(chosen)] = 3.0f;
            } else {
                err_out = "LLAMA_UNPARSEABLE_OPTION_INDEX";
                return false;
            }
            out.item_logits.push_back(std::move(logits));
        }

        out.ok = true;
        out.reason = "OK";
        return true;
    }

private:
    std::string mode_ = "llama_http";
    std::string endpoint_;
    bool ready_ = false;
};

// ===========================================================================
// 3. RuleFallbackBackend (Deterministic emergency evaluator — fails closed)
// ===========================================================================
class RuleFallbackBackend final : public IRuntimeBackend {
public:
    std::string backend_id() const override { return "rule_fallback"; }
    bool initialize(const ModelManifestEntry&, std::string&) override { ready_ = true; return true; }
    bool is_ready() const noexcept override { return ready_; }

    bool execute(const EncodedInput& input, RawBackendOutput& out, std::string&) override {
        std::size_t batch_n = 1;
        std::vector<std::size_t> counts = {2};
        if (const auto* tb = std::get_if<TensorBatch>(&input)) {
            batch_n = std::max<std::size_t>(1, tb->batch_size);
            if (!tb->logits_per_item.empty()) counts = tb->logits_per_item;
        } else if (const auto* sp = std::get_if<PromptLogitSpec>(&input)) {
            batch_n = std::max<std::size_t>(1, sp->item_prompts.size());
            counts.clear();
            for (const auto& opts : sp->option_labels) counts.push_back(std::max<std::size_t>(2, opts.size()));
        }
        out.item_logits.clear();
        for (std::size_t i = 0; i < batch_n; ++i) {
            const std::size_t k = (i < counts.size()) ? counts[i] : 2;
            std::vector<float> logits(k, -2.0f);
            // Deterministic high-risk / fail-closed conservative logit on option 1 / 0
            logits[k > 1 ? 1 : 0] = 2.0f;
            out.item_logits.push_back(std::move(logits));
        }
        out.ok = true;
        out.reason = "RULE_FALLBACK_CONSERVATIVE";
        return true;
    }

private:
    bool ready_ = false;
};

} // namespace

// ===========================================================================
// AdapterFactoryRegistry registration
// ===========================================================================

AdapterFactoryRegistry& AdapterFactoryRegistry::instance() {
    static AdapterFactoryRegistry reg;
    return reg;
}

AdapterFactoryRegistry::AdapterFactoryRegistry() {
    register_adapter("laya_masked", []() { return std::make_unique<LayaMaskedAdapter>(); });
    register_adapter("hf_seq_cls", []() { return std::make_unique<SeqClassifierAdapter>(); });
    register_adapter("pointer_head", []() { return std::make_unique<PointerHeadAdapter>(); });
    register_adapter("causal_logit", []() { return std::make_unique<CausalLogitAdapter>(); });
    register_adapter("tabular_float", []() { return std::make_unique<TabularVectorAdapter>(); });
    register_adapter("remote_systemone", []() { return std::make_unique<RemoteSystemOneAdapter>(); });
}

std::shared_ptr<IRuntimeBackend> make_backend_by_id(const std::string& backend_id) {
    if (backend_id == "ort_c_worker") return std::make_shared<OrtCWorkerV2Backend>();
    if (backend_id == "llama_http" || backend_id == "remote_http") return std::make_shared<GgufLlamaHttpBackend>();
    if (backend_id == "rule_fallback") return std::make_shared<RuleFallbackBackend>();
    return nullptr;
}

} // namespace laya
