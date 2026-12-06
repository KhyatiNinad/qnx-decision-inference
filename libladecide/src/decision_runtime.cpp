/*
 * decision_runtime.cpp - DecisionRuntime, MicroBatcher (--batch-wait-ms,
 * --max-batch-questions, --max-queue-depth, --no-batching), fallback_chain
 * cascade, QNX/POSIX deadline guard, and /v1/systemone + /v1/decisions JSON codec.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "decision_runtime.h"
#include "json_util.h"
#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <utility>

namespace laya {

std::shared_ptr<IRuntimeBackend> make_backend_by_id(const std::string& backend_id);

namespace {

std::vector<std::string> parse_json_string_array(const std::string& arr_slice) {
    std::vector<std::string> out;
    if (arr_slice.size() < 2 || arr_slice.front() != '[' || arr_slice.back() != ']') return out;
    std::size_t p = 1;
    while (p + 1 < arr_slice.size()) {
        p = detail::skip_ws(arr_slice, p);
        if (p + 1 < arr_slice.size() && arr_slice[p] == ',') { ++p; continue; }
        if (p + 1 >= arr_slice.size() || arr_slice[p] != '"') break;
        std::string v;
        if (!detail::parse_json_str(arr_slice, p, v)) break;
        out.push_back(std::move(v));
    }
    return out;
}

std::vector<float> parse_json_float_array(const std::string& arr_slice) {
    std::vector<float> out;
    if (arr_slice.size() < 2 || arr_slice.front() != '[' || arr_slice.back() != ']') return out;
    std::size_t p = 1;
    while (p + 1 < arr_slice.size()) {
        p = detail::skip_ws(arr_slice, p);
        if (p + 1 < arr_slice.size() && arr_slice[p] == ',') { ++p; continue; }
        if (p + 1 >= arr_slice.size() || arr_slice[p] == ']') break;
        double d = 0.0;
        if (!detail::parse_json_number(arr_slice, p, d)) break;
        out.push_back(static_cast<float>(d));
    }
    return out;
}

bool parse_question_object(const std::string& key, const std::string& obj, DecisionQuestion& q_out) {
    q_out = DecisionQuestion{};
    q_out.key = key;
    std::string type_s = "noul";
    (void)detail::find_json_string(obj, "type", type_s);
    if (!parse_question_type(type_s, q_out.type)) return false;

    if (!detail::find_json_string(obj, "instructions", q_out.instructions)) {
        (void)detail::find_json_string(obj, "question", q_out.instructions);
    }
    double thresh = 0.5;
    if (detail::find_json_number(obj, "threshold", thresh)) q_out.threshold = static_cast<float>(thresh);

    std::string feat_slice;
    if (detail::find_json_value_slice(obj, "features", feat_slice) && !feat_slice.empty() && feat_slice.front() == '[') {
        q_out.features = parse_json_float_array(feat_slice);
        if (type_s == "noul" && !q_out.features.empty() && q_out.instructions.empty()) {
            q_out.type = QuestionType::Tabular;
        }
    }

    std::string crit_slice;
    if (detail::find_json_value_slice(obj, "criteria", crit_slice) ||
        detail::find_json_value_slice(obj, "options", crit_slice)) {
        if (!crit_slice.empty() && crit_slice.front() == '[') {
            q_out.options = parse_json_string_array(crit_slice);
        } else if (!crit_slice.empty() && crit_slice.front() == '{') {
            std::size_t p = 1;
            const std::size_t end = crit_slice.size() - 1;
            while (p < end) {
                p = detail::skip_ws(crit_slice, p);
                if (p < end && crit_slice[p] == ',') { ++p; continue; }
                if (p >= end || crit_slice[p] != '"') break;
                std::string lbl;
                if (!detail::parse_json_str(crit_slice, p, lbl)) break;
                p = detail::skip_ws(crit_slice, p);
                if (p >= end || crit_slice[p] != ':') break;
                ++p;
                p = detail::skip_ws(crit_slice, p);
                std::string desc;
                if (p < end && crit_slice[p] == '"') (void)detail::parse_json_str(crit_slice, p, desc);
                q_out.options.push_back(lbl);
                q_out.criteria[lbl] = desc;
            }
        }
    }
    return true;
}

} // namespace

bool parse_decision_request_json(const std::string& json_body,
                                 DecisionRequestIR& req_out,
                                 std::string& err_out) {
    req_out = DecisionRequestIR{};
    const auto trimmed_s = detail::skip_ws(json_body, 0);
    if (trimmed_s >= json_body.size() || json_body[trimmed_s] != '{') {
        err_out = "INVALID_JSON_OBJECT";
        return false;
    }

    (void)detail::find_json_string(json_body, "model", req_out.model);
    if (req_out.model.empty()) req_out.model = "laya-latest";
    (void)detail::find_json_string(json_body, "id", req_out.request_id);
    (void)detail::find_json_string(json_body, "precision_tier", req_out.precision_tier);

    double dl_ms = 0.0;
    if (detail::find_json_number(json_body, "deadline_ms", dl_ms) && dl_ms > 0.0) {
        req_out.deadline_us = static_cast<std::uint64_t>(dl_ms * 1000.0);
    }
    double dl_us = 0.0;
    if (detail::find_json_number(json_body, "deadline_us", dl_us) && dl_us > 0.0) {
        req_out.deadline_us = static_cast<std::uint64_t>(dl_us);
    }

    std::string state_slice;
    if (detail::find_json_value_slice(json_body, "state", state_slice) ||
        detail::find_json_value_slice(json_body, "input", state_slice)) {
        if (!state_slice.empty() && state_slice.front() == '"') {
            std::size_t sp = 0;
            (void)detail::parse_json_str(state_slice, sp, req_out.state_text);
        } else {
            req_out.state_raw_json = state_slice;
            req_out.state_text = flatten_json_state(state_slice);
        }
    }

    std::string q_slice;
    if (!detail::find_json_value_slice(json_body, "questions", q_slice) &&
        !detail::find_json_value_slice(json_body, "tasks", q_slice)) {
        // Support top-level single tabular feature vector payload `{ "features": [...] }`
        std::string feat_top;
        if (detail::find_json_value_slice(json_body, "features", feat_top) && !feat_top.empty() && feat_top.front() == '[') {
            DecisionQuestion q;
            q.key = "risk";
            q.type = QuestionType::Tabular;
            q.features = parse_json_float_array(feat_top);
            if (!q.features.empty()) {
                req_out.questions.push_back(std::move(q));
                return true;
            }
        }
        err_out = "MISSING_QUESTIONS";
        return false;
    }

    if (!q_slice.empty() && q_slice.front() == '{') {
        std::size_t p = 1;
        const std::size_t end = q_slice.size() - 1;
        while (p < end) {
            p = detail::skip_ws(q_slice, p);
            if (p < end && q_slice[p] == ',') { ++p; continue; }
            if (p >= end || q_slice[p] != '"') break;
            std::string key;
            if (!detail::parse_json_str(q_slice, p, key)) { err_out = "BAD_QUESTION_KEY"; return false; }
            p = detail::skip_ws(q_slice, p);
            if (p >= end || q_slice[p] != ':') { err_out = "BAD_QUESTION_COLON"; return false; }
            ++p;
            p = detail::skip_ws(q_slice, p);
            if (p >= end || q_slice[p] != '{') { err_out = "QUESTION_MUST_BE_OBJECT"; return false; }
            const auto obj_end = detail::find_matching_delim(q_slice, p, '{', '}');
            if (obj_end == std::string::npos || obj_end > end) { err_out = "UNCLOSED_QUESTION"; return false; }
            DecisionQuestion q;
            if (!parse_question_object(key, q_slice.substr(p, obj_end - p + 1), q)) {
                err_out = "INVALID_QUESTION_SPEC:" + key;
                return false;
            }
            req_out.questions.push_back(std::move(q));
            p = obj_end + 1;
        }
    } else if (!q_slice.empty() && q_slice.front() == '[') {
        std::size_t p = 1;
        const std::size_t end = q_slice.size() - 1;
        std::size_t idx = 0;
        while (p < end) {
            p = detail::skip_ws(q_slice, p);
            if (p < end && q_slice[p] == ',') { ++p; continue; }
            if (p >= end || q_slice[p] != '{') break;
            const auto obj_end = detail::find_matching_delim(q_slice, p, '{', '}');
            if (obj_end == std::string::npos || obj_end > end) { err_out = "UNCLOSED_TASK"; return false; }
            const std::string obj = q_slice.substr(p, obj_end - p + 1);
            std::string k = "q" + std::to_string(idx++);
            (void)detail::find_json_string(obj, "key", k);
            DecisionQuestion q;
            if (!parse_question_object(k, obj, q)) { err_out = "INVALID_TASK:" + k; return false; }
            req_out.questions.push_back(std::move(q));
            p = obj_end + 1;
        }
    }

    if (req_out.questions.empty()) {
        err_out = "NO_VALID_QUESTIONS";
        return false;
    }
    return true;
}

std::string response_ir_to_json(const DecisionResponseIR& resp) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\"id\":\"" << detail::escape_json_str(resp.id) << "\"";
    oss << ",\"model\":\"" << detail::escape_json_str(resp.model_used) << "\"";
    oss << ",\"tier_used\":\"" << detail::escape_json_str(resp.tier_used) << "\"";
    oss << ",\"ok\":" << (resp.ok ? "true" : "false");
    oss << ",\"abstained\":" << (resp.abstained ? "true" : "false");
    oss << ",\"latency_us\":" << resp.latency_us;
    oss << ",\"reason\":\"" << detail::escape_json_str(resp.reason) << "\"";
    oss << ",\"timing_caveat\":\"QEMU timing is relative only; not hardware-grade.\"";
    oss << ",\"answers\":{";
    bool first_ans = true;
    for (const auto& kv : resp.answers) {
        if (!first_ans) oss << ",";
        first_ans = false;
        const auto& a = kv.second;
        oss << "\"" << detail::escape_json_str(kv.first) << "\":{";
        oss << "\"type\":\"" << question_type_to_string(a.type) << "\"";
        oss << ",\"choice\":\"" << detail::escape_json_str(a.best_label) << "\"";
        oss << ",\"best_index\":" << a.best_index;
        oss << ",\"noul\":" << (a.noul_result ? "true" : "false");
        oss << ",\"expected_score\":" << a.expected_score;
        oss << ",\"confidence\":" << a.confidence;
        oss << ",\"probabilities\":{";
        bool first_p = true;
        for (const auto& pk : a.probabilities) {
            if (!first_p) oss << ",";
            first_p = false;
            oss << "\"" << detail::escape_json_str(pk.first) << "\":" << pk.second;
        }
        oss << "},\"raw_logits\":[";
        for (std::size_t i = 0; i < a.raw_logits.size(); ++i) {
            if (i > 0) oss << ",";
            oss << a.raw_logits[i];
        }
        oss << "]}";
    }
    oss << "}}";
    return oss.str();
}

// ===========================================================================
// DecisionRuntime
// ===========================================================================

DecisionRuntime::DecisionRuntime() = default;
DecisionRuntime::~DecisionRuntime() { stop_batcher(); }

void DecisionRuntime::configure(const MicroBatchConfig& cfg) { cfg_ = cfg; }

bool DecisionRuntime::load_manifest(const std::string& yaml_path, std::string& err_out) {
    return registry_.load_manifest_yaml(yaml_path, err_out);
}

void DecisionRuntime::bind_custom_backend(const std::string& model_id,
                                          std::shared_ptr<IDecisionModelAdapter> adapter,
                                          std::shared_ptr<IRuntimeBackend> backend) {
    std::lock_guard<std::mutex> lk(slots_mtx_);
    auto slot = std::make_shared<LoadedModelSlot>();
    slot->entry.id = model_id;
    slot->entry.family_adapter = adapter ? adapter->family_id() : "tabular_float";
    slot->entry.backend = backend ? backend->backend_id() : "custom";
    slot->adapter = std::move(adapter);
    slot->backend = std::move(backend);
    slot->initialized = (slot->adapter && slot->backend && slot->backend->is_ready());
    slots_[model_id] = std::move(slot);
}

bool DecisionRuntime::ensure_model_ready(const std::string& model_id,
                                         std::shared_ptr<LoadedModelSlot>& slot_out,
                                         std::string& err_out) {
    ModelManifestEntry entry;
    const bool known = registry_.resolve(model_id, entry);
    const std::string resolved_id = known ? entry.id : model_id;

    {
        std::lock_guard<std::mutex> lk(slots_mtx_);
        const auto it = slots_.find(resolved_id);
        if (it != slots_.end() && it->second->initialized) {
            slot_out = it->second;
            return true;
        }
    }
    if (!known) {
        err_out = "UNKNOWN_OR_BLOCKED_MODEL:" + model_id;
        return false;
    }
    std::string lic_err;
    if (!registry_.license_policy().is_allowed(entry.license, lic_err)) {
        err_out = lic_err;
        return false;
    }

    auto adapter_u = AdapterFactoryRegistry::instance().create(entry.family_adapter);
    if (!adapter_u) {
        err_out = "UNKNOWN_ADAPTER_FAMILY:" + entry.family_adapter;
        return false;
    }
    std::shared_ptr<IDecisionModelAdapter> adapter(std::move(adapter_u));
    auto backend = make_backend_by_id(entry.backend);
    if (!backend) {
        err_out = "UNKNOWN_BACKEND:" + entry.backend;
        return false;
    }

    std::shared_ptr<ITokenizer> tok;
    if (!entry.tokenizer_path.empty() && entry.tokenizer != "runtime_native") {
        tok = load_tokenizer_auto(entry.tokenizer, entry.tokenizer_path);
        if (!tok) {
            err_out = "TOKENIZER_LOAD_FAILED:" + entry.tokenizer_path;
            return false;
        }
    }
    if (!adapter->initialize(entry, tok, err_out)) return false;
    if (!backend->initialize(entry, err_out)) return false;

    auto slot = std::make_shared<LoadedModelSlot>();
    slot->entry = entry;
    slot->adapter = std::move(adapter);
    slot->backend = std::move(backend);
    slot->initialized = true;

    std::lock_guard<std::mutex> lk(slots_mtx_);
    slots_[resolved_id] = slot;
    slot_out = std::move(slot);
    return true;
}

DecisionResponseIR DecisionRuntime::evaluate_single_with_fallback(const DecisionRequestIR& req) {
    DecisionResponseIR resp;
    resp.id = req.request_id;
    resp.ok = false;
    resp.abstained = true;

    const auto start = std::chrono::steady_clock::now();
    ModelManifestEntry primary;
    std::vector<std::string> candidates;
    if (registry_.resolve(req.model, primary)) {
        candidates.push_back(primary.id);
        for (const auto& fb : primary.fallback_chain) {
            if (std::find(candidates.begin(), candidates.end(), fb) == candidates.end()) {
                candidates.push_back(fb);
            }
        }
    } else {
        candidates.push_back(req.model);
    }

    const std::size_t start_tier = std::min(active_tier_idx_.load(), candidates.size() - 1);
    std::string last_err = "MODEL_UNAVAILABLE";
    for (std::size_t ti = start_tier; ti < candidates.size(); ++ti) {
        if (req.deadline_us > 0) {
            const auto elapsed = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count());
            if (elapsed >= req.deadline_us) {
                resp.latency_us = elapsed;
                resp.abstained = true;
                resp.ok = false;
                resp.reason = "DEADLINE_EXCEEDED_ABSTAIN";
                return resp;
            }
        }

        std::shared_ptr<LoadedModelSlot> slot;
        std::string init_err;
        if (!ensure_model_ready(candidates[ti], slot, init_err)) {
            last_err = init_err;
            continue;
        }
        EncodedInput encoded;
        if (!slot->adapter->encode(req, encoded, init_err)) {
            last_err = init_err;
            continue;
        }
        RawBackendOutput raw;
        if (!slot->backend->execute(encoded, raw, init_err)) {
            last_err = init_err;
            continue;
        }

        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count());
        if (req.deadline_us > 0 && elapsed > req.deadline_us) {
            resp.latency_us = elapsed;
            resp.abstained = true;
            resp.ok = false;
            resp.reason = "DEADLINE_EXCEEDED_ABSTAIN";
            return resp;
        }

        if (!slot->adapter->decode(req, raw, resp, init_err)) {
            last_err = init_err;
            continue;
        }
        resp.model_used = candidates[ti];
        resp.tier_used = (ti == 0) ? "PRIMARY" : ("FALLBACK_TIER_" + std::to_string(ti));
        resp.latency_us = elapsed;

        if (elapsed > cfg_.p99_budget_us) {
            if (consecutive_slow_.fetch_add(1) + 1 >= 3 && active_tier_idx_.load() + 1 < candidates.size()) {
                active_tier_idx_.store(ti + 1);
                consecutive_slow_.store(0);
            }
        } else {
            consecutive_slow_.store(0);
        }
        return resp;
    }

    resp.latency_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count());
    resp.reason = last_err;
    resp.ok = false;
    resp.abstained = true;
    return resp;
}

std::vector<DecisionResponseIR> DecisionRuntime::evaluate_batch_sync(const std::vector<DecisionRequestIR>& batch) {
    std::vector<DecisionResponseIR> out;
    out.reserve(batch.size());
    for (const auto& req : batch) {
        out.push_back(evaluate_single_with_fallback(req));
    }
    return out;
}

void DecisionRuntime::start_batcher() {
    std::lock_guard<std::mutex> lk(q_mtx_);
    if (running_ || cfg_.no_batching) return;
    stop_requested_ = false;
    running_ = true;
    worker_ = std::thread(&DecisionRuntime::batch_worker_loop, this);
}

void DecisionRuntime::stop_batcher() {
    {
        std::lock_guard<std::mutex> lk(q_mtx_);
        if (!running_) return;
        stop_requested_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(q_mtx_);
    running_ = false;
}

void DecisionRuntime::batch_worker_loop() {
    for (;;) {
        std::vector<std::shared_ptr<PendingItem>> batch;
        {
            std::unique_lock<std::mutex> lk(q_mtx_);
            q_cv_.wait(lk, [&]() { return stop_requested_ || !queue_.empty(); });
            if (stop_requested_ && queue_.empty()) break;

            if (cfg_.batch_wait_ms > 0 && queue_.size() < cfg_.max_batch_questions) {
                q_cv_.wait_for(lk, std::chrono::milliseconds(cfg_.batch_wait_ms), [&]() {
                    return stop_requested_ || queue_.size() >= cfg_.max_batch_questions;
                });
            }

            std::size_t q_count = 0;
            while (!queue_.empty() &&
                   (batch.empty() || q_count < cfg_.max_batch_questions)) {
                auto item = queue_.front();
                queue_.pop_front();
                q_count += std::max<std::size_t>(1, item->req.questions.size());
                batch.push_back(std::move(item));
            }
        }

        std::vector<DecisionRequestIR> reqs;
        reqs.reserve(batch.size());
        for (const auto& it : batch) reqs.push_back(it->req);
        const auto resps = evaluate_batch_sync(reqs);

        for (std::size_t i = 0; i < batch.size(); ++i) {
            std::lock_guard<std::mutex> ilk(batch[i]->mtx);
            batch[i]->resp = (i < resps.size()) ? resps[i] : DecisionResponseIR{};
            batch[i]->done = true;
            batch[i]->cv.notify_one();
        }
    }
}

DecisionResponseIR DecisionRuntime::evaluate(const DecisionRequestIR& req) {
    if (cfg_.no_batching || !running_) {
        return evaluate_single_with_fallback(req);
    }

    auto item = std::make_shared<PendingItem>();
    item->req = req;
    {
        std::lock_guard<std::mutex> lk(q_mtx_);
        if (queue_.size() >= cfg_.max_queue_depth) {
            rejected_count_.fetch_add(1);
            DecisionResponseIR full;
            full.id = req.request_id;
            full.ok = false;
            full.abstained = true;
            full.reason = "QUEUE_FULL";
            return full;
        }
        queue_.push_back(item);
    }
    q_cv_.notify_one();

    std::unique_lock<std::mutex> ilk(item->mtx);
    item->cv.wait(ilk, [&]() { return item->done; });
    return item->resp;
}

} // namespace laya
