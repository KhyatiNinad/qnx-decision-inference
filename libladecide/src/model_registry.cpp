/*
 * model_registry.cpp - ModelAutoDetector, decision_manifest.yaml loader,
 * SPDX licence policy gate, AdapterFactoryRegistry, and Decision IR helpers.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "decision_adapter.h"
#include "json_util.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <utility>

namespace laya {

std::string question_type_to_string(QuestionType t) {
    switch (t) {
        case QuestionType::Noul: return "noul";
        case QuestionType::Choice: return "choice";
        case QuestionType::Score: return "score";
        case QuestionType::Classify: return "classify";
        case QuestionType::Tabular: return "tabular";
    }
    return "noul";
}

bool parse_question_type(const std::string& s, QuestionType& out) {
    if (s == "noul") { out = QuestionType::Noul; return true; }
    if (s == "choice") { out = QuestionType::Choice; return true; }
    if (s == "score") { out = QuestionType::Score; return true; }
    if (s == "classify") { out = QuestionType::Classify; return true; }
    if (s == "tabular") { out = QuestionType::Tabular; return true; }
    return false;
}

double compute_ordinal_expected_score(const std::vector<float>& probs, double base_value) {
    if (probs.empty()) return 0.0;
    double exp_val = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double p = static_cast<double>(probs[i]);
        if (!std::isfinite(p)) return 0.0;
        exp_val += (base_value + static_cast<double>(i)) * p;
    }
    return exp_val;
}

namespace {

std::string trim_copy(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string unquote_yaml(const std::string& raw) {
    std::string s = trim_copy(raw);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string strip_yaml_comment(const std::string& line) {
    bool in_sq = false;
    bool in_dq = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\'' && !in_dq) in_sq = !in_sq;
        else if (c == '"' && !in_sq) in_dq = !in_dq;
        else if (c == '#' && !in_sq && !in_dq) return line.substr(0, i);
    }
    return line;
}

std::vector<std::string> parse_inline_yaml_list(const std::string& raw) {
    std::vector<std::string> items;
    std::string s = trim_copy(raw);
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') return items;
    s = s.substr(1, s.size() - 2);
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        const std::string v = unquote_yaml(part);
        if (!v.empty()) items.push_back(v);
    }
    return items;
}

void flatten_json_value(const std::string& s, std::size_t& pos, const std::string& prefix, std::vector<std::string>& out) {
    pos = detail::skip_ws(s, pos);
    if (pos >= s.size()) return;
    const char ch = s[pos];
    if (ch == '{') {
        const std::size_t close = detail::find_matching_delim(s, pos, '{', '}');
        if (close == std::string::npos) return;
        std::size_t p = pos + 1;
        while (p < close) {
            p = detail::skip_ws(s, p);
            if (p < close && s[p] == ',') { ++p; continue; }
            if (p >= close || s[p] != '"') break;
            std::string key;
            if (!detail::parse_json_str(s, p, key)) break;
            p = detail::skip_ws(s, p);
            if (p >= close || s[p] != ':') break;
            ++p;
            const std::string child_prefix = prefix.empty() ? key : (prefix + "." + key);
            flatten_json_value(s, p, child_prefix, out);
        }
        pos = close + 1;
        return;
    }
    if (ch == '[') {
        const std::size_t close = detail::find_matching_delim(s, pos, '[', ']');
        if (close == std::string::npos) return;
        std::size_t p = pos + 1;
        std::size_t idx = 0;
        while (p < close) {
            p = detail::skip_ws(s, p);
            if (p < close && s[p] == ',') { ++p; continue; }
            if (p >= close) break;
            const std::string child_prefix = prefix + "[" + std::to_string(idx++) + "]";
            flatten_json_value(s, p, child_prefix, out);
        }
        pos = close + 1;
        return;
    }
    if (ch == '"') {
        std::string val;
        if (detail::parse_json_str(s, pos, val)) {
            out.push_back(prefix.empty() ? val : (prefix + ": " + val));
        }
        return;
    }
    std::size_t end = pos;
    while (end < s.size() && s[end] != ',' && s[end] != '}' && s[end] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[end]))) {
        ++end;
    }
    const std::string scalar = s.substr(pos, end - pos);
    if (!scalar.empty()) {
        out.push_back(prefix.empty() ? scalar : (prefix + ": " + scalar));
    }
    pos = end;
}

} // namespace

std::string flatten_json_state(const std::string& json_or_text) {
    const std::string trimmed = trim_copy(json_or_text);
    if (trimmed.empty()) return "";
    if (trimmed.front() != '{' && trimmed.front() != '[') {
        return trimmed;
    }
    std::vector<std::string> lines;
    std::size_t pos = 0;
    flatten_json_value(trimmed, pos, "", lines);
    if (lines.empty()) return trimmed;
    std::string joined;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) joined += "; ";
        joined += lines[i];
    }
    return joined;
}

std::vector<std::string> format_option_prompts(const DecisionQuestion& q) {
    std::vector<std::string> opts = q.options;
    if (opts.empty()) {
        if (q.type == QuestionType::Noul) {
            opts = {"False", "True"};
        } else if (!q.criteria.empty()) {
            for (const auto& kv : q.criteria) opts.push_back(kv.first);
        } else if (q.type == QuestionType::Score) {
            opts = {"1", "2", "3", "4", "5"};
        }
    }
    if (q.criteria.empty()) return opts;
    for (auto& label : opts) {
        const auto it = q.criteria.find(label);
        if (it != q.criteria.end() && !it->second.empty()) {
            label = label + " (" + it->second + ")";
        }
    }
    return opts;
}

bool LicensePolicy::is_allowed(const std::string& spdx_tag, std::string& reason_out) const {
    if (spdx_tag.empty()) {
        reason_out = "EMPTY_SPDX_LICENSE";
        return allow_restricted_licenses;
    }
    std::string lower = spdx_tag;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("lfm") != std::string::npos ||
        lower.find("non-commercial") != std::string::npos ||
        lower.find("proprietary") != std::string::npos) {
        if (!allow_restricted_licenses) {
            reason_out = "RESTRICTED_LICENSE_BLOCKED:" + spdx_tag;
            return false;
        }
        reason_out = "RESTRICTED_LICENSE_OPT_IN";
        return true;
    }
    for (const auto& ok : allowed_spdx) {
        std::string ok_low = ok;
        std::transform(ok_low.begin(), ok_low.end(), ok_low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == ok_low) {
            reason_out = "OK";
            return true;
        }
    }
    if (!allow_restricted_licenses) {
        reason_out = "UNAPPROVED_SPDX_LICENSE:" + spdx_tag;
        return false;
    }
    reason_out = "OPT_IN";
    return true;
}

bool ModelAutoDetector::detect(const std::string& path, ModelManifestEntry& entry_out, std::string& err_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    entry_out = ModelManifestEntry{};

    if (fs::is_directory(p, ec)) {
        entry_out.bundle_dir = p.string();
        const fs::path cfg_p = p / "config.json";
        const fs::path tok_p = p / "tokenizer.json";
        const fs::path fp16_p = p / "model_fp16.onnx";
        const fs::path fp32_p = p / "model.onnx";

        if (fs::is_regular_file(cfg_p, ec)) entry_out.config_path = cfg_p.string();
        if (fs::is_regular_file(tok_p, ec)) entry_out.tokenizer_path = tok_p.string();
        if (fs::is_regular_file(fp16_p, ec)) entry_out.model_path = fp16_p.string();
        else if (fs::is_regular_file(fp32_p, ec)) entry_out.model_path = fp32_p.string();

        std::string tok_txt;
        if (!entry_out.tokenizer_path.empty() && detail::read_file_bytes(entry_out.tokenizer_path, tok_txt)) {
            if (tok_txt.find("\"Unigram\"") != std::string::npos) entry_out.tokenizer = "unigram_sp";
            else if (tok_txt.find("\"WordPiece\"") != std::string::npos) entry_out.tokenizer = "wordpiece";
            else entry_out.tokenizer = "bytelevel_bpe";
        } else {
            entry_out.tokenizer = "bytelevel_bpe";
        }

        std::string cfg_txt;
        if (!entry_out.config_path.empty() && detail::read_file_bytes(entry_out.config_path, cfg_txt)) {
            if (cfg_txt.find("temperature_by_options") != std::string::npos ||
                cfg_txt.find("ModernBertForMaskedLM") != std::string::npos ||
                cfg_txt.find("XLMRobertaForMaskedLM") != std::string::npos) {
                entry_out.family_adapter = "laya_masked";
            } else if (cfg_txt.find("SequenceClassification") != std::string::npos ||
                       cfg_txt.find("id2label") != std::string::npos) {
                entry_out.family_adapter = "hf_seq_cls";
            } else if (cfg_txt.find("pointer_head") != std::string::npos) {
                entry_out.family_adapter = "pointer_head";
            }
        }
        entry_out.backend = "ort_c_worker";
        if (entry_out.model_path.empty()) {
            err_out = "NO_ONNX_WEIGHTS_IN_BUNDLE";
            return false;
        }
        return true;
    }

    if (fs::is_regular_file(p, ec)) {
        entry_out.model_path = p.string();
        const std::string ext = p.extension().string();
        if (ext == ".gguf") {
            entry_out.family_adapter = "causal_logit";
            entry_out.tokenizer = "runtime_native";
            entry_out.backend = "llama_http";
            return true;
        }
        if (ext == ".onnx") {
            entry_out.family_adapter = "tabular_float";
            entry_out.tokenizer = "runtime_native";
            entry_out.backend = "ort_c_worker";
            return true;
        }
    }

    err_out = "UNRECOGNIZED_MODEL_PATH";
    return false;
}

ModelRegistry::ModelRegistry(LicensePolicy policy) : policy_(std::move(policy)) {}

bool ModelRegistry::register_entry(const ModelManifestEntry& entry, std::string& err_out) {
    if (entry.id.empty()) {
        err_out = "EMPTY_MODEL_ID";
        return false;
    }
    std::string lic_reason;
    if (!policy_.is_allowed(entry.license, lic_reason)) {
        err_out = lic_reason;
        return false;
    }
    if (!entry.sha256.empty()) {
        std::string target = !entry.model_path.empty() ? entry.model_path : entry.config_path;
        std::error_code ec;
        if (!target.empty() && std::filesystem::is_regular_file(target, ec)) {
            const std::string actual = detail::sha256_file_hex(target);
            if (actual != entry.sha256) {
                err_out = "SHA256_MISMATCH:" + entry.id;
                return false;
            }
        }
    }

    const std::size_t idx = entries_.size();
    entries_.push_back(entry);
    alias_index_[entry.id] = idx;
    for (const auto& al : entry.aliases) {
        if (!al.empty()) alias_index_[al] = idx;
    }
    return true;
}

bool ModelRegistry::auto_register_path(const std::string& id, const std::string& path, std::string& err_out) {
    ModelManifestEntry detected;
    if (!ModelAutoDetector::detect(path, detected, err_out)) return false;
    detected.id = id;
    return register_entry(detected, err_out);
}

bool ModelRegistry::resolve(const std::string& name_or_alias, ModelManifestEntry& out) const {
    const auto it = alias_index_.find(name_or_alias);
    if (it != alias_index_.end() && it->second < entries_.size()) {
        out = entries_[it->second];
        return true;
    }
    return false;
}

std::vector<ModelManifestEntry> ModelRegistry::list_entries() const {
    return entries_;
}

std::string ModelRegistry::compute_sha256_hex(const std::string& file_path) {
    return detail::sha256_file_hex(file_path);
}

bool ModelRegistry::load_manifest_yaml(const std::string& yaml_path, std::string& err_out) {
    std::string content;
    if (!detail::read_file_bytes(yaml_path, content)) {
        err_out = "MANIFEST_READ_FAILED:" + yaml_path;
        return false;
    }

    std::istringstream iss(content);
    const bool caller_optin = policy_.allow_restricted_licenses;
    std::string raw_line;
    std::vector<ModelManifestEntry> parsed;
    ModelManifestEntry cur;
    bool in_item = false;
    std::string active_list_key;

    auto flush_cur = [&]() {
        if (in_item && !cur.id.empty()) {
            parsed.push_back(cur);
        }
        cur = ModelManifestEntry{};
        in_item = false;
        active_list_key.clear();
    };

    while (std::getline(iss, raw_line)) {
        std::string line = strip_yaml_comment(raw_line);
        std::string tr = trim_copy(line);
        if (tr.empty()) continue;

        if (tr.rfind("allow_restricted_licenses:", 0) == 0) {
            const std::string v = unquote_yaml(tr.substr(26));
            policy_.allow_restricted_licenses = caller_optin || (v == "true" || v == "1" || v == "yes");
            continue;
        }
        if (tr == "models:") continue;

        if (tr.rfind("- id:", 0) == 0) {
            flush_cur();
            in_item = true;
            cur.id = unquote_yaml(tr.substr(5));
            continue;
        }
        if (in_item && tr.rfind("- ", 0) == 0 && !active_list_key.empty()) {
            const std::string item_val = unquote_yaml(tr.substr(2));
            if (active_list_key == "aliases") cur.aliases.push_back(item_val);
            else if (active_list_key == "fallback_chain") cur.fallback_chain.push_back(item_val);
            else if (active_list_key == "labels") cur.labels.push_back(item_val);
            continue;
        }
        if (!in_item) continue;

        const auto colon = tr.find(':');
        if (colon == std::string::npos) continue;
        const std::string k = trim_copy(tr.substr(0, colon));
        const std::string v_raw = trim_copy(tr.substr(colon + 1));
        active_list_key.clear();

        if (v_raw.empty()) {
            if (k == "aliases" || k == "fallback_chain" || k == "labels") active_list_key = k;
            continue;
        }
        const std::string v = unquote_yaml(v_raw);
        if (k == "id") cur.id = v;
        else if (k == "family_adapter") cur.family_adapter = v;
        else if (k == "tokenizer") cur.tokenizer = v;
        else if (k == "backend") cur.backend = v;
        else if (k == "bundle_dir") cur.bundle_dir = v;
        else if (k == "model_path") cur.model_path = v;
        else if (k == "tokenizer_path") cur.tokenizer_path = v;
        else if (k == "config_path") cur.config_path = v;
        else if (k == "endpoint_url") cur.endpoint_url = v;
        else if (k == "sha256") cur.sha256 = v;
        else if (k == "license") cur.license = v;
        else if (k == "min_ram_mb") cur.min_ram_mb = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "min_vram_mb") cur.min_vram_mb = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "pointer_scale") cur.pointer_scale = std::strtod(v.c_str(), nullptr);
        else if (k == "aliases") cur.aliases = parse_inline_yaml_list(v_raw);
        else if (k == "fallback_chain") cur.fallback_chain = parse_inline_yaml_list(v_raw);
        else if (k == "labels") cur.labels = parse_inline_yaml_list(v_raw);
    }
    flush_cur();

    if (parsed.empty()) {
        err_out = "NO_MODELS_IN_MANIFEST";
        return false;
    }

    bool any_registered = false;
    std::string last_err;
    for (const auto& entry : parsed) {
        std::string r_err;
        if (register_entry(entry, r_err)) {
            any_registered = true;
        } else {
            last_err = r_err;
        }
    }
    if (!any_registered) {
        err_out = last_err;
        return false;
    }
    return true;
}

void AdapterFactoryRegistry::register_adapter(const std::string& family_id, AdapterBuilderFn fn) {
    builders_[family_id] = std::move(fn);
}

std::unique_ptr<IDecisionModelAdapter> AdapterFactoryRegistry::create(const std::string& family_id) const {
    const auto it = builders_.find(family_id);
    if (it == builders_.end() || !it->second) return nullptr;
    return it->second();
}

std::vector<std::string> AdapterFactoryRegistry::registered_families() const {
    std::vector<std::string> keys;
    keys.reserve(builders_.size());
    for (const auto& kv : builders_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    return keys;
}

} // namespace laya
