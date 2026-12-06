/*
 * decision_ir.h - Canonical Intermediate Representation (IR) for Universal
 * Decision Model Inference on QNX 8.0 and POSIX hosts.
 * Supports /v1/systemone, /v1/decisions, and QNX IPC v1/v2.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace laya {

enum class QuestionType : std::uint8_t {
    Noul = 0,     // Binary False/True
    Choice = 1,   // N-way categorical selection
    Score = 2,    // Ordinal rubric returning expected_score + probabilities
    Classify = 3, // HuggingFace SequenceClassification labels
    Tabular = 4   // Numeric feature vector risk scoring
};

struct DecisionQuestion {
    std::string key = "q0";
    QuestionType type = QuestionType::Noul;
    std::string instructions;
    std::vector<std::string> options;              // Ordered labels (defaults ["False","True"] for Noul)
    std::map<std::string, std::string> criteria;   // Optional {label: description} rubric map
    std::vector<float> features;                   // Used when type == Tabular
    float threshold = 0.5f;
};

struct DecisionRequestIR {
    std::string request_id;
    std::string model = "laya-latest";
    std::string state_text;
    std::string state_raw_json;                    // Original JSON object if caller supplied structured state
    std::vector<DecisionQuestion> questions;
    std::uint64_t deadline_us = 0;                 // 0 = unbounded / runtime default
    std::string precision_tier = "auto";           // "auto" | "full" | "fast"
};

struct QuestionAnswer {
    QuestionType type = QuestionType::Noul;
    std::string best_label;
    std::size_t best_index = 0;
    bool noul_result = false;                      // For Noul: probs[1] >= threshold
    double expected_score = 0.0;                   // For Score: sum(level_idx * prob[level_idx])
    float confidence = 0.0f;
    std::vector<float> raw_logits;
    std::map<std::string, float> probabilities;
};

struct DecisionResponseIR {
    std::string id;
    std::string model_used;
    std::string tier_used = "PRIMARY";
    bool ok = false;
    bool abstained = true;                         // Fail-closed default
    std::uint64_t latency_us = 0;
    std::string reason = "UNINITIALIZED";
    std::map<std::string, QuestionAnswer> answers;
};

// Utility functions implemented in calibration.cpp / decision_ir helpers
std::string question_type_to_string(QuestionType t);
bool parse_question_type(const std::string& s, QuestionType& out);
double compute_ordinal_expected_score(const std::vector<float>& probs, double base_value = 0.0);

// Flattens a JSON object/array string into deterministic human-readable state text
// matching receptron/laya structured object state normalization.
std::string flatten_json_state(const std::string& json_or_text);

// Formats a question's criteria descriptions alongside option labels if criteria is present.
std::vector<std::string> format_option_prompts(const DecisionQuestion& q);

} // namespace laya
