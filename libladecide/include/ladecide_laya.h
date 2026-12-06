/*
 * ladecide_laya.h - Native dep-free C++17 Laya bundle loader, ByteLevel BPE
 * tokenizer, 5-tensor sequence builder, multi-qtype temperature calibration,
 * and ORT binary worker engine.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include "decision_adapter.h"
#include "decision_ir.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace laya {

struct LayaConfig {
    int64_t cls_id = 50281;
    int64_t sep_id = 50282;
    int64_t pad_id = 50283;
    int64_t mask_id = 50284;
    int64_t unk_id = 0;
    std::size_t max_seq_len = 512;
    double temp_noul_2 = 1.983399510383606;
    double temp_choice_2 = 1.9063563346862793;
    double temp_choice_3_5 = 1.7601518630981445;
    double temp_choice_6_10 = 1.0000158548355103;
    double temp_choice_11_plus = 0.10058280825614929;
    double temp_score_3_5 = 1.2514300346374512;
    std::string model_path;
    std::string tokenizer_path;
    std::string config_path;
    bool loaded = false;
};

struct LayaSequence {
    int64_t qtype = 2; // 0=choice, 1=score, 2=noul
    std::vector<int64_t> input_ids;
    std::vector<int64_t> marker_pos;
    bool valid = false;
};

struct LayaEvalResult {
    bool ok = false;
    bool allowed = false;
    std::size_t best_index = 0;
    float p_yes = 0.0f;
    double expected_score = 0.0;
    std::vector<float> raw_logits;
    std::vector<float> probs;
    uint64_t latency_us = 0;
    std::string reason;
};

// Backwards-compatible tokenizer wrapper delegating to ITokenizer (BPE, Unigram, WordPiece)
class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool load_from_file(const std::string& tokenizer_json_path);
    bool is_loaded() const noexcept;
    std::size_t vocab_size() const noexcept;

    std::vector<int64_t> encode(const std::string& text) const;

    int64_t cls_id() const noexcept;
    int64_t sep_id() const noexcept;
    int64_t pad_id() const noexcept;
    int64_t mask_id() const noexcept;
    int64_t unk_id() const noexcept;
    std::shared_ptr<ITokenizer> inner() const noexcept { return inner_; }

private:
    std::shared_ptr<ITokenizer> inner_;
};

class SequenceBuilder {
public:
    static LayaSequence build_noul(const ITokenizer& tok,
                                   const std::string& question,
                                   const std::string& state,
                                   std::size_t max_len = 512);
    static LayaSequence build_noul(const BpeTokenizer& tok,
                                   const std::string& question,
                                   const std::string& state,
                                   std::size_t max_len = 512);

    static LayaSequence build_choice(const ITokenizer& tok,
                                     const std::string& question,
                                     const std::vector<std::string>& options,
                                     const std::string& state,
                                     const std::string& qtype_str = "choice",
                                     std::size_t max_len = 512);
    static LayaSequence build_choice(const BpeTokenizer& tok,
                                     const std::string& question,
                                     const std::vector<std::string>& options,
                                     const std::string& state,
                                     const std::string& qtype_str = "choice",
                                     std::size_t max_len = 512);

    // Pre-tokenized state variant for shared-prefix multi-question batching
    static LayaSequence build_choice_pretokenized_state(
        const ITokenizer& tok,
        const std::string& question,
        const std::vector<std::string>& options,
        const std::vector<int64_t>& state_ids,
        const std::string& qtype_str = "choice",
        std::size_t max_len = 512);

    static std::size_t pad_to_bucket(LayaSequence& seq, int64_t pad_id = 50283);
};

class MultiQTypeCalibration {
public:
    static double select_temperature(const LayaConfig& cfg,
                                     const std::string& qtype_str,
                                     std::size_t num_options) noexcept;

    static std::vector<float> softmax_with_temperature(const std::vector<float>& logits,
                                                       double temperature);

    static double expected_score(const std::vector<float>& probs,
                                 double base_value = 0.0) noexcept;
};

class LayaEngine {
public:
    LayaEngine();
    ~LayaEngine();

    LayaEngine(const LayaEngine&) = delete;
    LayaEngine& operator=(const LayaEngine&) = delete;

    bool load_bundle(const std::string& model_dir);
    bool is_loaded() const noexcept { return loaded_; }
    const LayaConfig& config() const noexcept { return cfg_; }
    const BpeTokenizer& tokenizer() const noexcept { return tok_; }

    LayaEvalResult evaluate_noul(const std::string& question, const std::string& state);
    LayaEvalResult evaluate_choice(const std::string& question,
                                   const std::vector<std::string>& options,
                                   const std::string& state,
                                   const std::string& qtype_str = "choice");
    LayaEvalResult evaluate_score(const std::string& question,
                                  const std::vector<std::string>& levels,
                                  const std::string& state,
                                  double base_value = 0.0);

    // Evaluates 1..N heterogeneous questions sharing one (string or JSON) state
    DecisionResponseIR evaluate_ir(const DecisionRequestIR& req);

    // Batches heterogeneous questions across requests sharing state prefix where possible
    std::vector<DecisionResponseIR> evaluate_batch(const std::vector<DecisionRequestIR>& batch);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    LayaConfig cfg_;
    BpeTokenizer tok_;
    bool loaded_ = false;
};

} // namespace laya
