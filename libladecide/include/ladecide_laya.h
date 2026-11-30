/*
 * ladecide_laya.h - Native dep-free C++17 Laya bundle loader, ByteLevel BPE
 * tokenizer, 5-tensor sequence builder, multi-qtype temperature calibration,
 * and ORT binary worker engine.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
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
    std::vector<float> raw_logits;
    std::vector<float> probs;
    uint64_t latency_us = 0;
    std::string reason;
};

class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool load_from_file(const std::string& tokenizer_json_path);
    bool is_loaded() const noexcept { return loaded_; }
    std::size_t vocab_size() const noexcept { return vocab_.size(); }

    std::vector<int64_t> encode(const std::string& text) const;

    int64_t cls_id() const noexcept { return cls_id_; }
    int64_t sep_id() const noexcept { return sep_id_; }
    int64_t mask_id() const noexcept { return mask_id_; }
    int64_t unk_id() const noexcept { return unk_id_; }

private:
    std::vector<std::string> bpe(const std::string& token) const;

    bool loaded_ = false;
    int64_t cls_id_ = 50281;
    int64_t sep_id_ = 50282;
    int64_t mask_id_ = 50284;
    int64_t unk_id_ = 0;
    std::unordered_map<std::string, int64_t> vocab_;
    std::unordered_map<std::string, int> bpe_ranks_; // "first\x01second" -> rank
    std::vector<std::string> added_tokens_;          // sorted descending by length
    std::string byte_to_utf8_[256];
    bool is_wordpiece_ = false;
    std::string wp_prefix_ = "##";
};

class SequenceBuilder {
public:
    static LayaSequence build_noul(const BpeTokenizer& tok,
                                   const std::string& question,
                                   const std::string& state,
                                   std::size_t max_len = 512);

    static LayaSequence build_choice(const BpeTokenizer& tok,
                                     const std::string& question,
                                     const std::vector<std::string>& options,
                                     const std::string& state,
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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    LayaConfig cfg_;
    BpeTokenizer tok_;
    bool loaded_ = false;
};

} // namespace laya
