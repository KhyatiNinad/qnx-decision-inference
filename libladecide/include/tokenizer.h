/*
 * tokenizer.h - Multi-family dep-free C++17 tokenizers (ByteLevel BPE,
 * Unigram/SentencePiece Viterbi, WordPiece) implementing ITokenizer.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include "decision_adapter.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace laya {

class ByteLevelBpeTokenizer final : public ITokenizer {
public:
    ByteLevelBpeTokenizer() = default;

    std::string tokenizer_kind() const override { return "bytelevel_bpe"; }
    bool load_from_file(const std::string& path) override;
    bool is_loaded() const noexcept override { return loaded_; }
    std::size_t vocab_size() const noexcept override { return vocab_.size(); }
    std::vector<std::int64_t> encode(const std::string& text) const override;

    std::int64_t cls_id() const noexcept override { return cls_id_; }
    std::int64_t sep_id() const noexcept override { return sep_id_; }
    std::int64_t pad_id() const noexcept override { return pad_id_; }
    std::int64_t mask_id() const noexcept override { return mask_id_; }
    std::int64_t unk_id() const noexcept override { return unk_id_; }

private:
    std::vector<std::string> bpe(const std::string& token) const;

    bool loaded_ = false;
    std::int64_t cls_id_ = 50281;
    std::int64_t sep_id_ = 50282;
    std::int64_t pad_id_ = 50283;
    std::int64_t mask_id_ = 50284;
    std::int64_t unk_id_ = 0;
    std::unordered_map<std::string, std::int64_t> vocab_;
    std::unordered_map<std::string, int> bpe_ranks_;
    std::vector<std::string> added_tokens_;
    std::string byte_to_utf8_[256];
};

class UnigramSentencePieceTokenizer final : public ITokenizer {
public:
    UnigramSentencePieceTokenizer() = default;

    std::string tokenizer_kind() const override { return "unigram_sp"; }
    bool load_from_file(const std::string& path) override;
    bool is_loaded() const noexcept override { return loaded_; }
    std::size_t vocab_size() const noexcept override { return pieces_.size(); }
    std::vector<std::int64_t> encode(const std::string& text) const override;

    std::int64_t cls_id() const noexcept override { return cls_id_; }
    std::int64_t sep_id() const noexcept override { return sep_id_; }
    std::int64_t pad_id() const noexcept override { return pad_id_; }
    std::int64_t mask_id() const noexcept override { return mask_id_; }
    std::int64_t unk_id() const noexcept override { return unk_id_; }

private:
    struct PieceScore {
        std::int64_t id = 0;
        double score = -10.0;
    };

    void encode_segment_viterbi(const std::string& metaspace_text, std::vector<std::int64_t>& ids) const;

    bool loaded_ = false;
    bool add_prefix_space_ = true;
    std::int64_t cls_id_ = 0;
    std::int64_t sep_id_ = 2;
    std::int64_t pad_id_ = 1;
    std::int64_t mask_id_ = 250001;
    std::int64_t unk_id_ = 3;
    std::unordered_map<std::string, PieceScore> pieces_;
    std::unordered_map<std::string, std::int64_t> special_ids_;
    std::vector<std::string> added_tokens_;
    std::size_t max_piece_bytes_ = 0;
};

class WordPieceTokenizer final : public ITokenizer {
public:
    WordPieceTokenizer() = default;

    std::string tokenizer_kind() const override { return "wordpiece"; }
    bool load_from_file(const std::string& path) override;
    bool is_loaded() const noexcept override { return loaded_; }
    std::size_t vocab_size() const noexcept override { return vocab_.size(); }
    std::vector<std::int64_t> encode(const std::string& text) const override;

    std::int64_t cls_id() const noexcept override { return cls_id_; }
    std::int64_t sep_id() const noexcept override { return sep_id_; }
    std::int64_t pad_id() const noexcept override { return pad_id_; }
    std::int64_t mask_id() const noexcept override { return mask_id_; }
    std::int64_t unk_id() const noexcept override { return unk_id_; }

private:
    bool loaded_ = false;
    bool lowercase_ = true;
    std::int64_t cls_id_ = 101;
    std::int64_t sep_id_ = 102;
    std::int64_t pad_id_ = 0;
    std::int64_t mask_id_ = 103;
    std::int64_t unk_id_ = 100;
    std::string wp_prefix_ = "##";
    std::unordered_map<std::string, std::int64_t> vocab_;
    std::vector<std::string> added_tokens_;
};

// Auto-detects or loads exact tokenizer_kind ("auto" | "bytelevel_bpe" | "unigram_sp" | "wordpiece")
std::shared_ptr<ITokenizer> load_tokenizer_auto(const std::string& kind, const std::string& path);

} // namespace laya
