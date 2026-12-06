/*
 * tokenizer.cpp - ByteLevel BPE, SentencePiece Unigram Viterbi, and WordPiece
 * tokenizers for HuggingFace tokenizer.json bundles (C++17, zero external deps).
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "tokenizer.h"
#include "json_util.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace laya {

namespace {

void parse_added_tokens(const std::string& text,
                        std::unordered_map<std::string, std::int64_t>& vocab_out,
                        std::vector<std::string>& added_out) {
    const auto added_pos = text.find("\"added_tokens\"");
    if (added_pos == std::string::npos) return;
    const auto arr_start = text.find('[', added_pos);
    if (arr_start == std::string::npos) return;
    const auto arr_end = detail::find_matching_delim(text, arr_start, '[', ']');
    if (arr_end == std::string::npos) return;

    std::size_t cur = arr_start + 1;
    while (cur < arr_end) {
        const auto obj_s = text.find('{', cur);
        if (obj_s == std::string::npos || obj_s >= arr_end) break;
        const auto obj_e = detail::find_matching_delim(text, obj_s, '{', '}');
        if (obj_e == std::string::npos || obj_e > arr_end) break;
        const std::string obj = text.substr(obj_s, obj_e - obj_s + 1);
        double id_val = -1.0;
        std::string content;
        if (detail::find_json_string(obj, "content", content) && !content.empty() &&
            detail::find_json_number(obj, "id", id_val)) {
            vocab_out[content] = static_cast<std::int64_t>(id_val);
            added_out.push_back(content);
        }
        cur = obj_e + 1;
    }
    std::sort(added_out.begin(), added_out.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
}

bool parse_vocab_object(const std::string& text,
                        std::size_t model_pos,
                        std::unordered_map<std::string, std::int64_t>& vocab_out,
                        std::size_t& v_close_out) {
    const auto vocab_key = text.find("\"vocab\"", model_pos);
    if (vocab_key == std::string::npos) return false;
    const auto v_open = text.find('{', vocab_key);
    if (v_open == std::string::npos) return false;
    v_close_out = detail::find_matching_delim(text, v_open, '{', '}');
    if (v_close_out == std::string::npos) return false;

    std::size_t p = v_open + 1;
    while (p < v_close_out) {
        p = detail::skip_ws(text, p);
        if (p < v_close_out && text[p] == ',') { ++p; continue; }
        if (p >= v_close_out || text[p] != '"') break;
        std::string key;
        if (!detail::parse_json_str(text, p, key)) return false;
        p = detail::skip_ws(text, p);
        if (p >= v_close_out || text[p] != ':') return false;
        ++p;
        double id_val = 0.0;
        if (!detail::parse_json_number(text, p, id_val)) return false;
        vocab_out.emplace(std::move(key), static_cast<std::int64_t>(id_val));
    }
    return true;
}

template <typename MapT>
void resolve_special_ids(const MapT& vocab,
                         std::int64_t& cls_id,
                         std::int64_t& sep_id,
                         std::int64_t& pad_id,
                         std::int64_t& mask_id,
                         std::int64_t& unk_id) {
    auto lookup = [&](const char* k, std::int64_t& dst) {
        const auto it = vocab.find(k);
        if (it != vocab.end()) dst = it->second;
    };
    lookup("<s>", cls_id);
    lookup("[CLS]", cls_id);
    lookup("</s>", sep_id);
    lookup("[SEP]", sep_id);
    lookup("<pad>", pad_id);
    lookup("[PAD]", pad_id);
    lookup("<mask>", mask_id);
    lookup("[MASK]", mask_id);
    lookup("<unk>", unk_id);
    lookup("[UNK]", unk_id);
}

std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    std::vector<std::string> chunks;
    std::size_t i = 0;
    const std::size_t n = text.size();

    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    auto is_alpha = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto is_digit = [](unsigned char c) { return (c >= '0' && c <= '9'); };

    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\'' && i + 1 < n) {
            const std::string rem = text.substr(i);
            bool matched = false;
            for (const char* suf : {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"}) {
                const std::size_t slen = std::strlen(suf);
                if (rem.compare(0, slen, suf) == 0) {
                    chunks.push_back(rem.substr(0, slen));
                    i += slen;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        if (c == ' ' && i + 1 < n) {
            const unsigned char nx = static_cast<unsigned char>(text[i + 1]);
            if (is_alpha(nx)) {
                std::size_t j = i + 1;
                while (j < n && is_alpha(static_cast<unsigned char>(text[j]))) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (is_digit(nx)) {
                std::size_t j = i + 1;
                while (j < n && is_digit(static_cast<unsigned char>(text[j]))) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (!is_space(nx)) {
                std::size_t j = i + 1;
                while (j < n) {
                    const unsigned char cj = static_cast<unsigned char>(text[j]);
                    if (is_space(cj) || is_alpha(cj) || is_digit(cj)) break;
                    ++j;
                }
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        if (is_alpha(c)) {
            std::size_t j = i;
            while (j < n && is_alpha(static_cast<unsigned char>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_digit(c)) {
            std::size_t j = i;
            while (j < n && is_digit(static_cast<unsigned char>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_space(c)) {
            std::size_t j = i;
            while (j < n && is_space(static_cast<unsigned char>(text[j]))) ++j;
            if (j < n && j - i > 1 && text[j - 1] == ' ') --j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        std::size_t j = i;
        while (j < n) {
            const unsigned char cj = static_cast<unsigned char>(text[j]);
            if (is_space(cj) || is_alpha(cj) || is_digit(cj)) break;
            ++j;
        }
        chunks.push_back(text.substr(i, j - i));
        i = j;
    }
    return chunks;
}

template <typename PlainFn, typename AddedFn>
void split_with_added_tokens(const std::string& text,
                             const std::vector<std::string>& added_tokens,
                             PlainFn&& on_plain,
                             AddedFn&& on_added) {
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t earliest = std::string::npos;
        std::string matched_tok;
        for (const auto& sp : added_tokens) {
            const auto found = text.find(sp, pos);
            if (found != std::string::npos && (earliest == std::string::npos || found < earliest)) {
                earliest = found;
                matched_tok = sp;
                if (earliest == pos) break;
            }
        }
        const std::string plain = (earliest == std::string::npos)
                                      ? text.substr(pos)
                                      : text.substr(pos, earliest - pos);
        if (!plain.empty()) on_plain(plain);
        if (earliest == std::string::npos) break;
        on_added(matched_tok);
        pos = earliest + matched_tok.size();
    }
}

std::string ascii_lowercase(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') ch = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// ByteLevelBpeTokenizer
// ---------------------------------------------------------------------------

bool ByteLevelBpeTokenizer::load_from_file(const std::string& path) {
    std::string text;
    if (!detail::read_file_bytes(path, text)) return false;

    bool direct[256]{};
    unsigned int codepoints[256]{};
    for (int b = '!'; b <= '~'; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    unsigned int extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) codepoints[b] = extra++;
        byte_to_utf8_[b].clear();
        detail::encode_codepoint_utf8(codepoints[b], byte_to_utf8_[b]);
    }

    vocab_.clear();
    bpe_ranks_.clear();
    added_tokens_.clear();
    parse_added_tokens(text, vocab_, added_tokens_);

    const auto model_pos = text.find("\"model\"");
    if (model_pos == std::string::npos) return false;
    std::size_t v_close = 0;
    if (!parse_vocab_object(text, model_pos, vocab_, v_close)) return false;

    const auto merges_key = text.find("\"merges\"", v_close);
    if (merges_key != std::string::npos) {
        const auto m_open = text.find('[', merges_key);
        if (m_open != std::string::npos) {
            const auto m_close = detail::find_matching_delim(text, m_open, '[', ']');
            if (m_close != std::string::npos) {
                std::size_t mp = m_open + 1;
                int rank = 0;
                while (mp < m_close) {
                    mp = detail::skip_ws(text, mp);
                    if (mp < m_close && text[mp] == ',') { ++mp; continue; }
                    if (mp >= m_close) break;
                    if (text[mp] == '[') {
                        ++mp;
                        mp = detail::skip_ws(text, mp);
                        std::string a, b;
                        if (!detail::parse_json_str(text, mp, a)) break;
                        mp = detail::skip_ws(text, mp);
                        if (mp < m_close && text[mp] == ',') ++mp;
                        mp = detail::skip_ws(text, mp);
                        if (!detail::parse_json_str(text, mp, b)) break;
                        const auto pair_end = text.find(']', mp);
                        if (pair_end == std::string::npos) break;
                        mp = pair_end + 1;
                        bpe_ranks_.emplace(a + "\x01" + b, rank++);
                    } else if (text[mp] == '"') {
                        std::string line;
                        if (!detail::parse_json_str(text, mp, line)) break;
                        const auto sp = line.find(' ');
                        if (sp != std::string::npos) {
                            bpe_ranks_.emplace(line.substr(0, sp) + "\x01" + line.substr(sp + 1), rank++);
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    resolve_special_ids(vocab_, cls_id_, sep_id_, pad_id_, mask_id_, unk_id_);
    loaded_ = !vocab_.empty();
    return loaded_;
}

std::vector<std::string> ByteLevelBpeTokenizer::bpe(const std::string& token) const {
    auto word = detail::split_utf8_chars(token);
    if (word.size() <= 1) return word;
    while (word.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        std::size_t best_idx = std::string::npos;
        for (std::size_t i = 0; i + 1 < word.size(); ++i) {
            const auto it = bpe_ranks_.find(word[i] + "\x01" + word[i + 1]);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        const std::string first = word[best_idx];
        const std::string second = word[best_idx + 1];
        std::vector<std::string> next_word;
        next_word.reserve(word.size());
        std::size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                next_word.push_back(first + second);
                i += 2;
            } else {
                next_word.push_back(word[i]);
                ++i;
            }
        }
        word.swap(next_word);
    }
    return word;
}

std::vector<std::int64_t> ByteLevelBpeTokenizer::encode(const std::string& text) const {
    std::vector<std::int64_t> ids;
    if (!loaded_ || text.empty()) return ids;
    split_with_added_tokens(
        text, added_tokens_,
        [&](const std::string& plain) {
            for (const auto& chunk : gpt2_pretokenize(plain)) {
                std::string byte_encoded;
                byte_encoded.reserve(chunk.size() * 2);
                for (unsigned char b : chunk) byte_encoded += byte_to_utf8_[b];
                for (const auto& bpe_tok : bpe(byte_encoded)) {
                    const auto it = vocab_.find(bpe_tok);
                    ids.push_back((it != vocab_.end()) ? it->second : unk_id_);
                }
            }
        },
        [&](const std::string& tok) {
            const auto vit = vocab_.find(tok);
            ids.push_back((vit != vocab_.end()) ? vit->second : unk_id_);
        });
    return ids;
}

// ---------------------------------------------------------------------------
// UnigramSentencePieceTokenizer (Viterbi DP over UTF-8 char boundaries)
// ---------------------------------------------------------------------------

bool UnigramSentencePieceTokenizer::load_from_file(const std::string& path) {
    std::string text;
    if (!detail::read_file_bytes(path, text)) return false;

    pieces_.clear();
    special_ids_.clear();
    added_tokens_.clear();
    max_piece_bytes_ = 0;

    parse_added_tokens(text, special_ids_, added_tokens_);
    const auto model_pos = text.find("\"model\"");
    if (model_pos == std::string::npos) return false;

    double unk_val = 3.0;
    if (detail::find_json_number(text.substr(model_pos), "unk_id", unk_val)) {
        unk_id_ = static_cast<std::int64_t>(unk_val);
    }
    bool aps = true;
    if (detail::find_json_bool(text, "add_prefix_space", aps)) {
        add_prefix_space_ = aps;
    }

    const auto vocab_key = text.find("\"vocab\"", model_pos);
    if (vocab_key == std::string::npos) return false;
    const auto arr_open = text.find('[', vocab_key);
    if (arr_open == std::string::npos) return false;
    const auto arr_close = detail::find_matching_delim(text, arr_open, '[', ']');
    if (arr_close == std::string::npos) return false;

    std::size_t p = arr_open + 1;
    std::int64_t id = 0;
    while (p < arr_close) {
        p = detail::skip_ws(text, p);
        if (p < arr_close && text[p] == ',') { ++p; continue; }
        if (p >= arr_close) break;
        if (text[p] != '[') break;
        ++p;
        p = detail::skip_ws(text, p);
        std::string piece;
        if (!detail::parse_json_str(text, p, piece)) return false;
        p = detail::skip_ws(text, p);
        if (p < arr_close && text[p] == ',') ++p;
        double score = -10.0;
        if (!detail::parse_json_number(text, p, score)) return false;
        const auto pair_end = text.find(']', p);
        if (pair_end == std::string::npos || pair_end > arr_close) return false;
        p = pair_end + 1;

        if (!piece.empty()) {
            max_piece_bytes_ = std::max(max_piece_bytes_, piece.size());
            pieces_[piece] = PieceScore{id, score};
            if (special_ids_.find(piece) == special_ids_.end() &&
                (piece.front() == '<' || piece.front() == '[')) {
                special_ids_[piece] = id;
            }
        }
        ++id;
    }

    resolve_special_ids(special_ids_, cls_id_, sep_id_, pad_id_, mask_id_, unk_id_);
    loaded_ = !pieces_.empty();
    return loaded_;
}

void UnigramSentencePieceTokenizer::encode_segment_viterbi(const std::string& metaspace_text,
                                                           std::vector<std::int64_t>& ids) const {
    if (metaspace_text.empty()) return;
    const auto chars = detail::split_utf8_chars(metaspace_text);
    const std::size_t n = chars.size();
    std::vector<std::size_t> offsets(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) offsets[i + 1] = offsets[i] + chars[i].size();

    static constexpr double kNegInf = -1e30;
    static constexpr double kUnkPenalty = -100.0;
    std::vector<double> best_score(n + 1, kNegInf);
    std::vector<std::size_t> prev_idx(n + 1, 0);
    std::vector<std::int64_t> token_id_at(n + 1, unk_id_);
    std::vector<bool> is_unk_step(n + 1, false);
    best_score[0] = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        if (best_score[i] <= kNegInf / 2.0) continue;
        bool matched_any = false;
        for (std::size_t j = i + 1; j <= n; ++j) {
            const std::size_t blen = offsets[j] - offsets[i];
            if (max_piece_bytes_ > 0 && blen > max_piece_bytes_) break;
            const std::string sub = metaspace_text.substr(offsets[i], blen);
            const auto it = pieces_.find(sub);
            if (it != pieces_.end()) {
                matched_any = true;
                const double cand = best_score[i] + it->second.score;
                if (cand > best_score[j]) {
                    best_score[j] = cand;
                    prev_idx[j] = i;
                    token_id_at[j] = it->second.id;
                    is_unk_step[j] = false;
                }
            }
        }
        // Single character fallback (<0xNN> bytes if available, otherwise <unk>)
        if (!matched_any || best_score[i + 1] <= kNegInf / 2.0) {
            const double cand = best_score[i] + kUnkPenalty;
            if (cand > best_score[i + 1]) {
                best_score[i + 1] = cand;
                prev_idx[i + 1] = i;
                token_id_at[i + 1] = unk_id_;
                is_unk_step[i + 1] = true;
            }
        }
    }

    std::vector<std::int64_t> rev;
    std::size_t cur = n;
    bool prev_was_unk = false;
    while (cur > 0) {
        const std::size_t p = prev_idx[cur];
        if (is_unk_step[cur]) {
            const std::string ch = metaspace_text.substr(offsets[p], offsets[cur] - offsets[p]);
            // Try SentencePiece byte_fallback tokens `<0xXX>` first
            std::vector<std::int64_t> byte_ids;
            bool all_bytes = !pieces_.empty();
            for (unsigned char b : ch) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned int>(b));
                const auto bit = pieces_.find(buf);
                if (bit == pieces_.end()) { all_bytes = false; break; }
                byte_ids.push_back(bit->second.id);
            }
            if (all_bytes && !byte_ids.empty()) {
                for (auto it = byte_ids.rbegin(); it != byte_ids.rend(); ++it) rev.push_back(*it);
                prev_was_unk = false;
            } else if (!prev_was_unk) {
                // Coalesce adjacent unk runs like SentencePiece does
                rev.push_back(unk_id_);
                prev_was_unk = true;
            }
        } else {
            rev.push_back(token_id_at[cur]);
            prev_was_unk = false;
        }
        cur = p;
    }
    for (auto it = rev.rbegin(); it != rev.rend(); ++it) ids.push_back(*it);
}

std::vector<std::int64_t> UnigramSentencePieceTokenizer::encode(const std::string& text) const {
    std::vector<std::int64_t> ids;
    if (!loaded_ || text.empty()) return ids;

    static const std::string kMetaspace = "\xE2\x96\x81"; // U+2581 '▁'
    split_with_added_tokens(
        text, added_tokens_,
        [&](const std::string& plain) {
            std::string normalized;
            normalized.reserve(plain.size() * 2 + 4);
            bool prev_space = add_prefix_space_;
            for (std::size_t i = 0; i < plain.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(plain[i]);
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                    if (!prev_space) {
                        normalized += kMetaspace;
                        prev_space = true;
                    }
                } else {
                    if (prev_space && normalized.empty() && add_prefix_space_) {
                        normalized += kMetaspace;
                    }
                    prev_space = false;
                    normalized.push_back(static_cast<char>(c));
                }
            }
            encode_segment_viterbi(normalized, ids);
        },
        [&](const std::string& tok) {
            const auto it = special_ids_.find(tok);
            ids.push_back((it != special_ids_.end()) ? it->second : unk_id_);
        });
    return ids;
}

// ---------------------------------------------------------------------------
// WordPieceTokenizer
// ---------------------------------------------------------------------------

bool WordPieceTokenizer::load_from_file(const std::string& path) {
    std::string text;
    if (!detail::read_file_bytes(path, text)) return false;

    vocab_.clear();
    added_tokens_.clear();
    bool lc = true;
    if (detail::find_json_bool(text, "lowercase", lc)) lowercase_ = lc;
    std::string prefix;
    if (detail::find_json_string(text, "continuing_subword_prefix", prefix) && !prefix.empty()) {
        wp_prefix_ = prefix;
    }

    parse_added_tokens(text, vocab_, added_tokens_);
    const auto model_pos = text.find("\"model\"");
    if (model_pos == std::string::npos) return false;
    std::size_t v_close = 0;
    if (!parse_vocab_object(text, model_pos, vocab_, v_close)) return false;

    resolve_special_ids(vocab_, cls_id_, sep_id_, pad_id_, mask_id_, unk_id_);
    loaded_ = !vocab_.empty();
    return loaded_;
}

std::vector<std::int64_t> WordPieceTokenizer::encode(const std::string& text) const {
    std::vector<std::int64_t> ids;
    if (!loaded_ || text.empty()) return ids;

    split_with_added_tokens(
        text, added_tokens_,
        [&](const std::string& raw_plain) {
            const std::string plain = lowercase_ ? ascii_lowercase(raw_plain) : raw_plain;
            std::size_t p = 0;
            while (p < plain.size()) {
                while (p < plain.size() && std::isspace(static_cast<unsigned char>(plain[p]))) ++p;
                if (p >= plain.size()) break;
                std::size_t q = p;
                if (std::ispunct(static_cast<unsigned char>(plain[q]))) {
                    ++q;
                } else {
                    while (q < plain.size() &&
                           !std::isspace(static_cast<unsigned char>(plain[q])) &&
                           !std::ispunct(static_cast<unsigned char>(plain[q]))) {
                        ++q;
                    }
                }
                const std::string tok_str = plain.substr(p, q - p);
                std::size_t start = 0;
                bool bad = false;
                std::vector<std::int64_t> sub_ids;
                while (start < tok_str.size()) {
                    std::size_t end = tok_str.size();
                    std::int64_t matched = -1;
                    while (end > start) {
                        const std::string sub = (start == 0) ? tok_str.substr(start, end - start)
                                                             : (wp_prefix_ + tok_str.substr(start, end - start));
                        const auto vit = vocab_.find(sub);
                        if (vit != vocab_.end()) {
                            matched = vit->second;
                            break;
                        }
                        --end;
                    }
                    if (matched < 0) { bad = true; break; }
                    sub_ids.push_back(matched);
                    start = end;
                }
                if (bad) ids.push_back(unk_id_);
                else ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
                p = q;
            }
        },
        [&](const std::string& tok) {
            const auto vit = vocab_.find(tok);
            ids.push_back((vit != vocab_.end()) ? vit->second : unk_id_);
        });
    return ids;
}

std::shared_ptr<ITokenizer> load_tokenizer_auto(const std::string& kind, const std::string& path) {
    std::string chosen = kind;
    if (chosen.empty() || chosen == "auto") {
        std::string txt;
        if (!detail::read_file_bytes(path, txt)) return nullptr;
        if (txt.find("\"Unigram\"") != std::string::npos) chosen = "unigram_sp";
        else if (txt.find("\"WordPiece\"") != std::string::npos) chosen = "wordpiece";
        else chosen = "bytelevel_bpe";
    }
    std::shared_ptr<ITokenizer> tok;
    if (chosen == "unigram_sp") tok = std::make_shared<UnigramSentencePieceTokenizer>();
    else if (chosen == "wordpiece") tok = std::make_shared<WordPieceTokenizer>();
    else if (chosen == "bytelevel_bpe") tok = std::make_shared<ByteLevelBpeTokenizer>();
    else return nullptr;

    if (!tok->load_from_file(path)) return nullptr;
    return tok;
}

} // namespace laya
