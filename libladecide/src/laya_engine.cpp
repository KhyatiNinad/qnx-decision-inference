/*
 * laya_engine.cpp - Dep-free C++17 Laya bundle, ByteLevel BPE tokenizer,
 * 5-tensor sequence builder, multi-qtype calibration, and ORT binary engine.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "ladecide_laya.h"

#ifdef LADECIDE_HAS_BIN_PROTO
#include "ort_bin_proto.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

#if defined(__unix__) || defined(__QNXNTO__)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return !out.empty();
}

std::size_t skip_ws(const std::string& s, std::size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

bool parse_json_str(const std::string& s, std::size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') return true;
        if (ch == '\\' && pos < s.size()) {
            const char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
            continue;
        }
        out.push_back(ch);
    }
    return false;
}

bool parse_json_number(const std::string& s, std::size_t& pos, double& out) {
    pos = skip_ws(s, pos);
    const char* start = s.c_str() + pos;
    char* end = nullptr;
    out = std::strtod(start, &end);
    if (end == start) return false;
    pos = static_cast<std::size_t>(end - s.c_str());
    return std::isfinite(out);
}

bool find_json_number(const std::string& json_text, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    auto pos = json_text.find(needle);
    while (pos != std::string::npos) {
        auto colon = skip_ws(json_text, pos + needle.size());
        if (colon < json_text.size() && json_text[colon] == ':') {
            auto vpos = skip_ws(json_text, colon + 1);
            if (parse_json_number(json_text, vpos, out)) return true;
        }
        pos = json_text.find(needle, pos + needle.size());
    }
    return false;
}

std::size_t find_matching_delim(const std::string& s, std::size_t open_pos, char open_ch, char close_ch) {
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (std::size_t i = open_pos; i < s.size(); ++i) {
        const char c = s[i];
        if (esc) { esc = false; continue; }
        if (c == '\\' && in_str) { esc = true; continue; }
        if (c == '"') { in_str = !in_str; continue; }
        if (!in_str) {
            if (c == open_ch) ++depth;
            else if (c == close_ch && --depth == 0) return i;
        }
    }
    return std::string::npos;
}

void encode_codepoint_utf8(unsigned int cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        std::size_t len = 1;
        if ((b & 0x80u) == 0) len = 1;
        else if ((b & 0xE0u) == 0xC0u && i + 1 < s.size()) len = 2;
        else if ((b & 0xF0u) == 0xE0u && i + 2 < s.size()) len = 3;
        else if ((b & 0xF8u) == 0xF0u && i + 3 < s.size()) len = 4;
        chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

// Mirrors GPT-2 / ModernBERT ByteLevel pre-tokenizer chunks:
//   's|'t|'re|'ve|'m|'ll|'d | [ ]?[A-Za-z]+ | [ ]?[0-9]+ | [ ]?punct+ | whitespace
std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    std::vector<std::string> chunks;
    std::size_t i = 0;
    const std::size_t n = text.size();

    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    auto is_alpha = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto is_digit = [](unsigned char c) { return (c >= '0' && c <= '9'); };

    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);

        // Contractions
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

        // Optional leading space + letters/digits/non-space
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
            // If trailing whitespace stops before non-space, keep last space attached to next token
            if (j < n && j - i > 1 && text[j - 1] == ' ') {
                --j;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Punctuation / UTF-8 non-ASCII run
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

bool load_laya_config_json(const std::string& cfg_path, LayaConfig& cfg) {
    std::string json;
    if (!read_file_bytes(cfg_path, json)) return false;

    double v = 0.0;
    if (find_json_number(json, "cls_token_id", v)) cfg.cls_id = static_cast<int64_t>(v);
    if (find_json_number(json, "sep_token_id", v)) cfg.sep_id = static_cast<int64_t>(v);
    if (find_json_number(json, "pad_token_id", v)) cfg.pad_id = static_cast<int64_t>(v);
    if (find_json_number(json, "mask_token_id", v)) cfg.mask_id = static_cast<int64_t>(v);
    if (find_json_number(json, "noul:2", v)) cfg.temp_noul_2 = v;
    if (find_json_number(json, "choice:2", v)) cfg.temp_choice_2 = v;
    if (find_json_number(json, "choice:3-5", v)) cfg.temp_choice_3_5 = v;
    if (find_json_number(json, "choice:6-10", v)) cfg.temp_choice_6_10 = v;
    if (find_json_number(json, "choice:11+", v)) cfg.temp_choice_11_plus = v;
    if (find_json_number(json, "score:3-5", v)) cfg.temp_score_3_5 = v;

    cfg.config_path = cfg_path;
    cfg.loaded = true;
    return true;
}

std::string sha256_file_hex(const std::string& path) {
    std::string bytes;
    if (!read_file_bytes(path, bytes)) return {};
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    std::vector<uint8_t> msg(bytes.begin(), bytes.end());
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    std::array<uint32_t, 8> H = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    for (std::size_t off = 0; off < msg.size(); off += 64) {
        std::array<uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + i * 4]) << 24) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = H;
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t val : H) oss << std::setw(8) << val;
    return oss.str();
}

bool verify_manifest_if_present(const std::filesystem::path& base) {
    const auto manifest_p = base / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(manifest_p, ec)) {
        return true; // Manifest optional unless shipped with bundle
    }
    std::string mjson;
    if (!read_file_bytes(manifest_p.string(), mjson)) return false;

    for (const char* fname : {"config.json", "tokenizer.json", "model_fp16.onnx", "model.onnx"}) {
        const std::string needle = std::string("\"") + fname + "\"";
        const auto pos = mjson.find(needle);
        if (pos == std::string::npos) continue;
        const auto fpath = base / fname;
        if (!std::filesystem::is_regular_file(fpath, ec)) return false;
        const auto sha_key = mjson.find("\"sha256\"", pos);
        if (sha_key == std::string::npos) continue;
        const auto colon = skip_ws(mjson, sha_key + 8);
        if (colon >= mjson.size() || mjson[colon] != ':') return false;
        auto q = skip_ws(mjson, colon + 1);
        std::string expected;
        if (!parse_json_str(mjson, q, expected) || expected.empty()) return false;
        const std::string actual = sha256_file_hex(fpath.string());
        if (actual != expected) {
            std::fprintf(stderr, "[laya_engine] SHA-256 mismatch for %s\n", fname);
            return false;
        }
    }
    return true;
}

} // namespace

bool BpeTokenizer::load_from_file(const std::string& tokenizer_json_path) {
    std::string text;
    if (!read_file_bytes(tokenizer_json_path, text)) return false;

    // Build GPT-2 bytes_to_unicode lookup
    bool direct[256]{};
    unsigned int codepoints[256]{};
    for (int b = '!'; b <= '~'; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { direct[b] = true; codepoints[b] = static_cast<unsigned int>(b); }
    unsigned int extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) codepoints[b] = extra++;
        byte_to_utf8_[b].clear();
        encode_codepoint_utf8(codepoints[b], byte_to_utf8_[b]);
    }

    vocab_.clear();
    bpe_ranks_.clear();
    added_tokens_.clear();
    is_wordpiece_ = (text.find("\"WordPiece\"") != std::string::npos);
    wp_prefix_ = "##";

    // 1. Parse added_tokens[]
    const auto added_pos = text.find("\"added_tokens\"");
    if (added_pos != std::string::npos) {
        const auto arr_start = text.find('[', added_pos);
        if (arr_start != std::string::npos) {
            const auto arr_end = find_matching_delim(text, arr_start, '[', ']');
            if (arr_end != std::string::npos) {
                std::size_t cur = arr_start + 1;
                while (cur < arr_end) {
                    const auto obj_s = text.find('{', cur);
                    if (obj_s == std::string::npos || obj_s >= arr_end) break;
                    const auto obj_e = find_matching_delim(text, obj_s, '{', '}');
                    if (obj_e == std::string::npos || obj_e > arr_end) break;
                    const std::string obj = text.substr(obj_s, obj_e - obj_s + 1);
                    double id_val = -1.0;
                    std::string content;
                    const auto cpos = obj.find("\"content\"");
                    if (cpos != std::string::npos && find_json_number(obj, "id", id_val)) {
                        auto colon = skip_ws(obj, cpos + 9);
                        if (colon < obj.size() && obj[colon] == ':') {
                            auto q = skip_ws(obj, colon + 1);
                            if (parse_json_str(obj, q, content) && !content.empty()) {
                                vocab_[content] = static_cast<int64_t>(id_val);
                                added_tokens_.push_back(content);
                            }
                        }
                    }
                    cur = obj_e + 1;
                }
            }
        }
    }

    // 2. Parse model.vocab { token: id }
    const auto model_pos = text.find("\"model\"");
    if (model_pos == std::string::npos) return false;
    const auto vocab_key = text.find("\"vocab\"", model_pos);
    if (vocab_key == std::string::npos) return false;
    const auto v_open = text.find('{', vocab_key);
    if (v_open == std::string::npos) return false;
    const auto v_close = find_matching_delim(text, v_open, '{', '}');
    if (v_close == std::string::npos) return false;

    std::size_t p = v_open + 1;
    while (p < v_close) {
        p = skip_ws(text, p);
        if (p < v_close && text[p] == ',') { ++p; continue; }
        if (p >= v_close || text[p] != '"') break;
        std::string key;
        if (!parse_json_str(text, p, key)) return false;
        p = skip_ws(text, p);
        if (p >= v_close || text[p] != ':') return false;
        ++p;
        double id_val = 0.0;
        if (!parse_json_number(text, p, id_val)) return false;
        vocab_.emplace(std::move(key), static_cast<int64_t>(id_val));
    }

    // 3. Parse model.merges ([ ["a","b"], ... ] or ["a b", ...])
    const auto merges_key = text.find("\"merges\"", v_close);
    if (merges_key != std::string::npos) {
        const auto m_open = text.find('[', merges_key);
        if (m_open != std::string::npos) {
            const auto m_close = find_matching_delim(text, m_open, '[', ']');
            if (m_close != std::string::npos) {
                std::size_t mp = m_open + 1;
                int rank = 0;
                while (mp < m_close) {
                    mp = skip_ws(text, mp);
                    if (mp < m_close && text[mp] == ',') { ++mp; continue; }
                    if (mp >= m_close) break;
                    if (text[mp] == '[') {
                        ++mp;
                        mp = skip_ws(text, mp);
                        std::string a, b;
                        if (!parse_json_str(text, mp, a)) break;
                        mp = skip_ws(text, mp);
                        if (mp < m_close && text[mp] == ',') ++mp;
                        mp = skip_ws(text, mp);
                        if (!parse_json_str(text, mp, b)) break;
                        const auto pair_end = text.find(']', mp);
                        if (pair_end == std::string::npos) break;
                        mp = pair_end + 1;
                        bpe_ranks_.emplace(a + "\x01" + b, rank++);
                    } else if (text[mp] == '"') {
                        std::string line;
                        if (!parse_json_str(text, mp, line)) break;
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

    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    if (auto it = vocab_.find("[CLS]"); it != vocab_.end()) cls_id_ = it->second;
    if (auto it = vocab_.find("[SEP]"); it != vocab_.end()) sep_id_ = it->second;
    if (auto it = vocab_.find("[MASK]"); it != vocab_.end()) mask_id_ = it->second;
    if (auto it = vocab_.find("[UNK]"); it != vocab_.end()) unk_id_ = it->second;
    else if (auto it2 = vocab_.find("<unk>"); it2 != vocab_.end()) unk_id_ = it2->second;

    loaded_ = !vocab_.empty();
    return loaded_;
}

std::vector<std::string> BpeTokenizer::bpe(const std::string& token) const {
    auto word = split_utf8_chars(token);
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

        const std::string& first = word[best_idx];
        const std::string& second = word[best_idx + 1];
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

std::vector<int64_t> BpeTokenizer::encode(const std::string& text) const {
    std::vector<int64_t> ids;
    if (!loaded_ || text.empty()) return ids;

    // Split on added_tokens first (longest match first), then ByteLevel pretokenize
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t earliest = std::string::npos;
        std::string matched_tok;
        for (const auto& sp : added_tokens_) {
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
        if (!plain.empty()) {
            if (is_wordpiece_) {
                // WordPiece greedy longest-match splitting on whitespace/punctuation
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
                    std::vector<int64_t> sub_ids;
                    while (start < tok_str.size()) {
                        std::size_t end = tok_str.size();
                        int64_t matched = -1;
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
                        if (matched < 0) {
                            bad = true;
                            break;
                        }
                        sub_ids.push_back(matched);
                        start = end;
                    }
                    if (bad) ids.push_back(unk_id_);
                    else ids.insert(ids.end(), sub_ids.begin(), sub_ids.end());
                    p = q;
                }
            } else {
                for (const auto& chunk : gpt2_pretokenize(plain)) {
                    std::string byte_encoded;
                    byte_encoded.reserve(chunk.size() * 2);
                    for (unsigned char b : chunk) {
                        byte_encoded += byte_to_utf8_[b];
                    }
                    for (const auto& bpe_tok : bpe(byte_encoded)) {
                        const auto it = vocab_.find(bpe_tok);
                        ids.push_back((it != vocab_.end()) ? it->second : unk_id_);
                    }
                }
            }
        }

        if (earliest == std::string::npos) break;
        const auto vit = vocab_.find(matched_tok);
        ids.push_back((vit != vocab_.end()) ? vit->second : unk_id_);
        pos = earliest + matched_tok.size();
    }
    return ids;
}

LayaSequence SequenceBuilder::build_noul(const BpeTokenizer& tok,
                                         const std::string& question,
                                         const std::string& state,
                                         std::size_t max_len) {
    return build_choice(tok, question, {"False", "True"}, state, "noul", max_len);
}

LayaSequence SequenceBuilder::build_choice(const BpeTokenizer& tok,
                                           const std::string& question,
                                           const std::vector<std::string>& options,
                                           const std::string& state,
                                           const std::string& qtype_str,
                                           std::size_t max_len) {
    LayaSequence seq;
    if (!tok.is_loaded() || options.empty() || max_len < 16) return seq;

    seq.qtype = (qtype_str == "score") ? 1 : (qtype_str == "choice" ? 0 : 2);
    const std::string qtype_label = (seq.qtype == 0) ? "choice" : (seq.qtype == 1 ? "score" : "noul");

    const auto q_ids = tok.encode(qtype_label + " question: " + question);
    const auto s_ids = tok.encode(state);
    std::vector<std::vector<int64_t>> opt_ids_list;
    opt_ids_list.reserve(options.size());
    std::size_t tail_len = 2 + q_ids.size() + 2; // [CLS] q [SEP] ... [SEP]
    for (const auto& opt : options) {
        auto oids = tok.encode(" " + opt);
        if (oids.size() > 48) oids.resize(48);
        tail_len += 1 + oids.size(); // [MASK] + opt tokens
        opt_ids_list.push_back(std::move(oids));
    }

    // Reserve budget cleanly so state truncation happens BEFORE marker_pos assignment
    if (tail_len >= max_len) return seq;
    const std::size_t max_state_len = (max_len > tail_len + 1) ? (max_len - tail_len - 1) : 0;
    const std::size_t used_state = std::min(s_ids.size(), max_state_len);

    seq.input_ids.reserve(tail_len + used_state);
    seq.input_ids.push_back(tok.cls_id());
    seq.input_ids.insert(seq.input_ids.end(), q_ids.begin(), q_ids.end());
    seq.input_ids.push_back(tok.sep_id());

    for (const auto& oids : opt_ids_list) {
        seq.marker_pos.push_back(static_cast<int64_t>(seq.input_ids.size()));
        seq.input_ids.push_back(tok.mask_id());
        seq.input_ids.insert(seq.input_ids.end(), oids.begin(), oids.end());
    }

    if (used_state > 0) {
        seq.input_ids.push_back(tok.sep_id());
        seq.input_ids.insert(seq.input_ids.end(), s_ids.begin(), s_ids.begin() + static_cast<std::ptrdiff_t>(used_state));
    }
    seq.input_ids.push_back(tok.sep_id());
    seq.valid = !seq.marker_pos.empty() && seq.input_ids.size() <= max_len;
    return seq;
}

std::size_t SequenceBuilder::pad_to_bucket(LayaSequence& seq, int64_t pad_id) {
    if (!seq.valid || seq.input_ids.empty()) return 0;
    static constexpr std::array<std::size_t, 4> kBuckets = {64, 128, 256, 512};
    std::size_t target = 512;
    for (std::size_t b : kBuckets) {
        if (seq.input_ids.size() <= b) {
            target = b;
            break;
        }
    }
    if (seq.input_ids.size() < target) {
        seq.input_ids.resize(target, pad_id);
    }
    return seq.input_ids.size();
}

double MultiQTypeCalibration::select_temperature(const LayaConfig& cfg,
                                                 const std::string& qtype_str,
                                                 std::size_t num_options) noexcept {
    if (qtype_str == "noul") return cfg.temp_noul_2;
    if (qtype_str == "score") return cfg.temp_score_3_5;
    if (num_options <= 2) return cfg.temp_choice_2;
    if (num_options <= 5) return cfg.temp_choice_3_5;
    if (num_options <= 10) return cfg.temp_choice_6_10;
    return cfg.temp_choice_11_plus;
}

std::vector<float> MultiQTypeCalibration::softmax_with_temperature(const std::vector<float>& logits,
                                                                   double temperature) {
    if (logits.empty() || !std::isfinite(temperature) || temperature <= 0.0) {
        return {};
    }
    double max_v = -std::numeric_limits<double>::infinity();
    for (float l : logits) {
        if (!std::isfinite(l)) return {};
        const double scaled = static_cast<double>(l) / temperature;
        if (scaled > max_v) max_v = scaled;
    }
    std::vector<double> exps(logits.size(), 0.0);
    double sum_e = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        exps[i] = std::exp((static_cast<double>(logits[i]) / temperature) - max_v);
        sum_e += exps[i];
    }
    std::vector<float> probs(logits.size(), 0.0f);
    if (sum_e <= 0.0 || !std::isfinite(sum_e)) return {};
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = static_cast<float>(exps[i] / sum_e);
    }
    return probs;
}

struct LayaEngine::Impl {
#if defined(__unix__) || defined(__QNXNTO__)
    mutable std::mutex mtx;
    std::string model_path;
    pid_t pid = -1;
    int to_fd = -1;
    int from_fd = -1;
    std::string read_buf;
    std::string last_err;
    bool active = false;

    static bool write_all(int fd, const char* data, std::size_t len) {
        std::size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            off += static_cast<std::size_t>(w);
        }
        return true;
    }

    bool read_line_timeout(std::string& out, int timeout_ms) {
        out.clear();
        while (out.size() < 4096) {
            const auto nl = read_buf.find('\n');
            if (nl != std::string::npos) {
                out = read_buf.substr(0, nl);
                read_buf.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            struct pollfd pfd{from_fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                last_err = (pr == 0) ? "poll_timeout" : (std::string("poll_err:") + std::strerror(errno));
                return false;
            }
            char tmp[256];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                last_err = std::string("read_err:") + std::strerror(errno);
                return false;
            }
            if (r == 0) {
                last_err = "worker_eof_before_ready";
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        last_err = "ready_line_too_long";
        return false;
    }

    bool read_exact_timeout(char* dst, std::size_t need, int timeout_ms) {
        while (read_buf.size() < need) {
            struct pollfd pfd{from_fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        std::memcpy(dst, read_buf.data(), need);
        read_buf.erase(0, need);
        return true;
    }

    bool start_unlocked() {
        stop_unlocked();
        std::signal(SIGPIPE, SIG_IGN);
        int in_fds[2]{-1, -1}, out_fds[2]{-1, -1};
        if (::pipe(in_fds) != 0 || ::pipe(out_fds) != 0) return false;
        pid = ::fork();
        if (pid < 0) { ::close(in_fds[0]); ::close(in_fds[1]); ::close(out_fds[0]); ::close(out_fds[1]); return false; }
        if (pid == 0) {
            (void)::dup2(in_fds[0], STDIN_FILENO);
            (void)::dup2(out_fds[1], STDOUT_FILENO);
            ::close(in_fds[0]); ::close(in_fds[1]); ::close(out_fds[0]); ::close(out_fds[1]);
            const char* env_worker = std::getenv("ORT_C_WORKER_PATH");
            if (env_worker && *env_worker) {
                ::execl(env_worker, "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            }
            ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            if (std::getenv("ORT_C_WORKER_ALLOW_TMP") != nullptr) {
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            }
            _exit(127);
        }
        ::close(in_fds[0]);
        ::close(out_fds[1]);
        to_fd = in_fds[1];
        from_fd = out_fds[0];
        std::string ready;
        if (!read_line_timeout(ready, 60000) || ready.rfind("READY", 0) != 0) {
            std::fprintf(stderr, "[laya_engine] worker startup failed: err=%s line=%s\n",
                         last_err.c_str(), ready.c_str());
            stop_unlocked();
            return false;
        }
        active = true;
        return true;
    }

    bool infer_laya(const LayaSequence& seq, std::vector<float>& logits_out) {
        std::lock_guard<std::mutex> lk(mtx);
#ifndef LADECIDE_HAS_BIN_PROTO
        (void)seq; (void)logits_out;
        return false;
#else
        constexpr int kMaxRestarts = 2;
        for (int attempt = 0; attempt <= kMaxRestarts; ++attempt) {
            if (!active || to_fd < 0 || from_fd < 0) {
                if (model_path.empty()) return false;
                if (attempt > 0) std::this_thread::sleep_for(std::chrono::milliseconds(50 << (attempt - 1)));
                if (!start_unlocked()) continue;
            }
            OrtBinReqHdr req{};
            req.magic = ORT_BIN_MAGIC;
            req.version = ORT_BIN_VERSION;
            req.cmd = ORT_BIN_CMD_INFER_LAYA;
            req.qtype = static_cast<uint32_t>(seq.qtype);
            req.k = static_cast<uint32_t>(seq.marker_pos.size());
            req.count = static_cast<uint32_t>(seq.input_ids.size());

            if (!write_all(to_fd, reinterpret_cast<const char*>(&req), sizeof(req)) ||
                !write_all(to_fd, reinterpret_cast<const char*>(seq.marker_pos.data()), seq.marker_pos.size() * sizeof(int64_t)) ||
                !write_all(to_fd, reinterpret_cast<const char*>(seq.input_ids.data()), seq.input_ids.size() * sizeof(int64_t))) {
                active = false;
                continue;
            }
            OrtBinRespHdr resp{};
            if (!read_exact_timeout(reinterpret_cast<char*>(&resp), sizeof(resp), 30000)) {
                active = false;
                continue;
            }
            if (resp.magic != ORT_BIN_MAGIC || resp.version != ORT_BIN_VERSION ||
                resp.status != ORT_BIN_STATUS_OK || resp.count != seq.marker_pos.size()) {
                return false;
            }
            logits_out.resize(resp.count);
            if (!read_exact_timeout(reinterpret_cast<char*>(logits_out.data()), resp.count * sizeof(float), 30000)) {
                logits_out.clear();
                active = false;
                continue;
            }
            return true;
        }
        return false;
#endif
    }

    void stop_unlocked() {
        active = false;
        read_buf.clear();
        if (to_fd >= 0) { ::close(to_fd); to_fd = -1; }
        if (from_fd >= 0) { ::close(from_fd); from_fd = -1; }
        if (pid > 0) {
            (void)::kill(pid, SIGTERM);
            int st = 0;
            (void)::waitpid(pid, &st, 0);
            pid = -1;
        }
    }

    ~Impl() {
        std::lock_guard<std::mutex> lk(mtx);
        stop_unlocked();
    }
#endif
};

LayaEngine::LayaEngine() : impl_(std::make_unique<Impl>()) {}
LayaEngine::~LayaEngine() = default;

bool LayaEngine::load_bundle(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(model_dir);
    if (!fs::is_directory(base, ec)) return false;

    const fs::path cfg_p = base / "config.json";
    const fs::path tok_p = base / "tokenizer.json";
    const fs::path fp16_p = base / "model_fp16.onnx";
    const fs::path fp32_p = base / "model.onnx";

    if (!fs::is_regular_file(cfg_p, ec) || !fs::is_regular_file(tok_p, ec)) return false;
    const fs::path model_p = fs::is_regular_file(fp16_p, ec) ? fp16_p : fp32_p;
    if (!fs::is_regular_file(model_p, ec)) return false;
    if (!verify_manifest_if_present(base)) return false;

    if (!load_laya_config_json(cfg_p.string(), cfg_)) return false;
    if (!tok_.load_from_file(tok_p.string())) return false;
    cfg_.tokenizer_path = tok_p.string();
    cfg_.model_path = model_p.string();

#if defined(__unix__) || defined(__QNXNTO__)
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->model_path = cfg_.model_path;
    loaded_ = impl_->start_unlocked();
    return loaded_;
#else
    loaded_ = false;
    return false;
#endif
}

LayaEvalResult LayaEngine::evaluate_noul(const std::string& question, const std::string& state) {
    return evaluate_choice(question, {"False", "True"}, state, "noul");
}

LayaEvalResult LayaEngine::evaluate_choice(const std::string& question,
                                           const std::vector<std::string>& options,
                                           const std::string& state,
                                           const std::string& qtype_str) {
    LayaEvalResult out;
    if (!loaded_) {
        out.reason = "LAYA_BUNDLE_NOT_LOADED";
        return out;
    }
    const auto seq = SequenceBuilder::build_choice(tok_, question, options, state, qtype_str, cfg_.max_seq_len);
    if (!seq.valid) {
        out.reason = "LAYA_SEQUENCE_INVALID";
        return out;
    }
    const auto t0 = std::chrono::steady_clock::now();
#if defined(__unix__) || defined(__QNXNTO__)
    if (!impl_->infer_laya(seq, out.raw_logits)) {
        out.reason = "LAYA_ORT_INFER_FAILED";
        return out;
    }
#else
    out.reason = "UNSUPPORTED_HOST_PLATFORM";
    return out;
#endif
    out.latency_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());

    const double temp = MultiQTypeCalibration::select_temperature(cfg_, qtype_str, options.size());
    out.probs = MultiQTypeCalibration::softmax_with_temperature(out.raw_logits, temp);
    if (out.probs.empty()) {
        out.reason = "LAYA_CALIBRATION_FAILED";
        return out;
    }

    float best_p = -1.0f;
    for (std::size_t i = 0; i < out.probs.size(); ++i) {
        if (out.probs[i] > best_p) {
            best_p = out.probs[i];
            out.best_index = i;
        }
    }
    if (qtype_str == "noul" && out.probs.size() >= 2) {
        out.p_yes = out.probs[1];
        out.allowed = (out.p_yes >= 0.5f);
    } else {
        out.p_yes = best_p;
        out.allowed = true;
    }
    out.ok = true;
    out.reason = "OK";
    return out;
}

} // namespace laya

