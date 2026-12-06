/*
 * json_util.cpp - Shared dependency-free JSON, UTF-8, and SHA-256 helpers.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "json_util.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace laya {
namespace detail {

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return !out.empty();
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

std::size_t skip_ws(const std::string& s, std::size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

void encode_codepoint_utf8(unsigned int cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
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
                    encode_codepoint_utf8(cp, out);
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

namespace {

bool locate_key_value_pos(const std::string& json_text, const std::string& key, std::size_t& val_pos_out) {
    const std::string needle = "\"" + key + "\"";
    std::size_t pos = json_text.find(needle);
    while (pos != std::string::npos) {
        const std::size_t colon = skip_ws(json_text, pos + needle.size());
        if (colon < json_text.size() && json_text[colon] == ':') {
            val_pos_out = skip_ws(json_text, colon + 1);
            return val_pos_out < json_text.size();
        }
        pos = json_text.find(needle, pos + needle.size());
    }
    return false;
}

} // namespace

bool find_json_number(const std::string& json_text, const std::string& key, double& out) {
    std::size_t vpos = 0;
    if (!locate_key_value_pos(json_text, key, vpos)) return false;
    return parse_json_number(json_text, vpos, out);
}

bool find_json_string(const std::string& json_text, const std::string& key, std::string& out) {
    std::size_t vpos = 0;
    if (!locate_key_value_pos(json_text, key, vpos)) return false;
    if (json_text[vpos] != '"') return false;
    return parse_json_str(json_text, vpos, out);
}

bool find_json_bool(const std::string& json_text, const std::string& key, bool& out) {
    std::size_t vpos = 0;
    if (!locate_key_value_pos(json_text, key, vpos)) return false;
    if (json_text.compare(vpos, 4, "true") == 0) { out = true; return true; }
    if (json_text.compare(vpos, 5, "false") == 0) { out = false; return true; }
    return false;
}

bool find_json_value_slice(const std::string& json_text, const std::string& key, std::string& slice_out) {
    std::size_t vpos = 0;
    if (!locate_key_value_pos(json_text, key, vpos)) return false;
    const char ch = json_text[vpos];
    if (ch == '{') {
        const std::size_t end = find_matching_delim(json_text, vpos, '{', '}');
        if (end == std::string::npos) return false;
        slice_out = json_text.substr(vpos, end - vpos + 1);
        return true;
    }
    if (ch == '[') {
        const std::size_t end = find_matching_delim(json_text, vpos, '[', ']');
        if (end == std::string::npos) return false;
        slice_out = json_text.substr(vpos, end - vpos + 1);
        return true;
    }
    if (ch == '"') {
        std::size_t p = vpos;
        std::string tmp;
        if (!parse_json_str(json_text, p, tmp)) return false;
        slice_out = json_text.substr(vpos, p - vpos);
        return true;
    }
    std::size_t end = vpos;
    while (end < json_text.size() && json_text[end] != ',' && json_text[end] != '}' &&
           json_text[end] != ']' && !std::isspace(static_cast<unsigned char>(json_text[end]))) {
        ++end;
    }
    slice_out = json_text.substr(vpos, end - vpos);
    return !slice_out.empty();
}

std::string escape_json_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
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

} // namespace detail
} // namespace laya
