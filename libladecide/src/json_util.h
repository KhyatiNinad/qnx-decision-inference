/*
 * json_util.h - Shared dependency-free JSON/SHA-256 helpers for libladecide.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace laya {
namespace detail {

bool read_file_bytes(const std::string& path, std::string& out);
std::string sha256_file_hex(const std::string& path);

std::size_t skip_ws(const std::string& s, std::size_t i);
bool parse_json_str(const std::string& s, std::size_t& pos, std::string& out);
bool parse_json_number(const std::string& s, std::size_t& pos, double& out);
std::size_t find_matching_delim(const std::string& s, std::size_t open_pos, char open_ch, char close_ch);
bool find_json_number(const std::string& json_text, const std::string& key, double& out);
bool find_json_string(const std::string& json_text, const std::string& key, std::string& out);
bool find_json_bool(const std::string& json_text, const std::string& key, bool& out);
bool find_json_value_slice(const std::string& json_text, const std::string& key, std::string& slice_out);
std::string escape_json_str(const std::string& s);

void encode_codepoint_utf8(unsigned int cp, std::string& out);
std::vector<std::string> split_utf8_chars(const std::string& s);

} // namespace detail
} // namespace laya
