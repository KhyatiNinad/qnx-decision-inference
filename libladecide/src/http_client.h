/*
 * http_client.h - Hardened zero-dependency POSIX HTTP/1.1 client for localhost
 * and LAN decision backends (llama-server APK, /v1/systemone remote offload).
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <string>

namespace laya {

struct HttpResponse {
    bool ok = false;
    int status_code = 0;
    std::string body;
    std::string error;
};

struct ParsedUrl {
    bool valid = false;
    std::string host;
    std::string port = "80";
    std::string base_path;
};

ParsedUrl parse_http_url(const std::string& url);

HttpResponse http_post_json(const std::string& url,
                            const std::string& json_body,
                            int timeout_ms = 10000);

} // namespace laya
