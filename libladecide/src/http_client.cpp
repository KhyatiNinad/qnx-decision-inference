/*
 * http_client.cpp - Hardened zero-dependency POSIX/-lsocket HTTP/1.1 client.
 * Enforces CRLF injection guard, 1 MiB response ceiling, IPv4/IPv6 brackets,
 * MSG_NOSIGNAL / EINTR handling, and Content-Length + chunked decoding.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "http_client.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#if defined(__unix__) || defined(__QNXNTO__)
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

constexpr std::size_t kMaxHttpResponseBytes = 1024u * 1024u;

bool has_crlf(const std::string& s) {
    return s.find('\r') != std::string::npos || s.find('\n') != std::string::npos;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const auto crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string size_str = raw.substr(pos, crlf - pos);
        const auto semi = size_str.find(';');
        if (semi != std::string::npos) size_str.resize(semi);
        char* end = nullptr;
        const unsigned long chunk_len = std::strtoul(size_str.c_str(), &end, 16);
        if (end == size_str.c_str()) return false;
        pos = crlf + 2;
        if (chunk_len == 0) return true;
        if (pos + chunk_len + 2 > raw.size()) return false;
        if (out.size() + chunk_len > kMaxHttpResponseBytes) return false;
        out.append(raw, pos, chunk_len);
        pos += chunk_len;
        if (raw.compare(pos, 2, "\r\n") != 0) return false;
        pos += 2;
    }
    return false;
}

} // namespace

ParsedUrl parse_http_url(const std::string& url) {
    ParsedUrl out;
    if (url.rfind("http://", 0) != 0) return out;
    if (has_crlf(url)) return out;
    std::string rest = url.substr(7);
    const auto slash = rest.find('/');
    std::string authority = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    out.base_path = (slash == std::string::npos) ? "" : rest.substr(slash);
    if (authority.empty()) return out;

    if (authority.front() == '[') {
        const auto rb = authority.find(']');
        if (rb == std::string::npos || rb <= 1) return out;
        out.host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size()) {
            if (authority[rb + 1] != ':') return out;
            out.port = authority.substr(rb + 2);
        }
    } else {
        const auto colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            out.port = authority.substr(colon + 1);
        } else {
            out.host = authority;
        }
    }
    if (out.host.empty() || out.port.empty()) return out;
    for (unsigned char c : out.port) {
        if (!std::isdigit(c)) return ParsedUrl{};
    }
    out.valid = true;
    return out;
}

HttpResponse http_post_json(const std::string& url,
                            const std::string& json_body,
                            int timeout_ms) {
    HttpResponse resp;
#if !(defined(__unix__) || defined(__QNXNTO__))
    (void)url; (void)json_body; (void)timeout_ms;
    resp.error = "UNSUPPORTED_SOCKET_PLATFORM";
    return resp;
#else
    const ParsedUrl pu = parse_http_url(url);
    if (!pu.valid) {
        resp.error = "INVALID_OR_UNSAFE_URL";
        return resp;
    }
    const std::string path = pu.base_path.empty() ? "/" : pu.base_path;

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(pu.host.c_str(), pu.port.c_str(), &hints, &res) != 0 || !res) {
        resp.error = "DNS_RESOLVE_FAILED";
        return resp;
    }

    int fd = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        resp.error = "CONNECT_FAILED";
        return resp;
    }

    const std::string host_hdr = (pu.host.find(':') != std::string::npos)
                                     ? ("[" + pu.host + "]:" + pu.port)
                                     : (pu.host + ":" + pu.port);
    const std::string req =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: " + host_hdr + "\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n"
        "Content-Length: " + std::to_string(json_body.size()) + "\r\n\r\n" +
        json_body;

    std::size_t off = 0;
    int send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags = MSG_NOSIGNAL;
#endif
    while (off < req.size()) {
        const ssize_t w = ::send(fd, req.data() + off, req.size() - off, send_flags);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            ::close(fd);
            resp.error = "SEND_FAILED";
            return resp;
        }
        off += static_cast<std::size_t>(w);
    }

    std::string raw;
    char buf[4096];
    while (raw.size() < kMaxHttpResponseBytes) {
        struct pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            break;
        }
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        raw.append(buf, static_cast<std::size_t>(r));
    }
    ::close(fd);

    const auto hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        resp.error = "MALFORMED_HTTP_RESPONSE";
        return resp;
    }
    const std::string hdrs = raw.substr(0, hdr_end);
    const auto sp = hdrs.find(' ');
    if (sp == std::string::npos) {
        resp.error = "MISSING_HTTP_STATUS";
        return resp;
    }
    resp.status_code = std::atoi(hdrs.c_str() + sp + 1);
    const std::string raw_body = raw.substr(hdr_end + 4);
    const std::string low_hdrs = to_lower_ascii(hdrs);
    if (low_hdrs.find("transfer-encoding: chunked") != std::string::npos) {
        if (!decode_chunked_body(raw_body, resp.body)) {
            resp.error = "CHUNKED_DECODE_FAILED";
            return resp;
        }
    } else {
        resp.body = raw_body;
    }
    resp.ok = (resp.status_code >= 200 && resp.status_code < 300);
    if (!resp.ok) resp.error = "HTTP_STATUS_" + std::to_string(resp.status_code);
    return resp;
#endif
}

} // namespace laya
