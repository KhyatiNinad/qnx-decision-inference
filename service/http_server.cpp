/*
 * http_server.cpp - Hardened zero-dependency POSIX/-lsocket HTTP/1.1 server
 * for /v1/systemone and /v1/decisions on QNX 8.0 and Linux hosts.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "http_server.h"
#include "../libladecide/src/json_util.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>

#if defined(__unix__) || defined(__QNXNTO__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

constexpr std::size_t kMaxHeaderBytes = 16384u;

std::string to_lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string make_error_json(const std::string& code, const std::string& detail_msg) {
    return "{\"ok\":false,\"abstained\":true,\"error\":\"" +
           detail::escape_json_str(code) + "\",\"detail\":\"" +
           detail::escape_json_str(detail_msg) + "\"}";
}

} // namespace

DecisionHttpServer::DecisionHttpServer(DecisionRuntime& runtime) : runtime_(runtime) {}
DecisionHttpServer::~DecisionHttpServer() { stop(); }

DecisionHttpServer::RawHttpReply DecisionHttpServer::handle_http_request(const std::string& method,
                                                                         const std::string& path,
                                                                         const std::string& body) {
    if (method == "GET" && (path == "/health" || path == "/healthz")) {
        return {200, "OK",
                "{\"status\":\"ok\",\"models\":" +
                    std::to_string(runtime_.registry().list_entries().size()) +
                    ",\"active_tier\":" + std::to_string(runtime_.current_tier_index()) + "}"};
    }

    if (method == "GET" && path == "/v1/models") {
        std::ostringstream oss;
        oss << "{\"models\":[";
        const auto entries = runtime_.registry().list_entries();
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) oss << ",";
            const auto& e = entries[i];
            oss << "{\"id\":\"" << detail::escape_json_str(e.id) << "\""
                << ",\"family\":\"" << detail::escape_json_str(e.family_adapter) << "\""
                << ",\"tokenizer\":\"" << detail::escape_json_str(e.tokenizer) << "\""
                << ",\"backend\":\"" << detail::escape_json_str(e.backend) << "\""
                << ",\"license\":\"" << detail::escape_json_str(e.license) << "\""
                << ",\"min_ram_mb\":" << e.min_ram_mb
                << ",\"min_vram_mb\":" << e.min_vram_mb << "}";
        }
        oss << "]}";
        return {200, "OK", oss.str()};
    }

    if (method != "POST" || (path != "/v1/systemone" && path != "/v1/decisions")) {
        return {404, "Not Found", make_error_json("NOT_FOUND", "Unknown route: " + path)};
    }

    if (body.size() > kMaxBodyBytes) {
        return {413, "Payload Too Large", make_error_json("PAYLOAD_TOO_LARGE", "Max 1 MiB body exceeded")};
    }

    DecisionRequestIR req;
    std::string parse_err;
    if (!parse_decision_request_json(body, req, parse_err)) {
        return {400, "Bad Request", make_error_json("BAD_REQUEST", parse_err)};
    }

    // Check restricted SPDX licence eagerly if caller targeted a restricted model directly
    ModelManifestEntry resolved;
    if (runtime_.registry().resolve(req.model, resolved)) {
        std::string lic_err;
        if (!runtime_.registry().license_policy().is_allowed(resolved.license, lic_err)) {
            return {403, "Forbidden", make_error_json("LICENSE_FORBIDDEN", lic_err)};
        }
    }

    const DecisionResponseIR resp = runtime_.evaluate(req);
    if (resp.reason == "QUEUE_FULL") {
        return {429, "Too Many Requests", response_ir_to_json(resp)};
    }
    if (resp.reason.rfind("RESTRICTED_LICENSE", 0) == 0 || resp.reason.rfind("UNAPPROVED_SPDX", 0) == 0) {
        return {403, "Forbidden", response_ir_to_json(resp)};
    }
    return {200, "OK", response_ir_to_json(resp)};
}

bool DecisionHttpServer::start(std::uint16_t port, const std::string& bind_host) {
#if !(defined(__unix__) || defined(__QNXNTO__))
    (void)port; (void)bind_host;
    return false;
#else
    if (running_.load()) return true;

    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (bind_host == "0.0.0.0" || bind_host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return false;
    }

    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 32) != 0) {
        ::close(fd);
        return false;
    }

    struct sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
        bound_port_.store(ntohs(bound.sin_port));
    } else {
        bound_port_.store(port);
    }

    listen_fd_ = fd;
    stop_req_.store(false);
    running_.store(true);
    accept_thread_ = std::thread(&DecisionHttpServer::accept_loop, this);
    return true;
#endif
}

void DecisionHttpServer::stop() {
#if defined(__unix__) || defined(__QNXNTO__)
    stop_req_.store(true);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    running_.store(false);
    bound_port_.store(0);
#endif
}

void DecisionHttpServer::accept_loop() {
#if defined(__unix__) || defined(__QNXNTO__)
    while (!stop_req_.load()) {
        struct pollfd pfd{listen_fd_, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 50);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            if (pr < 0) break;
            continue;
        }
        struct sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int cfd = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        handle_client(cfd);
        ::close(cfd);
    }
#endif
}

void DecisionHttpServer::handle_client(int client_fd) {
#if !(defined(__unix__) || defined(__QNXNTO__))
    (void)client_fd;
#else
    struct timeval tv{5, 0};
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string buf;
    char tmp[4096];
    std::size_t hdr_end = std::string::npos;
    while (buf.size() < kMaxHeaderBytes) {
        const ssize_t r = ::recv(client_fd, tmp, sizeof(tmp), 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return;
        }
        buf.append(tmp, static_cast<std::size_t>(r));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
    }

    auto send_reply = [&](const RawHttpReply& rep) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << rep.status_code << " " << rep.status_text << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << rep.body_json.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << rep.body_json;
        const std::string s = oss.str();
        std::size_t off = 0;
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        while (off < s.size()) {
            const ssize_t w = ::send(client_fd, s.data() + off, s.size() - off, flags);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                break;
            }
            off += static_cast<std::size_t>(w);
        }
    };

    if (hdr_end == std::string::npos) {
        send_reply({400, "Bad Request", make_error_json("BAD_HEADERS", "Header limit exceeded")});
        return;
    }

    const std::string hdrs = buf.substr(0, hdr_end);
    const auto first_crlf = hdrs.find("\r\n");
    const std::string req_line = (first_crlf == std::string::npos) ? hdrs : hdrs.substr(0, first_crlf);

    std::istringstream rl(req_line);
    std::string method, target, http_ver;
    if (!(rl >> method >> target >> http_ver) ||
        http_ver.rfind("HTTP/1.", 0) != 0) {
        send_reply({400, "Bad Request", make_error_json("BAD_REQUEST_LINE", "Malformed HTTP request line")});
        return;
    }

    // Parse Content-Length strictly
    std::size_t content_len = 0;
    const std::string low_hdrs = to_lower_str(hdrs);
    const auto cl_pos = low_hdrs.find("\r\ncontent-length:");
    if (cl_pos != std::string::npos) {
        const auto val_start = cl_pos + 17;
        const auto val_end = low_hdrs.find("\r\n", val_start);
        const std::string cl_str = low_hdrs.substr(
            val_start, (val_end == std::string::npos) ? std::string::npos : (val_end - val_start));
        char* endp = nullptr;
        errno = 0;
        const unsigned long long cl_val = std::strtoull(cl_str.c_str(), &endp, 10);
        if (endp == cl_str.c_str() || errno == ERANGE) {
            send_reply({400, "Bad Request", make_error_json("BAD_CONTENT_LENGTH", "Invalid Content-Length")});
            return;
        }
        if (cl_val > kMaxBodyBytes) {
            send_reply({413, "Payload Too Large", make_error_json("PAYLOAD_TOO_LARGE", "Max 1 MiB body exceeded")});
            return;
        }
        content_len = static_cast<std::size_t>(cl_val);
    }

    std::string body = buf.substr(hdr_end + 4);
    while (body.size() < content_len) {
        const std::size_t need = std::min<std::size_t>(sizeof(tmp), content_len - body.size());
        const ssize_t r = ::recv(client_fd, tmp, need, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            send_reply({400, "Bad Request", make_error_json("TRUNCATED_BODY", "Incomplete HTTP body")});
            return;
        }
        body.append(tmp, static_cast<std::size_t>(r));
    }
    if (body.size() > content_len) body.resize(content_len);

    // Strip optional query string
    const auto qm = target.find('?');
    const std::string clean_path = (qm == std::string::npos) ? target : target.substr(0, qm);

    send_reply(handle_http_request(method, clean_path, body));
#endif
}

} // namespace laya
