/*
 * http_server.h - Hardened zero-dependency POSIX/-lsocket HTTP/1.1 Decision Server.
 * Serves GET /health, GET /v1/models, POST /v1/systemone, POST /v1/decisions.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include "decision_runtime.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

namespace laya {

class DecisionHttpServer {
public:
    static constexpr std::size_t kMaxBodyBytes = 1024u * 1024u; // 1 MiB strict ceiling

    explicit DecisionHttpServer(DecisionRuntime& runtime);
    ~DecisionHttpServer();

    DecisionHttpServer(const DecisionHttpServer&) = delete;
    DecisionHttpServer& operator=(const DecisionHttpServer&) = delete;

    bool start(std::uint16_t port, const std::string& bind_host = "127.0.0.1");
    void stop();
    bool is_running() const noexcept { return running_.load(); }
    std::uint16_t bound_port() const noexcept { return bound_port_.load(); }

    // Pure request-dispatch entry point (exposed for unit tests & socket loop)
    struct RawHttpReply {
        int status_code = 200;
        std::string status_text = "OK";
        std::string body_json;
    };
    RawHttpReply handle_http_request(const std::string& method,
                                     const std::string& path,
                                     const std::string& body);

private:
    void accept_loop();
    void handle_client(int client_fd);

    DecisionRuntime& runtime_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_req_{false};
    std::atomic<std::uint16_t> bound_port_{0};
    std::thread accept_thread_;
};

} // namespace laya
