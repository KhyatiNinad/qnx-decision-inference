/*
 * channel_server.h - QNX Neutrino Channel/Pulse server with host fallback.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace detinfer {

struct InferRequest {
    std::uint64_t request_id = 0;
    std::uint64_t deadline_ns = 0; // Optional relative timeout (0 = default 5s)
    std::vector<float> inputs;
};

struct InferResponse {
    std::uint64_t request_id = 0;
    std::vector<float> outputs;
    double latency_us = 0.0;
    bool ok = false;
    std::uint8_t status = 0; // 0 = error, 1 = ok, 2 = degraded, 3 = rejected
};

using InferHandler = std::function<InferResponse(const InferRequest&)>;

class ChannelServer {
public:
    static constexpr std::size_t kMaxPayload = 64;

    explicit ChannelServer(std::string channel_name = "detinfer_ch");
    ~ChannelServer();

    ChannelServer(const ChannelServer&) = delete;
    ChannelServer& operator=(const ChannelServer&) = delete;

    bool start(InferHandler handler);
    void stop();
    bool is_running() const noexcept { return running_.load(); }

    // Synchronous request submission (uses MsgSend with TimerTimeout on QNX, bounded queue on host).
    InferResponse submit(const InferRequest& req);

    // Connect to an external named QNX ChannelServer process and submit one request (QNX only).
    static InferResponse submit_named(const std::string& channel_name, const InferRequest& req);

    // Send an asynchronous user pulse (rejects reserved internal shutdown pulse code).
    bool send_pulse(std::int8_t code, std::int32_t value);

    const std::string& channel_name() const noexcept { return channel_name_; }
    std::uint64_t processed_count() const noexcept { return processed_count_.load(); }

private:
    void server_loop();

    std::string channel_name_;
    InferHandler handler_;
    std::atomic<bool> running_{false};
    std::atomic<std::uint64_t> processed_count_{0};
    std::mutex lifecycle_mtx_;
    std::thread worker_;

#ifdef __QNXNTO__
    void* name_attach_handle_ = nullptr; // name_attach_t* when attached
    int chid_ = -1;
    int coid_ = -1;
#else
    struct PendingCall {
        InferRequest req;
        InferResponse resp;
        bool done = false;
        std::mutex mtx;
        std::condition_variable cv;
    };
    std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    std::queue<PendingCall*> queue_;
#endif
};

} // namespace detinfer
