/*
 * channel_server.cpp - QNX Neutrino Channel/Pulse server with host fallback.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "channel_server.h"

#include <cerrno>
#include <chrono>
#include <cstring>

#ifdef __QNXNTO__
#include <sys/dispatch.h>
#include <sys/neutrino.h>
#include <sys/siginfo.h>
#include <time.h>
#include <unistd.h>
#endif

namespace detinfer {

namespace {
constexpr std::uint64_t kDefaultTimeoutNs = 5000000000ULL; // 5s bounded IPC wait

#ifdef __QNXNTO__
constexpr std::int8_t kPulseShutdown = _PULSE_CODE_MINAVAIL + 1;

struct QnxInferMsg {
    std::uint64_t request_id;
    std::uint32_t count;
    std::uint8_t ok;
    std::uint8_t status;
    std::uint8_t reserved[2];
    double latency_us;
    float payload[ChannelServer::kMaxPayload];
};
#endif
} // namespace

ChannelServer::ChannelServer(std::string channel_name)
    : channel_name_(std::move(channel_name)) {}

ChannelServer::~ChannelServer() {
    stop();
}

bool ChannelServer::start(InferHandler handler) {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mtx_);
    if (running_.load() || !handler) {
        return false;
    }

#ifdef __QNXNTO__
    name_attach_t* attach = name_attach(nullptr, channel_name_.c_str(), 0);
    if (attach != nullptr) {
        name_attach_handle_ = attach;
        chid_ = attach->chid;
    } else {
        chid_ = ChannelCreate(_NTO_CHF_DISCONNECT | _NTO_CHF_UNBLOCK);
    }
    if (chid_ == -1) {
        return false;
    }
    coid_ = ConnectAttach(0, 0, chid_, _NTO_SIDE_CHANNEL, 0);
    if (coid_ == -1) {
        if (name_attach_handle_ != nullptr) {
            name_detach(static_cast<name_attach_t*>(name_attach_handle_), 0);
            name_attach_handle_ = nullptr;
        } else {
            ChannelDestroy(chid_);
        }
        chid_ = -1;
        return false;
    }
#endif

    handler_ = std::move(handler);
    running_.store(true);
    worker_ = std::thread(&ChannelServer::server_loop, this);
    return true;
}

void ChannelServer::stop() {
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mtx_);
    if (!running_.exchange(false)) {
        return;
    }

#ifdef __QNXNTO__
    if (coid_ != -1) {
        (void)MsgSendPulse(coid_, -1, kPulseShutdown, 0);
    }
#else
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        queue_cv_.notify_all();
    }
#endif

    if (worker_.joinable()) {
        worker_.join();
    }

#ifdef __QNXNTO__
    if (coid_ != -1) {
        (void)ConnectDetach(coid_);
        coid_ = -1;
    }
    if (name_attach_handle_ != nullptr) {
        (void)name_detach(static_cast<name_attach_t*>(name_attach_handle_), 0);
        name_attach_handle_ = nullptr;
        chid_ = -1;
    } else if (chid_ != -1) {
        (void)ChannelDestroy(chid_);
        chid_ = -1;
    }
#endif
}

bool ChannelServer::send_pulse(std::int8_t code, std::int32_t value) {
#ifdef __QNXNTO__
    if (code == kPulseShutdown || coid_ == -1 || !running_.load()) {
        return false;
    }
    return MsgSendPulse(coid_, -1, code, value) == 0;
#else
    (void)code;
    (void)value;
    return false;
#endif
}

InferResponse ChannelServer::submit(const InferRequest& req) {
    InferResponse resp;
    resp.request_id = req.request_id;
    resp.ok = false;
    resp.status = 0;

    if (req.inputs.size() > kMaxPayload) {
        resp.status = 3; // rejected: payload exceeds fixed wire capacity
        return resp;
    }

#ifdef __QNXNTO__
    if (!running_.load() || coid_ == -1) {
        return resp;
    }
    QnxInferMsg msg{};
    msg.request_id = req.request_id;
    msg.count = static_cast<std::uint32_t>(req.inputs.size());
    for (std::uint32_t i = 0; i < msg.count; ++i) {
        msg.payload[i] = req.inputs[i];
    }

    const std::uint64_t timeout_ns = (req.deadline_ns > 0) ? req.deadline_ns : kDefaultTimeoutNs;
    (void)TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_SEND | _NTO_TIMEOUT_REPLY,
                       nullptr, &timeout_ns, nullptr);

    QnxInferMsg reply{};
    if (MsgSend(coid_, &msg, sizeof(msg), &reply, sizeof(reply)) == -1) {
        return resp;
    }
    if (reply.count > kMaxPayload) {
        return resp;
    }
    resp.request_id = reply.request_id;
    resp.ok = (reply.ok != 0);
    resp.status = reply.status;
    resp.latency_us = reply.latency_us;
    resp.outputs.assign(reply.payload, reply.payload + reply.count);
    return resp;
#else
    PendingCall call;
    call.req = req;
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        if (!running_.load()) {
            return resp;
        }
        queue_.push(&call);
    }
    queue_cv_.notify_one();

    const std::uint64_t timeout_ns = (req.deadline_ns > 0) ? req.deadline_ns : kDefaultTimeoutNs;
    std::unique_lock<std::mutex> lk(call.mtx);
    if (!call.cv.wait_for(lk, std::chrono::nanoseconds(timeout_ns),
                          [&call] { return call.done; })) {
        // Mark timed out; remove from queue if still pending before stack frame unwinds.
        {
            std::lock_guard<std::mutex> qlock(queue_mtx_);
            std::queue<PendingCall*> filtered;
            while (!queue_.empty()) {
                PendingCall* p = queue_.front();
                queue_.pop();
                if (p != &call) {
                    filtered.push(p);
                }
            }
            queue_.swap(filtered);
        }
        return resp;
    }
    return call.resp;
#endif
}

void ChannelServer::server_loop() {
#ifdef __QNXNTO__
    union {
        struct _pulse pulse;
        QnxInferMsg msg;
    } buf{};

    while (running_.load()) {
        struct _msg_info msg_info{};
        int rcvid = MsgReceive(chid_, &buf, sizeof(buf), &msg_info);
        if (rcvid == -1) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (rcvid == 0) {
            if (buf.pulse.code == kPulseShutdown) {
                break;
            }
            if (buf.pulse.code == _PULSE_CODE_DISCONNECT) {
                (void)ConnectDetach(buf.pulse.scoid);
            } else if (buf.pulse.code == _PULSE_CODE_UNBLOCK) {
                (void)MsgError(buf.pulse.value.sival_int, EINTR);
            }
            continue;
        }

        struct _client_info cinfo{};
        if (ConnectClientInfo(msg_info.scoid, &cinfo, 0) != 0 || cinfo.pid <= 0 ||
            (cinfo.cred.euid != ::geteuid() && cinfo.cred.euid != 0)) {
            QnxInferMsg err_reply{};
            err_reply.request_id = buf.msg.request_id;
            err_reply.ok = 0;
            err_reply.status = 4; // unauthorized caller UID
            (void)MsgReply(rcvid, EPERM, &err_reply, sizeof(err_reply));
            continue;
        }

        // TIMING_CAVEAT: QEMU timing is relative only — not hardware-grade
        const auto t0 = std::chrono::steady_clock::now();
        InferRequest req;
        req.request_id = buf.msg.request_id;
        if (buf.msg.count > kMaxPayload) {
            QnxInferMsg err_reply{};
            err_reply.request_id = req.request_id;
            err_reply.ok = 0;
            err_reply.status = 3;
            (void)MsgReply(rcvid, EOK, &err_reply, sizeof(err_reply));
            continue;
        }
        req.inputs.assign(buf.msg.payload, buf.msg.payload + buf.msg.count);

        InferResponse resp = handler_ ? handler_(req) : InferResponse{};
        const auto t1 = std::chrono::steady_clock::now();
        resp.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (resp.ok && resp.status == 0) {
            resp.status = 1;
        }

        QnxInferMsg reply{};
        reply.request_id = resp.request_id;
        if (resp.outputs.size() > kMaxPayload) {
            reply.ok = 0;
            reply.status = 0;
            reply.count = 0;
        } else {
            reply.ok = resp.ok ? 1 : 0;
            reply.status = resp.status;
            reply.count = static_cast<std::uint32_t>(resp.outputs.size());
            for (std::uint32_t i = 0; i < reply.count; ++i) {
                reply.payload[i] = resp.outputs[i];
            }
        }
        reply.latency_us = resp.latency_us;

        if (MsgReply(rcvid, EOK, &reply, sizeof(reply)) == 0 && resp.ok) {
            processed_count_.fetch_add(1);
        }
    }
#else
    while (true) {
        PendingCall* call = nullptr;
        {
            std::unique_lock<std::mutex> lock(queue_mtx_);
            queue_cv_.wait(lock, [this] {
                return !running_.load() || !queue_.empty();
            });
            if (!running_.load() && queue_.empty()) {
                break;
            }
            call = queue_.front();
            queue_.pop();
        }

        // TIMING_CAVEAT: QEMU timing is relative only — not hardware-grade
        const auto t0 = std::chrono::steady_clock::now();
        InferResponse resp = handler_ ? handler_(call->req) : InferResponse{};
        const auto t1 = std::chrono::steady_clock::now();
        resp.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (resp.ok) {
            if (resp.status == 0) {
                resp.status = 1;
            }
            processed_count_.fetch_add(1);
        }

        {
            std::lock_guard<std::mutex> lk(call->mtx);
            call->resp = std::move(resp);
            call->done = true;
        }
        call->cv.notify_one();
    }
#endif
}

InferResponse ChannelServer::submit_named(const std::string& channel_name, const InferRequest& req) {
    InferResponse resp;
    resp.request_id = req.request_id;
#ifdef __QNXNTO__
    if (req.inputs.empty() || req.inputs.size() > kMaxPayload) {
        return resp;
    }
    const int coid = name_open(channel_name.c_str(), 0);
    if (coid == -1) {
        return resp;
    }
    QnxInferMsg msg{};
    msg.request_id = req.request_id;
    msg.count = static_cast<std::uint32_t>(req.inputs.size());
    for (std::size_t i = 0; i < req.inputs.size(); ++i) {
        msg.payload[i] = req.inputs[i];
    }
    QnxInferMsg reply{};
    const std::uint64_t timeout_ns = (req.deadline_ns > 0) ? req.deadline_ns : kDefaultTimeoutNs;
    (void)TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_SEND | _NTO_TIMEOUT_REPLY, nullptr, &timeout_ns, nullptr);
    const int rc = MsgSend(coid, &msg, sizeof(msg), &reply, sizeof(reply));
    (void)name_close(coid);
    if (rc == -1 || reply.count > kMaxPayload) {
        return resp;
    }
    resp.request_id = reply.request_id;
    resp.ok = (reply.ok != 0);
    resp.status = reply.status;
    resp.latency_us = reply.latency_us;
    resp.outputs.assign(reply.payload, reply.payload + reply.count);
#else
    (void)channel_name;
#endif
    return resp;
}

} // namespace detinfer
