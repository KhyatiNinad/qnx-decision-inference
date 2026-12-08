/*
 * scorer.cpp - Scorer and Decider with ONNX Runtime IPC worker (fail-closed).
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "ladecide.h"

#ifdef LADECIDE_HAS_BIN_PROTO
#include "ort_bin_proto.h"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(__unix__) || defined(__QNXNTO__)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

constexpr std::size_t kMaxFeatures = 64;
constexpr std::size_t kMaxLineBytes = 65536;

#if defined(__unix__) || defined(__QNXNTO__)
struct UniqueFd {
    int fd = -1;
    ~UniqueFd() { reset(); }
    void reset(int new_fd = -1) noexcept {
        if (fd >= 0) {
            ::close(fd);
        }
        fd = new_fd;
    }
    int release() noexcept {
        const int out = fd;
        fd = -1;
        return out;
    }
};

void set_cloexec(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags >= 0) {
        (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
}
#endif

} // namespace

struct Scorer::OrtImpl {
#if defined(__unix__) || defined(__QNXNTO__)
    mutable std::mutex mtx;
    std::string saved_model_path;
    pid_t pid = -1;
    int to_fd = -1;
    int from_fd = -1;
    std::string read_buf;
    bool active = false;

    static bool write_all(int fd, const char* data, std::size_t len) {
        std::size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(fd, data + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += static_cast<std::size_t>(w);
        }
        return true;
    }

    bool read_line_timeout(std::string& out, int timeout_ms) {
        out.clear();
        while (out.size() < kMaxLineBytes) {
            const auto nl = read_buf.find('\n');
            if (nl != std::string::npos) {
                out = read_buf.substr(0, nl);
                read_buf.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') {
                    out.pop_back();
                }
                return true;
            }
            struct pollfd pfd{};
            pfd.fd = from_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) {
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        return false;
    }

    bool read_exact_timeout(char* dst, std::size_t need, int timeout_ms) {
        while (read_buf.size() < need) {
            struct pollfd pfd{};
            pfd.fd = from_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) {
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        std::memcpy(dst, read_buf.data(), need);
        read_buf.erase(0, need);
        return true;
    }

    bool start(const std::string& model_path) {
        std::lock_guard<std::mutex> lock(mtx);
        saved_model_path = model_path;
        return start_unlocked();
    }

    bool start_unlocked() {
        stop_unlocked();

        std::signal(SIGPIPE, SIG_IGN);

        int in_fds[2]{-1, -1};
        int out_fds[2]{-1, -1};
        if (::pipe(in_fds) != 0) {
            return false;
        }
        UniqueFd in_r{in_fds[0]}, in_w{in_fds[1]};
        if (::pipe(out_fds) != 0) {
            return false;
        }
        UniqueFd out_r{out_fds[0]}, out_w{out_fds[1]};

        set_cloexec(in_r.fd);
        set_cloexec(in_w.fd);
        set_cloexec(out_r.fd);
        set_cloexec(out_w.fd);

        pid = ::fork();
        if (pid < 0) {
            pid = -1;
            return false;
        }
        if (pid == 0) {
            if (in_r.fd != STDIN_FILENO) {
                if (::dup2(in_r.fd, STDIN_FILENO) == -1) _exit(127);
            } else {
                const int fl = ::fcntl(STDIN_FILENO, F_GETFD);
                if (fl >= 0) (void)::fcntl(STDIN_FILENO, F_SETFD, fl & ~FD_CLOEXEC);
            }
            if (out_w.fd != STDOUT_FILENO) {
                if (::dup2(out_w.fd, STDOUT_FILENO) == -1) _exit(127);
            } else {
                const int fl = ::fcntl(STDOUT_FILENO, F_GETFD);
                if (fl >= 0) (void)::fcntl(STDOUT_FILENO, F_SETFD, fl & ~FD_CLOEXEC);
            }
            in_r.reset();
            in_w.reset();
            out_r.reset();
            out_w.reset();
            if (std::getenv("ORT_WORKER_VERBOSE") == nullptr) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDERR_FILENO);
                    ::close(devnull);
                }
            }

#ifdef LADECIDE_HAS_BIN_PROTO
            const char* env_worker = std::getenv("ORT_C_WORKER_PATH");
            if (env_worker && *env_worker) {
                ::execl(env_worker, "ort_c_worker", "--binary", saved_model_path.c_str(), nullptr);
            }
            ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--binary", saved_model_path.c_str(), nullptr);
            ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--binary", saved_model_path.c_str(), nullptr);
            if (std::getenv("ORT_C_WORKER_ALLOW_TMP") != nullptr) {
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--binary", saved_model_path.c_str(), nullptr);
            }
#else
            const char* env_worker = std::getenv("ORT_C_WORKER_PATH");
            if (env_worker && *env_worker) {
                ::execl(env_worker, "ort_c_worker", saved_model_path.c_str(), nullptr);
            }
            ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", saved_model_path.c_str(), nullptr);
            ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", saved_model_path.c_str(), nullptr);
            if (std::getenv("ORT_C_WORKER_ALLOW_TMP") != nullptr) {
                ::execl("/tmp/ort_c_worker", "ort_c_worker", saved_model_path.c_str(), nullptr);
            }
#endif
            _exit(127);
        }

        in_r.reset();
        out_w.reset();
        to_fd = in_w.release();
        from_fd = out_r.release();

        std::string ready_line;
        if (!read_line_timeout(ready_line, 60000) || ready_line.rfind("READY", 0) != 0) {
            stop_unlocked();
            return false;
        }
        active = true;
        return true;
    }

    bool infer(const std::vector<float>& features, float& logit_out) {
        std::lock_guard<std::mutex> lock(mtx);
        if (features.empty() || features.size() > kMaxFeatures) {
            return false;
        }
        for (float f : features) {
            if (!std::isfinite(f)) return false;
        }

        constexpr int kMaxRestarts = 3;
        for (int attempt = 0; attempt <= kMaxRestarts; ++attempt) {
            if (!active || to_fd < 0 || from_fd < 0) {
                if (saved_model_path.empty()) return false;
                if (attempt > 0) {
                    const int backoff_ms = 50 << std::min(attempt - 1, 3);
                    std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
                }
                if (!start_unlocked()) continue;
            }

#ifdef LADECIDE_HAS_BIN_PROTO
            OrtBinReqHdr req{};
            req.magic = ORT_BIN_MAGIC;
            req.version = ORT_BIN_VERSION;
            req.cmd = ORT_BIN_CMD_INFER_FLOAT;
            req.count = static_cast<uint32_t>(features.size());
            if (!write_all(to_fd, reinterpret_cast<const char*>(&req), sizeof(req)) ||
                !write_all(to_fd, reinterpret_cast<const char*>(features.data()), features.size() * sizeof(float))) {
                active = false;
                continue;
            }
            OrtBinRespHdr resp{};
            if (!read_exact_timeout(reinterpret_cast<char*>(&resp), sizeof(resp), 5000)) {
                active = false;
                continue;
            }
            if (resp.magic != ORT_BIN_MAGIC || resp.version != ORT_BIN_VERSION ||
                resp.status != ORT_BIN_STATUS_OK || resp.count == 0 || resp.count > kMaxFeatures) {
                return false;
            }
            std::vector<float> outs(resp.count);
            if (!read_exact_timeout(reinterpret_cast<char*>(outs.data()), resp.count * sizeof(float), 5000)) {
                active = false;
                continue;
            }
            if (!std::isfinite(outs[0])) return false;
            logit_out = outs[0];
            return true;
#else
            std::ostringstream oss;
            oss << std::setprecision(9);
            for (std::size_t i = 0; i < features.size(); ++i) {
                if (i > 0) oss << ' ';
                oss << features[i];
            }
            oss << '\n';
            const std::string wire = oss.str();

            if (!write_all(to_fd, wire.data(), wire.size())) {
                active = false;
                continue;
            }

            std::string line;
            if (!read_line_timeout(line, 5000)) {
                active = false;
                continue;
            }
            if (line.rfind("OK ", 0) != 0) {
                return false;
            }

            std::istringstream iss(line.substr(3));
            float parsed = 0.0f;
            if (!(iss >> parsed) || !std::isfinite(parsed)) {
                return false;
            }
            logit_out = parsed;
            return true;
#endif
        }
        return false;
    }

    void stop_unlocked() {
        active = false;
        read_buf.clear();
        if (to_fd >= 0) {
            ::close(to_fd);
            to_fd = -1;
        }
        if (from_fd >= 0) {
            ::close(from_fd);
            from_fd = -1;
        }
        if (pid > 0) {
            int status = 0;
            bool reaped = false;
            for (int i = 0; i < 20; ++i) {
                const pid_t w = ::waitpid(pid, &status, WNOHANG);
                if (w == pid || (w == -1 && errno != EINTR)) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (!reaped) {
                (void)::kill(pid, SIGTERM);
                for (int i = 0; i < 20; ++i) {
                    const pid_t w = ::waitpid(pid, &status, WNOHANG);
                    if (w == pid || (w == -1 && errno != EINTR)) {
                        reaped = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            if (!reaped) {
                (void)::kill(pid, SIGKILL);
                while (::waitpid(pid, &status, 0) == -1 && errno == EINTR) {
                }
            }
            pid = -1;
        }
    }

    ~OrtImpl() {
        std::lock_guard<std::mutex> lock(mtx);
        stop_unlocked();
    }
#endif
};

Scorer::Scorer() = default;
Scorer::~Scorer() = default;
Scorer::Scorer(Scorer&&) noexcept = default;
Scorer& Scorer::operator=(Scorer&&) noexcept = default;

bool Scorer::load_model(const std::string& model_path, bool allow_synthetic_fallback) {
    ort_.reset();
    ort_active_ = false;
    loaded_ = false;
    allow_fallback_ = allow_synthetic_fallback;
    model_path_.clear();

    if (model_path.empty()) {
        return false;
    }

#if defined(__unix__) || defined(__QNXNTO__)
    auto impl = std::make_unique<OrtImpl>();
    if (impl->start(model_path)) {
        ort_ = std::move(impl);
        ort_active_ = true;
        loaded_ = true;
        model_path_ = model_path;
        return true;
    }
#endif

    // Fail closed unless caller explicitly opted into offline synthetic fallback (unit tests / --demo).
    if (!allow_synthetic_fallback) {
        return false;
    }

    loaded_ = true;
    model_path_ = model_path;
    return true;
}

bool Scorer::try_score_logit(const std::vector<float>& features, float& logit_out) const {
    if (!loaded_ || features.empty() || features.size() > kMaxFeatures) {
        return false;
    }
    for (float f : features) {
        if (!std::isfinite(f)) {
            return false;
        }
    }

#if defined(__unix__) || defined(__QNXNTO__)
    if (ort_active_) {
        if (!ort_) {
            return false;
        }
        return ort_->infer(features, logit_out);
    }
#endif

    if (!allow_fallback_) {
        return false;
    }

    double weighted_sum = 0.0;
    for (std::size_t i = 0; i < features.size(); ++i) {
        const double weight = 0.6 + 0.15 * static_cast<double>(i % 4);
        weighted_sum += static_cast<double>(features[i]) * weight;
    }
    const double mean_weighted = weighted_sum / static_cast<double>(features.size());
    logit_out = static_cast<float>((mean_weighted - 0.5) * 4.0);
    return std::isfinite(logit_out);
}

float Scorer::score_logit(const std::vector<float>& features) const {
    float out = std::numeric_limits<float>::quiet_NaN();
    if (!try_score_logit(features, out)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return out;
}

Decider::Decider(float risk_threshold)
    : calibration_(-1.2, 0.1),
      threshold_((std::isfinite(risk_threshold) && risk_threshold >= 0.0f && risk_threshold <= 1.0f)
                     ? risk_threshold
                     : 0.5f) {}

bool Decider::set_threshold(float threshold) noexcept {
    if (!std::isfinite(threshold) || threshold < 0.0f || threshold > 1.0f) {
        return false;
    }
    threshold_ = threshold;
    return true;
}

bool Decider::load_model(const std::string& model_path, bool allow_synthetic_fallback) {
    return scorer_.load_model(model_path, allow_synthetic_fallback);
}

DecisionResult Decider::evaluate(const std::vector<float>& features) {
    DecisionResult res;
    res.raw_logit = 0.0f;
    res.risk_score = 1.0f;
    res.allowed = false;

    if (!scorer_.is_loaded()) {
        res.reason = "MODEL_NOT_LOADED";
        return res;
    }
    if (features.empty() || features.size() > kMaxFeatures) {
        res.reason = "INVALID_FEATURES";
        return res;
    }
    for (float f : features) {
        if (!std::isfinite(f)) {
            res.reason = "NON_FINITE_FEATURE";
            return res;
        }
    }

    float logit = 0.0f;
    if (!scorer_.try_score_logit(features, logit) || !std::isfinite(logit)) {
        res.reason = scorer_.using_onnxruntime() ? "ORT_INFER_FAILED" : "SCORER_FAILED";
        return res;
    }

    res.raw_logit = logit;
    res.risk_score = calibration_.calibrate(res.raw_logit);
    if (!std::isfinite(res.risk_score)) {
        res.risk_score = 1.0f;
        res.allowed = false;
        res.reason = "NON_FINITE_RISK";
        return res;
    }

    res.allowed = (res.risk_score < threshold_);
    if (res.allowed) {
        res.reason = scorer_.using_onnxruntime() ? "ORT_BELOW_THRESHOLD" : "SYNTHETIC_TEST_BELOW_THRESHOLD";
    } else {
        res.reason = scorer_.using_onnxruntime() ? "ORT_RISK_EXCEEDED" : "SYNTHETIC_TEST_RISK_EXCEEDED";
    }
    return res;
}

} // namespace laya
