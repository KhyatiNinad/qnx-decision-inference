/*
 * detinfer: Deterministic ONNX Runtime Inference Daemon for QNX 8.0
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 *
 * Implements bounded-latency, pre-allocated arena inference for agent
 * runtime decisions and deadline-bounded gates.
 */

#include "admission.h"
#include "arena.h"
#include "channel_server.h"
#include "latency_tracker.h"
#include "ort_bin_proto.h"
#include "shm_tensor.h"
#include "trace_markers.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __QNXNTO__
#include <sys/mman.h>
#include <sys/neutrino.h>
#endif

#if defined(__unix__) || defined(__QNXNTO__)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

constexpr std::size_t kArenaBytes = 1024 * 1024; // 1 MiB fixed pre-allocated arena
constexpr std::size_t kInputDim = 8;

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) {
    g_stop_requested = 1;
}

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

class OrtWorkerClient {
public:
    ~OrtWorkerClient() { close(); }

    bool start(const std::string& model_path, bool enable_shm = false) {
        std::lock_guard<std::mutex> lock(mtx_);
        model_path_ = model_path;
        use_shm_ = enable_shm;
        if (use_shm_) {
            const std::string slot = "/detinfer_shm_" + std::to_string(static_cast<long>(::getpid()));
            if (!shm_.create(slot, ORT_SHM_MAX_FLOATS)) {
                use_shm_ = false;
            }
        }
        return start_unlocked();
    }

    bool start_unlocked() {
        close_unlocked();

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

        pid_ = ::fork();
        if (pid_ < 0) {
            pid_ = -1;
            return false;
        }
        if (pid_ == 0) {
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

            const char* env_worker = std::getenv("ORT_C_WORKER_PATH");
            const char* shm_arg = use_shm_ ? shm_.name().c_str() : nullptr;
            if (use_shm_ && shm_arg && *shm_arg) {
                if (env_worker && *env_worker) {
                    ::execl(env_worker, "ort_c_worker", "--binary", "--shm", shm_arg, model_path_.c_str(), nullptr);
                }
                ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--binary", "--shm", shm_arg, model_path_.c_str(), nullptr);
                ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--binary", "--shm", shm_arg, model_path_.c_str(), nullptr);
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--binary", "--shm", shm_arg, model_path_.c_str(), nullptr);
                ::execlp("ort_c_worker", "ort_c_worker", "--binary", "--shm", shm_arg, model_path_.c_str(), nullptr);
            } else {
                if (env_worker && *env_worker) {
                    ::execl(env_worker, "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
                }
                ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
                ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
                ::execlp("ort_c_worker", "ort_c_worker", "--binary", model_path_.c_str(), nullptr);
            }
            _exit(127);
        }

        in_r.reset();
        out_w.reset();
        to_fd_ = in_w.release();
        from_fd_ = out_r.release();

        std::string line;
        if (!read_line_timeout(line, 60000) || line.rfind("READY", 0) != 0) {
            close_unlocked();
            return false;
        }
        active_ = true;
        return true;
    }

    bool infer(const float* data, std::size_t n, std::vector<float>& outputs_out) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (n == 0 || n > 64) {
            return false;
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(data[i])) {
                return false;
            }
        }

        constexpr int kMaxRestarts = 3;
        for (int attempt = 0; attempt <= kMaxRestarts; ++attempt) {
            if (!active_ || to_fd_ < 0 || from_fd_ < 0) {
                if (model_path_.empty()) return false;
                if (attempt > 0) {
                    const int backoff_ms = 50 << std::min(attempt - 1, 3);
                    std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
                }
                if (!start_unlocked()) continue;
            }

            OrtBinReqHdr req{};
            req.magic = ORT_BIN_MAGIC;
            req.version = ORT_BIN_VERSION;
            req.count = static_cast<uint32_t>(n);

            if (use_shm_ && shm_.is_open() && n <= shm_.capacity()) {
                std::memcpy(shm_.data(), data, n * sizeof(float));
                req.cmd = ORT_BIN_CMD_INFER_SHM;
                if (!write_all(to_fd_, reinterpret_cast<const char*>(&req), sizeof(req))) {
                    active_ = false;
                    continue;
                }
            } else {
                req.cmd = ORT_BIN_CMD_INFER_FLOAT;
                if (!write_all(to_fd_, reinterpret_cast<const char*>(&req), sizeof(req)) ||
                    !write_all(to_fd_, reinterpret_cast<const char*>(data), n * sizeof(float))) {
                    active_ = false;
                    continue;
                }
            }

            OrtBinRespHdr resp{};
            if (!read_exact_timeout(reinterpret_cast<char*>(&resp), sizeof(resp), 5000)) {
                active_ = false;
                continue;
            }
            if (resp.magic != ORT_BIN_MAGIC || resp.version != ORT_BIN_VERSION ||
                resp.status != ORT_BIN_STATUS_OK || resp.count == 0 || resp.count > 64) {
                return false;
            }
            outputs_out.resize(resp.count);
            if (!read_exact_timeout(reinterpret_cast<char*>(outputs_out.data()),
                                    resp.count * sizeof(float), 5000)) {
                outputs_out.clear();
                active_ = false;
                continue;
            }
            for (float v : outputs_out) {
                if (!std::isfinite(v)) {
                    outputs_out.clear();
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mtx_);
        close_unlocked();
    }

    bool active() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return active_;
    }

private:
    static bool write_all(int fd, const char* buf, std::size_t len) {
        std::size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(fd, buf + off, len - off);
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
        constexpr std::size_t kMaxLineBytes = 65536;
        while (out.size() < kMaxLineBytes) {
            const auto nl = read_buf_.find('\n');
            if (nl != std::string::npos) {
                out = read_buf_.substr(0, nl);
                read_buf_.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') {
                    out.pop_back();
                }
                return true;
            }
            struct pollfd pfd{};
            pfd.fd = from_fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd_, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) {
                return false;
            }
            read_buf_.append(tmp, static_cast<std::size_t>(r));
        }
        return false;
    }

    bool read_exact_timeout(char* dst, std::size_t need, int timeout_ms) {
        while (read_buf_.size() < need) {
            struct pollfd pfd{};
            pfd.fd = from_fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd_, tmp, sizeof(tmp));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) {
                return false;
            }
            read_buf_.append(tmp, static_cast<std::size_t>(r));
        }
        std::memcpy(dst, read_buf_.data(), need);
        read_buf_.erase(0, need);
        return true;
    }

    void close_unlocked() {
        active_ = false;
        read_buf_.clear();
        if (to_fd_ >= 0) {
            ::close(to_fd_);
            to_fd_ = -1;
        }
        if (from_fd_ >= 0) {
            ::close(from_fd_);
            from_fd_ = -1;
        }
        if (pid_ > 0) {
            int status = 0;
            bool reaped = false;
            for (int attempt = 0; attempt < 20; ++attempt) {
                const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                if (w == pid_ || (w == -1 && errno != EINTR)) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (!reaped) {
                (void)::kill(pid_, SIGTERM);
                for (int attempt = 0; attempt < 20; ++attempt) {
                    const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                    if (w == pid_ || (w == -1 && errno != EINTR)) {
                        reaped = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            if (!reaped) {
                (void)::kill(pid_, SIGKILL);
                while (::waitpid(pid_, &status, 0) == -1 && errno == EINTR) {
                }
            }
            pid_ = -1;
        }
    }

    mutable std::mutex mtx_;
    std::string model_path_;
    pid_t pid_ = -1;
    int to_fd_ = -1;
    int from_fd_ = -1;
    std::string read_buf_;
    bool active_ = false;
    bool use_shm_ = false;
    detinfer::ShmTensorRegion shm_;
};
#endif

// Explicit synthetic demo kernel (only used when --demo is invoked without --model).
detinfer::InferResponse run_synthetic_demo_step(detinfer::ArenaAllocator& arena,
                                                const detinfer::InferRequest& req) {
    arena.reset();
    detinfer::InferResponse resp;
    resp.request_id = req.request_id;
    const std::size_t n = req.inputs.size();
    if (n == 0) {
        resp.ok = false;
        return resp;
    }
    float* scratch = arena.allocate_array<float>(n);
    float* out_buf = arena.allocate_array<float>(2);
    if (!scratch || !out_buf) {
        resp.ok = false;
        return resp;
    }
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float w = 0.125f * static_cast<float>((i % 4) + 1);
        scratch[i] = req.inputs[i] * w;
        acc0 += scratch[i];
        acc1 += scratch[i] * ((i % 2 == 0) ? 1.0f : -0.5f);
    }
    out_buf[0] = 1.0f / (1.0f + std::exp(-acc0));
    out_buf[1] = 1.0f / (1.0f + std::exp(-acc1));
    resp.outputs.assign(out_buf, out_buf + 2);
    resp.ok = true;
    resp.status = 1;
    return resp;
}

int run_demo(const std::string& model_path) {
    std::cout << "[detinfer] Running --demo: 5 deterministic zero-alloc inference steps\n";

    detinfer::ArenaAllocator worker_arena(kArenaBytes);
    std::atomic<std::size_t> last_arena_used{0};
    std::atomic<std::size_t> peak_arena_used{0};
    detinfer::ChannelServer server("detinfer_demo");

#if defined(__unix__) || defined(__QNXNTO__)
    OrtWorkerClient ort_worker;
    if (!model_path.empty()) {
        if (!ort_worker.start(model_path)) {
            std::cerr << "[detinfer] Failed to start ort_c_worker for model: " << model_path << "\n";
            return 1;
        }
        std::cout << "[detinfer] Loaded ONNX model via ort_c_worker (ORT 1.24.4 C API): "
                  << model_path << "\n";
    }
#else
    if (!model_path.empty()) {
        std::cerr << "[detinfer] ONNX worker subprocess is unsupported on non-POSIX hosts.\n";
        return 1;
    }
#endif

    if (!server.start([&](const detinfer::InferRequest& req) -> detinfer::InferResponse {
            detinfer::InferResponse resp;
            resp.request_id = req.request_id;
#if defined(__unix__) || defined(__QNXNTO__)
            if (!model_path.empty()) {
                if (!ort_worker.active()) {
                    resp.ok = false;
                    return resp;
                }
                worker_arena.reset();
                const std::size_t n = req.inputs.size();
                if (n == 0) {
                    resp.ok = false;
                    return resp;
                }
                float* in_buf = worker_arena.allocate_array<float>(n);
                if (!in_buf) {
                    resp.ok = false;
                    return resp;
                }
                for (std::size_t i = 0; i < n; ++i) in_buf[i] = req.inputs[i];
                if (!ort_worker.infer(in_buf, n, resp.outputs)) {
                    resp.ok = false;
                    return resp;
                }
                resp.ok = true;
                resp.status = 1;
                last_arena_used.store(worker_arena.used());
                peak_arena_used.store(worker_arena.peak_used());
                return resp;
            }
#endif
            resp = run_synthetic_demo_step(worker_arena, req);
            last_arena_used.store(worker_arena.used());
            peak_arena_used.store(worker_arena.peak_used());
            return resp;
        })) {
        std::cerr << "[detinfer] Failed to start ChannelServer\n";
        return 1;
    }

    std::vector<double> latencies_us;
    latencies_us.reserve(5);

    for (std::uint64_t step = 1; step <= 5; ++step) {
        detinfer::InferRequest req;
        req.request_id = step;
        req.inputs.resize(kInputDim);
        for (std::size_t j = 0; j < kInputDim; ++j) {
            req.inputs[j] = 0.1f * static_cast<float>(step + j);
        }

        // TIMING_CAVEAT: QEMU timing is relative only — not hardware-grade
        const auto t0 = std::chrono::steady_clock::now();
        const detinfer::InferResponse resp = server.submit(req);
        const auto t1 = std::chrono::steady_clock::now();
        const double roundtrip_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        latencies_us.push_back(roundtrip_us);

        std::cout << std::fixed << std::setprecision(3)
                  << "  step=" << step
                  << " ok=" << (resp.ok ? "true" : "false")
                  << " out=[" << (resp.outputs.size() > 0 ? resp.outputs[0] : 0.0f)
                  << ", " << (resp.outputs.size() > 1 ? resp.outputs[1] : 0.0f) << "]"
                  << " arena_used=" << last_arena_used.load() << "B"
                  << " latency_us=" << roundtrip_us << "\n";
        if (!resp.ok) {
            server.stop();
            std::cerr << "[detinfer] Inference failed on step " << step << "\n";
            return 1;
        }
    }

    server.stop();

    const auto minmax = std::minmax_element(latencies_us.begin(), latencies_us.end());
    const double sum = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0);
    const double avg = sum / static_cast<double>(latencies_us.size());

    std::cout << std::fixed << std::setprecision(3)
              << "[detinfer] Stats: steps=" << latencies_us.size()
              << " min_us=" << *minmax.first
              << " avg_us=" << avg
              << " max_us=" << *minmax.second
              << " peak_arena_bytes=" << peak_arena_used.load() << "\n";
    return 0;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--demo] [--model <path.onnx>] [--channel <name>] [--pin-cpu <mask>] [--prio <1..255>]\n"
              << "       [--p99-budget-us <us>] [--shm] [--batch-wait-ms <ms>] [--max-batch-questions <N>]\n"
              << "       [--max-queue-depth <N>] [--no-batching]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    std::cout << "[detinfer] Initializing deterministic inference service on QNX 8.0...\n";

    bool demo = false;
    bool use_shm = false;
    bool no_batching = false;
    std::string model_path;
    std::string channel_name = "detinfer_ch";
    unsigned long cpu_mask = 0;
    int rt_prio = 0;
    std::uint64_t p99_budget_us = 10000;
    std::uint32_t batch_wait_ms = 2;
    std::uint32_t max_batch_questions = 8;
    std::size_t max_queue_depth = 8;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--demo") {
            demo = true;
        } else if (arg == "--shm") {
            use_shm = true;
        } else if (arg == "--no-batching") {
            no_batching = true;
        } else if (arg == "--batch-wait-ms") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            batch_wait_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--max-batch-questions") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            max_batch_questions = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--max-queue-depth") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            max_queue_depth = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
            if (max_queue_depth == 0) max_queue_depth = 1;
        } else if (arg == "--model") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            model_path = argv[++i];
        } else if (arg == "--channel") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            channel_name = argv[++i];
        } else if (arg == "--p99-budget-us") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            char* end = nullptr;
            errno = 0;
            p99_budget_us = std::strtoull(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || errno == ERANGE || p99_budget_us == 0) {
                std::cerr << "[detinfer] Invalid --p99-budget-us\n";
                return 2;
            }
        } else if (arg == "--pin-cpu") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            char* end = nullptr;
            errno = 0;
            cpu_mask = std::strtoul(argv[++i], &end, 0);
            if (end == argv[i] || *end != '\0' || errno == ERANGE || cpu_mask == 0) {
                std::cerr << "[detinfer] Invalid --pin-cpu mask\n";
                return 2;
            }
        } else if (arg == "--prio") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            char* end = nullptr;
            errno = 0;
            const long p = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || errno == ERANGE || p < 1 || p > 255) {
                std::cerr << "[detinfer] Invalid --prio (expected 1..255)\n";
                return 2;
            }
            rt_prio = static_cast<int>(p);
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[detinfer] Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

#ifdef __QNXNTO__
    std::cout << "[detinfer] Target OS: QNX Neutrino RTOS detected.\n";
    if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[detinfer] Warning: mlockall failed (errno=" << errno << ")\n";
    }
    if (rt_prio > 0) {
        struct sched_param sp{};
        sp.sched_priority = rt_prio;
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0) {
            std::cerr << "[detinfer] Warning: SCHED_FIFO prio=" << rt_prio << " failed (errno=" << errno << ")\n";
        }
    }
    if (cpu_mask != 0) {
        unsigned runmask = static_cast<unsigned>(cpu_mask);
        if (ThreadCtl(_NTO_TCTL_RUNMASK, reinterpret_cast<void*>(static_cast<std::uintptr_t>(runmask))) == -1) {
            std::cerr << "[detinfer] Warning: ThreadCtl RUNMASK failed (errno=" << errno << ")\n";
        }
    }
#else
    (void)cpu_mask;
    (void)rt_prio;
    std::cout << "[detinfer] Target OS: Host/Emulated environment (Relative timing only).\n";
#endif

    if (demo) {
        return run_demo(model_path);
    }

    if (model_path.empty()) {
        std::cerr << "[detinfer] Error: --model <path.onnx> is required in service mode (or pass --demo).\n";
        return 2;
    }

#if defined(__unix__) || defined(__QNXNTO__)
    OrtWorkerClient ort_worker;
    if (!ort_worker.start(model_path, use_shm)) {
        std::cerr << "[detinfer] Failed to start ort_c_worker for model: " << model_path << "\n";
        return 1;
    }

    (void)batch_wait_ms;
    (void)max_batch_questions;
    (void)no_batching;
    detinfer::ArenaAllocator worker_arena(kArenaBytes);
    detinfer::LatencyTracker latency_tracker;
    detinfer::AdmissionController admission(max_queue_depth, p99_budget_us);
    detinfer::ChannelServer server(channel_name);
    if (!server.start([&](const detinfer::InferRequest& req) -> detinfer::InferResponse {
            detinfer::emit_trace_marker("detinfer_infer_start");
            const auto t0 = std::chrono::steady_clock::now();
            detinfer::InferResponse resp;
            resp.request_id = req.request_id;
            if (!admission.try_acquire()) {
                resp.ok = false;
                resp.status = 5; // admission rejected
                detinfer::emit_trace_marker("detinfer_infer_err");
                return resp;
            }
            auto release_guard = [&](std::uint64_t us) { admission.release(us); };
            if (req.inputs.empty()) {
                release_guard(0);
                resp.ok = false;
                detinfer::emit_trace_marker("detinfer_infer_err");
                return resp;
            }
            worker_arena.reset();
            float* in_buf = worker_arena.allocate_array<float>(req.inputs.size());
            if (!in_buf) {
                release_guard(0);
                resp.ok = false;
                detinfer::emit_trace_marker("detinfer_infer_err");
                return resp;
            }
            for (std::size_t i = 0; i < req.inputs.size(); ++i) {
                in_buf[i] = req.inputs[i];
            }
            if (!ort_worker.infer(in_buf, req.inputs.size(), resp.outputs)) {
                release_guard(0);
                resp.ok = false;
                detinfer::emit_trace_marker("detinfer_infer_err");
                return resp;
            }
            resp.ok = true;
            resp.status = 1;
            const auto us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            release_guard(us);
            latency_tracker.record(us);
            detinfer::emit_trace_marker("detinfer_infer_end");
            return resp;
        })) {
        std::cerr << "[detinfer] Failed to start ChannelServer on " << channel_name << "\n";
        return 1;
    }

    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    (void)::sigaction(SIGINT, &sa, nullptr);
    (void)::sigaction(SIGTERM, &sa, nullptr);

    std::cout << "[detinfer] Serving channel=" << channel_name
              << " model=" << model_path << " (SIGINT/SIGTERM to stop)" << std::endl;
    while (!g_stop_requested) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    server.stop();
    ort_worker.close();
    const auto stats = latency_tracker.snapshot();
    std::cout << "[detinfer] Shutdown complete. processed=" << server.processed_count()
              << " rejected=" << admission.rejected_count()
              << " tier=" << static_cast<int>(admission.current_tier())
              << " p50_us=" << stats.p50_us
              << " p95_us=" << stats.p95_us
              << " p99_us=" << stats.p99_us
              << " max_us=" << stats.max_us << "\n";
    return 0;
#else
    std::cerr << "[detinfer] Service mode with ort_c_worker requires POSIX/QNX.\n";
    return 1;
#endif
}
