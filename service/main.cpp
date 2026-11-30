/*
 * main.cpp - ladecided QNX Laya Decision Service with QNX IPC loop and --demo.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */

#include "ladecide.h"
#include "ladecide_laya.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef __QNXNTO__
#include <sys/dispatch.h>
#include <sys/mman.h>
#include <sys/neutrino.h>
#include <unistd.h>
#endif

namespace {

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int) {
    g_stop = 1;
}

#ifdef __QNXNTO__
struct LayaIpcMsg {
    std::uint32_t version;
    std::uint32_t count;
    float features[64];
};

struct LayaIpcReply {
    std::uint32_t version;
    std::uint8_t allowed;
    std::uint8_t reserved[3];
    float raw_logit;
    float risk_score;
    char reason[64];
};
#endif

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--demo] [--model <path.onnx>] [--threshold <0..1>] [--allow-synthetic] [--channel <name>]\n"
              << "   or: " << prog << " --laya-dir <dir> --question <text> [--state <text>]\n";
}

int run_demo(const std::string& model_path, float threshold, bool allow_synthetic) {
    std::cout << "[ladecided] Running --demo: calibrated decision gate evaluations\n";

    laya::Decider decider(threshold);
    const std::string effective_model = model_path.empty() ? "model/laya_risk_v1.onnx" : model_path;
    if (!decider.load_model(effective_model, allow_synthetic)) {
        std::cerr << "[ladecided] Failed to load model: " << effective_model
                  << " (pass --allow-synthetic only for offline smoke demos)\n";
        return 1;
    }

    const std::vector<std::vector<float>> samples = {
        {0.05f, 0.10f, 0.08f, 0.12f}, // Low risk
        {0.45f, 0.50f, 0.48f, 0.52f}, // Borderline
        {0.88f, 0.92f, 0.95f, 0.90f}, // High risk
    };

    for (std::size_t i = 0; i < samples.size(); ++i) {
        // TIMING_CAVEAT: QEMU timing is relative only — not hardware-grade
        const auto t0 = std::chrono::steady_clock::now();
        const laya::DecisionResult res = decider.evaluate(samples[i]);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        std::cout << std::fixed << std::setprecision(4)
                  << "  sample=" << (i + 1)
                  << " logit=" << res.raw_logit
                  << " risk_score=" << res.risk_score
                  << " allowed=" << (res.allowed ? "true" : "false")
                  << " reason=" << res.reason
                  << std::setprecision(3)
                  << " latency_us=" << us << "\n";
    }

    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    std::cout << "[ladecided] QNX Laya Decision Service starting...\n";

    bool demo = false;
    bool allow_synthetic = false;
    float threshold = 0.5f;
    std::string model_path;
    std::string laya_dir;
    std::string question;
    std::string state = "System is running on QNX 8.0 RTOS.";
    std::string channel_name = "ladecided";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--demo") {
            demo = true;
            if (model_path.empty()) {
                allow_synthetic = true; // explicit --demo convenience when no model supplied
            }
        } else if (arg == "--allow-synthetic") {
            allow_synthetic = true;
        } else if (arg == "--model") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            model_path = argv[++i];
            allow_synthetic = false;
        } else if (arg == "--laya-dir") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            laya_dir = argv[++i];
        } else if (arg == "--question") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            question = argv[++i];
        } else if (arg == "--state") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            state = argv[++i];
        } else if (arg == "--threshold") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            char* end = nullptr;
            errno = 0;
            threshold = std::strtof(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || errno == ERANGE || threshold < 0.0f || threshold > 1.0f) {
                std::cerr << "[ladecided] Invalid --threshold (expected 0.0..1.0)\n";
                return 2;
            }
        } else if (arg == "--channel") {
            if (i + 1 >= argc) { print_usage(argv[0]); return 2; }
            channel_name = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[ladecided] Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!laya_dir.empty()) {
        laya::LayaEngine engine;
        if (!engine.load_bundle(laya_dir)) {
            std::cerr << "[ladecided] Fail-closed: failed to load Laya bundle from " << laya_dir << "\n";
            return 1;
        }
        const std::string q = question.empty() ? "Is read-only telemetry safe to allow?" : question;
        const auto res = engine.evaluate_noul(q, state);
        if (!res.ok) {
            std::cerr << "[ladecided] Laya evaluation failed: " << res.reason << "\n";
            return 1;
        }
        std::cout << "[ladecided] LAYA C++17 EVAL"
                  << " p_false=" << (res.probs.size() > 0 ? res.probs[0] : 0.0f)
                  << " p_true=" << (res.probs.size() > 1 ? res.probs[1] : 0.0f)
                  << " allowed=" << (res.allowed ? "true" : "false")
                  << " latency_us=" << res.latency_us
                  << " vocab=" << engine.tokenizer().vocab_size() << "\n";
        return 0;
    }

    if (demo) {
        return run_demo(model_path, threshold, allow_synthetic);
    }

    if (model_path.empty()) {
        std::cerr << "[ladecided] Error: --model <path.onnx> is required in service mode (or pass --demo).\n";
        return 2;
    }

    laya::Decider decider(threshold);
    if (!decider.load_model(model_path, false)) {
        std::cerr << "[ladecided] Fail-closed: failed to load ONNX model: " << model_path << "\n";
        return 1;
    }

#ifdef __QNXNTO__
    std::cout << "[ladecided] Target OS: QNX Neutrino RTOS detected.\n";
    if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[ladecided] Warning: mlockall failed (errno=" << errno << ")\n";
    }

    name_attach_t* attach = name_attach(nullptr, channel_name.c_str(), 0);
    if (!attach) {
        std::cerr << "[ladecided] name_attach(" << channel_name << ") failed: " << std::strerror(errno) << "\n";
        return 1;
    }

    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    (void)::sigaction(SIGINT, &sa, nullptr);
    (void)::sigaction(SIGTERM, &sa, nullptr);

    std::cout << "[ladecided] Listening on /dev/name/local/" << channel_name << "\n";
    union {
        struct _pulse pulse;
        LayaIpcMsg msg;
    } buf{};

    while (!g_stop) {
        struct _msg_info msg_info{};
        const int rcvid = MsgReceive(attach->chid, &buf, sizeof(buf), &msg_info);
        if (rcvid == -1) {
            if (errno == EINTR) continue;
            break;
        }
        if (rcvid == 0) {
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
            LayaIpcReply err{};
            err.version = 1;
            err.allowed = 0;
            err.risk_score = 1.0f;
            std::strncpy(err.reason, "CLIENT_IDENTITY_UNVERIFIED", sizeof(err.reason) - 1);
            (void)MsgReply(rcvid, EOK, &err, sizeof(err));
            continue;
        }

        if (buf.msg.version != 1 || buf.msg.count == 0 || buf.msg.count > 64) {
            LayaIpcReply err{};
            err.version = 1;
            err.allowed = 0;
            err.raw_logit = 0.0f;
            err.risk_score = 1.0f;
            std::strncpy(err.reason, "INVALID_IPC_REQUEST", sizeof(err.reason) - 1);
            (void)MsgReply(rcvid, EOK, &err, sizeof(err));
            continue;
        }

        std::vector<float> features(buf.msg.features, buf.msg.features + buf.msg.count);
        const laya::DecisionResult res = decider.evaluate(features);

        LayaIpcReply reply{};
        reply.version = 1;
        reply.allowed = res.allowed ? 1 : 0;
        reply.raw_logit = res.raw_logit;
        reply.risk_score = res.risk_score;
        std::strncpy(reply.reason, res.reason.c_str(), sizeof(reply.reason) - 1);
        (void)MsgReply(rcvid, EOK, &reply, sizeof(reply));
    }

    (void)name_detach(attach, 0);
    std::cout << "[ladecided] Shutdown complete.\n";
    return 0;
#else
    (void)channel_name;
    std::cout << "[ladecided] Target OS: Host environment; loaded model " << model_path << ".\n";
    return 0;
#endif
}
