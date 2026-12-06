/*
 * main.cpp - ladecided Universal Decision Service (QNX IPC v1/v2 + SHM,
 * Zero-Dep POSIX HTTP /v1/systemone & /v1/decisions, CLI eval, and --demo).
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */

#include "decision_runtime.h"
#include "http_server.h"
#include "ipc_v2.h"
#include "ladecide.h"
#include "ladecide_laya.h"
#include "../libladecide/src/json_util.h"
#ifdef LADECIDE_HAS_BIN_PROTO
#include "ort_bin_proto.h"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef __QNXNTO__
#include <fcntl.h>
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

void install_signal_handlers() {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--demo [--dim N]] [--model <path.onnx>] [--threshold <0..1>] [--allow-synthetic] [--channel <name>]\n"
              << "   or: " << prog << " --laya-dir <dir> [--question <text>] [--state <text>]\n"
              << "   or: " << prog << " --serve-http <port> [--http-host <ip>] [--manifest <yaml>]\n"
              << "       [--batch-wait-ms <ms>] [--max-batch-questions <N>] [--max-queue-depth <N>] [--no-batching]\n"
              << "       [--p99-budget-us <us>] [--allow-restricted-licenses]\n"
              << "   or: " << prog << " --eval-json <json_or_path> [--manifest <yaml>]\n";
}

int run_demo(const std::string& model_path, float threshold, bool allow_synthetic, std::size_t dim) {
    std::cout << "[ladecided] Running --demo: calibrated decision gate evaluations\n";

    laya::Decider decider(threshold);
    const std::string effective_model = model_path.empty() ? "models/risk_model.onnx" : model_path;
    if (!decider.load_model(effective_model, allow_synthetic)) {
        std::cerr << "[ladecided] Failed to load model: " << effective_model
                  << " (pass --allow-synthetic only for offline smoke demos)\n";
        return 1;
    }

    auto pad_sample = [&](std::initializer_list<float> seed, float fill) {
        std::vector<float> v(seed);
        if (dim > 0 && v.size() < dim) v.resize(dim, fill);
        else if (dim > 0 && v.size() > dim) v.resize(dim);
        return v;
    };

    const std::vector<std::vector<float>> samples = {
        pad_sample({0.05f, 0.10f, 0.08f, 0.12f}, 0.08f),
        pad_sample({0.45f, 0.50f, 0.48f, 0.52f}, 0.48f),
        pad_sample({0.88f, 0.92f, 0.95f, 0.90f}, 0.90f),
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

std::string read_shm_v2_payload(const laya::LayaIpcMsgV2& msg2) {
#if defined(__QNXNTO__) && defined(LADECIDE_HAS_BIN_PROTO)
    if (!msg2.use_shm) {
        const std::size_t n = std::min<std::size_t>(msg2.payload_bytes, sizeof(msg2.inline_json));
        return std::string(msg2.inline_json, n);
    }
    if (msg2.shm_name[0] != '/') return {};
    const int sfd = ::shm_open(msg2.shm_name, O_RDONLY, 0);
    if (sfd < 0) return {};
    void* map_p = ::mmap(nullptr, ORT_SHM_V2_MAX_BYTES, PROT_READ, MAP_SHARED, sfd, 0);
    ::close(sfd);
    if (map_p == MAP_FAILED) return {};
    const auto* hdr = reinterpret_cast<const OrtShmArenaV2Hdr*>(map_p);
    std::string out;
    if (hdr->magic == ORT_BIN_MAGIC && hdr->version == ORT_BIN_VERSION_2 &&
        hdr->payload_bytes > 0 &&
        sizeof(OrtShmArenaV2Hdr) + hdr->payload_bytes <= ORT_SHM_V2_MAX_BYTES) {
        const char* body = reinterpret_cast<const char*>(map_p) + sizeof(OrtShmArenaV2Hdr);
        out.assign(body, hdr->payload_bytes);
    }
    (void)::munmap(map_p, ORT_SHM_V2_MAX_BYTES);
    return out;
#else
    const std::size_t n = std::min<std::size_t>(msg2.payload_bytes, sizeof(msg2.inline_json));
    return std::string(msg2.inline_json, n);
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    std::cout << "[ladecided] QNX Decision Inference Service starting...\n";

    bool demo = false;
    bool allow_synthetic = false;
    bool allow_restricted = false;
    float threshold = 0.5f;
    std::size_t demo_dim = 0;
    std::string model_path;
    std::string laya_dir;
    std::string manifest_path;
    std::string eval_json_arg;
    std::string question;
    std::string state = "System is running on QNX 8.0 RTOS.";
    std::string channel_name = "ladecided";
    std::uint16_t http_port = 0;
    std::string http_host = "127.0.0.1";
    laya::MicroBatchConfig mb_cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--demo") {
            demo = true;
            if (model_path.empty()) allow_synthetic = true;
        } else if (arg == "--allow-synthetic") {
            allow_synthetic = true;
        } else if (arg == "--allow-restricted-licenses") {
            allow_restricted = true;
        } else if (arg == "--no-batching") {
            mb_cfg.no_batching = true;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
            allow_synthetic = false;
        } else if (arg == "--laya-dir" && i + 1 < argc) {
            laya_dir = argv[++i];
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--eval-json" && i + 1 < argc) {
            eval_json_arg = argv[++i];
        } else if (arg == "--question" && i + 1 < argc) {
            question = argv[++i];
        } else if (arg == "--state" && i + 1 < argc) {
            state = argv[++i];
        } else if (arg == "--channel" && i + 1 < argc) {
            channel_name = argv[++i];
        } else if (arg == "--http-host" && i + 1 < argc) {
            http_host = argv[++i];
        } else if (arg == "--serve-http" && i + 1 < argc) {
            http_port = static_cast<std::uint16_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--batch-wait-ms" && i + 1 < argc) {
            mb_cfg.batch_wait_ms = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--max-batch-questions" && i + 1 < argc) {
            mb_cfg.max_batch_questions = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--max-queue-depth" && i + 1 < argc) {
            mb_cfg.max_queue_depth = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--p99-budget-us" && i + 1 < argc) {
            mb_cfg.p99_budget_us = static_cast<std::uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--dim" && i + 1 < argc) {
            demo_dim = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--threshold" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            threshold = std::strtof(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || errno == ERANGE || threshold < 0.0f || threshold > 1.0f) {
                std::cerr << "[ladecided] Invalid --threshold (expected 0.0..1.0)\n";
                return 2;
            }
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[ladecided] Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!laya_dir.empty() && http_port == 0 && eval_json_arg.empty()) {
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
        return run_demo(model_path, threshold, allow_synthetic, demo_dim);
    }

    laya::DecisionRuntime runtime;
    runtime.configure(mb_cfg);
    if (allow_restricted) {
        laya::LicensePolicy pol = runtime.registry().license_policy();
        pol.allow_restricted_licenses = true;
        runtime.registry().set_license_policy(pol);
    }
    if (!manifest_path.empty()) {
        std::string merr;
        if (!runtime.load_manifest(manifest_path, merr)) {
            std::cerr << "[ladecided] Manifest load error: " << merr << "\n";
            return 1;
        }
    } else if (!laya_dir.empty()) {
        std::string derr;
        if (!runtime.registry().auto_register_path("laya-latest", laya_dir, derr)) {
            std::cerr << "[ladecided] Auto-detect failed for " << laya_dir << ": " << derr << "\n";
            return 1;
        }
    } else if (!model_path.empty()) {
        std::string derr;
        (void)runtime.registry().auto_register_path("default", model_path, derr);
    }

    if (!eval_json_arg.empty()) {
        std::string payload = eval_json_arg;
        std::error_code ec;
        if (std::filesystem::is_regular_file(eval_json_arg, ec)) {
            if (!laya::detail::read_file_bytes(eval_json_arg, payload)) {
                std::cerr << "[ladecided] Failed reading --eval-json file: " << eval_json_arg << "\n";
                return 1;
            }
        }
        laya::DecisionRequestIR req;
        std::string perr;
        if (!laya::parse_decision_request_json(payload, req, perr)) {
            std::cerr << "[ladecided] Invalid JSON request: " << perr << "\n";
            return 2;
        }
        const auto resp = runtime.evaluate(req);
        std::cout << laya::response_ir_to_json(resp) << "\n";
        return resp.ok ? 0 : 1;
    }

    if (model_path.empty() && http_port == 0) {
        std::cerr << "[ladecided] Error: --model <path.onnx> or --serve-http <port> is required.\n";
        return 2;
    }

    laya::Decider decider(threshold);
    if (!model_path.empty() && !decider.load_model(model_path, false)) {
        std::cerr << "[ladecided] Fail-closed: failed to load ONNX model: " << model_path << "\n";
        return 1;
    }

    install_signal_handlers();
    runtime.start_batcher();

    laya::DecisionHttpServer http_server(runtime);
    if (http_port > 0) {
        if (!http_server.start(http_port, http_host)) {
            std::cerr << "[ladecided] Failed to start POSIX HTTP server on " << http_host << ":" << http_port << "\n";
            runtime.stop_batcher();
            return 1;
        }
        std::cout << "[ladecided] HTTP server listening on http://" << http_host << ":" << http_server.bound_port()
                  << " (POST /v1/systemone, POST /v1/decisions, GET /v1/models, GET /health)\n";
    }

#ifdef __QNXNTO__
    std::cout << "[ladecided] Target OS: QNX Neutrino RTOS detected.\n";
    if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[ladecided] Warning: mlockall failed (errno=" << errno << ")\n";
    }

    if (!model_path.empty() || !channel_name.empty()) {
        name_attach_t* attach = name_attach(nullptr, channel_name.c_str(), 0);
        if (!attach) {
            std::cerr << "[ladecided] name_attach(" << channel_name << ") failed: " << std::strerror(errno) << "\n";
            http_server.stop();
            runtime.stop_batcher();
            return 1;
        }

        std::cout << "[ladecided] Listening on /dev/name/local/" << channel_name << " (IPC v1 + v2)\n";
        union {
            struct _pulse pulse;
            laya::LayaIpcMsg msg;
            laya::LayaIpcMsgV2 msg2;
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
            const bool id_ok = (ConnectClientInfo(msg_info.scoid, &cinfo, 0) == 0 && cinfo.pid > 0 &&
                                (cinfo.cred.euid == ::geteuid() || cinfo.cred.euid == 0));

            if (buf.msg2.magic == laya::kLayaIpcV2Magic && buf.msg2.version == laya::kLayaIpcV2Version) {
                laya::LayaIpcReplyV2 r2{};
                r2.magic = laya::kLayaIpcV2Magic;
                r2.version = laya::kLayaIpcV2Version;
                r2.abstained = 1;
                if (!id_ok) {
                    const std::string err_j = "{\"ok\":false,\"abstained\":true,\"reason\":\"CLIENT_IDENTITY_UNVERIFIED\"}";
                    r2.payload_bytes = static_cast<std::uint32_t>(std::min(err_j.size(), sizeof(r2.json_out) - 1));
                    std::memcpy(r2.json_out, err_j.data(), r2.payload_bytes);
                    (void)MsgReply(rcvid, EOK, &r2, sizeof(r2));
                    continue;
                }
                const std::string payload = read_shm_v2_payload(buf.msg2);
                laya::DecisionRequestIR req;
                std::string perr;
                std::string out_json;
                if (!laya::parse_decision_request_json(payload, req, perr)) {
                    out_json = "{\"ok\":false,\"abstained\":true,\"reason\":\"" + perr + "\"}";
                } else {
                    const auto resp = runtime.evaluate(req);
                    r2.ok = resp.ok ? 1 : 0;
                    r2.abstained = resp.abstained ? 1 : 0;
                    out_json = laya::response_ir_to_json(resp);
                }
                r2.payload_bytes = static_cast<std::uint32_t>(std::min(out_json.size(), sizeof(r2.json_out) - 1));
                std::memcpy(r2.json_out, out_json.data(), r2.payload_bytes);
                (void)MsgReply(rcvid, EOK, &r2, sizeof(r2));
                continue;
            }

            if (!id_ok) {
                laya::LayaIpcReply err{};
                err.version = 1;
                err.allowed = 0;
                err.risk_score = 1.0f;
                std::strncpy(err.reason, "CLIENT_IDENTITY_UNVERIFIED", sizeof(err.reason) - 1);
                (void)MsgReply(rcvid, EOK, &err, sizeof(err));
                continue;
            }

            if (buf.msg.version != 1 || buf.msg.count == 0 || buf.msg.count > 64) {
                laya::LayaIpcReply err{};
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

            laya::LayaIpcReply reply{};
            reply.version = 1;
            reply.allowed = res.allowed ? 1 : 0;
            reply.raw_logit = res.raw_logit;
            reply.risk_score = res.risk_score;
            std::strncpy(reply.reason, res.reason.c_str(), sizeof(reply.reason) - 1);
            (void)MsgReply(rcvid, EOK, &reply, sizeof(reply));
        }

        (void)name_detach(attach, 0);
    }
    http_server.stop();
    runtime.stop_batcher();
    std::cout << "[ladecided] Shutdown complete.\n";
    return 0;
#else
    (void)channel_name;
    if (http_port > 0) {
        std::cout << "[ladecided] Target OS: Host environment serving HTTP (SIGINT/SIGTERM to stop).\n";
        while (!g_stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        http_server.stop();
    } else {
        std::cout << "[ladecided] Target OS: Host environment; loaded model " << model_path << ".\n";
    }
    runtime.stop_batcher();
    return 0;
#endif
}
