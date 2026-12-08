/*
 * laya_engine.cpp - Dep-free C++17 Laya bundle, multi-tokenizer sequence builder,
 * multi-qtype calibration (with ordinal expected_score), shared-prefix batching,
 * and ORT binary worker engine.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "ladecide_laya.h"
#include "json_util.h"
#include "tokenizer.h"

#ifdef LADECIDE_HAS_BIN_PROTO
#include "ort_bin_proto.h"
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__unix__) || defined(__QNXNTO__)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace laya {

namespace {

bool load_laya_config_json(const std::string& cfg_path, LayaConfig& cfg) {
    std::string json;
    if (!detail::read_file_bytes(cfg_path, json)) return false;

    double v = 0.0;
    if (detail::find_json_number(json, "cls_token_id", v)) cfg.cls_id = static_cast<int64_t>(v);
    if (detail::find_json_number(json, "sep_token_id", v)) cfg.sep_id = static_cast<int64_t>(v);
    if (detail::find_json_number(json, "pad_token_id", v)) cfg.pad_id = static_cast<int64_t>(v);
    if (detail::find_json_number(json, "mask_token_id", v)) cfg.mask_id = static_cast<int64_t>(v);
    if (detail::find_json_number(json, "noul:2", v)) cfg.temp_noul_2 = v;
    if (detail::find_json_number(json, "choice:2", v)) cfg.temp_choice_2 = v;
    if (detail::find_json_number(json, "choice:3-5", v)) cfg.temp_choice_3_5 = v;
    if (detail::find_json_number(json, "choice:6-10", v)) cfg.temp_choice_6_10 = v;
    if (detail::find_json_number(json, "choice:11+", v)) cfg.temp_choice_11_plus = v;
    if (detail::find_json_number(json, "score:3-5", v)) cfg.temp_score_3_5 = v;

    cfg.config_path = cfg_path;
    cfg.loaded = true;
    return true;
}

bool verify_manifest_if_present(const std::filesystem::path& base) {
    const auto manifest_p = base / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(manifest_p, ec)) {
        return true;
    }
    std::string mjson;
    if (!detail::read_file_bytes(manifest_p.string(), mjson)) return false;

    for (const char* fname : {"config.json", "tokenizer.json", "model_fp16.onnx", "model.onnx"}) {
        const std::string needle = std::string("\"") + fname + "\"";
        const auto pos = mjson.find(needle);
        if (pos == std::string::npos) continue;
        const auto fpath = base / fname;
        if (!std::filesystem::is_regular_file(fpath, ec)) return false;
        const auto sha_key = mjson.find("\"sha256\"", pos);
        if (sha_key == std::string::npos) continue;
        const auto colon = detail::skip_ws(mjson, sha_key + 8);
        if (colon >= mjson.size() || mjson[colon] != ':') return false;
        auto q = detail::skip_ws(mjson, colon + 1);
        std::string expected;
        if (!detail::parse_json_str(mjson, q, expected) || expected.empty()) return false;
        const std::string actual = detail::sha256_file_hex(fpath.string());
        if (actual != expected) {
            std::fprintf(stderr, "[laya_engine] SHA-256 mismatch for %s\n", fname);
            return false;
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// BpeTokenizer wrapper (delegates to ITokenizer: BPE / Unigram / WordPiece)
// ---------------------------------------------------------------------------

bool BpeTokenizer::load_from_file(const std::string& tokenizer_json_path) {
    inner_ = load_tokenizer_auto("auto", tokenizer_json_path);
    return is_loaded();
}

bool BpeTokenizer::is_loaded() const noexcept { return inner_ && inner_->is_loaded(); }
std::size_t BpeTokenizer::vocab_size() const noexcept { return inner_ ? inner_->vocab_size() : 0; }
std::vector<int64_t> BpeTokenizer::encode(const std::string& text) const {
    return inner_ ? inner_->encode(text) : std::vector<int64_t>{};
}
int64_t BpeTokenizer::cls_id() const noexcept { return inner_ ? inner_->cls_id() : 50281; }
int64_t BpeTokenizer::sep_id() const noexcept { return inner_ ? inner_->sep_id() : 50282; }
int64_t BpeTokenizer::pad_id() const noexcept { return inner_ ? inner_->pad_id() : 50283; }
int64_t BpeTokenizer::mask_id() const noexcept { return inner_ ? inner_->mask_id() : 50284; }
int64_t BpeTokenizer::unk_id() const noexcept { return inner_ ? inner_->unk_id() : 0; }

// ---------------------------------------------------------------------------
// SequenceBuilder
// ---------------------------------------------------------------------------

LayaSequence SequenceBuilder::build_noul(const ITokenizer& tok,
                                         const std::string& question,
                                         const std::string& state,
                                         std::size_t max_len) {
    return build_choice(tok, question, {"False", "True"}, state, "noul", max_len);
}

LayaSequence SequenceBuilder::build_noul(const BpeTokenizer& tok,
                                         const std::string& question,
                                         const std::string& state,
                                         std::size_t max_len) {
    if (!tok.is_loaded()) return LayaSequence{};
    return build_noul(*tok.inner(), question, state, max_len);
}

LayaSequence SequenceBuilder::build_choice(const ITokenizer& tok,
                                           const std::string& question,
                                           const std::vector<std::string>& options,
                                           const std::string& state,
                                           const std::string& qtype_str,
                                           std::size_t max_len) {
    if (!tok.is_loaded()) return LayaSequence{};
    const std::vector<int64_t> s_ids = tok.encode(state);
    return build_choice_pretokenized_state(tok, question, options, s_ids, qtype_str, max_len);
}

LayaSequence SequenceBuilder::build_choice(const BpeTokenizer& tok,
                                           const std::string& question,
                                           const std::vector<std::string>& options,
                                           const std::string& state,
                                           const std::string& qtype_str,
                                           std::size_t max_len) {
    if (!tok.is_loaded()) return LayaSequence{};
    return build_choice(*tok.inner(), question, options, state, qtype_str, max_len);
}

LayaSequence SequenceBuilder::build_choice_pretokenized_state(
    const ITokenizer& tok,
    const std::string& question,
    const std::vector<std::string>& options,
    const std::vector<int64_t>& s_ids,
    const std::string& qtype_str,
    std::size_t max_len) {
    LayaSequence seq;
    if (!tok.is_loaded() || options.empty() || max_len < 16) return seq;

    seq.qtype = (qtype_str == "score") ? 1 : (qtype_str == "choice" ? 0 : 2);
    const std::string qtype_label = (seq.qtype == 0) ? "choice" : (seq.qtype == 1 ? "score" : "noul");

    const auto q_ids = tok.encode(qtype_label + " question: " + question);
    std::vector<std::vector<int64_t>> opt_ids_list;
    opt_ids_list.reserve(options.size());
    std::size_t tail_len = 2 + q_ids.size() + 2; // [CLS] q [SEP] ... [SEP]
    for (const auto& opt : options) {
        auto oids = tok.encode(" " + opt);
        if (oids.size() > 48) oids.resize(48);
        tail_len += 1 + oids.size(); // [MASK] + opt tokens
        opt_ids_list.push_back(std::move(oids));
    }

    if (tail_len >= max_len) return seq;
    const std::size_t max_state_len = (max_len > tail_len + 1) ? (max_len - tail_len - 1) : 0;
    const std::size_t used_state = std::min(s_ids.size(), max_state_len);

    seq.input_ids.reserve(tail_len + used_state);
    seq.input_ids.push_back(tok.cls_id());
    seq.input_ids.insert(seq.input_ids.end(), q_ids.begin(), q_ids.end());
    seq.input_ids.push_back(tok.sep_id());

    for (const auto& oids : opt_ids_list) {
        seq.marker_pos.push_back(static_cast<int64_t>(seq.input_ids.size()));
        seq.input_ids.push_back(tok.mask_id());
        seq.input_ids.insert(seq.input_ids.end(), oids.begin(), oids.end());
    }

    if (used_state > 0) {
        seq.input_ids.push_back(tok.sep_id());
        seq.input_ids.insert(seq.input_ids.end(), s_ids.begin(),
                             s_ids.begin() + static_cast<std::ptrdiff_t>(used_state));
    }
    seq.input_ids.push_back(tok.sep_id());
    seq.valid = !seq.marker_pos.empty() && seq.input_ids.size() <= max_len;
    return seq;
}

std::size_t SequenceBuilder::pad_to_bucket(LayaSequence& seq, int64_t pad_id) {
    if (!seq.valid || seq.input_ids.empty()) return 0;
    static constexpr std::array<std::size_t, 4> kBuckets = {64, 128, 256, 512};
    std::size_t target = 512;
    for (std::size_t b : kBuckets) {
        if (seq.input_ids.size() <= b) {
            target = b;
            break;
        }
    }
    if (seq.input_ids.size() < target) {
        seq.input_ids.resize(target, pad_id);
    }
    return seq.input_ids.size();
}

// ---------------------------------------------------------------------------
// MultiQTypeCalibration
// ---------------------------------------------------------------------------

double MultiQTypeCalibration::select_temperature(const LayaConfig& cfg,
                                                 const std::string& qtype_str,
                                                 std::size_t num_options) noexcept {
    if (qtype_str == "noul") return cfg.temp_noul_2;
    if (qtype_str == "score") return cfg.temp_score_3_5;
    if (num_options <= 2) return cfg.temp_choice_2;
    if (num_options <= 5) return cfg.temp_choice_3_5;
    if (num_options <= 10) return cfg.temp_choice_6_10;
    return cfg.temp_choice_11_plus;
}

std::vector<float> MultiQTypeCalibration::softmax_with_temperature(const std::vector<float>& logits,
                                                                   double temperature) {
    if (logits.empty() || !std::isfinite(temperature) || temperature <= 0.0) {
        return {};
    }
    double max_v = -std::numeric_limits<double>::infinity();
    for (float l : logits) {
        if (!std::isfinite(l)) return {};
        const double scaled = static_cast<double>(l) / temperature;
        if (scaled > max_v) max_v = scaled;
    }
    std::vector<double> exps(logits.size(), 0.0);
    double sum_e = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        exps[i] = std::exp((static_cast<double>(logits[i]) / temperature) - max_v);
        sum_e += exps[i];
    }
    std::vector<float> probs(logits.size(), 0.0f);
    if (sum_e <= 0.0 || !std::isfinite(sum_e)) return {};
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = static_cast<float>(exps[i] / sum_e);
    }
    return probs;
}

double MultiQTypeCalibration::expected_score(const std::vector<float>& probs,
                                             double base_value) noexcept {
    return compute_ordinal_expected_score(probs, base_value);
}

// ---------------------------------------------------------------------------
// LayaEngine::Impl (Pure-C ort_c_worker bridge)
// ---------------------------------------------------------------------------

struct LayaEngine::Impl {
#if defined(__unix__) || defined(__QNXNTO__)
    mutable std::mutex mtx;
    std::string model_path;
    pid_t pid = -1;
    int to_fd = -1;
    int from_fd = -1;
    std::string read_buf;
    std::string last_err;
    bool active = false;

    static bool write_all(int fd, const char* data, std::size_t len) {
        std::size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            off += static_cast<std::size_t>(w);
        }
        return true;
    }

    bool read_line_timeout(std::string& out, int timeout_ms) {
        out.clear();
        while (out.size() < 4096) {
            const auto nl = read_buf.find('\n');
            if (nl != std::string::npos) {
                out = read_buf.substr(0, nl);
                read_buf.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            struct pollfd pfd{from_fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                last_err = (pr == 0) ? "poll_timeout" : (std::string("poll_err:") + std::strerror(errno));
                return false;
            }
            char tmp[256];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                last_err = (r == 0) ? "worker_eof_before_ready" : (std::string("read_err:") + std::strerror(errno));
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        last_err = "ready_line_too_long";
        return false;
    }

    bool read_exact_timeout(char* dst, std::size_t need, int timeout_ms) {
        while (read_buf.size() < need) {
            struct pollfd pfd{from_fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                return false;
            }
            char tmp[512];
            const ssize_t r = ::read(from_fd, tmp, sizeof(tmp));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            read_buf.append(tmp, static_cast<std::size_t>(r));
        }
        std::memcpy(dst, read_buf.data(), need);
        read_buf.erase(0, need);
        return true;
    }

    bool start_unlocked() {
        stop_unlocked();
        std::signal(SIGPIPE, SIG_IGN);
        int in_fds[2]{-1, -1}, out_fds[2]{-1, -1};
        if (::pipe(in_fds) != 0 || ::pipe(out_fds) != 0) return false;
        pid = ::fork();
        if (pid < 0) { ::close(in_fds[0]); ::close(in_fds[1]); ::close(out_fds[0]); ::close(out_fds[1]); return false; }
        if (pid == 0) {
            (void)::dup2(in_fds[0], STDIN_FILENO);
            (void)::dup2(out_fds[1], STDOUT_FILENO);
            ::close(in_fds[0]); ::close(in_fds[1]); ::close(out_fds[0]); ::close(out_fds[1]);
            if (std::getenv("ORT_WORKER_VERBOSE") == nullptr) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDERR_FILENO);
                    ::close(devnull);
                }
            }
            const char* env_worker = std::getenv("ORT_C_WORKER_PATH");
            if (env_worker && *env_worker) {
                ::execl(env_worker, "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            }
            ::execl("/usr/libexec/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            ::execl("/usr/local/bin/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            if (std::getenv("ORT_C_WORKER_ALLOW_TMP") != nullptr) {
                ::execl("/tmp/ort_c_worker", "ort_c_worker", "--laya", "--binary", model_path.c_str(), nullptr);
            }
            _exit(127);
        }
        ::close(in_fds[0]);
        ::close(out_fds[1]);
        to_fd = in_fds[1];
        from_fd = out_fds[0];
        std::string ready;
        if (!read_line_timeout(ready, 180000) || ready.rfind("READY", 0) != 0) {
            std::fprintf(stderr, "[laya_engine] worker startup failed: err=%s line=%s\n",
                         last_err.c_str(), ready.c_str());
            stop_unlocked();
            return false;
        }
        active = true;
        return true;
    }

    bool infer_laya(const LayaSequence& seq, std::vector<float>& logits_out) {
        std::lock_guard<std::mutex> lk(mtx);
#ifndef LADECIDE_HAS_BIN_PROTO
        (void)seq; (void)logits_out;
        return false;
#else
        constexpr int kMaxRestarts = 2;
        for (int attempt = 0; attempt <= kMaxRestarts; ++attempt) {
            if (!active || to_fd < 0 || from_fd < 0) {
                if (model_path.empty()) return false;
                if (attempt > 0) std::this_thread::sleep_for(std::chrono::milliseconds(50 << (attempt - 1)));
                if (!start_unlocked()) continue;
            }
            OrtBinReqHdr req{};
            req.magic = ORT_BIN_MAGIC;
            req.version = ORT_BIN_VERSION;
            req.cmd = ORT_BIN_CMD_INFER_LAYA;
            req.qtype = static_cast<uint32_t>(seq.qtype);
            req.k = static_cast<uint32_t>(seq.marker_pos.size());
            req.count = static_cast<uint32_t>(seq.input_ids.size());

            if (!write_all(to_fd, reinterpret_cast<const char*>(&req), sizeof(req)) ||
                !write_all(to_fd, reinterpret_cast<const char*>(seq.marker_pos.data()), seq.marker_pos.size() * sizeof(int64_t)) ||
                !write_all(to_fd, reinterpret_cast<const char*>(seq.input_ids.data()), seq.input_ids.size() * sizeof(int64_t))) {
                active = false;
                continue;
            }
            OrtBinRespHdr resp{};
            if (!read_exact_timeout(reinterpret_cast<char*>(&resp), sizeof(resp), 60000)) {
                active = false;
                continue;
            }
            if (resp.magic != ORT_BIN_MAGIC || resp.version != ORT_BIN_VERSION ||
                resp.status != ORT_BIN_STATUS_OK || resp.count != seq.marker_pos.size()) {
                return false;
            }
            logits_out.resize(resp.count);
            if (!read_exact_timeout(reinterpret_cast<char*>(logits_out.data()), resp.count * sizeof(float), 30000)) {
                logits_out.clear();
                active = false;
                continue;
            }
            return true;
        }
        return false;
#endif
    }

    void stop_unlocked() {
        active = false;
        read_buf.clear();
        if (to_fd >= 0) { ::close(to_fd); to_fd = -1; }
        if (from_fd >= 0) { ::close(from_fd); from_fd = -1; }
        if (pid > 0) {
            (void)::kill(pid, SIGTERM);
            int st = 0;
            (void)::waitpid(pid, &st, 0);
            pid = -1;
        }
    }

    ~Impl() {
        std::lock_guard<std::mutex> lk(mtx);
        stop_unlocked();
    }
#endif
};

LayaEngine::LayaEngine() : impl_(std::make_unique<Impl>()) {}
LayaEngine::~LayaEngine() = default;

bool LayaEngine::load_bundle(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base(model_dir);
    if (!fs::is_directory(base, ec)) return false;

    const fs::path cfg_p = base / "config.json";
    const fs::path tok_p = base / "tokenizer.json";
    const fs::path fp16_p = base / "model_fp16.onnx";
    const fs::path fp32_p = base / "model.onnx";

    if (!fs::is_regular_file(cfg_p, ec) || !fs::is_regular_file(tok_p, ec)) return false;
    const fs::path model_p = fs::is_regular_file(fp16_p, ec) ? fp16_p : fp32_p;
    if (!fs::is_regular_file(model_p, ec)) return false;
    if (!verify_manifest_if_present(base)) return false;

    if (!load_laya_config_json(cfg_p.string(), cfg_)) return false;
    if (!tok_.load_from_file(tok_p.string())) return false;
    cfg_.tokenizer_path = tok_p.string();
    cfg_.model_path = model_p.string();

#if defined(__unix__) || defined(__QNXNTO__)
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->model_path = cfg_.model_path;
    loaded_ = impl_->start_unlocked();
    return loaded_;
#else
    loaded_ = false;
    return false;
#endif
}

LayaEvalResult LayaEngine::evaluate_noul(const std::string& question, const std::string& state) {
    return evaluate_choice(question, {"False", "True"}, state, "noul");
}

LayaEvalResult LayaEngine::evaluate_choice(const std::string& question,
                                           const std::vector<std::string>& options,
                                           const std::string& state,
                                           const std::string& qtype_str) {
    LayaEvalResult out;
    if (!loaded_) {
        out.reason = "LAYA_BUNDLE_NOT_LOADED";
        return out;
    }
    const auto seq = SequenceBuilder::build_choice(tok_, question, options, state, qtype_str, cfg_.max_seq_len);
    if (!seq.valid) {
        out.reason = "LAYA_SEQUENCE_INVALID";
        return out;
    }
    const auto t0 = std::chrono::steady_clock::now();
#if defined(__unix__) || defined(__QNXNTO__)
    if (!impl_->infer_laya(seq, out.raw_logits)) {
        out.reason = "LAYA_ORT_INFER_FAILED";
        return out;
    }
#else
    out.reason = "UNSUPPORTED_HOST_PLATFORM";
    return out;
#endif
    out.latency_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());

    const double temp = MultiQTypeCalibration::select_temperature(cfg_, qtype_str, options.size());
    out.probs = MultiQTypeCalibration::softmax_with_temperature(out.raw_logits, temp);
    if (out.probs.empty()) {
        out.reason = "LAYA_CALIBRATION_FAILED";
        return out;
    }

    float best_p = -1.0f;
    for (std::size_t i = 0; i < out.probs.size(); ++i) {
        if (out.probs[i] > best_p) {
            best_p = out.probs[i];
            out.best_index = i;
        }
    }
    if (qtype_str == "score") {
        out.expected_score = MultiQTypeCalibration::expected_score(out.probs);
        out.p_yes = best_p;
        out.allowed = true;
    } else if (qtype_str == "noul" && out.probs.size() >= 2) {
        out.p_yes = out.probs[1];
        out.allowed = (out.p_yes >= 0.5f);
    } else {
        out.p_yes = best_p;
        out.allowed = true;
    }
    out.ok = true;
    out.reason = "OK";
    return out;
}

LayaEvalResult LayaEngine::evaluate_score(const std::string& question,
                                          const std::vector<std::string>& levels,
                                          const std::string& state,
                                          double base_value) {
    LayaEvalResult r = evaluate_choice(question, levels, state, "score");
    if (r.ok) {
        r.expected_score = MultiQTypeCalibration::expected_score(r.probs, base_value);
    }
    return r;
}

DecisionResponseIR LayaEngine::evaluate_ir(const DecisionRequestIR& req) {
    DecisionResponseIR resp;
    resp.id = req.request_id;
    resp.model_used = cfg_.model_path.empty() ? req.model : cfg_.model_path;
    resp.tier_used = "PRIMARY";
    if (!loaded_ || !tok_.is_loaded()) {
        resp.ok = false;
        resp.abstained = true;
        resp.reason = "LAYA_BUNDLE_NOT_LOADED";
        return resp;
    }
    if (req.questions.empty()) {
        resp.ok = false;
        resp.abstained = true;
        resp.reason = "NO_QUESTIONS";
        return resp;
    }

    const std::string normalized_state = !req.state_raw_json.empty()
                                             ? flatten_json_state(req.state_raw_json)
                                             : req.state_text;
    // Tokenize shared state prefix ONCE for all heterogeneous questions in the request
    const auto shared_state_ids = tok_.encode(normalized_state);

    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& q : req.questions) {
        const auto opts_prompts = format_option_prompts(q);
        const std::string qtype_s = question_type_to_string(q.type);
        const auto seq = SequenceBuilder::build_choice_pretokenized_state(
            *tok_.inner(), q.instructions, opts_prompts, shared_state_ids, qtype_s, cfg_.max_seq_len);
        if (!seq.valid) {
            resp.ok = false;
            resp.abstained = true;
            resp.reason = "LAYA_SEQUENCE_INVALID:" + q.key;
            return resp;
        }
        std::vector<float> logits;
#if defined(__unix__) || defined(__QNXNTO__)
        if (!impl_->infer_laya(seq, logits)) {
            resp.ok = false;
            resp.abstained = true;
            resp.reason = "LAYA_ORT_INFER_FAILED:" + q.key;
            return resp;
        }
#else
        (void)logits;
        resp.ok = false;
        resp.abstained = true;
        resp.reason = "UNSUPPORTED_HOST_PLATFORM";
        return resp;
#endif
        const double temp = MultiQTypeCalibration::select_temperature(cfg_, qtype_s, opts_prompts.size());
        const auto probs = MultiQTypeCalibration::softmax_with_temperature(logits, temp);
        if (probs.empty()) {
            resp.ok = false;
            resp.abstained = true;
            resp.reason = "LAYA_CALIBRATION_FAILED:" + q.key;
            return resp;
        }

        QuestionAnswer ans;
        ans.type = q.type;
        ans.raw_logits = std::move(logits);

        std::vector<std::string> clean_labels = q.options;
        if (clean_labels.empty()) {
            clean_labels = (q.type == QuestionType::Noul) ? std::vector<std::string>{"False", "True"}
                                                          : opts_prompts;
        }

        float best_p = -1.0f;
        std::size_t best_idx = 0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            const std::string lbl = (i < clean_labels.size()) ? clean_labels[i] : ("opt_" + std::to_string(i));
            ans.probabilities[lbl] = probs[i];
            if (probs[i] > best_p) {
                best_p = probs[i];
                best_idx = i;
            }
        }
        ans.best_index = best_idx;
        ans.best_label = (best_idx < clean_labels.size()) ? clean_labels[best_idx] : "";
        ans.confidence = best_p;
        if (q.type == QuestionType::Noul && probs.size() >= 2) {
            ans.noul_result = (probs[1] >= q.threshold);
            ans.confidence = probs[1];
        } else if (q.type == QuestionType::Score) {
            ans.expected_score = MultiQTypeCalibration::expected_score(probs);
        }
        resp.answers[q.key] = std::move(ans);
    }

    resp.latency_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    resp.ok = true;
    resp.abstained = false;
    resp.reason = "OK";
    return resp;
}

std::vector<DecisionResponseIR> LayaEngine::evaluate_batch(const std::vector<DecisionRequestIR>& batch) {
    std::vector<DecisionResponseIR> out;
    out.reserve(batch.size());
    for (const auto& req : batch) {
        out.push_back(evaluate_ir(req));
    }
    return out;
}

} // namespace laya
