/*
 * decision_runtime.h - Unified DecisionRuntime with M3 Adapters, M4 Micro-Batcher,
 * M5 GGUF/Remote Offload, Admission fallback_chain cascade, and Deadline guard.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include "decision_adapter.h"
#include "decision_ir.h"
#include "ladecide.h"
#include "ladecide_laya.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace laya {

struct MicroBatchConfig {
    std::uint32_t batch_wait_ms = 2;
    std::uint32_t max_batch_questions = 8;
    std::uint32_t max_queue_depth = 64;
    bool no_batching = false;
    std::uint64_t p99_budget_us = 10000;
};

// Serializes DecisionResponseIR to JSON matching /v1/systemone and /v1/decisions contracts
std::string response_ir_to_json(const DecisionResponseIR& resp);

// Parses /v1/systemone OR /v1/decisions JSON body into DecisionRequestIR
bool parse_decision_request_json(const std::string& json_body,
                                 DecisionRequestIR& req_out,
                                 std::string& err_out);

class DecisionRuntime {
public:
    DecisionRuntime();
    ~DecisionRuntime();

    DecisionRuntime(const DecisionRuntime&) = delete;
    DecisionRuntime& operator=(const DecisionRuntime&) = delete;

    void configure(const MicroBatchConfig& cfg);
    ModelRegistry& registry() noexcept { return registry_; }
    const ModelRegistry& registry() const noexcept { return registry_; }

    // Loads manifest entries cleanly without aborting if local weights for non-active models are absent
    bool load_manifest(const std::string& yaml_path, std::string& err_out);

    // Explicitly register a pre-loaded synthetic or test backend for an entry ID
    void bind_custom_backend(const std::string& model_id,
                             std::shared_ptr<IDecisionModelAdapter> adapter,
                             std::shared_ptr<IRuntimeBackend> backend);

    void start_batcher();
    void stop_batcher();

    // Evaluates a DecisionRequestIR through micro-batching (if active) + fallback_chain + deadline
    DecisionResponseIR evaluate(const DecisionRequestIR& req);

    // Direct synchronous evaluation (also used by micro-batcher worker)
    std::vector<DecisionResponseIR> evaluate_batch_sync(const std::vector<DecisionRequestIR>& batch);

    std::uint64_t queue_rejected_count() const noexcept { return rejected_count_.load(); }
    std::size_t current_tier_index() const noexcept { return active_tier_idx_.load(); }

private:
    struct LoadedModelSlot {
        ModelManifestEntry entry;
        std::shared_ptr<IDecisionModelAdapter> adapter;
        std::shared_ptr<IRuntimeBackend> backend;
        bool initialized = false;
    };

    struct PendingItem {
        DecisionRequestIR req;
        std::mutex mtx;
        std::condition_variable cv;
        bool done = false;
        DecisionResponseIR resp;
    };

    bool ensure_model_ready(const std::string& model_id,
                            std::shared_ptr<LoadedModelSlot>& slot_out,
                            std::string& err_out);
    DecisionResponseIR evaluate_single_with_fallback(const DecisionRequestIR& req);
    void batch_worker_loop();

    MicroBatchConfig cfg_;
    ModelRegistry registry_;
    mutable std::mutex slots_mtx_;
    std::unordered_map<std::string, std::shared_ptr<LoadedModelSlot>> slots_;

    std::mutex q_mtx_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<PendingItem>> queue_;
    std::thread worker_;
    bool running_ = false;
    bool stop_requested_ = false;

    std::atomic<std::uint64_t> rejected_count_{0};
    std::atomic<std::size_t> active_tier_idx_{0};
    std::atomic<std::uint32_t> consecutive_slow_{0};
};

} // namespace laya
