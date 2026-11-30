/*
 * admission.h - Queue depth / latency admission control & model ladder for detinfer.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace detinfer {

enum class ModelTier : std::uint8_t {
    FULL = 0,
    INT8_QUANTIZED = 1,
    LIGHTWEIGHT_FALLBACK = 2
};

class AdmissionController {
public:
    AdmissionController(std::size_t max_inflight = 8, std::uint64_t p99_budget_us = 10000) noexcept
        : max_inflight_(max_inflight), p99_budget_us_(p99_budget_us) {}

    bool try_acquire() noexcept {
        std::size_t cur = inflight_.load(std::memory_order_relaxed);
        while (cur < max_inflight_) {
            if (inflight_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {
                return true;
            }
        }
        rejected_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void release(std::uint64_t observed_us) noexcept {
        const auto prev = inflight_.load(std::memory_order_relaxed);
        if (prev > 0) {
            inflight_.fetch_sub(1, std::memory_order_release);
        }
        if (observed_us > p99_budget_us_) {
            consecutive_slow_.fetch_add(1, std::memory_order_relaxed);
            if (consecutive_slow_.load(std::memory_order_relaxed) >= 3) {
                const auto cur = tier_.load(std::memory_order_relaxed);
                if (cur == ModelTier::FULL) tier_.store(ModelTier::INT8_QUANTIZED, std::memory_order_release);
                else if (cur == ModelTier::INT8_QUANTIZED) tier_.store(ModelTier::LIGHTWEIGHT_FALLBACK, std::memory_order_release);
            }
        } else {
            consecutive_slow_.store(0, std::memory_order_relaxed);
        }
    }

    ModelTier current_tier() const noexcept { return tier_.load(std::memory_order_acquire); }
    std::uint64_t rejected_count() const noexcept { return rejected_.load(std::memory_order_relaxed); }

private:
    std::size_t max_inflight_;
    std::uint64_t p99_budget_us_;
    std::atomic<std::size_t> inflight_{0};
    std::atomic<std::uint64_t> rejected_{0};
    std::atomic<std::uint32_t> consecutive_slow_{0};
    std::atomic<ModelTier> tier_{ModelTier::FULL};
};

} // namespace detinfer
