/*
 * latency_tracker.h - Fixed-capacity N=1000 bounded latency ring buffer (no hot-path alloc).
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace detinfer {

struct LatencyStats {
    std::size_t count{0};
    uint64_t p50_us{0};
    uint64_t p95_us{0};
    uint64_t p99_us{0};
    uint64_t max_us{0};
};

class LatencyTracker {
public:
    static constexpr std::size_t kCapacity = 1000;

    void record(uint64_t latency_us) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        samples_[write_idx_] = latency_us;
        write_idx_ = (write_idx_ + 1) % kCapacity;
        if (count_ < kCapacity) {
            ++count_;
        }
    }

    LatencyStats snapshot() const {
        std::array<uint64_t, kCapacity> copy{};
        std::size_t n = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            n = count_;
            for (std::size_t i = 0; i < n; ++i) {
                copy[i] = samples_[i];
            }
        }
        LatencyStats stats{};
        stats.count = n;
        if (n == 0) return stats;

        std::sort(copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(n));
        auto pct = [&](double p) -> uint64_t {
            const std::size_t idx = static_cast<std::size_t>((p * static_cast<double>(n - 1)) / 100.0);
            return copy[std::min(idx, n - 1)];
        };
        stats.p50_us = pct(50.0);
        stats.p95_us = pct(95.0);
        stats.p99_us = pct(99.0);
        stats.max_us = copy[n - 1];
        return stats;
    }

private:
    mutable std::mutex mtx_;
    std::array<uint64_t, kCapacity> samples_{};
    std::size_t write_idx_{0};
    std::size_t count_{0};
};

} // namespace detinfer
