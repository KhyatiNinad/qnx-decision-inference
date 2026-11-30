/*
 * calibration.cpp - Platt scaling probability calibration.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#include "ladecide.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace laya {

Calibration::Calibration(double a, double b) noexcept
    : a_(std::isfinite(a) ? a : -1.0), b_(std::isfinite(b) ? b : 0.0) {}

bool Calibration::set_parameters(double a, double b) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    a_ = a;
    b_ = b;
    return true;
}

float Calibration::calibrate(float raw_logit) const noexcept {
    if (!std::isfinite(raw_logit) || !std::isfinite(a_) || !std::isfinite(b_)) {
        return 1.0f; // Fail-closed high risk on non-finite inputs
    }
    const double z = a_ * static_cast<double>(raw_logit) + b_;
    if (!std::isfinite(z)) {
        return 1.0f;
    }
    // Numerically stable sigmoid: 1 / (1 + exp(z))
    double prob = 0.5;
    if (z >= 0.0) {
        const double ez = std::exp(-z);
        prob = ez / (1.0 + ez);
    } else {
        const double ez = std::exp(z);
        prob = 1.0 / (1.0 + ez);
    }
    if (!std::isfinite(prob)) {
        return 1.0f;
    }
    prob = std::max(0.0, std::min(1.0, prob));
    return static_cast<float>(prob);
}

bool Calibration::fit(const std::vector<float>& logits,
                      const std::vector<int>& labels,
                      std::size_t max_iters,
                      double lr) {
    if (logits.empty() || logits.size() != labels.size() ||
        max_iters == 0 || !std::isfinite(lr) || lr <= 0.0) {
        return false;
    }
    for (float l : logits) {
        if (!std::isfinite(l)) {
            return false;
        }
    }

    double cand_a = a_;
    double cand_b = b_;
    const double n = static_cast<double>(logits.size());
    constexpr double kL2Reg = 1e-4;

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        double grad_a = 0.0;
        double grad_b = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const double target = labels[i] > 0 ? 1.0 : 0.0;
            const double z = cand_a * static_cast<double>(logits[i]) + cand_b;
            double p = 0.5;
            if (z >= 0.0) {
                const double ez = std::exp(-z);
                p = ez / (1.0 + ez);
            } else {
                const double ez = std::exp(z);
                p = 1.0 / (1.0 + ez);
            }
            const double err = target - p;
            grad_a += err * static_cast<double>(logits[i]);
            grad_b += err;
        }
        cand_a -= lr * ((grad_a / n) + kL2Reg * cand_a);
        cand_b -= lr * ((grad_b / n) + kL2Reg * cand_b);
        if (!std::isfinite(cand_a) || !std::isfinite(cand_b)) {
            return false;
        }
    }

    a_ = cand_a;
    b_ = cand_b;
    return true;
}

} // namespace laya
