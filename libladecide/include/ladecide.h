/*
 * ladecide.h - Deterministic risk scoring, Platt calibration, and decision gate.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace laya {

struct DecisionResult {
    float raw_logit = 0.0f;  // Uncalibrated model/fallback logit
    float risk_score = 1.0f; // Calibrated probability [0.0, 1.0] (fail-closed default 1.0)
    bool allowed = false;    // Threshold evaluation (risk_score < threshold)
    std::string reason;      // Explanation code
};

// Platt scaling calibrator: P(y=1|f) = 1 / (1 + exp(A * f + B))
class Calibration {
public:
    Calibration(double a = -1.0, double b = 0.0) noexcept;

    float calibrate(float raw_logit) const noexcept;
    bool set_parameters(double a, double b) noexcept;

    // Fit A, B via deterministic gradient descent on labeled logits.
    bool fit(const std::vector<float>& logits,
             const std::vector<int>& labels,
             std::size_t max_iters = 200,
             double lr = 0.1);

    double param_a() const noexcept { return a_; }
    double param_b() const noexcept { return b_; }

private:
    double a_;
    double b_;
};

class Scorer {
public:
    Scorer();
    ~Scorer();

    Scorer(const Scorer&) = delete;
    Scorer& operator=(const Scorer&) = delete;
    Scorer(Scorer&&) noexcept;
    Scorer& operator=(Scorer&&) noexcept;

    // Loads ONNX model via pure-C ort_c_worker. Fails closed (returns false) if worker/model
    // fails to initialize unless allow_synthetic_fallback is explicitly requested for offline tests.
    bool load_model(const std::string& model_path, bool allow_synthetic_fallback = false);
    bool is_loaded() const noexcept { return loaded_; }
    bool using_onnxruntime() const noexcept { return ort_active_; }
    const std::string& model_path() const noexcept { return model_path_; }

    // Evaluates features and writes raw logit. Returns false on inference/validation error
    // (never silently falls back when ONNX Runtime is active).
    bool try_score_logit(const std::vector<float>& features, float& logit_out) const;

    // Convenience wrapper returning NaN on error.
    float score_logit(const std::vector<float>& features) const;

private:
    struct OrtImpl;
    std::unique_ptr<OrtImpl> ort_;
    std::string model_path_;
    bool loaded_ = false;
    bool ort_active_ = false;
    bool allow_fallback_ = false;
};

class Decider {
public:
    explicit Decider(float risk_threshold = 0.5f);
    ~Decider() = default;

    bool load_model(const std::string& model_path, bool allow_synthetic_fallback = false);
    bool set_threshold(float threshold) noexcept;
    float threshold() const noexcept { return threshold_; }

    Calibration& calibration() noexcept { return calibration_; }
    const Calibration& calibration() const noexcept { return calibration_; }

    DecisionResult evaluate(const std::vector<float>& features);

private:
    Scorer scorer_;
    Calibration calibration_;
    float threshold_;
};

} // namespace laya
