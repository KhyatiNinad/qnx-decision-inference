/*
 * decision_adapter.h - 5-Layer Plug-and-Play Decision Adapter Contracts.
 *
 * Uses an opaque EncodedInput variant and AdapterFactoryRegistry so new
 * decision model families (Laya, Julia-1, Kev-4B/9B PointerHead, Nimble-9B,
 * HF SeqCls, Mammoth-1 Remote Offload) drop in cleanly without modifying HTTP,
 * QNX IPC, admission control, or calibration routing.
 *
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#include "decision_ir.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace laya {

enum class TensorDType : std::uint32_t {
    Float32 = 1,
    Float16 = 2,
    Int64 = 3,
    Int32 = 4,
    Uint8 = 5,
    Bool = 6
};

struct TensorSpec {
    std::string name;
    TensorDType dtype = TensorDType::Float32;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> raw_bytes;
};

struct TensorBatch {
    std::size_t batch_size = 1;
    std::vector<TensorSpec> inputs;
    std::vector<std::string> output_names;
    std::vector<std::size_t> logits_per_item; // Number of option logits expected per batch question
};

struct FeatureVector {
    std::vector<float> features;
};

struct PromptLogitSpec {
    std::string system_prompt;
    std::vector<std::string> item_prompts;
    std::vector<std::vector<std::string>> option_labels;
    std::vector<std::vector<float>> pointer_candidate_embeddings; // Optional [K, D] flattened for PointerHead
    std::size_t hidden_dim = 0;
};

struct RemoteJsonPayload {
    std::string endpoint_url;
    std::string json_body;
};

// Opaque encoded payload passed between IDecisionModelAdapter and IRuntimeBackend
using EncodedInput = std::variant<
    TensorBatch,
    FeatureVector,
    PromptLogitSpec,
    RemoteJsonPayload
>;

struct RawBackendOutput {
    bool ok = false;
    std::string reason;
    std::vector<std::vector<float>> item_logits;   // Per question in batch
    std::vector<std::vector<float>> hidden_states; // Optional final-layer hidden states [B][D]
    std::string raw_json_response;                 // Optional passthrough from RemoteSystemOneAdapter
};

// Abstract Tokenizer contract implemented by ByteLevelBPE, UnigramSP, WordPiece
class ITokenizer {
public:
    virtual ~ITokenizer() = default;
    virtual std::string tokenizer_kind() const = 0;
    virtual bool load_from_file(const std::string& path) = 0;
    virtual bool is_loaded() const noexcept = 0;
    virtual std::size_t vocab_size() const noexcept = 0;
    virtual std::vector<std::int64_t> encode(const std::string& text) const = 0;
    virtual std::int64_t cls_id() const noexcept = 0;
    virtual std::int64_t sep_id() const noexcept = 0;
    virtual std::int64_t pad_id() const noexcept = 0;
    virtual std::int64_t mask_id() const noexcept = 0;
    virtual std::int64_t unk_id() const noexcept = 0;
};

struct ModelManifestEntry {
    std::string id;
    std::vector<std::string> aliases;
    std::string family_adapter = "laya_masked"; // laya_masked | hf_seq_cls | pointer_head | causal_logit | tabular_float | remote_systemone
    std::string tokenizer = "auto";             // auto | bytelevel_bpe | unigram_sp | wordpiece | runtime_native
    std::string backend = "ort_c_worker";       // ort_c_worker | llama_http | remote_http | rule_fallback
    std::string bundle_dir;
    std::string model_path;
    std::string tokenizer_path;
    std::string config_path;
    std::string endpoint_url;                   // For llama_http / remote_systemone
    std::string sha256;                         // Optional expected SHA-256 hex digest
    std::string license = "Apache-2.0";
    std::uint64_t min_ram_mb = 64;
    std::uint64_t min_vram_mb = 0;
    std::vector<std::string> fallback_chain;    // Ordered cascade for AdmissionController
    std::vector<std::string> labels;            // Class labels for hf_seq_cls (e.g. ["SAFE", "UNSAFE"])
    double pointer_scale = 1.0;                 // Temperature / scaling for PointerHeadAdapter
};

struct LicensePolicy {
    bool allow_restricted_licenses = false;
    std::vector<std::string> allowed_spdx = {
        "Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause", "ISC"
    };

    bool is_allowed(const std::string& spdx_tag, std::string& reason_out) const;
};

class IDecisionModelAdapter {
public:
    virtual ~IDecisionModelAdapter() = default;
    virtual std::string family_id() const = 0;
    virtual bool initialize(const ModelManifestEntry& entry,
                            std::shared_ptr<ITokenizer> tokenizer,
                            std::string& err_out) = 0;
    virtual bool encode(const DecisionRequestIR& req,
                        EncodedInput& encoded_out,
                        std::string& err_out) const = 0;
    virtual bool decode(const DecisionRequestIR& req,
                        const RawBackendOutput& raw_out,
                        DecisionResponseIR& resp_out,
                        std::string& err_out) const = 0;
};

class IRuntimeBackend {
public:
    virtual ~IRuntimeBackend() = default;
    virtual std::string backend_id() const = 0;
    virtual bool initialize(const ModelManifestEntry& entry, std::string& err_out) = 0;
    virtual bool is_ready() const noexcept = 0;
    virtual bool execute(const EncodedInput& input, RawBackendOutput& out, std::string& err_out) = 0;
};

using AdapterBuilderFn = std::function<std::unique_ptr<IDecisionModelAdapter>()>;

class AdapterFactoryRegistry {
public:
    static AdapterFactoryRegistry& instance();

    void register_adapter(const std::string& family_id, AdapterBuilderFn fn);
    std::unique_ptr<IDecisionModelAdapter> create(const std::string& family_id) const;
    std::vector<std::string> registered_families() const;

private:
    AdapterFactoryRegistry();
    std::unordered_map<std::string, AdapterBuilderFn> builders_;
};

class ModelAutoDetector {
public:
    // Infers family_adapter, tokenizer, and backend from bundle_dir or model file
    static bool detect(const std::string& path, ModelManifestEntry& entry_out, std::string& err_out);
};

class ModelRegistry {
public:
    explicit ModelRegistry(LicensePolicy policy = {});

    void set_license_policy(const LicensePolicy& policy) { policy_ = policy; }
    const LicensePolicy& license_policy() const noexcept { return policy_; }

    bool load_manifest_yaml(const std::string& yaml_path, std::string& err_out);
    bool register_entry(const ModelManifestEntry& entry, std::string& err_out);
    bool auto_register_path(const std::string& id, const std::string& path, std::string& err_out);

    bool resolve(const std::string& name_or_alias, ModelManifestEntry& out) const;
    std::vector<ModelManifestEntry> list_entries() const;

    static std::string compute_sha256_hex(const std::string& file_path);

private:
    LicensePolicy policy_;
    std::vector<ModelManifestEntry> entries_;
    std::unordered_map<std::string, std::size_t> alias_index_;
};

} // namespace laya
