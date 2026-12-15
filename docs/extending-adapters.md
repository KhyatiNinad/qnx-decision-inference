# Extending `qnx-decision-inference` with New Decision Model Adapters

> **Target audience:** QNX C++17 / Python developers adding new decision model architectures, tokenizers, or inference backends without modifying QNX IPC, HTTP routing, admission control, or fail-closed safety envelopes.
>
> **Architecture status:** Specification & Extension Contract aligned with the planned `M1–M6` adapter runtime. Live QNX 8.0 QEMU execution is currently verified for native decision models (**Laya 421M FP16**, **`risk_model.onnx` (`--dim 8`)**) and **`CausalLogitAdapter` adapting standard causal LLMs** (**Qwen3.5-2B** via QNX `llama-server` APK using greedy `0..N-1` option-index decoding). Larger models (`Kev-9B`, `Nimble-9B`, `Mammoth-1` 27B) require higher-memory hardware or remote host offload (see [§6 Hardware Sizing Matrix](#6-hardware-sizing-matrix)).

---

## 1. Design Philosophy: 5 Pluggable Layers

Every model plugs into a five-layer pipeline connected by a canonical Intermediate Representation (`DecisionRequestIR` / `DecisionResponseIR`) and an opaque `EncodedInput` variant:

```text
1. Protocol Adapter (IProtocolAdapter)
   ├── POST /v1/systemone, /v1/decisions (Zero-dep POSIX / -lsocket HTTP/1.1)
   ├── QNX IPC v1 (LayaIpcMsg) & v2 (LayaIpcMsgV2 + shm_open)
   └── CLI (--laya-dir, --model, --serve-http)
            │
            ▼
2. Canonical IR, Micro-Batcher & Factory Registry
   ├── DecisionRequestIR { model, state, questions[], deadline_us, precision_tier }
   ├── AdmissionController (fallback_chain cascade on p99 overrun)
   └── AdapterFactoryRegistry + ModelAutoDetector (reads decision_manifest.yaml / config.json)
            │
            ▼
3. Model Family Adapter (IDecisionModelAdapter)
   ├── LayaMaskedAdapter       (Laya 421M, Julia-1 144M: [CLS]...[MASK]...[SEP])
   ├── SeqClassifierAdapter    (HF Encoders: DeBERTa-v3, PromptGuard, BGE)
   ├── PointerHeadAdapter      (Kev-4B / Kev-9B: hidden states + pointer projection)
   ├── CausalLogitAdapter      (Qwen3.5-2B, Nimble-9B v2, d1: constrained 0..N-1 option-index decode / logprobs)
   ├── TabularVectorAdapter    (Generic 1..N float32 feature risk models)
   └── RemoteSystemOneAdapter  (HTTP offload for 27B+ models like Mammoth-1 / OpenJev)
            │
            ▼
4. Tokenizer (ITokenizer) & Calibrator (ICalibrator)
   ├── ByteLevelBpeTokenizer | UnigramSentencePieceTokenizer | WordPieceTokenizer
   └── MultiQTypeTempCalibrator | PlattCalibrator | OrdinalExpectedScoreCalibrator
            │
            ▼
5. ABI-Isolated Execution Backend (IRuntimeBackend)
   ├── OrtCWorkerBackend       (Pure-C11 worker: INFER_TENSORS v2 + BATCH_IDS)
   ├── GgufLlamaBackend        (Clang-21 ABI isolated via HTTP / pure-C worker)
   └── RuleFallbackBackend     (Deterministic fail-closed emergency evaluator)
```

---

## 2. Core Contracts You Implement

### 2.1 Opaque `EncodedInput` Variant

Model families differ radically (token matrices vs float feature vectors vs raw causal prompts vs remote JSON payloads). Never leak tensor shapes into the router or HTTP server — pack your family-specific inputs inside `EncodedInput`:

```cpp
struct TensorSpec {
    std::string name;
    OrtDType    dtype;              // FLOAT, FLOAT16, INT64, INT32, UINT8, BOOL
    std::vector<int64_t> shape;     // e.g. {batch_size, seq_len}
    std::vector<uint8_t> raw_bytes; // row-major little-endian payload
};

using EncodedInput = std::variant<
    TensorBatch,        // multi-tensor inputs for ORT / GGML encoders
    FeatureVector,      // 1..N float32 scalars for TabularVectorAdapter
    PromptLogitSpec,    // prompt + option token sequences for CausalLogit / PointerHead
    RemoteJsonPayload   // pre-validated JSON payload for host/accelerator offload
>;
```

### 2.2 `IDecisionModelAdapter` Interface

```cpp
class IDecisionModelAdapter {
public:
    virtual ~IDecisionModelAdapter() = default;

    // Human-readable family id, e.g. "laya_masked", "pointer_head", "causal_logit"
    virtual std::string family_id() const = 0;

    // Validate manifest, weights SHA-256, SPDX licence, and warm up tokenizer/calibrator
    virtual bool initialize(const ModelManifestEntry& manifest,
                            std::shared_ptr<ITokenizer> tokenizer,
                            std::string& err_out) = 0;

    // Encode a canonical DecisionRequestIR (possibly batched questions sharing one state)
    virtual bool encode(const DecisionRequestIR& req,
                        EncodedInput& encoded_out,
                        std::string& err_out) const = 0;

    // Convert raw backend outputs (logits, hidden dot-products, logprobs) into calibrated probabilities
    virtual bool decode(const DecisionRequestIR& req,
                        const RawBackendOutput& raw_out,
                        DecisionResponseIR& resp_out,
                        std::string& err_out) const = 0;
};
```

### 2.3 QNX C++ ABI Isolation Rule (Mandatory for New Backends)

Live QNX 8.0 APK inspection shows why direct C++ linkage breaks:

- `onnxruntime` (`1.24.4-r0`) links `libc++.so.1`.
- `llama.cpp` (`0.0.9006-r1`) is compiled with **Clang 21.1.3** (`/usr/lib/llama.cpp/libllama.so`, `libggml.so`) and ships **no headers in `/usr/include`**.
- **Rule:** QNX SDP 8.0 `q++` (`libstdc++`) binaries **must never** directly link `libonnxruntime.so`, `libllama.so`, or `libggml.so`. All new backends MUST isolate across either:
  1. **A pure-C11 subprocess worker** communicating over binary pipes / `shm_open` (`ort_c_worker` for ONNX, or a future pure-C `ggml_c_worker`), OR
  2. **Localhost / remote HTTP** using our zero-dependency POSIX/`-lsocket` HTTP client (`GgufLlamaBackend` / `RemoteSystemOneAdapter`).

---

## 3. Step-by-Step Guide: Onboarding a New Model

### Path A: Zero-Code Onboarding via `decision_manifest.yaml`

If your new model matches an existing adapter family (`laya_masked`, `hf_seq_cls`, `pointer_head`, `causal_logit`, `tabular_float`, `remote_systemone`) and existing tokenizer (`bytelevel_bpe`, `unigram_sp`, `wordpiece`, `runtime_native`), add an entry to `decision_manifest.yaml` — **zero C++ edits required**:

```yaml
models:
  - id: julia-1-edge
    aliases: ["julia-1", "multilingual-fast"]
    family_adapter: laya_masked        # mmBERT-small / XLM-R masked encoder
    tokenizer: unigram_sp              # 256k SentencePiece / HF Unigram JSON
    backend: ort_c_worker
    model_path: /data/home/qnxuser/models/julia-1/model_fp16.onnx
    sha256: "<64-hex-sha256>"
    license: Apache-2.0                # Checked before loading weights
    min_ram_mb: 1024
    fallback_chain:
      - julia-1-edge
      - tabular-risk-fast
      - rule-abstain-emergency
```

**Fail-Closed Licence Gate:** The registry rejects non-OSI or revenue-capped licenses (such as `LFM-Open-1.0`) by default unless the deployment policy explicitly sets `allow_restricted_licenses: true`.

---

### Path B: Adding a Brand-New Model Family Adapter in C++

Suppose you want to add a new scoring mechanism (for example, a new dual-encoder reward model or an upgraded **Pointer Head** variant like `Kev-9B`):

1. **Create your adapter class** under `libladecide/src/adapters/<your_adapter>.cpp`:
   - Subclass `IDecisionModelAdapter`.
   - In `encode()`: pack prompts or feature tensors into `EncodedInput`.
   - In `decode()`: compute calibrated probabilities (temperature softmax, ordinal `expected_score`, or fail-closed abstain if NaN/Inf/empty).
2. **Register in `AdapterFactoryRegistry`** (`libladecide/src/model_registry.cpp`):

   ```cpp
   registry.register_adapter("my_custom_adapter", []() {
       return std::make_unique<MyCustomAdapter>();
   });
   ```

3. **Add `ModelAutoDetector` heuristic (optional):** Inspect `config.json` (`architectures`, `model_type`) or ONNX/GGUF tensor names so users do not even need to set `family_adapter` manually.
4. **Update `CMakeLists.txt`** to compile `<your_adapter>.cpp` into `ladecide` cleanly on both Host (`g++`/`clang++`) and QNX SDP 8.0 (`q++`).
5. **Add golden unit + parity fixtures (`tests/` + `host/`):**
   - Never rely on 9B/27B weight downloads in CI or QEMU tests.
   - Always test `encode()` / `decode()` mathematically against a lightweight synthetic tensor / hidden-state fixture (`float` vector or mock HTTP JSON) **first** on host (`ctest`) and QNX target.

---

### Path C: Adding a New Tokenizer or Execution Backend

- **New Tokenizer (`ITokenizer`):** Implement `tokenize(text, max_len, ids_out)` and add a Python HuggingFace `AutoTokenizer` comparison case in `host/parity_check.py`. Token IDs must match `100%` (especially special tokens `[CLS]`, `[SEP]`, `[MASK]`, Unicode bytes, and truncation markers).
- **New Backend (`IRuntimeBackend`):**
  - For ONNX graphs: reuse `ort_c_worker` with `ORT_BIN_CMD_INFER_TENSORS` (v2 dynamic tensor descriptor envelope) — you do **not** need a new worker binary.
  - For custom GGUF / accelerator runtimes: communicate over localhost POSIX sockets (`-lsocket` on QNX) or spawn a pure-C11 worker binary obeying binary pipe framing + `SIGEV_PULSE` deadlines.

---

## 4. Micro-Batching & Admission Tier Contracts

Adapters automatically benefit from `laya.cpp`-compatible micro-batching when running behind `detinfer` / `ladecided --serve-http`:

- `--batch-wait-ms <ms>` (default `2`): max coalesce window to group concurrent requests or `N` questions sharing a single `state`.
- `--max-batch-questions <N>` (default `8`): caps `(B, T)` tensor row count per ORT/backend pass.
- `--max-queue-depth <M>`: returns fail-closed `QUEUE_FULL` (`HTTP 429`) instead of unbounded queuing.
- `--no-batching`: disables coalescing for strict per-request jitter isolation.
- **`fallback_chain`:** When `AdmissionController` detects p99 latency above `--p99-budget-us`, it steps cleanly down the manifest's `fallback_chain` (`PRIMARY -> QUANTIZED -> FAST_TINY -> RULE_ABSTAIN`) rather than crashing or timing out silently.

---

## 5. Pre-Submission Checklist for New Adapters

Before opening a PR with a new adapter:

- [ ] **Fail-closed defaults verified:** missing weights, SHA-256 mismatch, NaN logits, deadline exceeded, or disallowed SPDX licence all yield `abstained = true` / `allowed = false, risk_score = 1.0`.
- [ ] **Zero ABI cross-contamination:** `ldd` / `objdump` confirms `q++` binaries do not directly depend on Clang-21 `libllama.so`/`libggml.so` or `libc++` `libonnxruntime.so`.
- [ ] **No weights committed:** `.onnx`, `.onnx_data`, `.gguf`, `.safetensors` excluded via `.gitignore`; only download URLs, byte sizes, SHA-256 hashes, and hardware sizing go in `models/` / `NOTICE`.
- [ ] **Parity & QNX cross-build green:** `ctest`, Python tokenizer/softmax parity checks, and `cmake -DCMAKE_TOOLCHAIN_FILE=cmake/qnx-toolchain.cmake` (`x86_64` & `aarch64le`) all pass.

---

## 6. Hardware Sizing Matrix (QNX Edge vs. High-Memory Targets)

Not every decision model fits inside an 8 GiB QEMU VM. Choose adapters according to target hardware RAM/VRAM and state honestly which models were tested live vs via synthetic/mock harnesses:

| Model (Source) | Architecture / Scoring | Recommended Hardware (RAM / VRAM) | 8 GiB QNX QEMU Status |
|---|---|---|---|
| **Tabular Risk Gate** | `TabularVectorAdapter` (1..64 floats → Platt) | `<64 MB` RAM | ✅ **Live Tested** |
| **Julia-1** (144.3M) | `mmBERT-small` Unigram 256k `[MASK]` / cls | `~1 GB` RAM | Feasible on QNX Edge |
| **Laya** (421M FP16) | ModernBERT-large `[MASK]` + multi-qtype temp | `~2–4 GB` RAM (`~811 MiB` disk) | ✅ **Live Tested** (`FP16` on QNX 8.0) |
| **Kev-4B** | Qwen3.5-Base + LoRA + Pointer Head (`Q4`) | `~2.5–3.5 GB` RAM | Tight on 8 GiB QEMU |
| **Kev-9B** | Qwen3.5-Base + LoRA + Pointer Head | **Min `10 GB` RAM / `12 GB` VRAM (`Q4_K_M`); `16–24 GB+` (`Q8`/`FP16`)** | **Adapter + Spec + Synthetic Fixture Tested Only** |
| **Nimble-9B v2** | Contrastive Causal LM logprobs (`Apache 2.0`) | **Min `10 GB` RAM / `12 GB` VRAM (`Q4_K_M`); `16–24 GB+` (`Q8`/`FP16`)** | **Adapter + Spec + Synthetic Fixture Tested Only** |
| **Mammoth-1 / OpenJev** (27B) | Large multimodal decision host offload | **`24 GB+` VRAM** host/accelerator node (`MIT`) | **HTTP Offload (`RemoteSystemOneAdapter`) + Mock Tests Only** |

> **Timing Caveat:** All timing figures are QEMU/software-emulation results only. No hardware benchmarks are claimed. Results on real QNX hardware will differ.
