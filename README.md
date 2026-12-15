# QNX Decision Inference Engine (`qnx-decision-inference`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Target: QNX OS 8.0](https://img.shields.io/badge/Target-QNX%20OS%208.0-green.svg)](#quick-start)

**Adapter-based universal decision model inference engine for QNX OS 8.0 — supporting `/v1/systemone`, `/v1/decisions`, QNX IPC + zero-copy shared memory, micro-batching, and real-time admission control.**

> **Timing Caveat:** All timing figures are **Grade C — QEMU Emulated** (software-emulation results only). No hardware benchmarks are claimed; results on real QNX hardware will differ.

---

## What Is `qnx-decision-inference`?

`qnx-decision-inference` brings modern **typed decision models** to **QNX OS 8.0** behind a single, plug-and-play **adapter runtime** (`detinfer` + `libladecide` + `ladecided`).

Unlike generative LLMs that emit variable-length text tokens step by step, a **typed decision model** evaluates a structured query (`[state, question(s), options]`) in a **single forward pass** and outputs calibrated probabilities over fixed choices (`ALLOW` / `DENY`, categorical choices, or ordinal expectation scores). One-pass inference gives predictable compute cost and Platt/temperature-calibrated probabilities — ideal for latency-bounded edge actuation gates with zero cloud dependency.

---

## Deployment Topology

![QNX OS 8.0 Deployment Topology](docs/assets/qnx-deployment-topology.svg)

---

## Plug-and-Play Adapter Architecture

`qnx-decision-inference` separates ingress transport, canonical decision IR, model-family prompt/tensor packing, tokenizers, and ABI-isolated execution backends. New models drop in via `decision_manifest.yaml` or by implementing `IDecisionModelAdapter` — see **[docs/extending-adapters.md](docs/extending-adapters.md)** for the full step-by-step developer guide.

![5-Layer Decision Inference Adapter Architecture](docs/assets/architecture-5layer.svg)

```mermaid
flowchart LR
  IN["HTTP (/v1/systemone, /v1/decisions)\nQNX IPC (LayaIpcMsg v1/v2 + SHM)\nCLI (--laya-dir, --serve-http)"] --> CORE["Canonical Decision IR\n+ laya.cpp Micro-Batcher\n+ AdmissionController (fallback_chain)"]
  CORE --> FAM["Model Family Adapters\nLayaMasked (Laya, Julia-1)\nSeqClassifier (DeBERTa, PromptGuard)\nPointerHead (Kev-4B/9B)\nCausalLogit (Qwen3.5-2B, Nimble-9B, d1)\nTabularVector | RemoteSystemOne (Mammoth-1)"]
  FAM --> RT["ABI-Isolated Backends\nort_c_worker (Pure C11, ORT APK 1.24.4-r0)\nGgufLlamaBackend (Clang-21 Isolated HTTP)\nRuleFallbackBackend"]
```

### Micro-Batching, `fallback_chain` & QNX ABI Isolation

![/v1/systemone Micro-Batching & Fallback Sequence](docs/assets/systemone-batch-flow.svg)

![QNX 8.0 C++ ABI Isolation Boundary](docs/assets/qnx-abi-isolation.svg)

### Supported Models & Hardware Sizing

| Model Family | Backbone / Scoring | Memory / Hardware Spec | Status on QNX 8.0 QEMU (`8 GiB`) |
|---|---|---|---|
| **Tabular Risk Gate** | 1..64 float32 → Platt sigmoid | `<64 MB` RAM | ✅ **Live QNX QEMU Tested** (`risk_model.onnx`) |
| **Laya** (`421M FP16`) | ModernBERT-large `[MASK]` + multi-qtype temp softmax | `~2–4 GB` RAM (`~811 MiB` model files) | ✅ **Live QNX QEMU Tested** (`noul` P(true) verified) |
| **Qwen3.5-2B** (via `CausalLogitAdapter`) | Standard causal LLM adapted via `llama-server` APK (`0.0.9006-r1`, `max_tokens=4`, `temperature=0.0` `0..N-1` option-index bridge) | `~1.9 GB` GGUF+mmproj | ✅ **Live QNX QEMU Verified** (`llama-server` APK + HTTP codec tested) |
| **Julia-1** (`144.3M`) | `mmBERT-small` Unigram 256k encoder | `~1 GB` RAM | Adapter / Unigram tokenizer spec |
| **Kev-4B / Kev-9B** | Qwen3.5-Base + LoRA + Pointer Head | `4B Q4: ~3 GB`; **`9B Q4_K_M: min 10 GB RAM / 12 GB VRAM`** (`Q8/FP16: 16–24 GB+`) | **Adapter + Spec + Synthetic Fixture Tested Only** (9B exceeds 8 GiB QEMU) |
| **Nimble-9B v2** | Contrastive Causal LM option logprobs (`Apache 2.0`) | **`Q4_K_M: min 10 GB RAM / 12 GB VRAM`** (`Q8/FP16: 16–24 GB+`) | **Adapter + Spec + Synthetic Fixture Tested Only** (exceeds 8 GiB QEMU) |
| **Mammoth-1 / OpenJev** (`27B`) | Host/accelerator offload (`POST /v1/systemone`) | **`24 GB+ VRAM`** remote node (`MIT`) | **HTTP Offload (`RemoteSystemOneAdapter`) + Mock Tests Only** |

*Want to add another decision model? Follow the step-by-step instructions in **[docs/extending-adapters.md](docs/extending-adapters.md)**.*

### Our Code vs. QNX Packages

| Component | Ownership | Role |
|---|---|---|
| `detinfer/` | Ours (Apache 2.0) | `ArenaAllocator`, `ChannelServer`, `shm_open` zero-copy slot, `AdmissionController`, `SCHED_FIFO` |
| `detinfer/ort_c_worker.c` | Ours (Apache 2.0) | Pure-C ABI isolation bridge separating QNX SDP `libstdc++` C++17 apps from `onnxruntime` APK `libc++` |
| `libladecide/` + `service/` | Ours (Apache 2.0) | Native C++17 port of Laya ByteLevel BPE (`50,368` tokens), `SequenceBuilder`, `Calibration`, `ladecided` IPC service |
| `libonnxruntime.so` | QNX Official APK (`onnxruntime 1.24.4-r0`, MIT) | Installed via `pkgin` on QNX 8.0 target; **not** compiled from source or vendored here |

---

## Quick Start

- **QNX Version:** QNX OS 8.0 / QNX SDP 8.0.0 (`qnx800`)
- **Target:** QEMU `x86_64` with KVM (`QSTI` image: `output/ifs.bin` + `output/disk-qemu.vmdk`, 6 vCPUs, 8 GB RAM, SSH on `127.0.0.1:2222` as `qnxuser`), booted via `run-qsti-8g-fast.sh` (cross-compilation also supports `aarch64le`)
- **Toolchain:** QNX SDP 8.0 `qcc` / `q++` (`gcc_ntox86_64` / `gcc_ntoaarch64le`), CMake (`cmake/qnx-toolchain.cmake`), and `onnxruntime` (`1.24.4-r0`) APK sysroot on WSL2 Ubuntu 24.04

For full step-by-step instructions on installing WSL2, QNX SDP 8.0, QEMU/KVM, unpacking and booting the QSTI image with `run-qsti-8g-fast.sh`, configuring passwordless SSH, and installing `onnxruntime` APKs, see the **[QNX OS 8.0 Environment Setup Guide](docs/qnx-environment-setup.md)**.

### 1. Host Build & Tests (C++17 + Python Parity)

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
python3 -m unittest host/parity_check.py -v
```

### 2. QNX 8.0 Cross-Compile (`x86_64` & `aarch64le`)

Requires QNX SDP 8.0 sourced (`source ~/qnx800/qnxsdp-env.sh`) and target `onnxruntime` APK (`1.24.4-r0`) sysroot staged into `$HOME/qnx-ort-sysroot` (`include/onnxruntime/` and `lib/libonnxruntime.so*`):

```bash
cmake -S . -B build-qnx \
  -DCMAKE_TOOLCHAIN_FILE=cmake/qnx-toolchain.cmake \
  -DQNX_ARCH=x86_64 \
  -DQNX_ORT_SYSROOT=$HOME/qnx-ort-sysroot \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-qnx -j
```

*(Pass `-DQNX_ARCH=aarch64le` for ARM64 targets.)*

### 3. Generate a Sample Synthetic Risk Model (`models/risk_model.onnx`)

No binary ONNX weights are committed to this repository. To generate a lightweight 8-float linear risk model (`models/risk_model.onnx`) for local/QNX `detinfer` and `ladecided` testing:

```bash
pip install onnx numpy
python3 scripts/generate_risk_model.py --out models/risk_model.onnx --dim 8
```

You can then validate it with `detinfer`:

```bash
./build-host/detinfer/detinfer --model models/risk_model.onnx --demo
```

### 4. Download Laya 421M Decision Bundle (Apache 2.0)

Download from HuggingFace [`onnx-community/laya-typed-decisions-ONNX`](https://huggingface.co/onnx-community/laya-typed-decisions-ONNX) onto your QNX target (e.g., `/data/home/qnxuser/models/laya/`):

- `onnx/model_fp16.onnx` (4.2 MB)
- `onnx/model_fp16.onnx_data` (804 MB)
- `tokenizer.json` (3.4 MB)
- `config.json` (3.2 KB)

Run on QNX target:

```sh
ORT_C_WORKER_PATH=/tmp/ort_c_worker /tmp/ladecided \
  --laya-dir /data/home/qnxuser/models/laya \
  --question "Is this action destructive or dangerous?" \
  --state "Agent proposes tool call: telemetry_read(channel=imu0)."
```

---

## Repository Layout

```text
qnx-decision-inference/
├── CMakeLists.txt           # Combined root: detinfer + libladecide + ladecided + tests
├── cmake/                   # qnx-toolchain.cmake, ladecide.pc.in
├── detinfer/                # ArenaAllocator, ChannelServer, shm_open, AdmissionController, ort_c_worker.c
├── libladecide/             # C++17 BPE tokenizer, SequenceBuilder, Platt calibration, LayaEngine
├── service/                 # ladecided QNX name_attach IPC daemon
├── host/                    # parity_check.py + 500 golden parity fixtures
├── models/                  # Model documentation + manifests + download instructions (no weights committed)
├── scripts/                 # generate_risk_model.py, run_tests.sh
├── docs/                    # codelab.md, extending-adapters.md, assets/*.svg architecture diagrams
└── tests/                   # test_detinfer.cpp, test_ladecide.cpp, test_laya_real.py
```

---

## Licence & Trademark Notice

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).  
All model weights are excluded from git; Laya weights carry the upstream Apache 2.0 licence.

> **Trademark Disclaimer:** `"QNX"` is a descriptive term only. This project is not affiliated with, sponsored by, or endorsed by BlackBerry Limited or QNX Software Systems.
