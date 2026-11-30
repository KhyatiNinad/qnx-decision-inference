# qnx-decision-inference

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Target: QNX 8.0](https://img.shields.io/badge/Target-QNX%20Neutrino%208.0-green.svg)](#prerequisites)

**Deterministic ONNX + Laya decision inference on QNX Neutrino 8.0, with bounded-latency IPC, zero-copy shared memory, and admission control.**

> **Trademark Notice:** `"QNX"` is a descriptive term only. This project is not affiliated with, sponsored by, or endorsed by BlackBerry Limited or QNX Software Systems.  
> **Timing Caveat:** All timing figures are QEMU/software-emulation results only. No hardware benchmarks are claimed. Results on real QNX hardware will differ.

---

## What Is a Decision Model?

Unlike generative LLMs that emit variable-length text tokens step by step, a **typed decision model** evaluates a structured query (`[state, question, options]`) in a **single forward pass** and outputs calibrated probabilities over fixed choices (`ALLOW` / `DENY`, or discrete option scores). One-pass inference gives predictable compute cost and Platt/temperature-calibrated probabilities — ideal for latency-bounded edge actuation gates.

---

## Architecture

```mermaid
flowchart LR
  CLIENT["Client / Safety Gate (QNX MsgSend + TimerTimeout)"] -->|"QnxInferMsg / SHM"| DET["detinfer (C++17 / ArenaAllocator + AdmissionController)"]
  SVC["ladecided (name_attach Service)"] --> LIB["libladecide (LayaEngine BPE + MultiQTypeCalibration)"]
  DET -->|"Binary/SHM Pipe"| WRK["ort_c_worker (Pure C11 / ABI Isolation)"]
  LIB -->|"Mutex + poll() Pipe"| WRK
  WRK -->|"ORT C API (Sequential, No Spin)"| ORT["libonnxruntime.so (QNX apk v1.24.4-r0)"]
```

### Our Code vs. QNX Packages

| Component | Ownership | Role |
|---|---|---|
| `detinfer/` | Ours (Apache 2.0) | `ArenaAllocator`, `ChannelServer`, `shm_open` zero-copy slot, `AdmissionController`, `SCHED_FIFO` |
| `detinfer/ort_c_worker.c` | Ours (Apache 2.0) | Pure-C ABI isolation bridge separating QNX SDP `libstdc++` C++17 apps from `onnxruntime` APK `libc++` |
| `libladecide/` + `service/` | Ours (Apache 2.0) | Native C++17 port of Laya ByteLevel BPE (`50,368` tokens), `SequenceBuilder`, `Calibration`, `ladecided` IPC service |
| `libonnxruntime.so` | QNX Official APK (`onnxruntime 1.24.4-r0`, MIT) | Installed via `pkgin` on QNX 8.0 target; **not** compiled from source or vendored here |

---

## Quick Start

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
./build-qnx/detinfer/detinfer --model models/risk_model.onnx --demo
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
├── models/                  # Model documentation + download instructions (no weights committed)
├── scripts/                 # generate_risk_model.py, run_tests.sh
├── docs/                    # codelab.md
└── tests/                   # test_detinfer.cpp, test_ladecide.cpp, test_laya_real.py
```

---

## Licence & Notice

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).  
All model weights are excluded from git; Laya weights carry the upstream Apache 2.0 licence.
