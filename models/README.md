# Laya Decision Model Artifacts

> **Target Deployment:** Place exported Laya ONNX bundles (outside git due to >800 MB FP16 weights) on QNX target storage, e.g. `/data/home/qnxuser/models/laya/`:
> - `model_fp16.onnx` + `model_fp16.onnx_data`
> - `tokenizer.json` (ModernBERT 50,368-token vocab)
> - `config.json` (includes multi-qtype temperature table `noul:2`, `choice:*`, `score:3-5`)
> - Optional `manifest.json` (`sha256` checksums verified by `LayaBundle::load_bundle()`).

Run on QNX 8.0 target:
```sh
ORT_C_WORKER_PATH=/tmp/ort_c_worker /tmp/ladecided \
  --laya-dir /data/home/qnxuser/models/laya \
  --question "Is this action destructive or dangerous?" \
  --state "Agent proposes tool call: telemetry_read(channel=imu0)."
```

## Sample Synthetic Risk Model (`risk_model.onnx`)

To generate a small 8-feature synthetic ONNX risk model for `detinfer` / `ladecided` smoke tests:
```sh
pip install onnx numpy
python3 scripts/generate_risk_model.py --out models/risk_model.onnx --dim 8
```
