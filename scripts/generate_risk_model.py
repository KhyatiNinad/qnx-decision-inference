#!/usr/bin/env python3
"""Generate a minimal synthetic ONNX risk model (--dim 8) for local/QNX smoke tests.

Creates models/risk_model.onnx mapping an 8-float input vector "input" ->
2-float output "output" ([safe_logit, risk_logit]) using standard ONNX MatMul + Add.
Requires: pip install onnx numpy
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic 8-float ONNX risk model")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "models" / "risk_model.onnx"),
        help="Output ONNX file path (default: models/risk_model.onnx)",
    )
    parser.add_argument("--dim", type=int, default=8, help="Input feature vector width (default: 8)")
    args = parser.parse_args()

    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, helper
    except ImportError as exc:
        print(
            f"Missing dependency ({exc}). Install with: pip install onnx numpy",
            file=sys.stderr,
        )
        return 1

    weights = np.zeros((args.dim, 2), dtype=np.float32)
    weights[:, 0] = -0.35  # safe logit weight
    weights[:, 1] = 0.65   # risk logit weight
    bias = np.array([0.4, -0.5], dtype=np.float32)

    w_init = helper.make_tensor("W", TensorProto.FLOAT, [args.dim, 2], weights.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [2], bias.tolist())

    matmul_node = helper.make_node("MatMul", inputs=["input", "W"], outputs=["mm_out"])
    add_node = helper.make_node("Add", inputs=["mm_out", "B"], outputs=["output"])

    graph = helper.make_graph(
        [matmul_node, add_node],
        "synthetic_risk_gate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, args.dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    print(f"[generate_risk_model] Wrote {out_path} (dim={args.dim}, opset=13)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
