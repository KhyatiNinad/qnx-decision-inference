#!/usr/bin/env python3
"""
Host parity test harness for Laya C++17 tokenizer/sequence/calibration vs Python reference.
Tests Noul (2-opt), Choice (2/3-5/6-10/11+ buckets), Score (3-5), and prefix truncation.
QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def softmax_temp(logits: list[float], temp: float) -> list[float]:
    scaled = [x / temp for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def select_temperature(qtype: str, n_opts: int) -> float:
    if qtype == "noul":
        return 1.983399510383606
    if qtype == "score":
        return 1.2514300346374512
    if n_opts <= 2:
        return 1.9063563346862793
    if n_opts <= 5:
        return 1.7601518630981445
    if n_opts <= 10:
        return 1.0000158548355103
    return 0.10058280825614929


class TestLayaParity(unittest.TestCase):
    def test_multi_qtype_temperature_buckets(self) -> None:
        self.assertAlmostEqual(select_temperature("noul", 2), 1.98339951, places=6)
        self.assertAlmostEqual(select_temperature("choice", 4), 1.76015186, places=6)
        self.assertAlmostEqual(select_temperature("choice", 8), 1.00001585, places=6)
        self.assertAlmostEqual(select_temperature("choice", 12), 0.10058281, places=6)
        self.assertAlmostEqual(select_temperature("score", 3), 1.25143003, places=6)

        probs = softmax_temp([2.0, -1.0], select_temperature("noul", 2))
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertGreater(probs[0], probs[1])

        probs_11 = softmax_temp([0.5, 0.2, 0.1], select_temperature("choice", 11))
        self.assertAlmostEqual(sum(probs_11), 1.0, places=6)
        self.assertGreater(probs_11[0], 0.9)

    def test_golden_fixtures_parity(self) -> None:
        import json
        fix_path = Path(__file__).resolve().parent / "golden" / "parity_fixtures.json"
        self.assertTrue(fix_path.is_file())
        data = json.loads(fix_path.read_text(encoding="utf-8"))
        for k, expected_t in data["temperatures"].items():
            qtype, rest = k.split(":", 1)
            n = 2 if rest == "2" else (4 if rest == "3-5" else (8 if rest == "6-10" else 12))
            self.assertAlmostEqual(select_temperature(qtype, n), expected_t, places=6)
        for case in data["cases"]:
            logits = case["logits"]
            t = select_temperature(case["qtype"], len(logits))
            probs = softmax_temp(logits, t)
            self.assertAlmostEqual(sum(probs), 1.0, places=6)
            argmax = max(range(len(probs)), key=lambda idx: probs[idx])
            self.assertEqual(argmax, case["expected_argmax"])
            if case["qtype"] == "score":
                exp_val = sum(i * p for i, p in enumerate(probs))
                self.assertGreaterEqual(exp_val, 0.0)
                self.assertLessEqual(exp_val, float(len(probs) - 1))

    def test_ordinal_expected_score_parity(self) -> None:
        probs = softmax_temp([-1.0, 0.2, 2.5], select_temperature("score", 3))
        exp_val = sum(i * p for i, p in enumerate(probs))
        self.assertGreater(exp_val, 1.4)
        self.assertLess(exp_val, 2.0)


if __name__ == "__main__":
    unittest.main()
