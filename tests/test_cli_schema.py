"""Schema and CLI integration tests invoked through the Python adapter."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import bench  # noqa: E402


def _ensure_binary() -> Path:
    try:
        return bench.find_binary()
    except FileNotFoundError:
        subprocess.run(["cargo", "build"], cwd=REPO_ROOT, check=True)
        return bench.find_binary()


def _sample_ndjson() -> str:
    rows = [
        {
            "id": 1,
            "ts_epoch_s": 1_704_067_200,
            "precinct": 1,
            "lat_e5": 4_075_000,
            "lon_e5": -7_399_000,
            "category": 1,
            "priority": "high",
        },
        {
            "id": 2,
            "ts_epoch_s": 1_704_067_210,
            "precinct": 1,
            "lat_e5": 4_075_100,
            "lon_e5": -7_399_100,
            "category": 2,
            "priority": "low",
        },
        {
            "id": 3,
            "ts_epoch_s": 1_704_070_800,
            "precinct": 2,
            "lat_e5": 4_076_000,
            "lon_e5": -7_398_000,
            "category": 1,
            "priority": "high",
        },
        {
            "id": 4,
            "ts_epoch_s": 1_704_070_810,
            "precinct": 2,
            "lat_e5": 4_076_050,
            "lon_e5": -7_398_050,
            "category": 2,
            "priority": "high",
        },
    ]
    return "\n".join(json.dumps(r) for r in rows) + "\n"


class TestCliSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.binary = _ensure_binary()

    def test_ingest_forecast_mine_schemas(self) -> None:
        payload = _sample_ndjson()
        ing = bench.run_cli("ingest", binary=self.binary, stdin_text=payload)
        self.assertEqual(ing["total_records"], 4)
        self.assertEqual(ing["cell_count"], 2)

        fc = bench.run_cli("forecast", binary=self.binary, stdin_text=payload)
        self.assertEqual(len(fc["forecasts"]), 2)
        self.assertEqual(len(fc["ridge_weights"]), 10)

        mn = bench.run_cli(
            "mine",
            binary=self.binary,
            stdin_text=payload,
            min_support=0.5,
            min_confidence=0.8,
        )
        self.assertGreaterEqual(len(mn["rules"]), 2)

    def test_bench_synthetic_and_strict_reject(self) -> None:
        res = bench.run_cli("bench", binary=self.binary, rows=200, seed=7)
        self.assertEqual(res["total_records"], 200)
        self.assertGreater(res["cell_count"], 0)

        bad_payload = '{"id":1,"precinct":0}\n'
        with self.assertRaises(RuntimeError):
            bench.run_cli("ingest", binary=self.binary, stdin_text=bad_payload, strict=True)

    def test_rejects_flag_as_path_and_malformed_schema(self) -> None:
        proc = subprocess.run(
            [str(self.binary), "--cmd", "ingest", "--output", "--strict"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("missing value for --output", proc.stderr)

        with self.assertRaises(ValueError):
            bench.validate_schema(
                "ingest",
                {
                    "command": "ingest",
                    "total_records": True,
                    "rejected_records": 0,
                    "elapsed_ms": 0.1,
                    "cell_count": 0,
                    "cells": [],
                },
            )
        with self.assertRaises(ValueError):
            bench.validate_schema(
                "forecast",
                {
                    "command": "forecast",
                    "total_records": 1,
                    "rejected_records": 0,
                    "elapsed_ms": 0.1,
                    "cell_count": 1,
                    "logistic_iterations": 1,
                    "ridge_weights": [],
                    "logistic_weights": [],
                    "forecasts": [
                        {
                            "precinct": 1,
                            "hour_bucket": 0,
                            "predicted_volume": float("nan"),
                            "high_priority_prob": 0.5,
                        }
                    ],
                },
            )

    def test_verify_parity_rejects_nan_swapped_keys_and_rule_metric_drift(self) -> None:
        base = {
            "total_records": 2,
            "rejected_records": 0,
            "cell_count": 2,
            "ridge_weights": [1.0],
            "logistic_weights": [0.5],
            "forecasts": [
                {"precinct": 1, "hour_bucket": 10, "predicted_volume": 2.0, "high_priority_prob": 0.4},
                {"precinct": 2, "hour_bucket": 10, "predicted_volume": 2.0, "high_priority_prob": 0.4},
            ],
            "rules": [
                {"antecedent": [1], "consequent": 2, "count": 2, "support": 1.0, "confidence": 1.0}
            ],
        }
        nan_case = json.loads(json.dumps(base))
        nan_case["ridge_weights"] = [float("nan")]
        with self.assertRaises(AssertionError):
            bench.verify_parity(base, nan_case)

        inf_case = json.loads(json.dumps(base))
        inf_case["logistic_weights"] = [float("inf")]
        with self.assertRaises(AssertionError):
            bench.verify_parity(base, inf_case)

        swapped = json.loads(json.dumps(base))
        swapped["forecasts"] = list(reversed(swapped["forecasts"]))
        with self.assertRaises(AssertionError):
            bench.verify_parity(base, swapped)

        drifted = json.loads(json.dumps(base))
        drifted["rules"][0]["confidence"] = 0.5
        with self.assertRaises(AssertionError):
            bench.verify_parity(base, drifted)


if __name__ == "__main__":
    unittest.main()
