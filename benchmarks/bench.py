"""Python CLI adapter and schema validator for the crimecast binary."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def find_binary(explicit: str | None = None) -> Path:
    """Locates the compiled crimecast executable."""
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"binary not found: {path}")
        return path
    for candidate in (
        REPO_ROOT / "target" / "release" / "crimecast",
        REPO_ROOT / "target" / "debug" / "crimecast",
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("crimecast binary not built; run cargo build first")


def run_cli(
    cmd: str,
    *,
    binary: Path | None = None,
    input_path: Path | None = None,
    stdin_text: str | None = None,
    threads: int = 4,
    chunk_size: int = 4096,
    lambda_ridge: float = 1.0,
    lambda_logistic: float = 1.0,
    min_support: float = 0.05,
    min_confidence: float = 0.5,
    max_itemset_len: int = 3,
    rows: int | None = None,
    seed: int = 42,
    strict: bool = False,
) -> dict[str, Any]:
    """Invokes the crimecast CLI and parses its JSON stdout payload."""
    exe = binary or find_binary()
    argv = [
        str(exe),
        "--cmd",
        cmd,
        "--threads",
        str(threads),
        "--chunk-size",
        str(chunk_size),
        "--lambda-ridge",
        str(lambda_ridge),
        "--lambda-logistic",
        str(lambda_logistic),
        "--min-support",
        str(min_support),
        "--min-confidence",
        str(min_confidence),
        "--max-itemset-len",
        str(max_itemset_len),
        "--seed",
        str(seed),
    ]
    if input_path is not None:
        argv.extend(["--input", str(input_path)])
    if rows is not None:
        argv.extend(["--rows", str(rows)])
    if strict:
        argv.append("--strict")

    proc = subprocess.run(
        argv,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"crimecast failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    validate_schema(cmd, payload)
    return payload


def validate_schema(cmd: str, payload: dict[str, Any]) -> None:
    """Validates required keys and value types returned by the Rust CLI."""
    if payload.get("command") != cmd:
        raise ValueError(f"expected command={cmd!r}, got {payload.get('command')!r}")
    for key in ("total_records", "rejected_records"):
        if not _is_int(payload.get(key)):
            raise ValueError(f"missing or non-int {key}")
    if not _is_finite_num(payload.get("elapsed_ms")):
        raise ValueError("missing or non-finite elapsed_ms")

    if cmd == "ingest":
        if not _is_int(payload.get("cell_count")):
            raise ValueError("ingest missing cell_count")
        cells = payload.get("cells")
        if not isinstance(cells, list):
            raise ValueError("ingest missing cells list")
        for cell in cells:
            for field in ("precinct", "hour_bucket", "count", "high_priority_count"):
                if not _is_int(cell.get(field)):
                    raise ValueError(f"invalid cell.{field}")
            if not isinstance(cell.get("categories"), list):
                raise ValueError("invalid cell.categories")

    if cmd in ("forecast", "bench"):
        for key in ("cell_count", "logistic_iterations"):
            if not _is_int(payload.get(key)):
                raise ValueError(f"{cmd} missing {key}")
        for key in ("ridge_weights", "logistic_weights", "forecasts"):
            if not isinstance(payload.get(key), list):
                raise ValueError(f"{cmd} missing {key}")
        for item in payload["forecasts"]:
            if not _is_int(item.get("precinct")) or not _is_int(item.get("hour_bucket")):
                raise ValueError("invalid forecast cell key")
            vol = item.get("predicted_volume")
            prob = item.get("high_priority_prob")
            if not _is_finite_num(vol) or vol < 0.0:
                raise ValueError("invalid predicted_volume")
            if not _is_finite_num(prob) or not (0.0 <= prob <= 1.0):
                raise ValueError("invalid high_priority_prob")

    if cmd in ("mine", "bench"):
        if cmd == "mine" and not _is_int(payload.get("transaction_count")):
            raise ValueError("mine missing transaction_count")
        rules = payload.get("rules")
        if not isinstance(rules, list):
            raise ValueError(f"{cmd} missing rules list")
        for rule in rules:
            if not isinstance(rule.get("antecedent"), list):
                raise ValueError("invalid rule.antecedent")
            if not _is_int(rule.get("consequent")) or not _is_int(rule.get("count")):
                raise ValueError("invalid rule integer fields")
            for field in ("support", "confidence"):
                val = rule.get(field)
                if not _is_finite_num(val) or not (0.0 <= val <= 1.0):
                    raise ValueError(f"invalid rule.{field}")
