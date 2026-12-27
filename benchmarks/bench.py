"""Python CLI adapter, schema validator, and Rust-vs-Python benchmark runner."""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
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


def _measure_rust_isolated(argv: list[str], out_path: Path) -> tuple[float, float]:
    """Measures wall time (ms) and peak RSS (KiB) of the Rust binary in a clean child."""
    helper = (
        "import json, resource, subprocess, sys, time\n"
        "t0 = time.perf_counter()\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as out_fh:\n"
        "    p = subprocess.run(sys.argv[2:], stdout=out_fh, stderr=subprocess.PIPE, text=True)\n"
        "dt = (time.perf_counter() - t0) * 1000.0\n"
        "if p.returncode != 0:\n"
        "    sys.stderr.write(p.stderr)\n"
        "    sys.exit(p.returncode)\n"
        "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
        "rss_kb = rss / 1024.0 if sys.platform == 'darwin' else float(rss)\n"
        "print(json.dumps({'wall_time_ms': dt, 'peak_rss_kb': rss_kb}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(out_path), *argv],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"rust benchmark failed: {proc.stderr.strip()}")
    stats = json.loads(proc.stdout)
    return float(stats["wall_time_ms"]), float(stats["peak_rss_kb"])


def _measure_python_isolated(
    input_path: Path,
    out_path: Path,
    args: argparse.Namespace,
) -> tuple[float, float]:
    """Measures wall time (ms) and peak RSS (KiB) of the pure-Python baseline."""
    bench_dir = str(REPO_ROOT / "benchmarks")
    helper = (
        f"import json, resource, sys, time\n"
        f"sys.path.insert(0, {bench_dir!r})\n"
        "from pathlib import Path\n"
        "import py_baseline\n"
        "t0 = time.perf_counter()\n"
        "res = py_baseline.run_python_pipeline(\n"
        "    Path(sys.argv[1]),\n"
        f"    lambda_ridge={args.lambda_ridge!r},\n"
        f"    lambda_logistic={args.lambda_logistic!r},\n"
        f"    min_support={args.min_support!r},\n"
        f"    min_confidence={args.min_confidence!r},\n"
        f"    max_itemset_len={args.max_itemset_len!r},\n"
        ")\n"
        "Path(sys.argv[2]).write_text(json.dumps(res), encoding='utf-8')\n"
        "dt = (time.perf_counter() - t0) * 1000.0\n"
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "rss_kb = rss / 1024.0 if sys.platform == 'darwin' else float(rss)\n"
        "print(json.dumps({'wall_time_ms': dt, 'peak_rss_kb': rss_kb}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", helper, str(input_path), str(out_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"python benchmark failed: {proc.stderr.strip()}")
    stats = json.loads(proc.stdout)
    return float(stats["wall_time_ms"]), float(stats["peak_rss_kb"])


def verify_parity(
    rust_out: dict[str, Any],
    py_out: dict[str, Any],
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verifies numeric parity within tolerance and exact rule set equality."""
    for key in ("total_records", "rejected_records", "cell_count"):
        if rust_out[key] != py_out[key]:
            raise AssertionError(f"mismatch on {key}: rust={rust_out[key]} py={py_out[key]}")

    def max_diff(xs: list[float], ys: list[float], name: str) -> float:
        if len(xs) != len(ys):
            raise AssertionError(f"length mismatch on {name}: {len(xs)} vs {len(ys)}")
        worst = 0.0
        for a, b in zip(xs, ys):
            if not _is_finite_num(a) or not _is_finite_num(b):
                raise AssertionError(f"non-finite value in {name}: {a!r} vs {b!r}")
            diff = abs(float(a) - float(b))
            if diff > worst:
                worst = diff
        return worst

    rust_keys = [(f["precinct"], f["hour_bucket"]) for f in rust_out["forecasts"]]
    py_keys = [(f["precinct"], f["hour_bucket"]) for f in py_out["forecasts"]]
    if rust_keys != py_keys:
        raise AssertionError("forecast cell key ordering mismatch")

    ridge_diff = max_diff(rust_out["ridge_weights"], py_out["ridge_weights"], "ridge_weights")
    log_diff = max_diff(
        rust_out["logistic_weights"], py_out["logistic_weights"], "logistic_weights"
    )
    vol_diff = max_diff(
        [f["predicted_volume"] for f in rust_out["forecasts"]],
        [f["predicted_volume"] for f in py_out["forecasts"]],
        "predicted_volume",
    )
    prob_diff = max_diff(
        [f["high_priority_prob"] for f in rust_out["forecasts"]],
        [f["high_priority_prob"] for f in py_out["forecasts"]],
        "high_priority_prob",
    )
    max_pred_diff = max(vol_diff, prob_diff)
    if max(ridge_diff, log_diff, max_pred_diff) > tol:
        raise AssertionError(
            f"parity exceeded {tol}: ridge={ridge_diff}, log={log_diff}, pred={max_pred_diff}"
        )

    rust_rules = rust_out["rules"]
    py_rules = py_out["rules"]
    if len(rust_rules) != len(py_rules):
        raise AssertionError(f"rule mismatch: rust={len(rust_rules)} vs py={len(py_rules)}")
    for rr, pr in zip(rust_rules, py_rules):
        if (rr["antecedent"], rr["consequent"], rr["count"]) != (
            pr["antecedent"],
            pr["consequent"],
            pr["count"],
        ):
            raise AssertionError(f"rule structure mismatch: {rr} vs {pr}")
        for metric in ("support", "confidence"):
            rv, pv = rr[metric], pr[metric]
            if not _is_finite_num(rv) or not _is_finite_num(pv) or abs(float(rv) - float(pv)) > tol:
                raise AssertionError(f"rule {metric} mismatch: {rv} vs {pv}")
    return {
        "max_ridge_weight_diff": ridge_diff,
        "max_logistic_weight_diff": log_diff,
        "max_volume_diff": vol_diff,
        "max_prob_diff": prob_diff,
        "rules_exact_match": True,
        "rule_count": len(rust_rules),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    rust = report["rust"]
    py = report["python"]
    parity = report["parity"]
    lines = [
        "# Benchmark Results (Rust CLI vs Pure-Python Baseline)",
        "",
        f"- **Rows:** `{report['rows']}` (seed `{report['seed']}`, cells `{report['cell_count']}`, rules `{parity['rule_count']}`)",
        f"- **Threads:** `{report['threads']}` | **Platform:** `{report['platform']}` | **Python:** `{report['python_version']}`",
        "",
        "| Metric | Rust CLI (`--release`) | Pure Python | Ratio |",
        "| --- | ---: | ---: | ---: |",
        f"| Wall time (ms) | {rust['wall_time_ms']:.2f} | {py['wall_time_ms']:.2f} | {report['speedup_x']:.2f}x faster |",
        f"| Peak RSS (KiB) | {rust['peak_rss_kb']:.1f} | {py['peak_rss_kb']:.1f} | {report['rss_ratio_x']:.2f}x |",
        "",
        "## Parity Verification",
        "",
        f"- Max `ridge_weights` diff: `{parity['max_ridge_weight_diff']:.3e}`",
        f"- Max `logistic_weights` diff: `{parity['max_logistic_weight_diff']:.3e}`",
        f"- Max `predicted_volume` diff: `{parity['max_volume_diff']:.3e}`",
        f"- Max `high_priority_prob` diff: `{parity['max_prob_diff']:.3e}`",
        f"- Mined rules exact match: `{parity['rules_exact_match']}` (`{parity['rule_count']}` rules)",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Rust CLI vs pure-Python baseline")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--lambda-ridge", type=float, default=1.0)
    parser.add_argument("--lambda-logistic", type=float, default=1.0)
    parser.add_argument("--min-support", type=float, default=0.5)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--max-itemset-len", type=int, default=3)
    parser.add_argument("--bin", dest="binary", default=None)
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    import py_baseline

    binary = find_binary(args.binary)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ndjson_path = tmp / "incidents.ndjson"
        rust_json = tmp / "rust.json"
        py_json = tmp / "py.json"

        py_baseline.generate_synthetic_ndjson(args.rows, args.seed, ndjson_path)

        rust_argv = [
            str(binary),
            "--cmd",
            "bench",
            "--input",
            str(ndjson_path),
            "--threads",
            str(args.threads),
            "--chunk-size",
            str(args.chunk_size),
            "--lambda-ridge",
            str(args.lambda_ridge),
            "--lambda-logistic",
            str(args.lambda_logistic),
            "--min-support",
            str(args.min_support),
            "--min-confidence",
            str(args.min_confidence),
            "--max-itemset-len",
            str(args.max_itemset_len),
        ]
        rust_ms, rust_rss = _measure_rust_isolated(rust_argv, rust_json)
        py_ms, py_rss = _measure_python_isolated(ndjson_path, py_json, args)

        rust_out = json.loads(rust_json.read_text(encoding="utf-8"))
        validate_schema("bench", rust_out)
        py_out = json.loads(py_json.read_text(encoding="utf-8"))

    parity = verify_parity(rust_out, py_out) if args.verify_parity else {
        "max_ridge_weight_diff": None,
        "max_logistic_weight_diff": None,
        "max_volume_diff": None,
        "max_prob_diff": None,
        "rules_exact_match": None,
        "rule_count": len(rust_out["rules"]),
    }

    report: dict[str, Any] = {
        "rows": args.rows,
        "seed": args.seed,
        "threads": args.threads,
        "cell_count": rust_out["cell_count"],
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "rust": {"wall_time_ms": round(rust_ms, 3), "peak_rss_kb": round(rust_rss, 1)},
        "python": {"wall_time_ms": round(py_ms, 3), "peak_rss_kb": round(py_rss, 1)},
        "speedup_x": round(py_ms / rust_ms, 2) if rust_ms > 0 else None,
        "rss_ratio_x": round(py_rss / rust_rss, 2) if rust_rss > 0 else None,
        "parity": parity,
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(_render_markdown(report), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
