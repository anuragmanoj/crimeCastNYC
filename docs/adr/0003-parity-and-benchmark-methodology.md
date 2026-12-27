# ADR-0003: Parity Verification and Benchmark Methodology

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Micro-benchmarks of isolated kernels miss JSON parsing, validation, memory allocation, and output serialization costs. Comparing Rust against Python also requires clean RSS isolation and shared inputs.

## Decision

- Generate one deterministic 100,000-row NDJSON file in a temporary directory and feed the exact same bytes to both the compiled Rust `--release` CLI and the pure-Python reference implementation (`benchmarks/py_baseline.py`).
- Isolate `resource.getrusage` in separate helper subprocesses so Rust and Python peak RSS measurements (`ru_maxrss`, normalized from bytes to KiB on macOS) never contaminate each other.
- Enforce `max_abs_diff <= 1e-6` across `ridge_weights`, `logistic_weights`, `predicted_volume`, and `high_priority_prob`, plus exact equality on mined `(antecedent, consequent, count)` rules.

## Consequences

Every benchmark report captures end-to-end subprocess latency, isolated peak RSS, and verified numerical parity against an independent implementation.
