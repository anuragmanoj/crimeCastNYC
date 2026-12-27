# ADR-0001: Zero-Dependency Rust 2021 Core

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

The forecasting and rule-mining engine must stay compact, deterministic, auditable, and quick to compile across environments without pulling in large crate dependency graphs.

## Decision

Keep `[dependencies]` empty in `Cargo.toml` and build all modules strictly on Rust `std`:

- `src/domain.rs`: NYC coordinate bounds, timestamp bounds, priority enum, `SplitMix64` PRNG.
- `src/json.rs`: strict RFC 8259 recursive-descent parser (nesting cap 64) with lossless `u64`/`i64` storage.
- `src/linalg.rs`: row-major dense matrix ops, Gram matrix accumulation, Cholesky solver, overflow-free `sigmoid`, `log1p_exp`, and `log_sum_exp`.
- `src/forecast.rs`: Ridge regression and weighted Newton-IRLS L2 logistic regression.
- `src/mining.rs`: vertical `u64` bitset Apriori association rule miner.
- `src/engine.rs`: bounded streaming NDJSON chunker and `std::thread::scope` aggregation.

## Consequences

Clean debug builds complete in under two seconds with zero external supply-chain exposure, while explicit numeric routines eliminate hidden approximations.
