# Architecture Decisions

## ADR-0001: Zero-dependency Rust 2021 core

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Keep `[dependencies]` empty in `Cargo.toml` and implement domain validation, JSON/NDJSON I/O, linear algebra, forecasting models, bitset Apriori mining, and scoped threading purely with `std`.
- **Rationale:** Eliminates supply-chain risk, keeps clean compile times fast, guarantees self-contained reproducible builds, and forces explicit handling of numeric stability and input bounds.
- **Alternatives considered:** Using `serde_json`, `rayon`, and `nalgebra` (rejected to avoid external crate graph and build overhead for a focused core engine).

## ADR-0002: Deterministic precinct-sharded execution

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Stream NDJSON in bounded chunks, shard record aggregation deterministically across `std::thread::scope` workers, and store aggregates in `BTreeMap<GridCell, CellStats>` with sorted unique category lists.
- **Rationale:** Guarantees bit-exact output parity across single-threaded and multi-threaded runs while keeping peak memory bounded on large inputs.
- **Alternatives considered:** Shared `HashMap` protected by mutexes or randomized thread work queues (rejected due to lock contention and nondeterministic iteration ordering).

## ADR-0003: Exact-parity benchmarking against pure Python

- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Measure wall time and peak RSS on 100,000 synthetic NYC incident records from the identical NDJSON input file against pure-Python reference implementations of Cholesky Ridge, weighted Newton-IRLS Logistic, and bitset Apriori.
- **Rationale:** Verifies both numerical correctness (`<= 1e-6` max abs diff on weights and predictions, exact match on mined rules) and end-to-end subprocess performance including CLI parsing and serialization.
- **Alternatives considered:** Micro-benchmarking isolated kernels only (rejected because end-to-end I/O and serialization dominate real CLI workflows).
