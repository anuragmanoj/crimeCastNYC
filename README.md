# crimeCastNYC

Clean-room, zero-dependency Rust 2021 engine for spatio-temporal incident aggregation, volume forecasting, high-priority classification, and category co-occurrence mining on NYC incident data.

## Safety Invariants

- Rejects zero precincts and coordinates outside the NYC bounding box (`lat_e5` in `[4_047_000, 4_092_000]`, `lon_e5` in `[-7_426_000, -7_370_000]`).
- Rejects non-finite (`NaN`/`Inf`) floating-point inputs, invalid probabilities outside `[0.0, 1.0]`, negative predicted volumes, and out-of-range timestamps.
- Zero free-text caller description storage; unknown text fields are discarded during parsing.
- Deterministic execution using `SplitMix64`, sorted keys (`BTreeMap`), slice-order merges, and canonical rule ordering.

## Architecture

- `src/domain.rs`: core types (`IncidentRecord`, `GridCell`, `ForecastResult`, `Priority`), validators, and `SplitMix64`.
- `src/json.rs`: strict zero-dependency JSON/NDJSON parser and serializer with lossless `u64`/`i64` storage.
- `src/linalg.rs`: row-major dense matrix ops, Gram accumulation, Cholesky solver, overflow-free `sigmoid`, `log1p_exp`, and `log_sum_exp`.
- `src/forecast.rs`: Ridge regression and weighted Newton-IRLS L2 logistic regression with cancellation-free residuals and Armijo backtracking.
- `src/mining.rs`: vertical `u64` bitset Apriori association rule miner.
- `src/engine.rs`: bounded-memory streaming NDJSON chunker, invalid-record policy handling, and fallible `std::thread::scope` aggregation.
- `src/main.rs`: JSON CLI (`ingest`, `forecast`, `mine`, `bench`).

See `DECISIONS.md` and `docs/adr/` for architecture decision records.

## Usage

```bash
cargo build --release
cargo test --release

# Run forecasting and rule mining on an NDJSON file
./target/release/crimecast --cmd bench --input incidents.ndjson --threads 4 --min-support 0.5

# Run built-in synthetic dataset benchmark
./target/release/crimecast --cmd bench --rows 100000 --seed 42 --threads 4

# Verify Rust CLI vs pure-Python baseline parity and timing
python3 benchmarks/bench.py --rows 100000 --verify-parity
```

## Benchmark (100,000 synthetic records, `seed=42`, `5,040` cells, `462` rules)

Measured on `macOS-27.2.1-arm64-arm-64bit` with Python `3.12.7` and `threads=4` (see `benchmarks/results/bench_100k.json`):

| Metric | Rust CLI (`--release`) | Pure Python | Ratio |
| --- | ---: | ---: | ---: |
| Wall time (ms) | 117.94 | 345.03 | 2.93x faster |
| Peak RSS (KiB) | 10144.0 | 26048.0 | 2.57x |

Parity check: max `ridge_weights` diff `5.070e-13`, max `logistic_weights` diff `4.784e-13`, max `predicted_volume` diff `5.116e-13`, max `high_priority_prob` diff `4.997e-13`, and exact match on all `462` mined rules.

## License

MIT
