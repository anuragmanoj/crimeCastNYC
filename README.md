# crimeCastNYC

Clean-room, zero-dependency Rust 2021 engine for spatio-temporal incident aggregation, volume forecasting, high-priority classification, and category co-occurrence mining on NYC incident data.

## Safety Invariants

- Rejects zero precincts and coordinates outside the NYC bounding box (`lat_e5` in `[4_047_000, 4_092_000]`, `lon_e5` in `[-7_426_000, -7_370_000]`).
- Rejects non-finite (`NaN`/`Inf`) floating-point inputs and out-of-range timestamps.
- Zero free-text caller description storage; immutable read-only processing.
- Deterministic execution using `SplitMix64`, sorted keys (`BTreeMap`), and canonical rule ordering.

## Milestones

1. Domain types, validation, invariants, and minimal JSON/NDJSON parser
2. Linear algebra, Ridge regression, Logistic IRLS, and bitset Apriori miner
3. Bounded streaming chunker and deterministic precinct-sharded engine
4. CLI JSON interface and Python benchmark adapter
5. Edge-case, numerical stability, and multi-thread determinism tests
6. Pure-Python reference baselines, reproducible 100k-row benchmark, and ADRs

## License

MIT
