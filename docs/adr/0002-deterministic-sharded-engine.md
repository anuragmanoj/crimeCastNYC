# ADR-0002: Deterministic Precinct-Sharded Execution

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

Parallel ingestion must remain bit-for-bit reproducible regardless of thread scheduling, chunk boundaries, or input failures.

## Decision

- Stream NDJSON lines via `read_until(b'\n')` into bounded chunks capped at `MAX_CHUNK_SIZE = 1_048_576`, validating UTF-8 per line under the active `InvalidRecordPolicy` (`SkipAndCount` or `Reject`).
- Spawn scoped workers with fallible `std::thread::Builder::spawn_scoped`, accumulating thread-local `BTreeMap<GridCell, CellStats>` maps and merging deterministically in slice order.
- Under `InvalidRecordPolicy::Reject`, report the smallest global line/record index across all workers and chunks.
- Store categories sorted and deduplicated per cell so transaction sets and rule outputs remain invariant to execution concurrency.

## Consequences

Single-threaded and multi-threaded runs produce identical weights, predictions, and mined rules, verified across thread counts `1, 2, 4, 8` and chunk sizes `7, 13, 64, 97, 5000`.
