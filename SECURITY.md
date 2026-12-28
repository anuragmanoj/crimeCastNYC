# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.2.x` / `main` | Yes |
| `< 0.2` | No |

## Reporting a Vulnerability

Please report security issues privately by opening a GitHub Security Advisory on
`anuragmanoj/crimeCastNYC`. Do not disclose unpatched vulnerabilities in public
issues or pull requests.

Include:

- A minimal reproduction input or command.
- Observed behavior vs. expected invariant.
- Affected crate version and platform.

## Security Model and Hardening Invariants (v0.2)

`crimecast_core` processes untrusted NDJSON incident streams without external
Rust dependencies. The v0.2 hardening pass enforces the following bounds and
invariants:

- **Privacy by schema:** Only structured numeric/enum fields (`id`, `ts_epoch_s`,
  `precinct`, `lat_e5`, `lon_e5`, `category`, `priority`) are retained. Extra
  free-text JSON fields are ignored and never persisted.
- **Bounded parsing & streaming:**
  - JSON nesting depth is capped at `64` levels (`JsonError::MaxDepthExceeded`).
  - NDJSON line length is capped at `MAX_LINE_BYTES` (`1_048_576` bytes) via a
    bounded streaming reader that drains oversized lines without unbounded
    allocation.
  - Chunk pre-allocation is bounded by `MAX_CHUNK_SIZE` (`1_048_576` lines).
  - Worker thread count is bounded by `MAX_THREADS` (`256`).
  - Apriori itemset length is bounded by `MAX_ITEMSET_LEN` (`16`).
- **Numeric and memory safety:**
  - `Matrix::{zeros, from_vec, get, set, add_assign, row}` use checked
    arithmetic, fallible reservation, bounds checks, and strict finiteness
    validation so out-of-bounds indices or `NaN`/`Inf` values return typed
    `LinalgError` results instead of panicking or poisoning state.
  - `JsonValue::as_f64` documents IEEE-754 integer rounding above `2^53`, and
    `JsonValue::as_f64_exact` rejects integers outside `[-(2^53), 2^53]`.
  - Solver hyperparameters (`lambda > 0`, finite; `max_logistic_iter` in
    `1..=50`) and NYC coordinate/timestamp domain bounds are validated before
    execution.
