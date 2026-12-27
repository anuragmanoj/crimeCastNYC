# Benchmark Results (Rust CLI vs Pure-Python Baseline)

- **Rows:** `100000` (seed `42`, cells `5040`, rules `462`)
- **Threads:** `4` | **Platform:** `macOS-27.2.1-arm64-arm-64bit` | **Python:** `3.12.7`

| Metric | Rust CLI (`--release`) | Pure Python | Ratio |
| --- | ---: | ---: | ---: |
| Wall time (ms) | 45.05 | 302.93 | 6.72x faster |
| Peak RSS (KiB) | 10576.0 | 26096.0 | 2.47x |

## Parity Verification

- Max `ridge_weights` diff: `5.070e-13`
- Max `logistic_weights` diff: `4.784e-13`
- Max `predicted_volume` diff: `5.116e-13`
- Max `high_priority_prob` diff: `4.997e-13`
- Mined rules exact match: `True` (`462` rules)
