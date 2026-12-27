# Benchmark Results (Rust CLI vs Pure-Python Baseline)

- **Rows:** `100000` (seed `42`, cells `5040`, rules `462`)
- **Threads:** `4` | **Platform:** `macOS-27.2.1-arm64-arm-64bit` | **Python:** `3.12.7`

| Metric | Rust CLI (`--release`) | Pure Python | Ratio |
| --- | ---: | ---: | ---: |
| Wall time (ms) | 117.94 | 345.03 | 2.93x faster |
| Peak RSS (KiB) | 10144.0 | 26048.0 | 2.57x |

## Parity Verification

- Max `ridge_weights` diff: `5.070e-13`
- Max `logistic_weights` diff: `4.784e-13`
- Max `predicted_volume` diff: `5.116e-13`
- Max `high_priority_prob` diff: `4.997e-13`
- Mined rules exact match: `True` (`462` rules)
