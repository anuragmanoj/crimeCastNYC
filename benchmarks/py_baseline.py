"""Pure-Python reference baselines matching the crimecast_core engine."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MASK64 = (1 << 64) - 1
SYNTHETIC_BASE_EPOCH_S = 1_704_067_200
NYC_LAT_MIN_E5 = 4_047_000
NYC_LON_MIN_E5 = -7_426_000
SECONDS_PER_HOUR = 3_600
TAU = 2.0 * math.pi


class SplitMix64:
    """Exact 64-bit SplitMix64 PRNG matching src/domain.rs."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E37_79B9_7F4A_7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def next_bounded(self, bound: int) -> int:
        return 0 if bound == 0 else self.next_u64() % bound


def generate_synthetic_ndjson(rows: int, seed: int, path: Path) -> None:
    """Writes deterministic synthetic NYC incident records to an NDJSON file."""
    rng = SplitMix64(seed)
    with path.open("w", encoding="utf-8") as fh:
        for idx in range(rows):
            precinct = 1 + rng.next_bounded(30)
            hour_offset = rng.next_bounded(168)
            sec_offset = rng.next_bounded(3600)
            ts_epoch_s = SYNTHETIC_BASE_EPOCH_S + hour_offset * SECONDS_PER_HOUR + sec_offset
            lat_e5 = NYC_LAT_MIN_E5 + rng.next_bounded(45_000)
            lon_e5 = NYC_LON_MIN_E5 + rng.next_bounded(56_000)
            cluster = rng.next_bounded(10)
            if cluster < 3:
                category = 1 + rng.next_bounded(3)
            elif cluster < 6:
                category = 4 + rng.next_bounded(3)
            else:
                category = 7 + rng.next_bounded(6)
            night = not (6 <= (hour_offset % 24) < 20)
            high_score = (0.42 if night else 0.22) + (0.18 if category <= 3 else 0.0)
            priority = "high" if rng.next_f64() < high_score else "low"
            fh.write(
                f'{{"category":{category},"id":{idx + 1},"lat_e5":{lat_e5},'
                f'"lon_e5":{lon_e5},"precinct":{precinct},"priority":"{priority}",'
                f'"ts_epoch_s":{ts_epoch_s}}}\n'
            )


def build_cell_features(precinct: int, hour_bucket: int) -> list[float]:
    hour = float(hour_bucket % 24)
    dow = float((hour_bucket // 24) % 7)
    h_angle = TAU * hour / 24.0
    h2_angle = 2.0 * h_angle
    d_angle = TAU * dow / 7.0
    p_norm = float(precinct) / 123.0
    p_angle = TAU * p_norm
    return [
        1.0,
        math.sin(h_angle),
        math.cos(h_angle),
        math.sin(h2_angle),
        math.cos(h2_angle),
        math.sin(d_angle),
        math.cos(d_angle),
        math.sin(p_angle),
        math.cos(p_angle),
        p_norm,
    ]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _log1p_exp(z: float) -> float:
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _solve_spd(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 0.0 or not math.isfinite(s):
                    raise ValueError("matrix is not positive definite")
                lower[i][j] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def fit_ridge(x: list[list[float]], y: list[float], lam: float) -> list[float]:
    d = len(x[0])
    gram = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d
    for row, target in zip(x, y):
        for i in range(d):
            ri = row[i]
            rhs[i] += ri * target
            for j in range(i, d):
                gram[i][j] += ri * row[j]
    for i in range(d):
        gram[i][i] += lam
        for j in range(i + 1, d):
            gram[j][i] = gram[i][j]
    return _solve_spd(gram, rhs)


def _logistic_obj(
    logits: list[float],
    pos_counts: list[int],
    neg_counts: list[int],
    weights: list[float],
    lam: float,
) -> float:
    loss = 0.0
    for z, pos, neg in zip(logits, pos_counts, neg_counts):
        if pos:
            loss += pos * _log1p_exp(-z)
        if neg:
            loss += neg * _log1p_exp(z)
    return loss + 0.5 * lam * sum(w * w for w in weights)


def fit_logistic_weighted(
    x: list[list[float]],
    pos_counts: list[int],
    neg_counts: list[int],
    lam: float,
    max_iter: int = 50,
) -> tuple[list[float], float | None, int]:
    d = len(x[0])
    total_pos = sum(pos_counts)
    total_neg = sum(neg_counts)
    if total_pos == 0:
        return [0.0] * d, 0.0, 0
    if total_neg == 0:
        return [0.0] * d, 1.0, 0

    tol = max(1e-10, 1e-13 * float(total_pos + total_neg))
    weights = [0.0] * d
    iterations = 0

    for it in range(max_iter):
        logits = [_dot(row, weights) for row in x]
        obj = _logistic_obj(logits, pos_counts, neg_counts, weights, lam)
        grad = [lam * w for w in weights]
        hess = [[0.0] * d for _ in range(d)]

        for row, z, pos, neg in zip(x, logits, pos_counts, neg_counts):
            p = _sigmoid(z)
            q = _sigmoid(-z)
            res = neg * p - pos * q
            curv = (pos + neg) * p * q
            for i in range(d):
                ri = row[i]
                grad[i] += res * ri
                if curv != 0.0:
                    wri = curv * ri
                    for j in range(i, d):
                        hess[i][j] += wri * row[j]

        if math.sqrt(sum(g * g for g in grad)) <= tol:
            break
        for i in range(d):
            hess[i][i] += lam
            for j in range(i + 1, d):
                hess[j][i] = hess[i][j]
        step = _solve_spd(hess, grad)
        directional = _dot(grad, step)
        if not math.isfinite(directional) or directional <= 0.0:
            raise RuntimeError("invalid Newton descent direction")

        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = [w - alpha * s for w, s in zip(weights, step)]
            cand_logits = [_dot(row, cand) for row in x]
            cand_obj = _logistic_obj(cand_logits, pos_counts, neg_counts, cand, lam)
            if math.isfinite(cand_obj) and cand_obj <= obj - 1e-4 * alpha * directional:
                weights = cand
                accepted = True
                break
            alpha *= 0.5
        iterations = it + 1
        if not accepted:
            raise RuntimeError("backtracking line search failed")

    return weights, None, iterations


def mine_rules_py(
    transactions: list[list[int]],
    min_support: float,
    min_confidence: float,
    max_itemset_len: int,
) -> list[dict[str, Any]]:
    non_empty = [sorted(set(tx)) for tx in transactions if tx]
    n_tx = len(non_empty)
    if n_tx == 0:
        return []

    bitsets: dict[int, int] = {}
    for tx_idx, tx in enumerate(non_empty):
        bit = 1 << tx_idx
        for item in tx:
            bitsets[item] = bitsets.get(item, 0) | bit

    all_counts: dict[tuple[int, ...], int] = {}
    current: dict[tuple[int, ...], tuple[int, int]] = {}
    for item in sorted(bitsets):
        bits = bitsets[item]
        cnt = bits.bit_count()
        if cnt / n_tx >= min_support:
            key = (item,)
            all_counts[key] = cnt
            current[key] = (bits, cnt)

    frequent: list[tuple[tuple[int, ...], int]] = []
    size = 2
    while size <= max_itemset_len and len(current) >= 2:
        keys = sorted(current)
        next_level: dict[tuple[int, ...], tuple[int, int]] = {}
        for i in range(len(keys)):
            a = keys[i]
            for j in range(i + 1, len(keys)):
                b = keys[j]
                if a[: size - 2] != b[: size - 2]:
                    break
                cand = a + (b[size - 2],)
                if not all((cand[:s] + cand[s + 1 :]) in current for s in range(size)):
                    continue
                inter = current[a][0] & current[b][0]
                cnt = inter.bit_count()
                if cnt / n_tx >= min_support:
                    all_counts[cand] = cnt
                    frequent.append((cand, cnt))
                    next_level[cand] = (inter, cnt)
        current = next_level
        size += 1

    rules: list[dict[str, Any]] = []
    for itemset, item_count in frequent:
        support = item_count / n_tx
        for idx, cons in enumerate(itemset):
            ante = itemset[:idx] + itemset[idx + 1 :]
            ante_count = all_counts[ante]
            conf = item_count / ante_count
            if conf >= min_confidence:
                rules.append(
                    {
                        "antecedent": list(ante),
                        "consequent": cons,
                        "support": support,
                        "confidence": conf,
                        "count": item_count,
                    }
                )
    rules.sort(key=lambda r: (r["antecedent"], r["consequent"]))
    return rules


def run_python_pipeline(
    input_path: Path,
    *,
    lambda_ridge: float = 1.0,
    lambda_logistic: float = 1.0,
    min_support: float = 0.05,
    min_confidence: float = 0.5,
    max_itemset_len: int = 3,
) -> dict[str, Any]:
    """Runs end-to-end pure-Python ingestion, forecasting, and Apriori mining."""
    cells: dict[tuple[int, int], tuple[int, int, set[int]]] = {}
    total = 0
    rejected = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                precinct = obj["precinct"]
                ts_epoch_s = obj["ts_epoch_s"]
                lat_e5 = obj["lat_e5"]
                lon_e5 = obj["lon_e5"]
                cat = obj["category"]
                prio = obj["priority"]
                if (
                    precinct == 0
                    or not (0 <= ts_epoch_s <= 4_102_444_800)
                    or not (4_047_000 <= lat_e5 <= 4_092_000)
                    or not (-7_426_000 <= lon_e5 <= -7_370_000)
                ):
                    rejected += 1
                    continue
                is_high = 1 if str(prio).lower() == "high" or prio == 1 else 0
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue

            total += 1
            key = (precinct, ts_epoch_s // SECONDS_PER_HOUR)
            entry = cells.get(key)
            if entry is None:
                cells[key] = (1, is_high, {cat})
            else:
                cells[key] = (entry[0] + 1, entry[1] + is_high, entry[2] | {cat})

    sorted_keys = sorted(cells)
    x = [build_cell_features(p, h) for p, h in sorted_keys]
    y_vol = [float(cells[k][0]) for k in sorted_keys]
    pos = [cells[k][1] for k in sorted_keys]
    neg = [cells[k][0] - cells[k][1] for k in sorted_keys]

    ridge_w = fit_ridge(x, y_vol, lambda_ridge)
    log_w, base_rate, log_iters = fit_logistic_weighted(x, pos, neg, lambda_logistic)

    forecasts = []
    for (p, h), row in zip(sorted_keys, x):
        vol = max(0.0, _dot(ridge_w, row))
        prob = base_rate if base_rate is not None else _sigmoid(_dot(log_w, row))
        forecasts.append(
            {
                "precinct": p,
                "hour_bucket": h,
                "predicted_volume": vol,
                "high_priority_prob": prob,
            }
        )

    transactions = [sorted(cells[k][2]) for k in sorted_keys]
    rules = mine_rules_py(transactions, min_support, min_confidence, max_itemset_len)
    return {
        "command": "bench",
        "total_records": total,
        "rejected_records": rejected,
        "cell_count": len(sorted_keys),
        "ridge_weights": ridge_w,
        "logistic_weights": log_w,
        "logistic_iterations": log_iters,
        "forecasts": forecasts,
        "rules": rules,
    }
