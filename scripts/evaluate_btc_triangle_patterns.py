"""Descriptive holdout study for causal triangle compression breakouts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from historical_data import load_kraken_history_csv
from triangle_patterns import detect_triangle_patterns

HOLDOUT = pd.Timestamp("2022-01-01", tz="UTC")
HORIZONS = (5, 10, 20)
COOLDOWN = 20


def wilson(successes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(center - half), 4), round(float(center + half), 4)]


def evaluate(frame: pd.DataFrame, interval: str) -> dict:
    frame = frame.sort_index()
    warmup = frame.loc[frame.index < HOLDOUT].tail(500)
    frame = pd.concat([warmup, frame.loc[frame.index >= HOLDOUT]])
    patterns = detect_triangle_patterns(frame)
    selected = np.asarray(frame.index >= HOLDOUT, dtype=bool)
    usable = np.arange(len(frame)) + max(HORIZONS) < len(frame)
    positions = np.flatnonzero(selected & usable & (patterns["triangle_event"].to_numpy() != ""))
    kept = []
    last = -COOLDOWN
    for pos in positions:
        if pos - last >= COOLDOWN:
            kept.append(int(pos))
            last = int(pos)
    results = {}
    for direction, label in (("UP", "up"), ("DOWN", "down")):
        events = [i for i in kept if patterns["triangle_event"].iloc[i].endswith(direction)]
        metrics = {}
        sign = 1 if direction == "UP" else -1
        for horizon in HORIZONS:
            values = [
                sign * (
                    float(frame["close"].iloc[i + horizon])
                    / float(frame["open"].iloc[i + 1]) - 1
                ) * 100
                for i in events
            ]
            vals = np.asarray(values, dtype=float)
            hits = int(np.sum(vals > 0))
            metrics[str(horizon)] = {
                "followthrough_pct": round(hits / len(vals) * 100, 2) if len(vals) else None,
                "wilson_95": wilson(hits, len(vals)),
                "median_return_pct": round(float(np.median(vals)), 3) if len(vals) else None,
            }
        results[label] = {"events": len(events), "horizons": metrics}
    return {
        "interval": interval,
        "holdout_start": HOLDOUT.isoformat(),
        "holdout_end": frame.index[max(0, len(frame) - max(HORIZONS) - 1)].isoformat(),
        "cooldown_bars": COOLDOWN,
        "breakouts": results,
        "warning": "Descriptive only; no matched controls, transaction costs or strategy PnL.",
    }


def main() -> None:
    data = ROOT / "data"
    print(json.dumps({
        "method": "causal confirmed-pivot triangles; close breakout; next-open entry",
        "results": [
            evaluate(load_kraken_history_csv(data / "btc_4h.csv.gz"), "4h"),
            evaluate(load_kraken_history_csv(data / "btc_1d.csv.gz"), "1d"),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
