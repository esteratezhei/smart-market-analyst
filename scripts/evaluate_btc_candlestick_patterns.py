"""Descriptive holdout evaluation for causal candlestick pattern events."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candlestick_patterns import detect_candlestick_patterns
from historical_data import load_kraken_history_csv

HOLDOUT = pd.Timestamp("2022-01-01", tz="UTC")
HORIZONS = (5, 10, 20)
COOLDOWN = 10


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
    patterns = detect_candlestick_patterns(frame)
    selected = np.asarray(frame.index >= HOLDOUT, dtype=bool)
    usable = np.arange(len(frame)) + max(HORIZONS) < len(frame)
    positions = np.flatnonzero(selected & usable)
    events = [
        int(i) for i in positions
        if int(patterns["pattern_direction"].iloc[i]) != 0
    ]
    kept: list[int] = []
    last = -COOLDOWN
    for i in events:
        if i - last >= COOLDOWN:
            kept.append(i)
            last = i

    results = {}
    for direction, label in ((1, "bullish"), (-1, "bearish")):
        selected_events = [
            i for i in kept
            if int(patterns["pattern_direction"].iloc[i]) == direction
        ]
        metrics = {}
        for horizon in HORIZONS:
            returns = []
            for i in selected_events:
                entry = float(frame["open"].iloc[i + 1])
                exit_price = float(frame["close"].iloc[i + horizon])
                returns.append(direction * (exit_price / entry - 1) * 100)
            vals = np.asarray(returns, dtype=float)
            hits = int(np.sum(vals > 0))
            metrics[str(horizon)] = {
                "followthrough_pct": round(hits / len(vals) * 100, 2) if len(vals) else None,
                "wilson_95": wilson(hits, len(vals)),
                "median_return_pct": round(float(np.median(vals)), 3) if len(vals) else None,
            }
        results[label] = {"events": len(selected_events), "horizons": metrics}

    type_counts: dict[str, int] = {}
    for i in positions:
        for name in str(patterns["candle_patterns"].iloc[i]).split("|"):
            if name:
                type_counts[name] = type_counts.get(name, 0) + 1

    return {
        "interval": interval,
        "holdout_start": HOLDOUT.isoformat(),
        "holdout_end": frame.index[max(0, len(frame) - max(HORIZONS) - 1)].isoformat(),
        "cooldown_bars": COOLDOWN,
        "pattern_type_counts": type_counts,
        "events": results,
        "warning": "Descriptive only; no matched controls, transaction costs or strategy PnL.",
    }


def main() -> None:
    data = ROOT / "data"
    print(json.dumps({
        "method": "causal candle patterns with prior 5-bar trend context; next-open entry",
        "results": [
            evaluate(load_kraken_history_csv(data / "btc_4h.csv.gz"), "4h"),
            evaluate(load_kraken_history_csv(data / "btc_1d.csv.gz"), "1d"),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
