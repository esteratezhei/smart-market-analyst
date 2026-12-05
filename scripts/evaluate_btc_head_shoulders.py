"""Descriptive chronological holdout study for causal H&S neckline breaks."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from head_shoulders import detect_head_shoulders
from historical_data import load_kraken_history_csv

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
    warmup = frame.loc[frame.index < HOLDOUT].tail(600)
    frame = pd.concat([warmup, frame.loc[frame.index >= HOLDOUT]])
    patterns = detect_head_shoulders(frame)
    selected = np.asarray(frame.index >= HOLDOUT, dtype=bool)
    usable = np.arange(len(frame)) + max(HORIZONS) < len(frame)
    events = patterns["pattern_event"].to_numpy()
    positions = np.flatnonzero(selected & usable & (events != ""))
    kept = []
    last = -COOLDOWN
    for pos in positions:
        if pos - last >= COOLDOWN:
            kept.append(int(pos))
            last = int(pos)

    results = {}
    for kind, label, sign in (
        ("HEAD_AND_SHOULDERS_BREAK_DOWN", "head_shoulders_bearish", -1),
        ("INVERSE_HEAD_AND_SHOULDERS_BREAK_UP", "inverse_head_shoulders_bullish", 1),
    ):
        indices = [i for i in kept if events[i] == kind]
        horizons = {}
        for horizon in HORIZONS:
            values = np.asarray([
                sign * (
                    float(frame["close"].iloc[i + horizon])
                    / float(frame["open"].iloc[i + 1]) - 1
                ) * 100
                for i in indices
            ], dtype=float)
            hits = int(np.sum(values > 0))
            horizons[str(horizon)] = {
                "followthrough_pct": round(hits / len(values) * 100, 2) if len(values) else None,
                "wilson_95": wilson(hits, len(values)),
                "median_directional_return_pct": round(float(np.median(values)), 3) if len(values) else None,
            }
        results[label] = {"events": len(indices), "horizons": horizons}
    return {
        "interval": interval,
        "holdout_start": HOLDOUT.isoformat(),
        "holdout_end": frame.index[max(0, len(frame) - max(HORIZONS) - 1)].isoformat(),
        "cooldown_bars": COOLDOWN,
        "patterns": results,
        "warning": "Descriptive only; no matched controls, costs, or executable strategy PnL.",
    }


def main() -> None:
    data = ROOT / "data"
    print(json.dumps({
        "method": "causal five-pivot H&S; right shoulder confirmed; close neckline break; next-open mark",
        "results": [
            evaluate(load_kraken_history_csv(data / "btc_4h.csv.gz"), "4h"),
            evaluate(load_kraken_history_csv(data / "btc_1d.csv.gz"), "1d"),
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
