"""Descriptive chronological holdout study for causal OHLC liquidity proxies."""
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
from liquidity_proxies import detect_liquidity_proxies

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
    half = z * np.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / den
    return [round(float(center - half), 4), round(float(center + half), 4)]


def event_metrics(frame: pd.DataFrame, event_rows: pd.DataFrame, event_type: str) -> dict:
    positions = np.flatnonzero(event_rows[event_type].to_numpy())
    kept: list[int] = []
    last = -COOLDOWN
    for pos in positions:
        if pos - last >= COOLDOWN and pos + max(HORIZONS) < len(frame):
            kept.append(int(pos))
            last = int(pos)
    if not kept:
        return {"events": 0, "followthrough": {}, "median_return_pct": {}}

    directions = []
    for pos in kept:
        label = event_rows[event_type].iloc[pos]
        if event_type == "sweep":
            directions.append(-1 if label == "BUY_SIDE_SWEEP" else 1)
        else:
            directions.append(1 if label == "BULLISH_FVG" else -1)

    returns = {str(h): [] for h in HORIZONS}
    for pos, direction in zip(kept, directions):
        entry = float(frame["open"].iloc[pos + 1])
        for h in HORIZONS:
            exit_price = float(frame["close"].iloc[pos + h])
            returns[str(h)].append(direction * (exit_price / entry - 1) * 100)

    follow = {}
    medians = {}
    for h in HORIZONS:
        vals = np.asarray(returns[str(h)], dtype=float)
        successes = int(np.sum(vals > 0))
        follow[str(h)] = {
            "pct": round(successes / len(vals) * 100, 2),
            "wilson_95": wilson(successes, len(vals)),
        }
        medians[str(h)] = round(float(np.median(vals)), 3)
    return {
        "events": len(kept),
        "followthrough": follow,
        "median_return_pct": medians,
    }


def evaluate(frame: pd.DataFrame, interval: str) -> dict:
    frame = frame.sort_index()
    prior = frame.loc[frame.index < HOLDOUT].tail(500)
    frame = pd.concat([prior, frame.loc[frame.index >= HOLDOUT]])
    proxy = detect_liquidity_proxies(frame)
    holdout = frame.index >= HOLDOUT
    usable = np.arange(len(frame)) + max(HORIZONS) < len(frame)
    selected = np.asarray(holdout, dtype=bool) & usable
    frame = frame.loc[selected]
    proxy = proxy.loc[selected]
    event_rows = pd.DataFrame(index=frame.index)
    event_rows["sweep"] = proxy["liquidity_event"].fillna("")
    event_rows["fvg"] = proxy["fvg_event"].fillna("")
    return {
        "interval": interval,
        "holdout_start": HOLDOUT.isoformat(),
        "holdout_end": frame.index[-1].isoformat() if not frame.empty else None,
        "cooldown_bars": COOLDOWN,
        "sweep_reversal": event_metrics(frame, event_rows, "sweep"),
        "fvg_continuation": event_metrics(frame, event_rows, "fvg"),
        "warning": "Descriptive event study only; no matched controls, costs or strategy PnL.",
    }


def main() -> None:
    data = ROOT / "data"
    results = [
        evaluate(load_kraken_history_csv(data / "btc_4h.csv.gz"), "4h"),
        evaluate(load_kraken_history_csv(data / "btc_1d.csv.gz"), "1d"),
    ]
    print(json.dumps({"method": "causal OHLC liquidity proxy holdout", "results": results},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
