"""Descriptive, chronological evaluation of causal BTC channel breakouts.

This is not a trading strategy or a parameter optimizer. It measures:
- qualified channel breakouts in the post-2022 holdout,
- re-entry into the signal-time channel within three bars (failed break),
- directional close follow-through at fixed 5/10/20-bar horizons,
- adverse/favorable close excursion at the 10-bar horizon.

All channel boundaries are fitted only on candles before the signal candle.
No holdout-derived parameter tuning is performed.
"""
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
from price_action import detect_price_action

DATA = ROOT / "data"
HOLDOUT_START = pd.Timestamp("2022-01-01", tz="UTC")
WINDOW = 80
FALSE_BREAK_BARS = 3
HORIZONS = (5, 10, 20)


def evaluate_interval(frame: pd.DataFrame, interval: str) -> dict[str, object]:
    frame = frame.sort_index()
    action = detect_price_action(frame, window=WINDOW)
    holdout = frame.index >= HOLDOUT_START
    signals = action.index[
        holdout
        & action["channel_valid"].astype(bool)
        & action["breakout"].ne("")
    ]
    rows: list[dict[str, object]] = []
    for timestamp in signals:
        i = frame.index.get_loc(timestamp)
        direction = 1 if action.at[timestamp, "breakout"] == "شکست صعودی" else -1
        upper = float(action.at[timestamp, "channel_upper"])
        lower = float(action.at[timestamp, "channel_lower"])
        signal_close = float(frame["close"].iloc[i])
        if i + max(HORIZONS) >= len(frame):
            continue
        future = frame.iloc[i + 1:i + max(HORIZONS) + 1]
        reentry = (
            (future["close"] <= upper) & (future["close"] >= lower)
        ).iloc[:FALSE_BREAK_BARS].any()
        item: dict[str, object] = {
            "time": timestamp.isoformat(),
            "direction": direction,
            "signal_close": signal_close,
            "reentered_within_3_bars": bool(reentry),
        }
        for horizon in HORIZONS:
            future_close = float(frame["close"].iloc[i + horizon])
            item[f"directional_return_{horizon}"] = (
                direction * (future_close / signal_close - 1.0) * 100.0
            )
        path = frame["close"].iloc[i + 1:i + 11].to_numpy(dtype=float)
        signed_returns = direction * (path / signal_close - 1.0) * 100.0
        item["max_favorable_close_10"] = float(np.max(signed_returns))
        item["max_adverse_close_10"] = float(np.min(signed_returns))
        rows.append(item)

    if not rows:
        return {
            "interval": interval,
            "holdout_start": HOLDOUT_START.isoformat(),
            "signals": 0,
            "failed_breakouts_3_bars": None,
            "directional_followthrough_pct": {str(h): None for h in HORIZONS},
            "median_directional_return_pct": {str(h): None for h in HORIZONS},
            "median_max_favorable_close_10_pct": None,
            "median_max_adverse_close_10_pct": None,
        }

    results = pd.DataFrame(rows)
    return {
        "interval": interval,
        "holdout_start": HOLDOUT_START.isoformat(),
        "signals": int(len(results)),
        "failed_breakouts_3_bars": round(
            float(results["reentered_within_3_bars"].mean()) * 100.0, 2
        ),
        "directional_followthrough_pct": {
            str(h): round(float((results[f"directional_return_{h}"] > 0).mean()) * 100.0, 2)
            for h in HORIZONS
        },
        "median_directional_return_pct": {
            str(h): round(float(results[f"directional_return_{h}"].median()), 3)
            for h in HORIZONS
        },
        "median_max_favorable_close_10_pct": round(
            float(results["max_favorable_close_10"].median()), 3
        ),
        "median_max_adverse_close_10_pct": round(
            float(results["max_adverse_close_10"].median()), 3
        ),
    }


def main() -> None:
    datasets = {
        "4h": load_kraken_history_csv(DATA / "btc_4h.csv.gz"),
        "1d": load_kraken_history_csv(DATA / "btc_1d.csv.gz"),
    }
    output = {
        "method": "causal prior-window channel; fixed holdout; descriptive only",
        "window_bars": WINDOW,
        "false_break_definition": "close re-enters signal-time channel within next 3 bars",
        "results": [
            evaluate_interval(frame, interval)
            for interval, frame in datasets.items()
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
