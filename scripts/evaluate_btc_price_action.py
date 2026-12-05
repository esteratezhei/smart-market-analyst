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


def _summarize_events(
    frame: pd.DataFrame,
    action: pd.DataFrame,
    indices: list[int],
    directions: list[int],
    *,
    include_false_breaks: bool,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for i, direction in zip(indices, directions):
        if i + max(HORIZONS) >= len(frame):
            continue
        timestamp = frame.index[i]
        signal_close = float(frame["close"].iloc[i])
        upper = float(action["channel_upper"].iloc[i])
        lower = float(action["channel_lower"].iloc[i])
        future = frame.iloc[i + 1:i + max(HORIZONS) + 1]
        item: dict[str, object] = {}
        if include_false_breaks:
            item["reentered_within_3_bars"] = bool(
                ((future["close"] <= upper) & (future["close"] >= lower))
                .iloc[:FALSE_BREAK_BARS].any()
            )
        for horizon in HORIZONS:
            future_close = float(frame["close"].iloc[i + horizon])
            item[f"directional_return_{horizon}"] = (
                direction * (future_close / signal_close - 1.0) * 100.0
            )
        path = future["close"].iloc[:10].to_numpy(dtype=float)
        signed_returns = direction * (path / signal_close - 1.0) * 100.0
        item["max_favorable_close_10"] = float(np.max(signed_returns))
        item["max_adverse_close_10"] = float(np.min(signed_returns))
        rows.append(item)

    if not rows:
        return {
            "events": 0,
            "followthrough_pct": {str(h): None for h in HORIZONS},
            "median_directional_return_pct": {str(h): None for h in HORIZONS},
            "median_max_favorable_close_10_pct": None,
            "median_max_adverse_close_10_pct": None,
            "failed_breakouts_3_bars_pct": None,
        }

    results = pd.DataFrame(rows)
    return {
        "events": int(len(results)),
        "followthrough_pct": {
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
        "failed_breakouts_3_bars_pct": (
            round(float(results["reentered_within_3_bars"].mean()) * 100.0, 2)
            if include_false_breaks else None
        ),
    }


def evaluate_interval(frame: pd.DataFrame, interval: str) -> dict[str, object]:
    frame = frame.sort_index()
    # Only the fixed 80-bar warm-up plus holdout is needed. Avoid recalculating
    # descriptive channels over the entire pre-holdout history.
    prior = frame.loc[frame.index < HOLDOUT_START].tail(WINDOW)
    holdout_frame = frame.loc[frame.index >= HOLDOUT_START]
    frame = pd.concat([prior, holdout_frame])
    action = detect_price_action(frame, window=WINDOW)
    holdout_positions = np.flatnonzero(frame.index >= HOLDOUT_START)
    last_usable = len(frame) - max(HORIZONS) - 1
    holdout_positions = holdout_positions[holdout_positions <= last_usable]

    raw_breakouts: list[int] = []
    raw_directions: list[int] = []
    control_candidates: list[int] = []
    control_directions: list[int] = []
    for i in holdout_positions:
        if not bool(action["channel_valid"].iloc[i]):
            continue
        breakout = action["breakout"].iloc[i]
        if breakout:
            raw_breakouts.append(int(i))
            raw_directions.append(1 if breakout == "شکست صعودی" else -1)
        else:
            slope = float(action["slope_pct_per_window"].iloc[i])
            if np.isfinite(slope) and slope != 0:
                control_candidates.append(int(i))
                control_directions.append(1 if slope > 0 else -1)

    # De-cluster events using the fixed longest evaluation horizon (20 bars).
    # This is fixed ex ante and is not optimized on the holdout.
    def decluster(indices: list[int], directions: list[int]) -> tuple[list[int], list[int]]:
        kept_i: list[int] = []
        kept_d: list[int] = []
        last_kept = -HORIZONS[-1]
        for i, direction in zip(indices, directions):
            if i - last_kept >= HORIZONS[-1]:
                kept_i.append(i)
                kept_d.append(direction)
                last_kept = i
        return kept_i, kept_d

    event_i, event_d = decluster(raw_breakouts, raw_directions)
    control_i, control_d = decluster(control_candidates, control_directions)
    return {
        "interval": interval,
        "holdout_start": HOLDOUT_START.isoformat(),
        "holdout_end": frame.index[holdout_positions[-1]].isoformat()
        if len(holdout_positions) else None,
        "raw_qualified_breakouts": len(raw_breakouts),
        "event_decluster_rule": "first event, then 20-bar cooldown",
        "breakouts": _summarize_events(
            frame, action, event_i, event_d, include_false_breaks=True
        ),
        "non_breakout_channel_control": _summarize_events(
            frame, action, control_i, control_d, include_false_breaks=False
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
        "control_definition": "qualified channel bars without a breakout; direction follows prior-window slope; same 20-bar event cooldown",
        "results": [
            evaluate_interval(frame, interval)
            for interval, frame in datasets.items()
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
