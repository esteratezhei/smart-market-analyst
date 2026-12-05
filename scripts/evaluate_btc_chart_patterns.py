"""Descriptive holdout evaluation for causal double-top/bottom patterns.

Signals are observed only after the second pivot is confirmed and the close
crosses the neckline. The comparison group consists of same-direction
BOS/CHOCH events that are not simultaneous with a double-pattern event.
This is a diagnostic study, not an executable strategy or parameter search.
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

from chart_patterns import detect_double_patterns
from historical_data import load_kraken_history_csv
from market_structure import detect_market_structure

DATA = ROOT / "data"
HOLDOUT_START = pd.Timestamp("2022-01-01", tz="UTC")
WARMUP_START = pd.Timestamp("2021-01-01", tz="UTC")
HORIZONS = (5, 10, 20)
COOLDOWN = 20


def _decluster(indices: list[int], directions: list[int]) -> tuple[list[int], list[int]]:
    kept_i: list[int] = []
    kept_d: list[int] = []
    last = -COOLDOWN
    for i, direction in zip(indices, directions):
        if i - last >= COOLDOWN:
            kept_i.append(i)
            kept_d.append(direction)
            last = i
    return kept_i, kept_d


def _summarize(
    frame: pd.DataFrame,
    indices: list[int],
    directions: list[int],
    *,
    pattern_rows: pd.DataFrame | None = None,
) -> dict[str, object]:
    rows: list[dict[str, float | bool]] = []
    for i, direction in zip(indices, directions):
        if i + max(HORIZONS) >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1])
        if not np.isfinite(entry) or entry <= 0:
            continue
        future = frame.iloc[i + 1:i + max(HORIZONS) + 1]
        item: dict[str, float | bool] = {}
        for horizon in HORIZONS:
            exit_close = float(frame["close"].iloc[i + horizon])
            item[f"return_{horizon}"] = direction * (exit_close / entry - 1.0) * 100.0
        signed_path = direction * (future["close"].to_numpy(dtype=float) / entry - 1.0) * 100.0
        item["mfe_10"] = float(np.max(signed_path[:10]))
        item["mae_10"] = float(np.min(signed_path[:10]))
        if pattern_rows is not None:
            neckline = float(pattern_rows["neckline"].iloc[i])
            event = str(pattern_rows["pattern_event"].iloc[i])
            reclaim = (
                bool((future["close"].iloc[:3] > neckline).any())
                if event == "DOUBLE_TOP_BREAK"
                else bool((future["close"].iloc[:3] < neckline).any())
            )
            item["neckline_reclaim_3"] = reclaim
        rows.append(item)

    if not rows:
        return {
            "events": 0,
            "followthrough_pct": {str(h): None for h in HORIZONS},
            "median_directional_return_pct": {str(h): None for h in HORIZONS},
            "median_mfe_10_pct": None,
            "median_mae_10_pct": None,
            "neckline_reclaim_3_pct": None,
        }

    result = pd.DataFrame(rows)
    return {
        "events": len(result),
        "followthrough_pct": {
            str(h): round(float((result[f"return_{h}"] > 0).mean()) * 100.0, 2)
            for h in HORIZONS
        },
        "median_directional_return_pct": {
            str(h): round(float(result[f"return_{h}"].median()), 3)
            for h in HORIZONS
        },
        "median_mfe_10_pct": round(float(result["mfe_10"].median()), 3),
        "median_mae_10_pct": round(float(result["mae_10"].median()), 3),
        "neckline_reclaim_3_pct": (
            round(float(result["neckline_reclaim_3"].mean()) * 100.0, 2)
            if "neckline_reclaim_3" in result else None
        ),
    }


def evaluate_interval(frame: pd.DataFrame, interval: str) -> dict[str, object]:
    frame = frame.loc[frame.index >= WARMUP_START].copy().sort_index()
    patterns = detect_double_patterns(frame)
    structure = detect_market_structure(frame)
    holdout = frame.index >= HOLDOUT_START
    last_usable = len(frame) - max(HORIZONS) - 1

    pattern_i: list[int] = []
    pattern_d: list[int] = []
    control_i: list[int] = []
    control_d: list[int] = []
    for i in np.flatnonzero(holdout):
        if i > last_usable:
            continue
        event = patterns["pattern_event"].iloc[i]
        if event == "DOUBLE_TOP_BREAK":
            pattern_i.append(int(i))
            pattern_d.append(-1)
        elif event == "DOUBLE_BOTTOM_BREAK":
            pattern_i.append(int(i))
            pattern_d.append(1)

        structure_event = structure["structure_event"].iloc[i]
        if structure_event.endswith("_UP"):
            direction = 1
        elif structure_event.endswith("_DOWN"):
            direction = -1
        else:
            continue
        # Exclude simultaneous pattern events so the control is not a copy
        # of the pattern sample.
        if event == "":
            control_i.append(int(i))
            control_d.append(direction)

    pattern_i, pattern_d = _decluster(pattern_i, pattern_d)
    control_i, control_d = _decluster(control_i, control_d)
    return {
        "interval": interval,
        "holdout_start": HOLDOUT_START.isoformat(),
        "holdout_end": frame.index[last_usable].isoformat() if last_usable >= 0 else None,
        "cooldown_bars": COOLDOWN,
        "patterns": _summarize(frame, pattern_i, pattern_d, pattern_rows=patterns),
        "non_pattern_structure_break_control": _summarize(frame, control_i, control_d),
    }


def main() -> None:
    datasets = {
        "4h": load_kraken_history_csv(DATA / "btc_4h.csv.gz"),
        "1d": load_kraken_history_csv(DATA / "btc_1d.csv.gz"),
    }
    output = {
        "method": "causal double-pattern neckline breaks; next-open entry; descriptive only",
        "pattern_rules": {
            "left_right_swing_bars": 3,
            "pivot_separation_bars": "5 to 100",
            "similarity": "0.75 ATR",
            "minimum_pattern_depth": "1.0 ATR",
            "completion": "second pivot confirmed, then close crosses neckline",
        },
        "control": "same-direction BOS/CHOCH events excluding simultaneous double-pattern events",
        "results": [
            evaluate_interval(frame, interval)
            for interval, frame in datasets.items()
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
