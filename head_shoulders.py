"""Causal head-and-shoulders and inverse head-and-shoulders pattern detector."""
from __future__ import annotations

import numpy as np
import pandas as pd

from market_structure import detect_market_structure


def detect_head_shoulders(
    candles: pd.DataFrame,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    min_span_bars: int = 10,
    max_span_bars: int = 160,
    shoulder_tolerance_atr: float = 1.0,
    head_prominence_atr: float = 0.75,
    invalidation_buffer_atr: float = 0.25,
    max_wait_bars: int = 100,
) -> pd.DataFrame:
    """Emit H&S neckline breaks only after the right shoulder is confirmed.

    Pivot timestamps and confirmation timestamps are kept distinct. The module
    is descriptive; it does not generate trade signals or probabilities.
    """
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in candles.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing:
        raise ValueError("Candle timestamps must be timezone-aware and ascending.")
    if candles.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps are not allowed.")
    if min_span_bars < 5 or max_span_bars <= min_span_bars or max_wait_bars < 1:
        raise ValueError("Invalid pattern span or waiting period.")
    if shoulder_tolerance_atr <= 0 or head_prominence_atr <= 0 or invalidation_buffer_atr < 0:
        raise ValueError("Invalid ATR geometry thresholds.")

    x = candles[required].astype(float)
    arr = x.to_numpy()
    if not np.isfinite(arr).all() or (x <= 0).any().any():
        raise ValueError("OHLC values must be finite and positive.")
    if (x["high"] < x[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (x["low"] > x[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    structure = detect_market_structure(x, left_bars=left_bars, right_bars=right_bars)
    high = x["high"].to_numpy()
    low = x["low"].to_numpy()
    close = x["close"].to_numpy()
    previous_close = np.r_[np.nan, close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - previous_close), np.abs(low - previous_close)))
    atr = pd.Series(tr, index=x.index).rolling(14, min_periods=5).mean().to_numpy()

    out = pd.DataFrame(index=x.index)
    out["pattern_state"] = ""
    out["pattern_event"] = ""
    out["neckline"] = np.nan
    out["measured_target"] = np.nan
    out["invalidation_level"] = np.nan
    for name in ("left_shoulder_time", "head_time", "right_shoulder_time", "confirmed_at"):
        out[name] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")

    pivots: list[dict] = []
    candidate: dict | None = None

    for i, timestamp in enumerate(x.index):
        current_atr = float(atr[i]) if np.isfinite(atr[i]) else np.nan
        event = ""
        if candidate is not None:
            age = i - candidate["confirmed_i"]
            if age > max_wait_bars:
                candidate = None
            elif candidate["kind"] == "top":
                invalid = close[i] > candidate["invalidation"]
                prev_neck = candidate["neckline_at(i-1)"]
                now_neck = candidate["neckline_at(i)"]
                broken = (
                    i > candidate["confirmed_i"]
                    and np.isfinite(previous_close[i])
                    and previous_close[i] >= prev_neck
                    and close[i] < now_neck
                )
                if invalid:
                    candidate = None
                elif broken:
                    event = "HEAD_AND_SHOULDERS_BREAK_DOWN"
            else:
                invalid = close[i] < candidate["invalidation"]
                prev_neck = candidate["neckline_at(i-1)"]
                now_neck = candidate["neckline_at(i)"]
                broken = (
                    i > candidate["confirmed_i"]
                    and np.isfinite(previous_close[i])
                    and previous_close[i] <= prev_neck
                    and close[i] > now_neck
                )
                if invalid:
                    candidate = None
                elif broken:
                    event = "INVERSE_HEAD_AND_SHOULDERS_BREAK_UP"

        if event:
            out.iloc[i, out.columns.get_loc("pattern_event")] = event
            out.iloc[i, out.columns.get_loc("pattern_state")] = (
                "تکمیل سر و شانه" if candidate["kind"] == "top" else "تکمیل سر و شانه معکوس"
            )
            neck = candidate["neckline_at(i)"]
            depth = candidate["depth"]
            target = neck - depth if candidate["kind"] == "top" else neck + depth
            out.iloc[i, out.columns.get_loc("neckline")] = neck
            out.iloc[i, out.columns.get_loc("measured_target")] = target
            out.iloc[i, out.columns.get_loc("invalidation_level")] = candidate["invalidation"]
            for name, value in (
                ("left_shoulder_time", candidate["times"][0]),
                ("head_time", candidate["times"][2]),
                ("right_shoulder_time", candidate["times"][4]),
                ("confirmed_at", candidate["confirmed_at"]),
            ):
                out.iloc[i, out.columns.get_loc(name)] = value
            candidate = None

        # A pivot confirmed on this candle is appended only after any
        # candidate's breakout test; it cannot complete and break on one bar.
        for kind, value, pivot_time_column in (
            ("H", structure["swing_high"].iloc[i], "swing_high_pivot_time"),
            ("L", structure["swing_low"].iloc[i], "swing_low_pivot_time"),
        ):
            if pd.notna(value):
                pivot_time = structure[pivot_time_column].iloc[i]
                pivot_i = int(x.index.get_loc(pivot_time))
                pivots.append({
                    "kind": kind, "i": pivot_i, "price": float(value),
                    "confirmed_i": i, "confirmed_at": timestamp,
                    "time": pd.Timestamp(pivot_time),
                })
        pivots.sort(key=lambda p: p["i"])
        # Keep a bounded recent pivot history.
        pivots = pivots[-12:]

        if candidate is None and len(pivots) >= 5 and np.isfinite(current_atr) and current_atr > 0:
            seq = pivots[-5:]
            kinds = "".join(p["kind"] for p in seq)
            span = seq[-1]["i"] - seq[0]["i"]
            if min_span_bars <= span <= max_span_bars:
                prices = [p["price"] for p in seq]
                if kinds == "HLHLH":
                    left_shoulder, left_neck, head, right_neck, right_shoulder = prices
                    shoulder_close = abs(left_shoulder - right_shoulder) <= shoulder_tolerance_atr * current_atr
                    head_high = head - max(left_shoulder, right_shoulder) >= head_prominence_atr * current_atr
                    if shoulder_close and head_high:
                        x1, y1 = seq[1]["i"], left_neck
                        x2, y2 = seq[3]["i"], right_neck
                        slope = (y2 - y1) / (x2 - x1)
                        intercept = y1 - slope * x1
                        depth = head - (slope * seq[2]["i"] + intercept)
                        candidate = {
                            "kind": "top", "confirmed_i": i, "confirmed_at": timestamp,
                            "times": [p["time"] for p in seq],
                            "invalidation": head + invalidation_buffer_atr * current_atr,
                            "depth": depth,
                            "neckline_at": lambda pos, m=slope, b=intercept: m * pos + b,
                        }
                        candidate["neckline_at(i)"] = lambda pos, fn=candidate["neckline_at"]: fn(pos)
                        candidate["neckline_at(i-1)"] = lambda pos, fn=candidate["neckline_at"]: fn(pos)
                elif kinds == "LHLHL":
                    left_shoulder, left_neck, head, right_neck, right_shoulder = prices
                    shoulder_close = abs(left_shoulder - right_shoulder) <= shoulder_tolerance_atr * current_atr
                    head_low = min(left_shoulder, right_shoulder) - head >= head_prominence_atr * current_atr
                    if shoulder_close and head_low:
                        x1, y1 = seq[1]["i"], left_neck
                        x2, y2 = seq[3]["i"], right_neck
                        slope = (y2 - y1) / (x2 - x1)
                        intercept = y1 - slope * x1
                        depth = (slope * seq[2]["i"] + intercept) - head
                        candidate = {
                            "kind": "inverse", "confirmed_i": i, "confirmed_at": timestamp,
                            "times": [p["time"] for p in seq],
                            "invalidation": head - invalidation_buffer_atr * current_atr,
                            "depth": depth,
                            "neckline_at": lambda pos, m=slope, b=intercept: m * pos + b,
                        }
                        candidate["neckline_at(i)"] = lambda pos, fn=candidate["neckline_at"]: fn(pos)
                        candidate["neckline_at(i-1)"] = lambda pos, fn=candidate["neckline_at"]: fn(pos)

        if candidate is not None and out["pattern_event"].iloc[i] == "":
            out.iloc[i, out.columns.get_loc("pattern_state")] = (
                "در حال شکل‌گیری سر و شانه" if candidate["kind"] == "top"
                else "در حال شکل‌گیری سر و شانه معکوس"
            )
            out.iloc[i, out.columns.get_loc("neckline")] = candidate["neckline_at"](i)
            out.iloc[i, out.columns.get_loc("measured_target")] = (
                candidate["neckline_at"](i) - candidate["depth"]
                if candidate["kind"] == "top"
                else candidate["neckline_at"](i) + candidate["depth"]
            )
            out.iloc[i, out.columns.get_loc("invalidation_level")] = candidate["invalidation"]
            for name, value in (
                ("left_shoulder_time", candidate["times"][0]),
                ("head_time", candidate["times"][2]),
                ("right_shoulder_time", candidate["times"][4]),
                ("confirmed_at", candidate["confirmed_at"]),
            ):
                out.iloc[i, out.columns.get_loc(name)] = value

    return out
