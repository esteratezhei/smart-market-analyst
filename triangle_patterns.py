"""Causal triangle compression and close-breakout descriptions from confirmed pivots."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from market_structure import detect_market_structure


def detect_triangle_patterns(
    candles: pd.DataFrame,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    pivot_lookback: int = 120,
    min_span_bars: int = 12,
    max_line_error_atr: float = 0.65,
    flat_slope_atr_per_bar: float = 0.025,
    min_width_atr: float = 1.0,
    breakout_buffer_atr: float = 0.05,
) -> pd.DataFrame:
    """Detect converging triangle boundaries using only pivots confirmed earlier.

    Emits ASCENDING/DESCENDING/SYMMETRICAL_TRIANGLE_BREAK events at close.
    These are descriptive pattern events, not trade recommendations.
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
    if pivot_lookback < min_span_bars or min_span_bars < 4:
        raise ValueError("Invalid triangle lookback or minimum span.")
    if min_width_atr <= 0 or max_line_error_atr <= 0 or flat_slope_atr_per_bar < 0:
        raise ValueError("Invalid triangle geometry thresholds.")

    x = candles[required].astype(float)
    arr = x.to_numpy()
    if not np.isfinite(arr).all() or (x <= 0).any().any():
        raise ValueError("OHLC values must be finite and positive.")
    if (x["high"] < x[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (x["low"] > x[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    structure = detect_market_structure(x, left_bars=left_bars, right_bars=right_bars)
    o, h, l, c = (x[col].to_numpy() for col in required)
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr, index=x.index).rolling(14, min_periods=5).mean().to_numpy()

    out = pd.DataFrame(index=x.index)
    out["triangle_state"] = ""
    out["triangle_event"] = ""
    out["upper_boundary"] = np.nan
    out["lower_boundary"] = np.nan
    out["upper_slope_atr_per_bar"] = np.nan
    out["lower_slope_atr_per_bar"] = np.nan

    highs: list[tuple[int, float, int]] = []
    lows: list[tuple[int, float, int]] = []
    for i in range(len(x)):
        current_atr = atr[i]
        # Boundaries use only pivots whose confirmation candle is strictly earlier.
        high_known = [p for p in highs if i - p[2] <= pivot_lookback]
        low_known = [p for p in lows if i - p[2] <= pivot_lookback]
        geometry = None
        if np.isfinite(current_atr) and current_atr > 0 and len(high_known) >= 3 and len(low_known) >= 3:
            hp = high_known[-3:]
            lp = low_known[-3:]
            points = hp + lp
            first_i = min(p[0] for p in points)
            last_i = max(p[0] for p in points)
            if last_i - first_i >= min_span_bars:
                hx = np.asarray([p[0] for p in hp], dtype=float)
                hy = np.asarray([p[1] for p in hp], dtype=float)
                lx = np.asarray([p[0] for p in lp], dtype=float)
                ly = np.asarray([p[1] for p in lp], dtype=float)
                hs, hi = np.polyfit(hx, hy, 1)
                ls, li = np.polyfit(lx, ly, 1)
                h_err = float(np.sqrt(np.mean((hy - (hs * hx + hi)) ** 2)) / current_atr)
                l_err = float(np.sqrt(np.mean((ly - (ls * lx + li)) ** 2)) / current_atr)
                upper = float(hs * i + hi)
                lower = float(ls * i + li)
                width = upper - lower
                hs_atr = hs / current_atr
                ls_atr = ls / current_atr
                if (
                    width >= min_width_atr * current_atr
                    and h_err <= max_line_error_atr
                    and l_err <= max_line_error_atr
                    and hs < ls
                ):
                    if abs(hs_atr) <= flat_slope_atr_per_bar and ls_atr > flat_slope_atr_per_bar:
                        kind = "ASCENDING_TRIANGLE"
                    elif hs_atr < -flat_slope_atr_per_bar and abs(ls_atr) <= flat_slope_atr_per_bar:
                        kind = "DESCENDING_TRIANGLE"
                    elif hs_atr < -flat_slope_atr_per_bar and ls_atr > flat_slope_atr_per_bar:
                        kind = "SYMMETRICAL_TRIANGLE"
                    else:
                        kind = ""
                    if kind:
                        geometry = (kind, upper, lower, hs_atr, ls_atr)

        if geometry is not None:
            kind, upper, lower, hs_atr, ls_atr = geometry
            out.iloc[i, out.columns.get_loc("triangle_state")] = kind
            out.iloc[i, out.columns.get_loc("upper_boundary")] = upper
            out.iloc[i, out.columns.get_loc("lower_boundary")] = lower
            out.iloc[i, out.columns.get_loc("upper_slope_atr_per_bar")] = hs_atr
            out.iloc[i, out.columns.get_loc("lower_slope_atr_per_bar")] = ls_atr
            if np.isfinite(prev_c[i]):
                buffer = breakout_buffer_atr * current_atr
                if prev_c[i] <= upper and c[i] > upper + buffer:
                    out.iloc[i, out.columns.get_loc("triangle_event")] = f"{kind}_BREAK_UP"
                elif prev_c[i] >= lower and c[i] < lower - buffer:
                    out.iloc[i, out.columns.get_loc("triangle_event")] = f"{kind}_BREAK_DOWN"

        # Add pivots after this bar's geometry/breakout decision so a pivot
        # confirmed on this candle cannot affect the same candle's classification.
        high_pivot = structure["swing_high"].iloc[i]
        if pd.notna(high_pivot):
            pivot_time = structure["swing_high_pivot_time"].iloc[i]
            highs.append((int(x.index.get_loc(pivot_time)), float(high_pivot), i))
        low_pivot = structure["swing_low"].iloc[i]
        if pd.notna(low_pivot):
            pivot_time = structure["swing_low_pivot_time"].iloc[i]
            lows.append((int(x.index.get_loc(pivot_time)), float(low_pivot), i))

    return out
