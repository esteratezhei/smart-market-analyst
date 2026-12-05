"""Causal classical double-top and double-bottom pattern candidates.

Patterns become actionable *descriptions* only after a neckline close-break
that occurs after the second pivot was confirmed. This module does not emit
BUY/SELL signals and does not claim predictive edge.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from market_structure import detect_market_structure


def detect_double_patterns(
    candles: pd.DataFrame,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    min_separation: int = 5,
    max_separation: int = 100,
    similarity_atr: float = 0.75,
    min_depth_atr: float = 1.0,
    invalidation_atr: float = 0.25,
    max_age_after_confirmation: int = 100,
) -> pd.DataFrame:
    """Detect confirmed double tops/bottoms using only information then known.

    Pivot times and their confirmation times are kept distinct. The second
    pivot must be confirmed before a later close crosses the neckline.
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
    if min_separation < 2 or max_separation <= min_separation:
        raise ValueError("Invalid pivot separation bounds.")
    if similarity_atr <= 0 or min_depth_atr <= 0 or invalidation_atr < 0:
        raise ValueError("ATR thresholds must be positive (invalidation may be zero).")
    if max_age_after_confirmation < 1:
        raise ValueError("Pattern maximum age must be positive.")

    ohlc = candles[required].astype(float)
    arr = ohlc.to_numpy()
    if not np.isfinite(arr).all() or (ohlc <= 0).any().any():
        raise ValueError("OHLC values must be finite and positive.")
    if (ohlc["high"] < ohlc[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (ohlc["low"] > ohlc[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    structure = detect_market_structure(
        ohlc, left_bars=left_bars, right_bars=right_bars
    )
    high = ohlc["high"].to_numpy()
    low = ohlc["low"].to_numpy()
    close = ohlc["close"].to_numpy()
    previous_close = np.r_[np.nan, close[:-1]]
    true_range = np.maximum(
        high - low,
        np.maximum(np.abs(high - previous_close), np.abs(low - previous_close)),
    )
    atr = pd.Series(true_range, index=ohlc.index).rolling(14, min_periods=5).mean().to_numpy()

    out = pd.DataFrame(index=ohlc.index)
    out["pattern_state"] = "بدون الگوی تأییدشده"
    out["pattern_event"] = ""
    out["neckline"] = np.nan
    out["measured_target"] = np.nan
    out["invalidation_level"] = np.nan
    out["first_pivot_time"] = pd.Series(pd.NaT, index=ohlc.index, dtype="datetime64[ns, UTC]")
    out["second_pivot_time"] = pd.Series(pd.NaT, index=ohlc.index, dtype="datetime64[ns, UTC]")
    out["second_pivot_confirmed_at"] = pd.Series(pd.NaT, index=ohlc.index, dtype="datetime64[ns, UTC]")

    highs: list[dict] = []
    lows: list[dict] = []
    candidates: dict[str, dict | None] = {"top": None, "bottom": None}

    for i, timestamp in enumerate(ohlc.index):
        current_atr = float(atr[i]) if np.isfinite(atr[i]) else np.nan
        active = None
        active_kind = None

        # Existing candidates are checked first: a breakout cannot occur on
        # the same candle that first confirms the second pivot.
        for kind in ("top", "bottom"):
            candidate = candidates[kind]
            if candidate is None:
                continue
            age = i - candidate["confirmed_i"]
            if age > max_age_after_confirmation:
                candidates[kind] = None
                continue
            if kind == "top":
                invalid = close[i] > candidate["invalidation"]
                broken = (
                    i > candidate["confirmed_i"]
                    and np.isfinite(previous_close[i])
                    and previous_close[i] >= candidate["neckline"]
                    and close[i] < candidate["neckline"]
                )
            else:
                invalid = close[i] < candidate["invalidation"]
                broken = (
                    i > candidate["confirmed_i"]
                    and np.isfinite(previous_close[i])
                    and previous_close[i] <= candidate["neckline"]
                    and close[i] > candidate["neckline"]
                )
            if invalid:
                candidates[kind] = None
            elif broken:
                candidate["event_i"] = i
                active = candidate
                active_kind = kind
                candidates[kind] = None
                break

        if active is not None:
            out.iloc[i, out.columns.get_loc("pattern_state")] = (
                "تکمیل سقف دوقلو" if active_kind == "top" else "تکمیل کف دوقلو"
            )
            out.iloc[i, out.columns.get_loc("pattern_event")] = (
                "DOUBLE_TOP_BREAK" if active_kind == "top" else "DOUBLE_BOTTOM_BREAK"
            )
            out.iloc[i, out.columns.get_loc("neckline")] = active["neckline"]
            out.iloc[i, out.columns.get_loc("measured_target")] = active["target"]
            out.iloc[i, out.columns.get_loc("invalidation_level")] = active["invalidation"]
            out.iloc[i, out.columns.get_loc("first_pivot_time")] = active["first_time"]
            out.iloc[i, out.columns.get_loc("second_pivot_time")] = active["second_time"]
            out.iloc[i, out.columns.get_loc("second_pivot_confirmed_at")] = active["confirmed_at"]

        # Add pivots only when the structure engine confirms them.
        confirmed_high = structure["swing_high"].iloc[i]
        if pd.notna(confirmed_high):
            pivot_time = structure["swing_high_pivot_time"].iloc[i]
            pivot_i = int(ohlc.index.get_loc(pivot_time))
            highs.append({
                "i": pivot_i, "price": float(confirmed_high),
                "confirmed_i": i, "confirmed_at": timestamp,
            })
            if len(highs) >= 2 and np.isfinite(current_atr) and current_atr > 0:
                first, second = highs[-2], highs[-1]
                separation = second["i"] - first["i"]
                intervening = [x for x in lows if first["i"] < x["i"] < second["i"]]
                if min_separation <= separation <= max_separation and intervening:
                    neckline_pivot = intervening[-1]
                    depth = min(first["price"], second["price"]) - neckline_pivot["price"]
                    similar = abs(first["price"] - second["price"]) <= similarity_atr * current_atr
                    if similar and depth >= min_depth_atr * current_atr:
                        candidates["top"] = {
                            "confirmed_i": i, "confirmed_at": timestamp,
                            "first_i": first["i"], "second_i": second["i"],
                            "first_time": ohlc.index[first["i"]],
                            "second_time": ohlc.index[second["i"]],
                            "neckline": neckline_pivot["price"],
                            "target": neckline_pivot["price"] - depth,
                            "invalidation": max(first["price"], second["price"]) + invalidation_atr * current_atr,
                        }

        confirmed_low = structure["swing_low"].iloc[i]
        if pd.notna(confirmed_low):
            pivot_time = structure["swing_low_pivot_time"].iloc[i]
            pivot_i = int(ohlc.index.get_loc(pivot_time))
            lows.append({
                "i": pivot_i, "price": float(confirmed_low),
                "confirmed_i": i, "confirmed_at": timestamp,
            })
            if len(lows) >= 2 and np.isfinite(current_atr) and current_atr > 0:
                first, second = lows[-2], lows[-1]
                separation = second["i"] - first["i"]
                intervening = [x for x in highs if first["i"] < x["i"] < second["i"]]
                if min_separation <= separation <= max_separation and intervening:
                    neckline_pivot = intervening[-1]
                    depth = neckline_pivot["price"] - max(first["price"], second["price"])
                    similar = abs(first["price"] - second["price"]) <= similarity_atr * current_atr
                    if similar and depth >= min_depth_atr * current_atr:
                        candidates["bottom"] = {
                            "confirmed_i": i, "confirmed_at": timestamp,
                            "first_i": first["i"], "second_i": second["i"],
                            "first_time": ohlc.index[first["i"]],
                            "second_time": ohlc.index[second["i"]],
                            "neckline": neckline_pivot["price"],
                            "target": neckline_pivot["price"] + depth,
                            "invalidation": min(first["price"], second["price"]) - invalidation_atr * current_atr,
                        }

        # Show a still-forming candidate, but never label it complete.
        if out["pattern_event"].iloc[i] == "":
            available = [
                (kind, item) for kind, item in candidates.items() if item is not None
            ]
            if available:
                kind, candidate = max(available, key=lambda pair: pair[1]["confirmed_i"])
                out.iloc[i, out.columns.get_loc("pattern_state")] = (
                    "در حال شکل‌گیری سقف دوقلو" if kind == "top"
                    else "در حال شکل‌گیری کف دوقلو"
                )
                out.iloc[i, out.columns.get_loc("neckline")] = candidate["neckline"]
                out.iloc[i, out.columns.get_loc("measured_target")] = candidate["target"]
                out.iloc[i, out.columns.get_loc("invalidation_level")] = candidate["invalidation"]
                out.iloc[i, out.columns.get_loc("first_pivot_time")] = candidate["first_time"]
                out.iloc[i, out.columns.get_loc("second_pivot_time")] = candidate["second_time"]
                out.iloc[i, out.columns.get_loc("second_pivot_confirmed_at")] = candidate["confirmed_at"]

    return out
