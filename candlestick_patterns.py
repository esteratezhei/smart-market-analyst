"""Causal candlestick-shape and local-context descriptions.

Patterns are descriptive candle geometry, not standalone trading signals.
All context uses only candles closed before the candle being classified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_candlestick_patterns(candles: pd.DataFrame) -> pd.DataFrame:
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

    x = candles[required].astype(float)
    v = x.to_numpy()
    if not np.isfinite(v).all() or (x <= 0).any().any():
        raise ValueError("OHLC values must be finite and positive.")
    if (x["high"] < x[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (x["low"] > x[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    o, h, l, c = (x[col].to_numpy() for col in required)
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr, index=x.index).rolling(14, min_periods=5).mean().to_numpy()

    out = pd.DataFrame(index=x.index)
    out["candle_patterns"] = ""
    out["trend_context"] = "INSUFFICIENT"
    out["pattern_direction"] = 0
    out["atr"] = atr

    for i in range(len(x)):
        if i >= 5:
            prior_move = c[i - 1] - c[i - 5]
            trend = "UP" if prior_move > 0 else "DOWN" if prior_move < 0 else "FLAT"
            out.iloc[i, out.columns.get_loc("trend_context")] = trend
        else:
            continue

        current_range = h[i] - l[i]
        if current_range <= 0 or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        body = abs(c[i] - o[i])
        upper_wick = h[i] - max(o[i], c[i])
        lower_wick = min(o[i], c[i]) - l[i]
        body_fraction = body / current_range
        patterns: list[str] = []
        directions: list[int] = []

        if body_fraction <= 0.10:
            patterns.append("DOJI")

        if (
            trend == "DOWN" and 0.05 <= body_fraction <= 0.35
            and lower_wick >= 2.0 * body
            and upper_wick <= 0.5 * body
        ):
            patterns.append("HAMMER")
            directions.append(1)
        if (
            trend == "UP" and 0.05 <= body_fraction <= 0.35
            and upper_wick >= 2.0 * body
            and lower_wick <= 0.5 * body
        ):
            patterns.append("SHOOTING_STAR")
            directions.append(-1)

        if i >= 1:
            prev_body = abs(c[i - 1] - o[i - 1])
            bullish_engulf = (
                trend == "DOWN" and c[i - 1] < o[i - 1] and c[i] > o[i]
                and o[i] <= c[i - 1] and c[i] >= o[i - 1]
                and body > prev_body
            )
            bearish_engulf = (
                trend == "UP" and c[i - 1] > o[i - 1] and c[i] < o[i]
                and o[i] >= c[i - 1] and c[i] <= o[i - 1]
                and body > prev_body
            )
            if bullish_engulf:
                patterns.append("BULLISH_ENGULFING")
                directions.append(1)
            if bearish_engulf:
                patterns.append("BEARISH_ENGULFING")
                directions.append(-1)

        if i >= 2:
            first_body = abs(c[i - 2] - o[i - 2])
            middle_body = abs(c[i - 1] - o[i - 1])
            first_midpoint = (o[i - 2] + c[i - 2]) / 2.0
            bullish_star = (
                trend == "DOWN" and c[i - 2] < o[i - 2]
                and first_body >= 0.6 * atr[i]
                and middle_body <= 0.3 * atr[i]
                and c[i] > o[i] and c[i] >= first_midpoint
            )
            bearish_star = (
                trend == "UP" and c[i - 2] > o[i - 2]
                and first_body >= 0.6 * atr[i]
                and middle_body <= 0.3 * atr[i]
                and c[i] < o[i] and c[i] <= first_midpoint
            )
            if bullish_star:
                patterns.append("MORNING_STAR")
                directions.append(1)
            if bearish_star:
                patterns.append("EVENING_STAR")
                directions.append(-1)

        out.iloc[i, out.columns.get_loc("candle_patterns")] = "|".join(patterns)
        if directions:
            out.iloc[i, out.columns.get_loc("pattern_direction")] = (
                1 if sum(directions) > 0 else -1 if sum(directions) < 0 else 0
            )

    return out
