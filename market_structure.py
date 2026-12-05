"""Causal swing and market-structure events for BTC OHLC data.

A swing is not visible to the model until its right-hand confirmation bars
have closed. Event timestamps distinguish the pivot candle from confirmation.
"""
from __future__ import annotations

import math

import pandas as pd


def detect_market_structure(
    candles: pd.DataFrame,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
) -> pd.DataFrame:
    """Detect confirmed swing points and close-confirmed BOS/CHOCH events.

    This is a conservative first-pass structure layer. It does not create
    trade signals, support/resistance zones, or probabilistic forecasts.
    """
    required = ["open", "high", "low", "close"]
    missing = [column for column in required if column not in candles.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing:
        raise ValueError("Candle timestamps must be timezone-aware and ascending.")
    if candles.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps are not allowed.")
    if left_bars < 1 or right_bars < 1:
        raise ValueError("Swing confirmation bars must both be at least one.")

    ohlc = candles[required].astype(float)
    if not all(ohlc[column].map(math.isfinite).all() for column in required):
        raise ValueError("OHLC values must be finite.")
    if (ohlc <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")
    if (ohlc["high"] < ohlc[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (ohlc["low"] > ohlc[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    result = pd.DataFrame(index=candles.index)
    result["swing_high"] = float("nan")
    result["swing_low"] = float("nan")
    result["swing_high_pivot_time"] = pd.Series(
        pd.NaT, index=candles.index, dtype="datetime64[ns, UTC]"
    )
    result["swing_low_pivot_time"] = pd.Series(
        pd.NaT, index=candles.index, dtype="datetime64[ns, UTC]"
    )
    result["swing_high_class"] = ""
    result["swing_low_class"] = ""
    result["structure_event"] = ""
    result["trend_state"] = 0

    last_high: float | None = None
    last_low: float | None = None
    high_confirmed_at = -1
    low_confirmed_at = -1
    high_already_broken = False
    low_already_broken = False
    trend = 0

    highs = ohlc["high"].tolist()
    lows = ohlc["low"].tolist()
    closes = ohlc["close"].tolist()
    index = candles.index

    for current in range(len(candles)):
        candidate = current - right_bars
        if candidate >= left_bars:
            left_highs = highs[candidate - left_bars:candidate]
            right_highs = highs[candidate + 1:current + 1]
            left_lows = lows[candidate - left_bars:candidate]
            right_lows = lows[candidate + 1:current + 1]

            candidate_high = highs[candidate]
            if candidate_high > max(left_highs + right_highs):
                label = (
                    "HH" if last_high is not None and candidate_high > last_high
                    else "LH" if last_high is not None
                    else "H"
                )
                last_high = candidate_high
                high_confirmed_at = current
                high_already_broken = False
                result.iloc[current, result.columns.get_loc("swing_high")] = candidate_high
                result.iloc[current, result.columns.get_loc("swing_high_pivot_time")] = index[candidate]
                result.iloc[current, result.columns.get_loc("swing_high_class")] = label

            candidate_low = lows[candidate]
            if candidate_low < min(left_lows + right_lows):
                label = (
                    "HL" if last_low is not None and candidate_low > last_low
                    else "LL" if last_low is not None
                    else "L"
                )
                last_low = candidate_low
                low_confirmed_at = current
                low_already_broken = False
                result.iloc[current, result.columns.get_loc("swing_low")] = candidate_low
                result.iloc[current, result.columns.get_loc("swing_low_pivot_time")] = index[candidate]
                result.iloc[current, result.columns.get_loc("swing_low_class")] = label

        event = ""
        previous_close = closes[current - 1] if current > 0 else None
        if current > 0 and last_high is not None and high_confirmed_at < current:
            if (
                not high_already_broken
                and previous_close <= last_high
                and closes[current] > last_high
            ):
                event = "CHOCH_UP" if trend < 0 else "BOS_UP"
                trend = 1
                high_already_broken = True

        if current > 0 and last_low is not None and low_confirmed_at < current:
            if (
                not low_already_broken
                and previous_close >= last_low
                and closes[current] < last_low
            ):
                event = "CHOCH_DOWN" if trend > 0 else "BOS_DOWN"
                trend = -1
                low_already_broken = True

        result.iloc[current, result.columns.get_loc("structure_event")] = event
        result.iloc[current, result.columns.get_loc("trend_state")] = trend

    result["swing_high_pivot_time"] = pd.to_datetime(
        result["swing_high_pivot_time"], utc=True
    )
    result["swing_low_pivot_time"] = pd.to_datetime(
        result["swing_low_pivot_time"], utc=True
    )
    return result
