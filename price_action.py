"""Causal price-action context: rolling trend, range and parallel-channel geometry.

Each row is evaluated using only candles strictly before that row. The current
close is compared with a channel projected from the prior window, so breakout
labels do not use the candle being classified to fit their own boundary.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def detect_price_action(
    candles: pd.DataFrame,
    *,
    window: int = 80,
    min_r_squared: float = 0.45,
    trend_to_width: float = 0.30,
    range_to_width: float = 0.18,
    touch_tolerance_atr: float = 0.35,
    min_touches_per_side: int = 2,
) -> pd.DataFrame:
    """Return causal rolling trend/channel state and current-bar breakout flags.

    The channel is a robust log-price regression envelope fitted to the prior
    window. Upper/lower offsets are quantiles of high/low residuals.
    It is descriptive context only; it never creates a trade signal.
    """
    required = ["high", "low", "close"]
    missing = [c for c in required if c not in candles.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing:
        raise ValueError("Candle timestamps must be timezone-aware and ascending.")
    if candles.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps are not allowed.")
    if window < 20:
        raise ValueError("window must be at least 20.")
    if not 0 < min_r_squared <= 1:
        raise ValueError("min_r_squared must be in (0, 1].")
    if trend_to_width <= range_to_width or range_to_width < 0:
        raise ValueError("Trend threshold must exceed a non-negative range threshold.")
    if touch_tolerance_atr <= 0 or min_touches_per_side < 1:
        raise ValueError("Touch tolerance and minimum touches must be positive.")

    values = candles[required].astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values <= 0).any().any():
        raise ValueError("OHLC prices must be finite and positive.")
    if (values["high"] < values[["low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (values["low"] > values[["high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    out = pd.DataFrame(index=candles.index)
    out["price_action_state"] = "داده ناکافی"
    out["channel_upper"] = np.nan
    out["channel_lower"] = np.nan
    out["slope_pct_per_window"] = np.nan
    out["fit_r_squared"] = np.nan
    out["upper_touches"] = 0
    out["lower_touches"] = 0
    out["breakout"] = ""
    out["channel_valid"] = False

    log_close = np.log(values["close"].to_numpy())
    log_high = np.log(values["high"].to_numpy())
    log_low = np.log(values["low"].to_numpy())
    highs = values["high"].to_numpy()
    lows = values["low"].to_numpy()
    closes = values["close"].to_numpy()
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denominator = float(np.dot(x_centered, x_centered))

    for end in range(window, len(values)):
        start = end - window
        y = log_close[start:end]
        y_mean = float(y.mean())
        slope = float(np.dot(x_centered, y - y_mean) / denominator)
        intercept = y_mean - slope * float(x.mean())
        fitted = intercept + slope * x
        residual = y - fitted
        ss_total = float(np.dot(y - y_mean, y - y_mean))
        ss_residual = float(np.dot(residual, residual))
        r_squared = 1.0 if ss_total == 0 and ss_residual == 0 else (
            0.0 if ss_total == 0 else max(0.0, 1.0 - ss_residual / ss_total)
        )

        upper_residuals = log_high[start:end] - fitted
        lower_residuals = log_low[start:end] - fitted
        upper_offset = float(np.quantile(upper_residuals, 0.85))
        lower_offset = float(np.quantile(lower_residuals, 0.15))
        if upper_offset <= lower_offset:
            continue

        # Median true-range percentage is used as the volatility scale for
        # channel-touch tolerance (not raw candle range).
        prior_closes = closes[start - 1:end - 1] if start > 0 else closes[start:end]
        true_range = np.maximum(
            highs[start:end] - lows[start:end],
            np.maximum(
                np.abs(highs[start:end] - prior_closes),
                np.abs(lows[start:end] - prior_closes),
            ),
        )
        atr_pct = float(np.median(true_range / closes[start:end]))
        tolerance = max(atr_pct * touch_tolerance_atr, 1e-8)
        upper_touches = int(np.sum(np.abs(upper_residuals - upper_offset) <= tolerance))
        lower_touches = int(np.sum(np.abs(lower_residuals - lower_offset) <= tolerance))

        projected_center = intercept + slope * float(window)
        upper = math.exp(projected_center + upper_offset)
        lower = math.exp(projected_center + lower_offset)
        if not (math.isfinite(upper) and math.isfinite(lower) and 0 < lower < upper):
            continue

        width = upper_offset - lower_offset
        net_slope = abs(slope) * window
        channel_valid = (
            r_squared >= min_r_squared
            and upper_touches >= min_touches_per_side
            and lower_touches >= min_touches_per_side
        )
        if channel_valid and net_slope >= width * trend_to_width:
            state = "کانال صعودی" if slope > 0 else "کانال نزولی"
        elif net_slope <= width * range_to_width:
            state = "محدوده خنثی / رنج"
        elif r_squared >= min_r_squared:
            state = "روند صعودی" if slope > 0 else "روند نزولی"
        else:
            state = "گذار / ساختار نامشخص"

        # A breakout is only reported when the prior window supports a
        # qualified parallel channel; an arbitrary regression envelope is
        # not enough evidence to label a channel break.
        current_close = closes[end]
        breakout = ""
        if channel_valid:
            breakout = "شکست صعودی" if current_close > upper else (
                "شکست نزولی" if current_close < lower else ""
            )
        out.iloc[end, out.columns.get_loc("price_action_state")] = state
        out.iloc[end, out.columns.get_loc("channel_upper")] = upper
        out.iloc[end, out.columns.get_loc("channel_lower")] = lower
        out.iloc[end, out.columns.get_loc("slope_pct_per_window")] = (
            math.expm1(slope * window) * 100.0
        )
        out.iloc[end, out.columns.get_loc("fit_r_squared")] = r_squared
        out.iloc[end, out.columns.get_loc("upper_touches")] = upper_touches
        out.iloc[end, out.columns.get_loc("lower_touches")] = lower_touches
        out.iloc[end, out.columns.get_loc("breakout")] = breakout
        out.iloc[end, out.columns.get_loc("channel_valid")] = channel_valid

    return out
