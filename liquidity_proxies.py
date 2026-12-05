"""Causal OHLCV liquidity-proxy events for BTC.

Equal swing levels, wick sweeps, displacement and three-candle fair-value
gaps are price-derived proxies only. They are NOT order-book liquidity,
institutional flow, whale activity or proof of smart-money participation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from market_structure import detect_market_structure


def detect_liquidity_proxies(
    candles: pd.DataFrame,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    pool_lookback: int = 60,
    pool_tolerance_atr: float = 0.35,
    sweep_buffer_atr: float = 0.05,
    min_fvg_atr: float = 0.10,
    displacement_atr: float = 1.20,
    min_body_fraction: float = 0.65,
) -> pd.DataFrame:
    """Return only events knowable at each candle close; no trading signals."""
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
    if pool_lookback < 5 or pool_tolerance_atr <= 0 or sweep_buffer_atr < 0:
        raise ValueError("Invalid liquidity-pool parameters.")
    if min_fvg_atr < 0 or displacement_atr <= 0 or not 0 < min_body_fraction <= 1:
        raise ValueError("Invalid displacement/FVG parameters.")

    x = candles[required].astype(float)
    values = x.to_numpy()
    if not np.isfinite(values).all() or (x <= 0).any().any():
        raise ValueError("OHLC values must be finite and positive.")
    if (x["high"] < x[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (x["low"] > x[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    structure = detect_market_structure(
        x, left_bars=left_bars, right_bars=right_bars
    )
    o = x["open"].to_numpy()
    h = x["high"].to_numpy()
    l = x["low"].to_numpy()
    c = x["close"].to_numpy()
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr, index=x.index).rolling(14, min_periods=5).mean().to_numpy()

    out = pd.DataFrame(index=x.index)
    out["liquidity_event"] = ""
    out["liquidity_level"] = np.nan
    out["pool_confirmed_at"] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    out["displacement"] = ""
    out["fvg_event"] = ""
    out["fvg_lower"] = np.nan
    out["fvg_upper"] = np.nan
    out["fvg_size_atr"] = np.nan

    confirmed_highs: list[tuple[int, float, int]] = []
    confirmed_lows: list[tuple[int, float, int]] = []
    active_high_pool: tuple[float, int, int] | None = None
    active_low_pool: tuple[float, int, int] | None = None
    last_high_pool_signature: tuple[int, int] | None = None
    last_low_pool_signature: tuple[int, int] | None = None
    last_high_sweep = -10**9
    last_low_sweep = -10**9

    for i in range(len(x)):
        current_atr = atr[i]
        high_pivot = structure["swing_high"].iloc[i]
        low_pivot = structure["swing_low"].iloc[i]
        if pd.notna(high_pivot):
            pivot_time = structure["swing_high_pivot_time"].iloc[i]
            pivot_i = x.index.get_indexer([pivot_time])[0]
            confirmed_highs.append((int(pivot_i), float(high_pivot), i))
        if pd.notna(low_pivot):
            pivot_time = structure["swing_low_pivot_time"].iloc[i]
            pivot_i = x.index.get_indexer([pivot_time])[0]
            confirmed_lows.append((int(pivot_i), float(low_pivot), i))

        confirmed_highs = [p for p in confirmed_highs if i - p[2] <= pool_lookback]
        confirmed_lows = [p for p in confirmed_lows if i - p[2] <= pool_lookback]

        if np.isfinite(current_atr):
            tol = current_atr * pool_tolerance_atr
            if len(confirmed_highs) >= 2:
                a, b = confirmed_highs[-2:]
                signature = (a[0], b[0])
                if (
                    abs(a[1] - b[1]) <= tol and i > b[2]
                    and signature != last_high_pool_signature
                ):
                    active_high_pool = ((a[1] + b[1]) / 2.0, b[2], i)
                    last_high_pool_signature = signature
            if len(confirmed_lows) >= 2:
                a, b = confirmed_lows[-2:]
                signature = (a[0], b[0])
                if (
                    abs(a[1] - b[1]) <= tol and i > b[2]
                    and signature != last_low_pool_signature
                ):
                    active_low_pool = ((a[1] + b[1]) / 2.0, b[2], i)
                    last_low_pool_signature = signature

            events = []
            if active_high_pool is not None:
                level, confirmed_i, _ = active_high_pool
                if (
                    i > confirmed_i and i - last_high_sweep >= right_bars + 1
                    and h[i] > level + current_atr * sweep_buffer_atr
                    and c[i] < level
                ):
                    events.append("BUY_SIDE_SWEEP")
                    out.iloc[i, out.columns.get_loc("liquidity_level")] = level
                    out.iloc[i, out.columns.get_loc("pool_confirmed_at")] = x.index[confirmed_i]
                    last_high_sweep = i
                    active_high_pool = None
            if active_low_pool is not None:
                level, confirmed_i, _ = active_low_pool
                if (
                    i > confirmed_i and i - last_low_sweep >= right_bars + 1
                    and l[i] < level - current_atr * sweep_buffer_atr
                    and c[i] > level
                ):
                    events.append("SELL_SIDE_SWEEP")
                    out.iloc[i, out.columns.get_loc("liquidity_level")] = level
                    out.iloc[i, out.columns.get_loc("pool_confirmed_at")] = x.index[confirmed_i]
                    last_low_sweep = i
                    active_low_pool = None
            if events:
                out.iloc[i, out.columns.get_loc("liquidity_event")] = "+".join(events)

            body = abs(c[i] - o[i])
            candle_range = h[i] - l[i]
            if body >= displacement_atr * current_atr and candle_range > 0:
                if body / candle_range >= min_body_fraction:
                    out.iloc[i, out.columns.get_loc("displacement")] = (
                        "BULLISH" if c[i] > o[i] else "BEARISH"
                    )

        # A three-candle FVG is only known when its third candle closes.
        if i >= 2 and np.isfinite(current_atr):
            bullish_gap = l[i] - h[i - 2]
            bearish_gap = l[i - 2] - h[i]
            if bullish_gap > 0 and bullish_gap >= min_fvg_atr * current_atr:
                out.iloc[i, out.columns.get_loc("fvg_event")] = "BULLISH_FVG"
                out.iloc[i, out.columns.get_loc("fvg_lower")] = h[i - 2]
                out.iloc[i, out.columns.get_loc("fvg_upper")] = l[i]
                out.iloc[i, out.columns.get_loc("fvg_size_atr")] = bullish_gap / current_atr
            elif bearish_gap > 0 and bearish_gap >= min_fvg_atr * current_atr:
                out.iloc[i, out.columns.get_loc("fvg_event")] = "BEARISH_FVG"
                out.iloc[i, out.columns.get_loc("fvg_lower")] = h[i]
                out.iloc[i, out.columns.get_loc("fvg_upper")] = l[i - 2]
                out.iloc[i, out.columns.get_loc("fvg_size_atr")] = bearish_gap / current_atr

    return out
