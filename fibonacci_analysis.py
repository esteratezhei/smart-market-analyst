"""Causal Fibonacci price retracements/extensions and time-window references."""
from __future__ import annotations

import numpy as np
import pandas as pd


PRICE_RATIOS = (0.382, 0.5, 0.618, 0.786)
EXTENSION_RATIOS = (1.272, 1.618)
TIME_RATIOS = (0.618, 1.0, 1.618)


def calculate_fibonacci_context(
    candles: pd.DataFrame,
    structure: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate levels from the latest two opposite confirmed pivots.

    Current-bar pivots are excluded until the next candle. Time projections
    are mechanical references from the latest impulse duration, not forecasts.
    """
    required = {"high", "low", "close"}
    pivot_required = {
        "swing_high", "swing_low", "swing_high_pivot_time", "swing_low_pivot_time"
    }
    if required.difference(candles.columns):
        raise ValueError(f"Missing candle columns: {sorted(required.difference(candles.columns))}")
    if pivot_required.difference(structure.columns):
        raise ValueError(f"Missing structure columns: {sorted(pivot_required.difference(structure.columns))}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing or candles.index.has_duplicates:
        raise ValueError("Candle timestamps must be unique, timezone-aware and ascending.")
    if not candles.index.equals(structure.index):
        raise ValueError("Candle and structure indexes must match exactly.")
    prices = candles[["high", "low", "close"]].astype(float)
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Prices must be finite and positive.")
    if (prices["high"] < prices[["low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (prices["low"] > prices[["high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    output = pd.DataFrame(index=candles.index)
    output["swing_direction"] = ""
    output["impulse_start_price"] = np.nan
    output["impulse_end_price"] = np.nan
    output["retracement_0_382"] = np.nan
    output["retracement_0_500"] = np.nan
    output["retracement_0_618"] = np.nan
    output["retracement_0_786"] = np.nan
    output["extension_1_272"] = np.nan
    output["extension_1_618"] = np.nan
    output["impulse_start_time"] = pd.Series(pd.NaT, index=candles.index, dtype="datetime64[ns, UTC]")
    output["impulse_end_time"] = pd.Series(pd.NaT, index=candles.index, dtype="datetime64[ns, UTC]")
    for ratio in TIME_RATIOS:
        output[f"time_{str(ratio).replace('.', '_')}"] = pd.Series(
            pd.NaT, index=candles.index, dtype="datetime64[ns, UTC]"
        )

    pivots: list[dict] = []
    median_bar_delta = candles.index.to_series().diff().dropna().median()
    if pd.isna(median_bar_delta) or median_bar_delta <= pd.Timedelta(0):
        raise ValueError("Unable to infer positive candle interval.")

    for i, timestamp in enumerate(candles.index):
        # The active impulse uses only pivots confirmed before the current bar.
        if len(pivots) >= 2:
            first, last = pivots[-2], pivots[-1]
            if first["kind"] != last["kind"] and last["i"] > first["i"]:
                start_price, end_price = first["price"], last["price"]
                distance = abs(end_price - start_price)
                if distance > 0:
                    if first["kind"] == "L" and last["kind"] == "H":
                        direction = "UP"
                        levels = {ratio: end_price - distance * ratio for ratio in PRICE_RATIOS}
                        extensions = {ratio: start_price + distance * ratio for ratio in EXTENSION_RATIOS}
                    elif first["kind"] == "H" and last["kind"] == "L":
                        direction = "DOWN"
                        levels = {ratio: end_price + distance * ratio for ratio in PRICE_RATIOS}
                        extensions = {ratio: start_price - distance * ratio for ratio in EXTENSION_RATIOS}
                    else:
                        direction = ""
                        levels = {}
                        extensions = {}
                    if direction:
                        output.iloc[i, output.columns.get_loc("swing_direction")] = direction
                        output.iloc[i, output.columns.get_loc("impulse_start_price")] = start_price
                        output.iloc[i, output.columns.get_loc("impulse_end_price")] = end_price
                        output.iloc[i, output.columns.get_loc("impulse_start_time")] = first["time"]
                        output.iloc[i, output.columns.get_loc("impulse_end_time")] = last["time"]
                        for ratio, value in levels.items():
                            col = f"retracement_{ratio:.3f}".replace(".", "_")
                            output.iloc[i, output.columns.get_loc(col)] = value
                        for ratio, value in extensions.items():
                            col = f"extension_{ratio:.3f}".replace(".", "_")
                            output.iloc[i, output.columns.get_loc(col)] = value
                        duration_bars = last["i"] - first["i"]
                        for ratio in TIME_RATIOS:
                            col = f"time_{str(ratio).replace('.', '_')}"
                            projection = last["time"] + median_bar_delta * duration_bars * ratio
                            output.iloc[i, output.columns.get_loc(col)] = projection

        # Pivots confirmed on this candle are available only from the next one.
        high_pivot = structure["swing_high"].iloc[i]
        if pd.notna(high_pivot) and pd.notna(structure["swing_high_pivot_time"].iloc[i]):
            pivots.append({
                "kind": "H", "i": int(candles.index.get_loc(
                    structure["swing_high_pivot_time"].iloc[i]
                )),
                "price": float(high_pivot),
                "time": pd.Timestamp(structure["swing_high_pivot_time"].iloc[i]),
            })
        low_pivot = structure["swing_low"].iloc[i]
        if pd.notna(low_pivot) and pd.notna(structure["swing_low_pivot_time"].iloc[i]):
            pivots.append({
                "kind": "L", "i": int(candles.index.get_loc(
                    structure["swing_low_pivot_time"].iloc[i]
                )),
                "price": float(low_pivot),
                "time": pd.Timestamp(structure["swing_low_pivot_time"].iloc[i]),
            })
        pivots.sort(key=lambda p: p["i"])
        pivots = pivots[-20:]

    return output
