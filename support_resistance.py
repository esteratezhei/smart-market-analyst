"""Causal support/resistance zones built from already-confirmed swing pivots."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def calculate_support_resistance(
    candles: pd.DataFrame,
    structure: pd.DataFrame,
    *,
    atr_period: int = 14,
    tolerance_atr: float = 0.5,
    max_age_bars: int = 500,
    minimum_touches: int = 2,
) -> pd.DataFrame:
    """Return nearest pivot-cluster support/resistance known before each close.

    The current candle's newly confirmed pivots are deliberately excluded.
    Clusters use a fixed anchor tolerance to avoid transitive chaining.
    """
    required = {"high", "low", "close"}
    if required.difference(candles.columns):
        raise ValueError(f"Missing candle columns: {sorted(required.difference(candles.columns))}")
    pivot_required = {
        "swing_high", "swing_low", "swing_high_pivot_time", "swing_low_pivot_time"
    }
    if pivot_required.difference(structure.columns):
        raise ValueError(f"Missing structure columns: {sorted(pivot_required.difference(structure.columns))}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing or candles.index.has_duplicates:
        raise ValueError("Candle timestamps must be unique, timezone-aware and ascending.")
    if not candles.index.equals(structure.index):
        raise ValueError("Candle and structure indexes must match exactly.")
    if atr_period < 2 or tolerance_atr <= 0 or max_age_bars < 1 or minimum_touches < 1:
        raise ValueError("Invalid support/resistance parameters.")

    x = candles[["high", "low", "close"]].astype(float)
    if not np.isfinite(x.to_numpy()).all() or (x <= 0).any().any():
        raise ValueError("Prices must be finite and positive.")
    high, low, close = (x[col].to_numpy() for col in ("high", "low", "close"))
    prev_close = np.r_[np.nan, close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = pd.Series(tr, index=x.index).rolling(atr_period, min_periods=atr_period).mean().to_numpy()

    pivots: list[dict] = []
    output = pd.DataFrame(index=x.index)
    for col in (
        "support", "support_lower", "support_upper", "support_touches",
        "support_distance_atr", "resistance", "resistance_lower",
        "resistance_upper", "resistance_touches", "resistance_distance_atr",
    ):
        output[col] = np.nan
    output["support_last_pivot_time"] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    output["resistance_last_pivot_time"] = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")

    for i, timestamp in enumerate(x.index):
        # Only pivots whose confirmation candle is strictly before i are known.
        cutoff = i - 1
        pivots = [p for p in pivots if cutoff - p["confirmed_i"] <= max_age_bars]
        current_atr = atr[i]
        if np.isfinite(current_atr) and current_atr > 0 and pivots:
            tolerance = tolerance_atr * current_atr
            ordered = sorted(pivots, key=lambda p: p["price"])
            clusters: list[list[dict]] = []
            for pivot in ordered:
                if not clusters or pivot["price"] - clusters[-1][0]["price"] > tolerance:
                    clusters.append([pivot])
                else:
                    clusters[-1].append(pivot)

            levels = []
            for cluster in clusters:
                if len(cluster) < minimum_touches:
                    continue
                prices = [p["price"] for p in cluster]
                center = float(np.median(prices))
                levels.append({
                    "center": center,
                    "lower": min(prices) - tolerance / 2,
                    "upper": max(prices) + tolerance / 2,
                    "touches": len(cluster),
                    "last_time": max(p["pivot_time"] for p in cluster),
                })
            supports = [z for z in levels if z["center"] <= close[i]]
            resistances = [z for z in levels if z["center"] >= close[i]]
            if supports:
                z = max(supports, key=lambda item: item["center"])
                output.iloc[i, output.columns.get_loc("support")] = z["center"]
                output.iloc[i, output.columns.get_loc("support_lower")] = z["lower"]
                output.iloc[i, output.columns.get_loc("support_upper")] = z["upper"]
                output.iloc[i, output.columns.get_loc("support_touches")] = z["touches"]
                output.iloc[i, output.columns.get_loc("support_distance_atr")] = (
                    close[i] - z["center"]
                ) / current_atr
                output.iloc[i, output.columns.get_loc("support_last_pivot_time")] = z["last_time"]
            if resistances:
                z = min(resistances, key=lambda item: item["center"])
                output.iloc[i, output.columns.get_loc("resistance")] = z["center"]
                output.iloc[i, output.columns.get_loc("resistance_lower")] = z["lower"]
                output.iloc[i, output.columns.get_loc("resistance_upper")] = z["upper"]
                output.iloc[i, output.columns.get_loc("resistance_touches")] = z["touches"]
                output.iloc[i, output.columns.get_loc("resistance_distance_atr")] = (
                    z["center"] - close[i]
                ) / current_atr
                output.iloc[i, output.columns.get_loc("resistance_last_pivot_time")] = z["last_time"]

        # Newly confirmed pivots become eligible from the next candle only.
        high_pivot = structure["swing_high"].iloc[i]
        if pd.notna(high_pivot):
            pivots.append({
                "price": float(high_pivot),
                "pivot_time": pd.Timestamp(structure["swing_high_pivot_time"].iloc[i]),
                "confirmed_i": i,
            })
        low_pivot = structure["swing_low"].iloc[i]
        if pd.notna(low_pivot):
            pivots.append({
                "price": float(low_pivot),
                "pivot_time": pd.Timestamp(structure["swing_low_pivot_time"].iloc[i]),
                "confirmed_i": i,
            })

    return output
