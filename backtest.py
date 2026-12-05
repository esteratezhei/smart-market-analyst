"""Leakage-aware, long/flat backtesting primitives.

Signals are observed at a candle close and executed no earlier than the next
candle open. This module is infrastructure, not a released trading strategy.
"""
from __future__ import annotations

import math

import pandas as pd


def run_long_flat_backtest(
    candles: pd.DataFrame,
    target_exposure: pd.Series,
    *,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_position: int = 0,
    initial_signal: int | None = None,
    previous_close: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Backtest a close-generated 0/1 exposure using next-open execution.

    Returns a per-candle ledger and compact portfolio metrics. Costs are
    charged on each unit of exposure turnover. No leverage or shorting.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing:
        raise ValueError("Candle timestamps must be timezone-aware and ascending.")
    if candles.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps are not allowed.")
    if not target_exposure.index.equals(candles.index):
        raise ValueError("Target exposure index must exactly match candle index.")
    if target_exposure.isna().any():
        raise ValueError("Target exposure cannot contain missing values.")
    if not target_exposure.isin([0, 1]).all():
        raise ValueError("Only spot long/flat exposure values 0 and 1 are supported.")
    if initial_position not in (0, 1):
        raise ValueError("initial_position must be 0 or 1.")
    if initial_signal is not None and initial_signal not in (0, 1):
        raise ValueError("initial_signal must be 0 or 1 when supplied.")
    if previous_close is not None and (
        not math.isfinite(previous_close) or previous_close <= 0
    ):
        raise ValueError("previous_close must be finite and positive when supplied.")
    for name, value in (("fee_bps", fee_bps), ("slippage_bps", slippage_bps)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    if fee_bps + slippage_bps >= 10_000:
        raise ValueError("Combined fee and slippage must be below 10,000 bps.")
    prices = candles[["open", "high", "low", "close"]].astype(float)
    if not all(prices[column].map(math.isfinite).all() for column in prices.columns):
        raise ValueError("Candle prices must be finite.")
    if (prices <= 0).any().any():
        raise ValueError("Candle prices must be positive.")
    if (prices["high"] < prices[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Invalid candle high relationship.")
    if (prices["low"] > prices[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Invalid candle low relationship.")

    signal = target_exposure.astype(float)
    first_signal = (
        float(initial_position) if initial_signal is None else float(initial_signal)
    )
    position = signal.shift(1).fillna(first_signal)
    previous_position = position.shift(1).fillna(float(initial_position))
    prior_close_series = prices["close"].shift(1)
    if previous_close is not None:
        prior_close_series.iloc[0] = float(previous_close)

    gap_return = previous_position * (prices["open"] / prior_close_series - 1.0)
    if previous_close is None:
        gap_return.iloc[0] = 0.0
    intrabar_return = position * (prices["close"] / prices["open"] - 1.0)
    turnover = (position - previous_position).abs()
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    costs = turnover * cost_rate
    gross_return = (1.0 + gap_return) * (1.0 + intrabar_return) - 1.0
    net_return = gross_return - costs
    equity = (1.0 + net_return).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    ledger = pd.DataFrame(
        {
            "signal_at_close": signal,
            "position": position,
            "gap_return": gap_return,
            "intrabar_return": intrabar_return,
            "turnover": turnover,
            "cost": costs,
            "gross_return": gross_return,
            "net_return": net_return,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=candles.index,
    )

    elapsed_days = (
        candles.index[-1] - candles.index[0]
    ).total_seconds() / 86_400.0
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = (
        float(equity.iloc[-1] ** (365.25 / elapsed_days) - 1.0)
        if elapsed_days > 0 and equity.iloc[-1] > 0
        else float("nan")
    )
    position_changes = position.diff()
    position_changes.iloc[0] = position.iloc[0] - float(initial_position)
    entries = int((position_changes > 0).sum())
    exits = int((position_changes < 0).sum())
    metrics: dict[str, float | int | str] = {
        "bars": int(len(ledger)),
        "start_utc": candles.index[0].isoformat(),
        "end_utc": candles.index[-1].isoformat(),
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": float(drawdown.min()),
        "exposure_pct": float(position.mean() * 100.0),
        "entries": entries,
        "exits": exits,
        "turnover_events": float(turnover.sum()),
        "fee_bps": float(fee_bps),
        "slippage_bps": float(slippage_bps),
    }
    return ledger, metrics


def ema_trend_baseline(candles_with_indicators: pd.DataFrame) -> pd.Series:
    """Return a simple EMA50/EMA200 long/flat benchmark, not a live signal."""
    if not {"EMA50", "EMA200"}.issubset(candles_with_indicators.columns):
        raise ValueError("EMA50 and EMA200 are required for the trend baseline.")
    ready = candles_with_indicators[["EMA50", "EMA200"]].notna().all(axis=1)
    target = (
        candles_with_indicators["EMA50"] > candles_with_indicators["EMA200"]
    ).astype(float)
    return target.where(ready, 0.0).rename("target_exposure")

def structure_long_flat_baseline(structure: pd.DataFrame) -> pd.Series:
    """Convert close-confirmed BOS/CHOCH events into a causal spot long/flat baseline."""
    if "structure_event" not in structure.columns:
        raise ValueError("Structure data must contain structure_event.")
    if structure.empty or not isinstance(structure.index, pd.DatetimeIndex):
        raise ValueError("Structure must be a non-empty time-indexed DataFrame.")
    if structure.index.tz is None or not structure.index.is_monotonic_increasing:
        raise ValueError("Structure timestamps must be timezone-aware and ascending.")
    if structure.index.has_duplicates:
        raise ValueError("Duplicate structure timestamps are not allowed.")

    state = 0.0
    exposure: list[float] = []
    for event in structure["structure_event"]:
        if event in ("BOS_UP", "CHOCH_UP"):
            state = 1.0
        elif event in ("BOS_DOWN", "CHOCH_DOWN"):
            state = 0.0
        exposure.append(state)
    return pd.Series(exposure, index=structure.index, name="structure_target_exposure")
