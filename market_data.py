"""Testable market-data primitives for Smart Market Analyst v4.

No network calls or UI dependencies live in this module.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume", "trades"]


def parse_kraken_ohlc_payload(payload: dict[str, Any]) -> pd.DataFrame:
    errors = payload.get("error") or []
    if errors:
        raise RuntimeError("; ".join(errors))
    result = payload.get("result") or {}
    pair_keys = [key for key in result if key != "last"]
    if not pair_keys:
        raise RuntimeError("Kraken response contains no pair data.")
    rows = result[pair_keys[0]]
    if not isinstance(rows, list) or len(rows) < 3:
        raise RuntimeError("Too few OHLC rows returned.")

    columns = ["timestamp", "open", "high", "low", "close", "vwap", "volume", "trades"]
    df = pd.DataFrame(rows, columns=columns)
    df["time"] = pd.to_datetime(df["timestamp"], unit="s", utc=True, errors="coerce")
    if df["time"].isna().any():
        raise RuntimeError("Kraken response contains an invalid candle timestamp.")
    for col in OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("time").sort_index()
    # Kraken's last row is the currently-forming candle.
    return df.iloc[:-1][OHLCV_COLUMNS]


def aggregate_complete_utc_weeks(
    daily: pd.DataFrame, now: pd.Timestamp | None = None
) -> pd.DataFrame:
    if daily.empty:
        return daily.copy()
    now = now or pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")

    week_start = daily.index.normalize() - pd.to_timedelta(daily.index.day_of_week, unit="D")
    complete_starts = []
    for start, group in daily.groupby(week_start, sort=True):
        expected_days = pd.date_range(start, periods=7, freq="D", tz="UTC")
        actual_days = group.index.normalize()
        if len(group) == 7 and actual_days.equals(expected_days):
            complete_starts.append(start)
    weekly = daily.groupby(week_start).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        trades=("trades", "sum"),
    )
    weekly = weekly.loc[weekly.index.isin(complete_starts)]
    return weekly.loc[(weekly.index + pd.Timedelta(days=7)) <= now]


def validate_ohlcv(
    df: pd.DataFrame,
    interval_minutes: int,
    now: pd.Timestamp | None = None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if interval_minutes <= 0:
        return ["Candle interval must be positive."], warnings
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        return ["Candle timestamps must be timezone-aware datetime values."], warnings
    if df.empty:
        return ["No closed candles received."], warnings

    required = ["open", "high", "low", "close", "volume"]
    if not df.index.is_monotonic_increasing:
        errors.append("Candle timestamps are not ordered.")
    if df.index.has_duplicates:
        errors.append("Duplicate candle timestamps detected.")
    if df[required].isna().any().any():
        errors.append("Missing or non-numeric OHLCV values detected.")
    values = df[required].to_numpy(dtype=float)
    if not all(math.isfinite(float(value)) for value in values.ravel()):
        errors.append("Non-finite OHLCV values detected.")

    if not errors:
        prices = df[["open", "high", "low", "close"]]
        if (prices <= 0).any().any():
            errors.append("Zero or negative price detected.")
        if (df["volume"] < 0).any():
            errors.append("Negative volume detected.")
        if (df["high"] < df[["open", "low", "close"]].max(axis=1)).any():
            errors.append("Invalid candle high relationship.")
        if (df["low"] > df[["open", "high", "close"]].min(axis=1)).any():
            errors.append("Invalid candle low relationship.")

    if len(df) < 210:
        warnings.append(
            f"Only {len(df)} candles available; 200-period long-term averages may be incomplete."
        )
    if len(df) > 1:
        expected = pd.Timedelta(minutes=interval_minutes)
        gaps = df.index.to_series().diff().dropna()
        if (gaps > expected * 2.5).any():
            warnings.append("Unexpectedly large gap in candle timestamps.")

    now = now or pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    last_close_time = df.index[-1] + pd.Timedelta(minutes=interval_minutes)
    age = now - last_close_time
    if age < -pd.Timedelta(minutes=interval_minutes):
        errors.append("Latest candle timestamp is unexpectedly in the future.")
    if age > pd.Timedelta(minutes=interval_minutes * 2.5):
        errors.append(f"Latest closed candle is stale (age: {age}); analysis is blocked.")
    return errors, warnings


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    for period in (20, 50, 100, 200):
        out[f"EMA{period}"] = close.ewm(span=period, adjust=False).mean()
    out["SMA200"] = close.rolling(200, min_periods=200).mean()

    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)
    out["RSI14"] = rsi

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()

    previous = close.shift(1)
    true_range = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - previous).abs(),
            (out["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["Volume_SMA20"] = out["volume"].rolling(20).mean()
    out["Relative_Volume"] = out["volume"] / out["Volume_SMA20"].replace(0, float("nan"))
    return out
