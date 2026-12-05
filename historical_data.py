"""Strict loader for Kraken's official headerless OHLCVT archive CSV files.

The loader deliberately preserves missing intervals; it never fabricates candles.
"""
from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import IO

import pandas as pd

ARCHIVE_COLUMNS = [
    "timestamp", "open", "high", "low", "close", "volume", "trades"
]
OUTPUT_COLUMNS = ["open", "high", "low", "close", "volume", "trades"]


def load_kraken_ohlcvt_csv(
    source: str | Path | IO[str] | IO[bytes],
) -> pd.DataFrame:
    """Load one Kraken OHLCVT CSV into a UTC-indexed, validated DataFrame.

    Kraken's documented archive format has no header row and contains:
    timestamp, open, high, low, close, volume, trades.
    """
    try:
        if isinstance(source, (str, Path)):
            raw = pd.read_csv(
                source, header=None, names=ARCHIVE_COLUMNS, usecols=range(7)
            )
        elif isinstance(source, BytesIO):
            raw = pd.read_csv(
                source, header=None, names=ARCHIVE_COLUMNS, usecols=range(7)
            )
        else:
            raw = pd.read_csv(
                source, header=None, names=ARCHIVE_COLUMNS, usecols=range(7)
            )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Kraken OHLCVT archive file is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read Kraken OHLCVT CSV: {exc}") from exc

    if raw.empty:
        raise ValueError("Kraken OHLCVT archive file contains no rows.")

    for column in ARCHIVE_COLUMNS:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    if raw[ARCHIVE_COLUMNS].isna().any().any():
        raise ValueError("Archive contains missing or non-numeric fields.")

    timestamps = raw["timestamp"]
    if ((timestamps % 1) != 0).any():
        raise ValueError("Archive timestamps must be whole Unix seconds.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Archive timestamps are not in ascending order.")
    if timestamps.duplicated().any():
        raise ValueError("Archive contains duplicate timestamps.")

    for column in OUTPUT_COLUMNS:
        values = raw[column].to_numpy(dtype=float)
        if not pd.Series(values).map(lambda value: pd.notna(value) and abs(value) != float("inf")).all():
            raise ValueError(f"Archive contains non-finite values in {column}.")

    prices = raw[["open", "high", "low", "close"]]
    if (prices <= 0).any().any():
        raise ValueError("Archive contains zero or negative prices.")
    if (raw["volume"] < 0).any() or (raw["trades"] < 0).any():
        raise ValueError("Archive contains negative volume or trade counts.")
    if ((raw["high"] < prices[["open", "low", "close"]].max(axis=1))).any():
        raise ValueError("Archive contains an invalid candle high.")
    if ((raw["low"] > prices[["open", "high", "close"]].min(axis=1))).any():
        raise ValueError("Archive contains an invalid candle low.")

    index = pd.to_datetime(timestamps, unit="s", utc=True, errors="coerce")
    if index.isna().any():
        raise ValueError("Archive contains an invalid Unix timestamp.")

    result = raw[OUTPUT_COLUMNS].copy()
    result.index = pd.DatetimeIndex(index, name="time")
    # Intentionally do not resample or fill missing intervals.
    return result
