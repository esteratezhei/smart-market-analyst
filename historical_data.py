"""Strict loader for Kraken's official headerless OHLCVT archive CSV files.

The loader deliberately preserves missing intervals; it never fabricates candles.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import IO

import numpy as np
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
        raw = pd.read_csv(source, header=None)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Kraken OHLCVT archive file is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read Kraken OHLCVT CSV: {exc}") from exc

    if raw.empty:
        raise ValueError("Kraken OHLCVT archive file contains no rows.")
    if raw.shape[1] != len(ARCHIVE_COLUMNS):
        raise ValueError(
            f"Expected exactly {len(ARCHIVE_COLUMNS)} columns; found {raw.shape[1]}."
        )
    raw.columns = ARCHIVE_COLUMNS

    for column in ARCHIVE_COLUMNS:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    if raw[ARCHIVE_COLUMNS].isna().any().any():
        raise ValueError("Archive contains missing or non-numeric fields.")
    for column in ARCHIVE_COLUMNS:
        if not raw[column].map(math.isfinite).all():
            raise ValueError(f"Archive contains non-finite values in {column}.")

    timestamps = raw["timestamp"]
    if ((timestamps % 1) != 0).any():
        raise ValueError("Archive timestamps must be whole Unix seconds.")
    if ((raw["trades"] % 1) != 0).any():
        raise ValueError("Archive trade counts must be whole numbers.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Archive timestamps are not in ascending order.")
    if timestamps.duplicated().any():
        raise ValueError("Archive contains duplicate timestamps.")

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


def reconcile_archive_with_live(
    archive: pd.DataFrame,
    live: pd.DataFrame,
    *,
    min_overlap: int = 3,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    """Compare overlapping candles and prefer live rows after price validation.

    OHLC disagreements fail closed. Volume and trade-count differences are
    measured and reported, not silently treated as price corruption: Kraken's
    archive and public OHLC endpoint can revise/aggregate these fields
    differently. The live row wins for all fields inside the overlap.
    """
    required = ["open", "high", "low", "close", "volume", "trades"]
    price_columns = ["open", "high", "low", "close"]
    for label, frame in (("archive", archive), ("live", live)):
        if frame.empty:
            raise ValueError(f"{label} dataset is empty.")
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{label} dataset is missing columns: {missing}")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{label} timestamps must be timezone-aware.")
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError(f"{label} timestamps must be unique and ascending.")
        for column in required:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"{label} contains invalid values in {column}.")

    common = archive.index.intersection(live.index)
    if len(common) < min_overlap:
        raise ValueError(
            f"Insufficient archive/API overlap: {len(common)} candles; "
            f"at least {min_overlap} required."
        )

    left = archive.loc[common, required].astype(float)
    right = live.loc[common, required].astype(float)
    price_mismatches: list[str] = []
    max_price_error = 0.0
    for column in price_columns:
        a = left[column].to_numpy()
        b = right[column].to_numpy()
        bad = ~np.isclose(a, b, rtol=rtol, atol=atol)
        if bad.any():
            first = common[int(bad.argmax())]
            price_mismatches.append(f"{column} at {first.isoformat()}")
        if len(a):
            max_price_error = max(max_price_error, float(np.abs(a - b).max()))

    volume_bad = ~np.isclose(
        left["volume"].to_numpy(), right["volume"].to_numpy(),
        rtol=rtol, atol=atol,
    )
    trade_bad = left["trades"].to_numpy() != right["trades"].to_numpy()
    volume_relative_errors = (
        np.abs(left["volume"].to_numpy() - right["volume"].to_numpy())
        / np.maximum(np.abs(left["volume"].to_numpy()), 1e-12)
    )
    if price_mismatches:
        raise ValueError(
            "Archive/API OHLC overlap mismatch: " + "; ".join(price_mismatches[:5])
        )

    combined = pd.concat([archive[required], live[required]]).sort_index()
    combined = combined.loc[~combined.index.duplicated(keep="last")]
    diagnostics: dict[str, int | float | str] = {
        "archive_rows": len(archive),
        "live_rows": len(live),
        "overlap_rows": len(common),
        "merged_rows": len(combined),
        "max_absolute_overlap_error": max_price_error,
        "max_volume_relative_error_pct": (
            float(volume_relative_errors.max() * 100.0)
            if len(volume_relative_errors) else 0.0
        ),
        "volume_mismatch_rows": int(volume_bad.sum()),
        "trade_count_mismatch_rows": int(trade_bad.sum()),
        "archive_last_utc": archive.index[-1].isoformat(),
        "live_first_utc": live.index[0].isoformat(),
        "live_last_utc": live.index[-1].isoformat(),
    }
    return combined, diagnostics


def load_kraken_history_csv(source: str | Path | IO[str] | IO[bytes]) -> pd.DataFrame:
    """Load the normalized, headered CSV committed by the bootstrap workflow."""
    try:
        frame = pd.read_csv(source, index_col=0)
    except Exception as exc:
        raise ValueError(f"Unable to read normalized Kraken history CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("Normalized Kraken history file is empty.")
    if list(frame.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            f"Expected normalized columns {OUTPUT_COLUMNS}; found {list(frame.columns)}."
        )
    index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    if index.isna().any():
        raise ValueError("Normalized history contains invalid timestamps.")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Normalized history timestamps must be unique and ascending.")
    for column in OUTPUT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[OUTPUT_COLUMNS].isna().any().any():
        raise ValueError("Normalized history contains missing or non-numeric fields.")
    for column in OUTPUT_COLUMNS:
        if not frame[column].map(math.isfinite).all():
            raise ValueError(f"Normalized history contains non-finite values in {column}.")
    prices = frame[["open", "high", "low", "close"]]
    if (prices <= 0).any().any():
        raise ValueError("Normalized history contains non-positive prices.")
    if (frame["volume"] < 0).any() or (frame["trades"] < 0).any():
        raise ValueError("Normalized history contains negative volume or trades.")
    if (frame["high"] < prices[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Normalized history contains invalid candle highs.")
    if (frame["low"] > prices[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Normalized history contains invalid candle lows.")
    frame.index = pd.DatetimeIndex(index, name="time")
    return frame[OUTPUT_COLUMNS]
