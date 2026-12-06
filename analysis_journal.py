"""Portable, user-controlled CSV journal for on-demand analysis snapshots.

This is deliberately not presented as durable server storage or a validated
forecast ledger. Forecast fields remain empty while the release is WAIT-only.
"""
from __future__ import annotations

from io import BytesIO
import math
from typing import Any

import pandas as pd

JOURNAL_COLUMNS = [
    "schema_version", "record_id", "recorded_at_utc", "symbol", "timeframe",
    "source", "last_candle_at_utc", "reference_price",
    "selected_regime", "regime_4h", "regime_1d", "regime_1w",
    "rsi14", "ema20", "ema50", "ema100", "ema200", "sma200",
    "relative_volume", "structure_event", "last_turn_type",
    "last_turn_pivot_time_utc", "last_turn_pivot_price",
    "overall_action", "tactical_action", "cycle_action",
    "tactical_blockers", "cycle_blockers", "forecast_status",
    "forecast_direction", "target_low", "target_high",
    "target_time_start_utc", "target_time_end_utc", "invalidation_price",
    "model_version",
]
SCHEMA_VERSION = "1"


def empty_journal() -> pd.DataFrame:
    """Return an empty journal with the current stable schema."""
    return pd.DataFrame(columns=JOURNAL_COLUMNS)


def load_journal_csv(content: bytes | str) -> pd.DataFrame:
    """Load and validate a previously exported journal CSV."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    if not isinstance(content, bytes) or not content:
        raise ValueError("فایل دفتر تحلیل خالی یا نامعتبر است.")
    try:
        frame = pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"خواندن فایل دفتر تحلیل ناموفق بود: {exc}") from exc
    missing = set(JOURNAL_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"ستون‌های لازم در فایل وجود ندارند: {sorted(missing)}")
    frame = frame[JOURNAL_COLUMNS].copy()
    if not frame.empty:
        if not frame["schema_version"].eq(SCHEMA_VERSION).all():
            raise ValueError("نسخه ساختار فایل دفتر تحلیل پشتیبانی نمی‌شود.")
        if frame["record_id"].eq("").any():
            raise ValueError("شناسه رکورد در فایل خالی است.")
        if frame["record_id"].duplicated().any():
            raise ValueError("شناسه تکراری در فایل دفتر تحلیل وجود دارد.")
    return frame


def append_analysis_record(
    journal: pd.DataFrame, record: dict[str, Any]
) -> pd.DataFrame:
    """Append one immutable snapshot; reject malformed and duplicate records."""
    if not isinstance(journal, pd.DataFrame):
        raise ValueError("دفتر تحلیل باید DataFrame باشد.")
    missing = set(JOURNAL_COLUMNS).difference(journal.columns)
    if missing:
        raise ValueError(f"ستون‌های دفتر تحلیل ناقص‌اند: {sorted(missing)}")
    missing_record = set(JOURNAL_COLUMNS).difference(record)
    if missing_record:
        raise ValueError(f"رکورد جدید ناقص است: {sorted(missing_record)}")
    row = {key: record.get(key) for key in JOURNAL_COLUMNS}
    row["schema_version"] = str(row["schema_version"])
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("نسخه ساختار رکورد پشتیبانی نمی‌شود.")
    for key in ("record_id", "recorded_at_utc", "symbol", "timeframe"):
        if row[key] is None or str(row[key]).strip() == "":
            raise ValueError(f"فیلد الزامی {key} خالی است.")
    if str(row["record_id"]) in set(journal["record_id"].astype(str)):
        return journal[JOURNAL_COLUMNS].copy()
    try:
        timestamp = pd.Timestamp(row["recorded_at_utc"])
        candle_time = pd.Timestamp(row["last_candle_at_utc"])
        if timestamp.tzinfo is None or candle_time.tzinfo is None:
            raise ValueError
        price = float(row["reference_price"])
    except Exception as exc:
        raise ValueError("زمان‌ها باید timezone-aware و قیمت مبنا عددی باشد.") from exc
    if not math.isfinite(price) or price <= 0:
        raise ValueError("قیمت مبنا باید مثبت و محدود باشد.")
    row["recorded_at_utc"] = timestamp.tz_convert("UTC").isoformat()
    row["last_candle_at_utc"] = candle_time.tz_convert("UTC").isoformat()
    combined = pd.concat(
        [journal[JOURNAL_COLUMNS], pd.DataFrame([row], columns=JOURNAL_COLUMNS)],
        ignore_index=True,
    )
    return combined


def serialize_journal_csv(journal: pd.DataFrame) -> bytes:
    """Serialize a validated journal for user download and backup."""
    if not isinstance(journal, pd.DataFrame):
        raise ValueError("دفتر تحلیل باید DataFrame باشد.")
    missing = set(JOURNAL_COLUMNS).difference(journal.columns)
    if missing:
        raise ValueError(f"ستون‌های دفتر تحلیل ناقص‌اند: {sorted(missing)}")
    return journal[JOURNAL_COLUMNS].to_csv(index=False).encode("utf-8-sig")
