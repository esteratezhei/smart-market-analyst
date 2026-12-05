"""Latest macro context from public FRED graph CSV; descriptive, not point-in-time backtest data."""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import math

import pandas as pd


FRED_CSV_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=FEDFUNDS,CPIAUCSL,UNRATE,DGS2,DTWEXBGS&cosd=2023-01-01"
)

SERIES = {
    "FEDFUNDS": {"label": "نرخ مؤثر وجوه فدرال", "unit": "%", "max_age_days": 75},
    "CPIAUCSL": {"label": "شاخص قیمت مصرف‌کننده آمریکا", "unit": "index", "max_age_days": 75},
    "UNRATE": {"label": "نرخ بیکاری آمریکا", "unit": "%", "max_age_days": 75},
    "DGS2": {"label": "بازده اوراق دوساله آمریکا", "unit": "%", "max_age_days": 10},
    "DTWEXBGS": {"label": "شاخص گسترده دلار", "unit": "index", "max_age_days": 10},
}


def parse_fred_macro_csv(
    csv_text: str,
    *,
    now: datetime | None = None,
) -> dict[str, dict[str, object]]:
    """Parse latest available observations and expose explicit staleness.

    FRED observations may be revised; these values are current context only,
    not vintage-safe inputs for historical model validation.
    """
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("FRED CSV payload is empty.")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    now_utc = pd.Timestamp(now).tz_convert("UTC")
    try:
        frame = pd.read_csv(StringIO(csv_text), na_values=[".", ""])
    except Exception as exc:
        raise ValueError("FRED CSV could not be parsed.") from exc
    date_col = "observation_date" if "observation_date" in frame.columns else "DATE"
    if date_col not in frame.columns:
        raise ValueError("FRED CSV is missing observation_date.")
    dates = pd.to_datetime(frame[date_col], errors="coerce", utc=True)
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("FRED observation dates must be valid, unique and ascending.")

    result: dict[str, dict[str, object]] = {}
    for series_id, config in SERIES.items():
        if series_id not in frame.columns:
            result[series_id] = {
                **config, "value": None, "observation_date": None,
                "status": "unavailable", "age_days": None,
            }
            continue
        values = pd.to_numeric(frame[series_id], errors="coerce")
        valid = values.notna() & values.map(lambda v: math.isfinite(float(v)) if pd.notna(v) else False)
        if not valid.any():
            result[series_id] = {
                **config, "value": None, "observation_date": None,
                "status": "unavailable", "age_days": None,
            }
            continue
        idx = int(valid[valid].index[-1])
        observation_date = dates.iloc[idx]
        age_days = max(0.0, (now_utc - observation_date).total_seconds() / 86400)
        value = float(values.iloc[idx])
        status = "fresh" if age_days <= config["max_age_days"] else "stale"
        result[series_id] = {
            **config,
            "value": value,
            "observation_date": observation_date.isoformat(),
            "age_days": round(age_days, 1),
            "status": status,
        }

    cpi = pd.to_numeric(frame["CPIAUCSL"], errors="coerce") if "CPIAUCSL" in frame else None
    if cpi is not None:
        valid_cpi = cpi.dropna()
        inflation = None
        inflation_date = None
        if len(valid_cpi) >= 2:
            latest_idx = int(valid_cpi.index[-1])
            latest_date = dates.iloc[latest_idx]
            year_ago_date = latest_date - pd.DateOffset(months=12)
            year_ago_indices = [
                int(idx) for idx in valid_cpi.index
                if dates.iloc[int(idx)].year == year_ago_date.year
                and dates.iloc[int(idx)].month == year_ago_date.month
            ]
            if year_ago_indices:
                latest = float(valid_cpi.iloc[-1])
                year_ago = float(values.iloc[year_ago_indices[-1]])
                if year_ago > 0:
                    inflation = (latest / year_ago - 1) * 100
                    inflation_date = latest_date.isoformat()
        result["CPI_YOY"] = {
            "label": "تورم CPI دوازده‌ماهه محاسبه‌شده",
            "unit": "%",
            "value": None if inflation is None else round(inflation, 3),
            "observation_date": inflation_date,
            "status": result["CPIAUCSL"]["status"] if inflation is not None else "insufficient",
            "age_days": result["CPIAUCSL"]["age_days"] if inflation is not None else None,
            "method": "CPIAUCSL latest index / index 12 monthly observations earlier - 1",
        }
    else:
        result["CPI_YOY"] = {
            "label": "تورم CPI دوازده‌ماهه محاسبه‌شده", "unit": "%",
            "value": None, "observation_date": None, "status": "unavailable",
            "age_days": None,
        }
    return result
