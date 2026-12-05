"""Confirmed structural reversal events; these are not guaranteed cycle extrema."""
from __future__ import annotations

import pandas as pd


def detect_structural_turns(structure: pd.DataFrame) -> pd.DataFrame:
    """Extract CHOCH events and attach the latest causally confirmed swing pivot.

    CHOCH_UP is a potential bottom-reversal confirmation; CHOCH_DOWN is a
    potential top-reversal confirmation. The pivot and its confirmation time
    are retained separately from the later reversal-confirmation time.
    """
    required = {
        "structure_event",
        "swing_high",
        "swing_low",
        "swing_high_pivot_time",
        "swing_low_pivot_time",
    }
    missing = required.difference(structure.columns)
    if missing:
        raise ValueError(f"Missing structure columns: {sorted(missing)}")
    if structure.empty or not isinstance(structure.index, pd.DatetimeIndex):
        raise ValueError("Structure must be a non-empty time-indexed DataFrame.")
    if structure.index.tz is None or not structure.index.is_monotonic_increasing:
        raise ValueError("Structure timestamps must be timezone-aware and ascending.")
    if structure.index.has_duplicates:
        raise ValueError("Structure timestamps must be unique.")

    rows: list[dict[str, object]] = []
    for event_time, row in structure.iterrows():
        event = row["structure_event"]
        if event not in ("CHOCH_UP", "CHOCH_DOWN"):
            continue

        pivot_column = "swing_low" if event == "CHOCH_UP" else "swing_high"
        pivot_time_column = (
            "swing_low_pivot_time" if event == "CHOCH_UP"
            else "swing_high_pivot_time"
        )
        candidates = structure.loc[:event_time].dropna(subset=[pivot_column])
        if candidates.empty:
            continue
        pivot_confirmation_time = candidates.index[-1]
        pivot = candidates.iloc[-1]
        pivot_time = pivot[pivot_time_column]
        if pd.isna(pivot_time):
            continue

        rows.append(
            {
                "event": event,
                "turn_type": "potential_bottom" if event == "CHOCH_UP" else "potential_top",
                "pivot_price": float(pivot[pivot_column]),
                "pivot_time": pd.Timestamp(pivot_time),
                "pivot_confirmed_at": pivot_confirmation_time,
                "reversal_confirmed_at": event_time,
                "bars_from_pivot_confirmation": int(
                    structure.index.get_loc(event_time)
                    - structure.index.get_loc(pivot_confirmation_time)
                ),
            }
        )

    columns = [
        "event", "turn_type", "pivot_price", "pivot_time",
        "pivot_confirmed_at", "reversal_confirmed_at",
        "bars_from_pivot_confirmation",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).set_index("reversal_confirmed_at")


def summarize_turn_intervals(
    turns: pd.DataFrame,
    turn_type: str,
    *,
    minimum_intervals: int = 4,
) -> dict[str, int | float | bool | str]:
    """Summarize historical pivot spacing; never extrapolate a forecast date."""
    if turn_type not in ("potential_bottom", "potential_top"):
        raise ValueError("turn_type must be potential_bottom or potential_top.")
    if "turn_type" not in turns.columns or "pivot_time" not in turns.columns:
        raise ValueError("Turning-point data must contain turn_type and pivot_time.")
    if minimum_intervals < 1:
        raise ValueError("minimum_intervals must be positive.")

    selected = turns.loc[turns["turn_type"] == turn_type].copy()
    if selected.empty:
        return {
            "sufficient": False,
            "interval_count": 0,
            "median_days": float("nan"),
            "q25_days": float("nan"),
            "q75_days": float("nan"),
            "message": "هنوز رویداد کافی ثبت نشده است.",
        }

    times = pd.to_datetime(selected["pivot_time"], utc=True).dropna().sort_values()
    intervals = times.diff().dropna().dt.total_seconds() / 86_400.0
    count = int(len(intervals))
    if count < minimum_intervals:
        return {
            "sufficient": False,
            "interval_count": count,
            "median_days": float("nan"),
            "q25_days": float("nan"),
            "q75_days": float("nan"),
            "message": "تعداد چرخه‌های تاریخی برای برآورد بازه زمانی کافی نیست.",
        }

    return {
        "sufficient": True,
        "interval_count": count,
        "median_days": float(intervals.median()),
        "q25_days": float(intervals.quantile(0.25)),
        "q75_days": float(intervals.quantile(0.75)),
        "message": "فقط توصیف فاصله‌های تاریخی؛ نه پیش‌بینی تاریخ کف یا سقف بعدی.",
    }
