"""Causal detection-latency diagnostics for confirmed structural turns."""
from __future__ import annotations

import math
import pandas as pd


def summarize_detection_latency(predictions: pd.DataFrame) -> dict[str, object]:
    """Summarize elapsed time from a candidate pivot to its causal confirmation.

    This measures how late a structural alert becomes observable after its own
    pivot timestamp. It is not a forecast metric and does not imply tradability.
    """
    required = {"turn_type", "pivot_time", "reversal_confirmed_at"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing latency columns: {sorted(missing)}")
    valid_types = {"potential_bottom", "potential_top"}
    if not set(predictions["turn_type"]).issubset(valid_types):
        raise ValueError("Predictions contain an unknown turn_type.")

    frame = predictions.copy()
    for column in ("pivot_time", "reversal_confirmed_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"{column} cannot contain missing timestamps.")
    latency = (
        frame["reversal_confirmed_at"] - frame["pivot_time"]
    ).dt.total_seconds() / 86400.0
    if not latency.map(math.isfinite).all() or (latency < 0).any():
        raise ValueError("Detection confirmation cannot precede its pivot.")

    frame["detection_latency_days"] = latency
    summary: dict[str, object] = {
        "definition": "reversal confirmation timestamp minus candidate pivot timestamp",
        "interpretation": (
            "Elapsed delay before the structural event is observable; not the "
            "error versus the true market turning point and not a forecast probability."
        ),
        "overall": _distribution(latency),
        "by_turn_type": {},
    }
    by_type = {}
    for kind in ("potential_bottom", "potential_top"):
        values = frame.loc[
            frame["turn_type"] == kind, "detection_latency_days"
        ]
        by_type[kind] = _distribution(values)
    summary["by_turn_type"] = by_type
    return summary


def _distribution(values: pd.Series) -> dict[str, int | float | None]:
    clean = pd.to_numeric(values, errors="raise").dropna()
    if clean.empty:
        return {
            "events": 0, "median_days": None, "q25_days": None,
            "q75_days": None, "max_days": None,
        }
    return {
        "events": int(len(clean)),
        "median_days": float(clean.median()),
        "q25_days": float(clean.quantile(0.25)),
        "q75_days": float(clean.quantile(0.75)),
        "max_days": float(clean.max()),
    }
