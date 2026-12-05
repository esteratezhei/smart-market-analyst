"""Conservative market-regime description from independent structure and trend evidence."""
from __future__ import annotations

import math

import pandas as pd


def classify_market_regime(
    indicators: pd.DataFrame,
    structure: pd.DataFrame,
    *,
    slope_lookback: int = 20,
) -> dict[str, object]:
    """Classify aligned trend or mixed/transition context; never emits a trade.

    A directional label requires structure direction, EMA50/EMA200 alignment,
    and EMA50 slope to agree. All other combinations remain mixed.
    """
    required_indicators = {"close", "EMA50", "EMA200"}
    missing_indicators = required_indicators.difference(indicators.columns)
    if missing_indicators:
        raise ValueError(f"Missing indicator columns: {sorted(missing_indicators)}")
    if "trend_state" not in structure.columns:
        raise ValueError("Structure data must contain trend_state.")
    if not indicators.index.equals(structure.index):
        raise ValueError("Indicator and structure indexes must match exactly.")
    if len(indicators) <= slope_lookback:
        raise ValueError("Insufficient rows for the requested EMA slope lookback.")
    if slope_lookback < 1:
        raise ValueError("slope_lookback must be positive.")

    latest = indicators.iloc[-1]
    prior = indicators.iloc[-1 - slope_lookback]
    values = [latest["close"], latest["EMA50"], latest["EMA200"], prior["EMA50"]]
    if any(pd.isna(value) or not math.isfinite(float(value)) for value in values):
        return {
            "regime": "داده ناکافی",
            "direction": 0,
            "reasons": ["مقادیر لازم برای تشخیص هم‌زمان ساختار و روند کامل نیست."],
            "structure_state": int(structure["trend_state"].iloc[-1]),
            "ema_alignment": "نامشخص",
            "ema50_slope": "نامشخص",
        }

    structure_state = int(structure["trend_state"].iloc[-1])
    ema_alignment = (
        "صعودی" if latest["EMA50"] > latest["EMA200"]
        else "نزولی" if latest["EMA50"] < latest["EMA200"]
        else "خنثی"
    )
    slope = (
        "صعودی" if latest["EMA50"] > prior["EMA50"]
        else "نزولی" if latest["EMA50"] < prior["EMA50"]
        else "خنثی"
    )

    if structure_state == 1 and ema_alignment == "صعودی" and slope == "صعودی":
        regime, direction = "روند صعودی هم‌راستا", 1
        reasons = ["شکست ساختار صعودی", "EMA50 بالاتر از EMA200", "شیب EMA50 مثبت"]
    elif structure_state == -1 and ema_alignment == "نزولی" and slope == "نزولی":
        regime, direction = "روند نزولی هم‌راستا", -1
        reasons = ["شکست ساختار نزولی", "EMA50 پایین‌تر از EMA200", "شیب EMA50 منفی"]
    else:
        regime, direction = "گذار یا شواهد مختلط", 0
        reasons = [
            "ساختار بازار، جایگاه میانگین‌ها و شیب روند هم‌جهت نیستند؛ "
            "از تحمیل جهت بازار خودداری می‌شود."
        ]

    return {
        "regime": regime,
        "direction": direction,
        "reasons": reasons,
        "structure_state": structure_state,
        "ema_alignment": ema_alignment,
        "ema50_slope": slope,
    }
