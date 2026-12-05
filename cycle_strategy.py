"""Conservative cycle-turn long/flat research strategy.

Only confirmed CHOCH reversals change exposure. Signals are observed at close
and the shared backtester executes them at the next bar open. This is a
candidate for evaluation, not an approved/live strategy.
"""
from __future__ import annotations

import pandas as pd


def cycle_choch_long_flat(structure: pd.DataFrame) -> pd.Series:
    """Enter on confirmed CHOCH_UP and exit on confirmed CHOCH_DOWN.

    BOS continuation events are deliberately ignored. No pivot-time entry,
    anticipatory signal, shorting, or parameter fitting is used.
    """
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
        if event == "CHOCH_UP":
            state = 1.0
        elif event == "CHOCH_DOWN":
            state = 0.0
        exposure.append(state)
    return pd.Series(exposure, index=structure.index, name="cycle_choch_exposure")
