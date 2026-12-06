"""Evaluate causal BTC CHOCH turns against fixed retrospective daily labels.

This is an event-detection diagnostic, not a live signal or optimized strategy.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cycle_events import detect_structural_turns
from cycle_latency import summarize_detection_latency
from cycle_validation import (
    evaluate_turn_predictions, label_directional_change_turns, label_major_turns,
    block_bootstrap_turn_metrics,
)
from historical_data import load_kraken_history_csv
from market_structure import detect_market_structure

# Predeclared reference definition; do not tune these on the final evaluation.
LABEL_CONFIG = {
    "left_window_days": 45,
    "right_window_days": 45,
    "forward_horizon_days": 180,
    "minimum_reversal_pct": 0.25,
    "minimum_separation_days": 120,
}
STRUCTURE_CONFIG = {"left_bars": 7, "right_bars": 7}
MAXIMUM_TIME_ERROR_DAYS = 45


def filter_predictions_known_by(
    predictions: pd.DataFrame, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Keep only pivots whose reversal confirmation was observable by cutoff."""
    required = {"pivot_time", "reversal_confirmed_at"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing maturity columns: {sorted(missing)}")
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("Evaluation cutoff must be timezone-aware.")
    pivot_times = pd.to_datetime(predictions["pivot_time"], utc=True, errors="raise")
    confirmation_times = pd.to_datetime(
        predictions["reversal_confirmed_at"], utc=True, errors="raise"
    )
    if pivot_times.isna().any() or confirmation_times.isna().any():
        raise ValueError("Prediction pivot and confirmation times cannot be missing.")
    cutoff = cutoff.tz_convert("UTC")
    known = (pivot_times <= cutoff) & (confirmation_times <= cutoff)
    return predictions.loc[known].copy()



def filter_reference_labels_known_by(
    labels: pd.DataFrame, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Keep only retrospective labels fully confirmed by the evaluation cutoff."""
    required = {"pivot_time", "label_confirmed_at"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Reference labels are missing maturity columns: {sorted(missing)}")
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("Evaluation cutoff must be timezone-aware.")
    pivot_times = pd.to_datetime(labels["pivot_time"], utc=True, errors="raise")
    confirmation_times = pd.to_datetime(
        labels["label_confirmed_at"], utc=True, errors="raise"
    )
    if pivot_times.isna().any() or confirmation_times.isna().any():
        raise ValueError("Reference pivot and confirmation times cannot be missing.")
    cutoff = cutoff.tz_convert("UTC")
    known = (pivot_times <= cutoff) & (confirmation_times <= cutoff)
    return labels.loc[known].copy()

def filter_events_by_pivot_window(
    events: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Select events by pivot time in a half-open UTC window [start, end)."""
    if "pivot_time" not in events.columns:
        raise ValueError("Events must contain pivot_time.")
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Event-window boundaries must be timezone-aware.")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if start >= end:
        raise ValueError("Event-window start must be earlier than end.")
    pivot_times = pd.to_datetime(events["pivot_time"], utc=True, errors="raise")
    if pivot_times.isna().any():
        raise ValueError("Event pivot times cannot be missing.")
    return events.loc[(pivot_times >= start) & (pivot_times < end)].copy()


def apply_confirmation_cooldown(
    predictions: pd.DataFrame, cooldown_days: int
) -> pd.DataFrame:
    """Suppress same-type repeats inside a causal confirmation-time window."""
    if not isinstance(cooldown_days, int) or cooldown_days < 0:
        raise ValueError("cooldown_days must be a non-negative integer.")
    required = {"turn_type", "reversal_confirmed_at"}
    if required.difference(predictions.columns):
        raise ValueError("Predictions are missing cooldown event columns.")
    if predictions.empty or cooldown_days == 0:
        return predictions.copy()

    confirmed = pd.to_datetime(
        predictions["reversal_confirmed_at"], utc=True, errors="raise"
    )
    if confirmed.isna().any():
        raise ValueError("Confirmation timestamps cannot be missing.")

    kept_positions = []
    for turn_type in predictions["turn_type"].drop_duplicates():
        positions = [
            pos for pos, value in enumerate(predictions["turn_type"])
            if value == turn_type
        ]
        positions.sort(key=lambda pos: confirmed.iloc[pos])
        last_kept = None
        for pos in positions:
            timestamp = confirmed.iloc[pos]
            if (
                last_kept is None
                or timestamp - last_kept >= pd.Timedelta(days=cooldown_days)
            ):
                kept_positions.append(pos)
                last_kept = timestamp

    # Positional selection avoids assumptions about index labels or tuple fields.
    kept_positions.sort()
    return predictions.iloc[kept_positions].copy()


def evaluate_daily_btc() -> dict[str, object]:
    candles = load_kraken_history_csv(ROOT / "data" / "btc_1d.csv.gz")
    structure = detect_market_structure(candles, **STRUCTURE_CONFIG)
    turns = detect_structural_turns(structure)
    predictions = turns.reset_index()
    if "reversal_confirmed_at" not in predictions.columns:
        predictions["reversal_confirmed_at"] = pd.Series(dtype="datetime64[ns, UTC]")
    labels = label_major_turns(candles, **LABEL_CONFIG)

    # Do not score recent predictions whose full reference horizon has not elapsed.
    evaluation_cutoff = candles.index[-1] - pd.Timedelta(
        days=LABEL_CONFIG["forward_horizon_days"]
    )
    # Reference labels are retrospective: exclude any label whose right-window
    # or forward reversal confirmation was not yet observable at this cutoff.
    labels = filter_reference_labels_known_by(labels, evaluation_cutoff)
    mature_predictions = filter_predictions_known_by(predictions, evaluation_cutoff)
    censored_predictions = len(predictions) - len(mature_predictions)
    predictions = mature_predictions
    detection_latency = summarize_detection_latency(predictions)

    # Independent reference benchmark: close-only directional-change labels.
    # This avoids reusing the symmetric wick-extrema definition above.
    directional_labels = label_directional_change_turns(
        candles, reversal_pct=LABEL_CONFIG["minimum_reversal_pct"]
    )
    directional_labels = directional_labels[
        (pd.to_datetime(directional_labels["pivot_time"], utc=True) <= evaluation_cutoff)
        & (
            pd.to_datetime(directional_labels["label_confirmed_at"], utc=True)
            <= evaluation_cutoff
        )
    ]
    directional_reference_result = evaluate_turn_predictions(
        predictions, directional_labels,
        maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
    )

    result = evaluate_turn_predictions(
        predictions, labels,
        maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
    )
    result["censored_immature_predictions"] = censored_predictions
    result["temporal_block_bootstrap"] = block_bootstrap_turn_metrics(
        predictions, labels,
        maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
        block_days=365, replicates=200, seed=20261205,
    )
    result["temporal_block_bootstrap_sensitivity"] = {
        str(block_days): block_bootstrap_turn_metrics(
            predictions, labels,
            maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
            block_days=block_days, replicates=200, seed=20261205,
        )
        for block_days in (180, 730)
    }
    result["evaluation_cutoff_utc"] = evaluation_cutoff.isoformat()
    matches = result.pop("matches")
    result["matched_events"] = matches.to_dict(orient="records")

    # Chronological slices reveal whether aggregate performance hides regime
    # dependence. These are diagnostics, not model-training folds.
    chronological_slices = {}
    split_points = [
        ("early_history", candles.index[0], pd.Timestamp("2020-01-01", tz="UTC")),
        ("recent_history", pd.Timestamp("2020-01-01", tz="UTC"), evaluation_cutoff),
    ]
    for name, start, end in split_points:
        p = predictions[
            (pd.to_datetime(predictions["pivot_time"], utc=True) >= start)
            & (pd.to_datetime(predictions["pivot_time"], utc=True) < end)
        ]
        y = labels[
            (pd.to_datetime(labels["pivot_time"], utc=True) >= start)
            & (pd.to_datetime(labels["pivot_time"], utc=True) < end)
        ]
        slice_result = evaluate_turn_predictions(
            p, y, maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS
        )
        chronological_slices[name] = slice_result["by_turn_type"]

    # Multi-scale sensitivity tests whether wider confirmed swings reduce
    # noisy turns without imposing a fixed cooldown. All variants remain
    # diagnostic-only and use the same frozen reference labels.
    structure_sensitivity = {}
    for swing_bars in (7, 14, 21):
        scale_structure = detect_market_structure(
            candles, left_bars=swing_bars, right_bars=swing_bars
        )
        scale_turns = detect_structural_turns(scale_structure).reset_index()
        if "reversal_confirmed_at" not in scale_turns.columns:
            scale_turns["reversal_confirmed_at"] = pd.Series(
                dtype="datetime64[ns, UTC]"
            )
        scale_turns = filter_predictions_known_by(scale_turns, evaluation_cutoff)
        scale_result = evaluate_turn_predictions(
            scale_turns, labels, maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS
        )
        structure_sensitivity[str(swing_bars)] = {
            "predictions": len(scale_turns),
            "by_turn_type": scale_result["by_turn_type"],
        }

    # Major-cycle experiment: independently defined, larger close-to-close
    # reversals compared with wider causal structure pivots. These are
    # sensitivity diagnostics only; no best-performing combination is selected.
    major_cycle_sensitivity = {}
    # A fixed chronological holdout is reported separately. No parameters are
    # selected from this period; every prediction and reference label must
    # have become knowable before its period's evaluation cutoff.
    holdout_start = pd.Timestamp("2022-01-01", tz="UTC")
    period_windows = {
        "development_history": (candles.index[0], holdout_start),
        "chronological_holdout": (holdout_start, evaluation_cutoff + pd.Timedelta(nanoseconds=1)),
    }
    # Precompute each causal structure scale once. The previous nested loop
    # rebuilt identical structures for every reference reversal threshold,
    # adding runtime without changing any evaluation result.
    major_scale_turns = {}
    for swing_bars in (14, 21, 30, 45):
        scale_structure = detect_market_structure(
            candles, left_bars=swing_bars, right_bars=swing_bars
        )
        scale_turns = detect_structural_turns(scale_structure).reset_index()
        if "reversal_confirmed_at" not in scale_turns.columns:
            scale_turns["reversal_confirmed_at"] = pd.Series(
                dtype="datetime64[ns, UTC]"
            )
        major_scale_turns[swing_bars] = filter_predictions_known_by(
            scale_turns, evaluation_cutoff
        )

    for reversal_pct in (0.35, 0.45, 0.55):
        major_labels = label_directional_change_turns(
            candles, reversal_pct=reversal_pct
        )
        major_labels = major_labels[
            (pd.to_datetime(major_labels["pivot_time"], utc=True) <= evaluation_cutoff)
            & (
                pd.to_datetime(major_labels["label_confirmed_at"], utc=True)
                <= evaluation_cutoff
            )
        ]
        scale_results = {}
        for swing_bars, scale_turns in major_scale_turns.items():
            scale_eval = evaluate_turn_predictions(
                scale_turns, major_labels,
                maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
            )
            period_metrics = {}
            for period_name, (period_start, period_end) in period_windows.items():
                period_predictions = filter_events_by_pivot_window(
                    scale_turns, period_start, period_end
                )
                period_labels = filter_events_by_pivot_window(
                    major_labels, period_start, period_end
                )
                # A development/holdout event is eligible only if both the
                # model and the retrospective reference were knowable by the
                # end of that period. This prevents confirmation-time leakage.
                maturity_cutoff = period_end - pd.Timedelta(nanoseconds=1)
                period_predictions = filter_predictions_known_by(
                    period_predictions, maturity_cutoff
                )
                period_labels = period_labels[
                    pd.to_datetime(period_labels["label_confirmed_at"], utc=True)
                    <= maturity_cutoff
                ]
                period_eval = evaluate_turn_predictions(
                    period_predictions, period_labels,
                    maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
                )
                period_metrics[period_name] = {
                    "predictions": len(period_predictions),
                    "reference_turns": len(period_labels),
                    "by_turn_type": period_eval["by_turn_type"],
                }
            # Matching tolerance is a material modelling choice for slow
            # macro turns. Report a predeclared range on the untouched
            # chronological holdout; do not select the best tolerance.
            holdout_predictions = filter_events_by_pivot_window(
                scale_turns, holdout_start,
                evaluation_cutoff + pd.Timedelta(nanoseconds=1),
            )
            holdout_labels = filter_events_by_pivot_window(
                major_labels, holdout_start,
                evaluation_cutoff + pd.Timedelta(nanoseconds=1),
            )
            holdout_predictions = filter_predictions_known_by(
                holdout_predictions, evaluation_cutoff
            )
            holdout_labels = holdout_labels[
                pd.to_datetime(holdout_labels["label_confirmed_at"], utc=True)
                <= evaluation_cutoff
            ]
            tolerance_sensitivity = {}
            for tolerance_days in (45, 90, 180):
                tolerance_eval = evaluate_turn_predictions(
                    holdout_predictions, holdout_labels,
                    maximum_time_error_days=tolerance_days,
                )
                tolerance_sensitivity[str(tolerance_days)] = {
                    "maximum_time_error_days": tolerance_days,
                    "by_turn_type": tolerance_eval["by_turn_type"],
                }
            scale_results[str(swing_bars)] = {
                "predictions": len(scale_turns),
                "by_turn_type": scale_eval["by_turn_type"],
                "chronological_periods": period_metrics,
                "holdout_time_tolerance_sensitivity": tolerance_sensitivity,
            }
        major_cycle_sensitivity[f"{int(reversal_pct * 100)}pct"] = {
            "reference_turns": len(major_labels),
            "structure_scales": scale_results,
        }

    # Diagnostic-only cooldown experiments test whether repeat CHOCH events
    # inflate false positives. No cooldown is selected for live use here.
    cooldown_sensitivity = {}
    for cooldown_days in (60, 90, 120):
        cooled = apply_confirmation_cooldown(predictions, cooldown_days)
        cooled_result = evaluate_turn_predictions(
            cooled, labels, maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS
        )
        cooldown_sensitivity[str(cooldown_days)] = {
            "retained_predictions": len(cooled),
            "by_turn_type": cooled_result["by_turn_type"],
        }

    # Test whether conclusions depend heavily on the arbitrary 25% label
    # reversal threshold. The causal prediction series stays unchanged.
    definition_sensitivity = {}
    for reversal_pct in (0.20, 0.25, 0.30):
        config = {**LABEL_CONFIG, "minimum_reversal_pct": reversal_pct}
        sensitivity_labels = label_major_turns(candles, **config)
        sensitivity_labels = filter_reference_labels_known_by(
            sensitivity_labels, evaluation_cutoff
        )
        sensitivity = evaluate_turn_predictions(
            predictions, sensitivity_labels,
            maximum_time_error_days=MAXIMUM_TIME_ERROR_DAYS,
        )
        definition_sensitivity[f"{int(reversal_pct * 100)}pct"] = {
            key: {
                metric: value
                for metric, value in metrics.items()
                if metric in ("predictions", "reference_turns", "matched",
                              "false_positives", "missed_reference_turns",
                              "precision", "recall", "f1",
                              "median_absolute_time_error_days")
            }
            for key, metrics in sensitivity["by_turn_type"].items()
        }

    return {
        "asset": "BTC",
        "interval": "1d",
        "data_rows": len(candles),
        "data_start_utc": candles.index[0].isoformat(),
        "data_end_utc": candles.index[-1].isoformat(),
        "label_definition": LABEL_CONFIG,
        "causal_prediction_definition": {
            "event": "CHOCH_UP / CHOCH_DOWN",
            "structure": STRUCTURE_CONFIG,
        },
        "evaluation": result,
        "detection_latency": detection_latency,
        "chronological_slices": chronological_slices,
        "definition_sensitivity": definition_sensitivity,
        "independent_directional_change_reference": {
            "definition": "close-only 25% directional-change pivots; retrospective labels",
            "reference_turns": len(directional_labels),
            "evaluation": directional_reference_result["by_turn_type"],
        },
        "structure_sensitivity": structure_sensitivity,
        "major_cycle_sensitivity": major_cycle_sensitivity,
        "cooldown_sensitivity": cooldown_sensitivity,
        "release_status": "diagnostic_only_not_a_trading_signal",
    }


def main() -> int:
    print(json.dumps(evaluate_daily_btc(), indent=2, ensure_ascii=False, allow_nan=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
