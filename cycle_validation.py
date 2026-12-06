"""Retrospective major-turn labels and causal-event evaluation.

Ground-truth labels use future price movement and are strictly evaluation-only.
Predictions must be generated causally and timestamped when they became knowable.
"""
from __future__ import annotations

import math

import pandas as pd


def _validate_candles(candles: pd.DataFrame) -> None:
    required = {"high", "low"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    if candles.empty or not isinstance(candles.index, pd.DatetimeIndex):
        raise ValueError("Candles must be a non-empty time-indexed DataFrame.")
    if candles.index.tz is None or not candles.index.is_monotonic_increasing:
        raise ValueError("Candle timestamps must be timezone-aware and ascending.")
    if candles.index.has_duplicates:
        raise ValueError("Duplicate candle timestamps are not allowed.")
    prices = candles[["high", "low"]].astype(float)
    if not all(prices[col].map(math.isfinite).all() for col in prices.columns):
        raise ValueError("High/low prices must be finite.")
    if (prices <= 0).any().any():
        raise ValueError("High/low prices must be positive.")
    if (prices["high"] < prices["low"]).any():
        raise ValueError("Candle high cannot be below candle low.")


def _separated_candidates(
    candidates: list[dict[str, object]],
    *,
    turn_type: str,
    minimum_days: int,
) -> list[dict[str, object]]:
    """Collapse nearby same-type candidates, retaining the most extreme."""
    if not candidates:
        return []
    candidates = sorted(candidates, key=lambda row: row["pivot_time"])
    groups: list[list[dict[str, object]]] = []
    for candidate in candidates:
        if (
            not groups
            or candidate["pivot_time"] - groups[-1][0]["pivot_time"]
            >= pd.Timedelta(days=minimum_days)
        ):
            groups.append([candidate])
        else:
            groups[-1].append(candidate)

    selected = []
    for group in groups:
        key = "pivot_price"
        chooser = min if turn_type == "potential_bottom" else max
        selected.append(chooser(group, key=lambda row: float(row[key])))
    return selected


def label_major_turns(
    candles: pd.DataFrame,
    *,
    left_window_days: int = 45,
    right_window_days: int = 45,
    forward_horizon_days: int = 180,
    minimum_reversal_pct: float = 0.25,
    minimum_separation_days: int = 120,
) -> pd.DataFrame:
    """Create retrospective reference labels; never use these as live signals.

    A bottom/top must be the lowest low/highest high in a symmetric local
    window and be followed, within the full forward horizon, by at least the
    configured percentage reversal. The label is knowable only in hindsight.
    """
    for name, value in (
        ("left_window_days", left_window_days),
        ("right_window_days", right_window_days),
        ("forward_horizon_days", forward_horizon_days),
        ("minimum_separation_days", minimum_separation_days),
    ):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not math.isfinite(minimum_reversal_pct) or not 0 < minimum_reversal_pct < 1:
        raise ValueError("minimum_reversal_pct must be between 0 and 1.")
    _validate_candles(candles)

    index = candles.index
    highs = candles["high"].astype(float).to_numpy()
    lows = candles["low"].astype(float).to_numpy()
    bottoms: list[dict[str, object]] = []
    tops: list[dict[str, object]] = []

    for i, pivot_time in enumerate(index):
        left_start = index.searchsorted(
            pivot_time - pd.Timedelta(days=left_window_days), side="left"
        )
        right_end_time = pivot_time + pd.Timedelta(days=right_window_days)
        local_end = index.searchsorted(right_end_time, side="right") - 1
        future_end_time = pivot_time + pd.Timedelta(days=forward_horizon_days)
        future_end = index.searchsorted(future_end_time, side="right") - 1

        # Require complete left/right context and the complete future horizon.
        if left_start >= i or local_end <= i or future_end <= i:
            continue
        if index[local_end] < right_end_time or index[future_end] < future_end_time:
            continue

        local_lows = lows[left_start:local_end + 1]
        local_highs = highs[left_start:local_end + 1]
        future_highs = highs[i + 1:future_end + 1]
        future_lows = lows[i + 1:future_end + 1]

        if (
            i - left_start == int(local_lows.argmin())
            and float(future_highs.max()) >= lows[i] * (1 + minimum_reversal_pct)
        ):
            target = lows[i] * (1 + minimum_reversal_pct)
            hit_offsets = [
                offset for offset, value in enumerate(future_highs, start=i + 1)
                if value >= target
            ]
            bottoms.append({
                "turn_type": "potential_bottom",
                "pivot_time": pivot_time,
                "pivot_price": float(lows[i]),
                "label_confirmed_at": max(index[local_end], index[hit_offsets[0]]),
            })

        if (
            i - left_start == int(local_highs.argmax())
            and float(future_lows.min()) <= highs[i] * (1 - minimum_reversal_pct)
        ):
            target = highs[i] * (1 - minimum_reversal_pct)
            hit_offsets = [
                offset for offset, value in enumerate(future_lows, start=i + 1)
                if value <= target
            ]
            tops.append({
                "turn_type": "potential_top",
                "pivot_time": pivot_time,
                "pivot_price": float(highs[i]),
                "label_confirmed_at": max(index[local_end], index[hit_offsets[0]]),
            })

    selected = (
        _separated_candidates(
            bottoms, turn_type="potential_bottom",
            minimum_days=minimum_separation_days,
        )
        + _separated_candidates(
            tops, turn_type="potential_top",
            minimum_days=minimum_separation_days,
        )
    )
    # Candidate clustering chooses the most extreme pivot within a
    # minimum-separation window. That choice is not fully knowable until every
    # candidate that could join the cluster has completed its own forward
    # label horizon. Use a conservative maturity bound for the selected label.
    for row in selected:
        cluster_resolution = (
            row["pivot_time"]
            + pd.Timedelta(days=minimum_separation_days + forward_horizon_days)
        )
        row["label_confirmed_at"] = max(
            row["label_confirmed_at"], cluster_resolution
        )
    columns = ["turn_type", "pivot_time", "pivot_price", "label_confirmed_at"]
    if not selected:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(selected, columns=columns).sort_values(
        "pivot_time"
    ).reset_index(drop=True)



def label_directional_change_turns(
    candles: pd.DataFrame,
    *,
    reversal_pct: float = 0.25,
) -> pd.DataFrame:
    """Build independent close-only directional-change reference labels.

    Initial movement only establishes direction; the first boundary pivot is
    censored because data before the sample is unknown. Subsequent pivots are
    recorded only after a close reverses by the configured fraction. This is
    retrospective evaluation data, never a live signal.
    """
    if not math.isfinite(reversal_pct) or not 0 < reversal_pct < 1:
        raise ValueError("reversal_pct must be between 0 and 1.")
    _validate_candles(candles)
    closes = candles["close"].astype(float).to_numpy()
    if not all(math.isfinite(value) and value > 0 for value in closes):
        raise ValueError("Close prices must be finite and positive.")
    index = candles.index

    direction = 0
    low_idx = high_idx = 0
    rows: list[dict[str, object]] = []
    for i in range(1, len(closes)):
        price = float(closes[i])
        if direction == 0:
            if price < closes[low_idx]:
                low_idx = i
            if price > closes[high_idx]:
                high_idx = i
            rise = price >= closes[low_idx] * (1 + reversal_pct)
            fall = price <= closes[high_idx] * (1 - reversal_pct)
            if rise and fall:
                # A single OHLC bar cannot reveal the order of both moves.
                low_idx = high_idx = i
            elif rise:
                direction = 1
                high_idx = i
            elif fall:
                direction = -1
                low_idx = i
        elif direction == 1:
            if price > closes[high_idx]:
                high_idx = i
            if price <= closes[high_idx] * (1 - reversal_pct):
                rows.append({
                    "turn_type": "potential_top",
                    "pivot_time": index[high_idx],
                    "pivot_price": float(closes[high_idx]),
                    "label_confirmed_at": index[i],
                })
                direction = -1
                low_idx = i
        else:
            if price < closes[low_idx]:
                low_idx = i
            if price >= closes[low_idx] * (1 + reversal_pct):
                rows.append({
                    "turn_type": "potential_bottom",
                    "pivot_time": index[low_idx],
                    "pivot_price": float(closes[low_idx]),
                    "label_confirmed_at": index[i],
                })
                direction = 1
                high_idx = i

    columns = ["turn_type", "pivot_time", "pivot_price", "label_confirmed_at"]
    return pd.DataFrame(rows, columns=columns)



def wilson_interval(successes: int, trials: int, *, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided Wilson score interval for a binomial proportion.

    This quantifies sampling uncertainty only; it is not a forecast probability.
    """
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise ValueError("successes and trials must be integers.")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive.")
    if trials == 0:
        return None
    proportion = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = (proportion + z2 / (2.0 * trials)) / denominator
    half_width = (
        z * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z2 / (4.0 * trials * trials)
        ) / denominator
    )
    return [
        round(max(0.0, center - half_width), 6),
        round(min(1.0, center + half_width), 6),
    ]



def evaluate_turn_predictions(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    maximum_time_error_days: int = 45,
) -> dict[str, object]:
    """One-to-one event matching and timing/price error metrics."""
    if not isinstance(maximum_time_error_days, int) or maximum_time_error_days < 0:
        raise ValueError("maximum_time_error_days must be a non-negative integer.")
    prediction_columns = {
        "turn_type", "pivot_time", "pivot_price", "reversal_confirmed_at"
    }
    label_columns = {"turn_type", "pivot_time", "pivot_price"}
    if prediction_columns.difference(predictions.columns):
        raise ValueError("Predictions are missing required event columns.")
    if label_columns.difference(labels.columns):
        raise ValueError("Labels are missing required event columns.")

    valid_types = {"potential_bottom", "potential_top"}
    if not set(predictions["turn_type"]).issubset(valid_types):
        raise ValueError("Predictions contain an unknown turn_type.")
    if not set(labels["turn_type"]).issubset(valid_types):
        raise ValueError("Labels contain an unknown turn_type.")

    pred = predictions.copy().reset_index(drop=True)
    truth = labels.copy().reset_index(drop=True)
    for frame, columns in (
        (pred, ["pivot_time", "reversal_confirmed_at"]),
        (truth, ["pivot_time"]),
    ):
        for column in columns:
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="raise")
            if frame[column].isna().any():
                raise ValueError(f"Event timestamp {column} cannot be missing.")
        frame["pivot_price"] = pd.to_numeric(frame["pivot_price"], errors="raise")
        if not frame["pivot_price"].map(math.isfinite).all() or (frame["pivot_price"] <= 0).any():
            raise ValueError("Event pivot prices must be finite and positive.")

    # A causal event cannot be observable before its own pivot has occurred.
    if (pred["reversal_confirmed_at"] < pred["pivot_time"]).any():
        raise ValueError("Prediction confirmation cannot precede its pivot.")
    if "label_confirmed_at" in truth.columns:
        truth["label_confirmed_at"] = pd.to_datetime(
            truth["label_confirmed_at"], utc=True, errors="raise"
        )
        if truth["label_confirmed_at"].isna().any():
            raise ValueError("Reference label confirmation time cannot be missing.")
        if (truth["label_confirmed_at"] < truth["pivot_time"]).any():
            raise ValueError("Reference label confirmation cannot precede its pivot.")

    matched_rows = []
    summary = {}
    tolerance = pd.Timedelta(days=maximum_time_error_days)

    for turn_type in sorted(valid_types):
        pred_ids = list(pred.index[pred["turn_type"] == turn_type])
        truth_ids = list(truth.index[truth["turn_type"] == turn_type])
        # Dynamic programming finds maximum-cardinality, minimum-error
        # order-preserving matches. Greedy nearest-edge matching can miss
        # valid pairs when several events fall inside overlapping windows.
        pred_ids.sort(key=lambda event_id: pred.loc[event_id, "pivot_time"])
        truth_ids.sort(key=lambda event_id: truth.loc[event_id, "pivot_time"])
        n_pred, n_truth = len(pred_ids), len(truth_ids)
        dp = [[(0, 0.0, ()) for _ in range(n_truth + 1)] for _ in range(n_pred + 1)]

        def better(left, right):
            if left[0] != right[0]:
                return left if left[0] > right[0] else right
            if abs(left[1] - right[1]) > 1e-12:
                return left if left[1] < right[1] else right
            return left if left[2] <= right[2] else right

        for i in range(1, n_pred + 1):
            for j in range(1, n_truth + 1):
                best = better(dp[i - 1][j], dp[i][j - 1])
                pred_id, truth_id = pred_ids[i - 1], truth_ids[j - 1]
                error = abs(pred.loc[pred_id, "pivot_time"] - truth.loc[truth_id, "pivot_time"])
                if error <= tolerance:
                    previous = dp[i - 1][j - 1]
                    candidate = (
                        previous[0] + 1,
                        previous[1] + error.total_seconds(),
                        previous[2] + ((pred_id, truth_id),),
                    )
                    best = better(best, candidate)
                dp[i][j] = best

        matched_pairs = dp[n_pred][n_truth][2]
        used_predictions = {pair[0] for pair in matched_pairs}
        used_labels = {pair[1] for pair in matched_pairs}
        for pred_id, truth_id in matched_pairs:
            error = abs(pred.loc[pred_id, "pivot_time"] - truth.loc[truth_id, "pivot_time"])
            predicted = pred.loc[pred_id]
            actual = truth.loc[truth_id]
            matched_rows.append({
                "turn_type": turn_type,
                "prediction_pivot_time": predicted["pivot_time"],
                "label_pivot_time": actual["pivot_time"],
                "absolute_time_error_days": error.total_seconds() / 86400.0,
                "signed_confirmation_lag_days": (
                    predicted["reversal_confirmed_at"] - actual["pivot_time"]
                ).total_seconds() / 86400.0,
                "prediction_vs_label_confirmation_days": (
                    (predicted["reversal_confirmed_at"] - actual["label_confirmed_at"])
                    .total_seconds() / 86400.0
                    if "label_confirmed_at" in actual.index else None
                ),
                "absolute_price_error_pct": abs(
                    float(predicted["pivot_price"]) / float(actual["pivot_price"]) - 1
                ) * 100.0,
            })

        tp = len(used_predictions)
        fp = len(pred_ids) - tp
        fn = len(truth_ids) - len(used_labels)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        matched_type = [row for row in matched_rows if row["turn_type"] == turn_type]

        def median_or_none(key: str):
            values = [float(row[key]) for row in matched_type if row[key] is not None]
            return float(pd.Series(values).median()) if values else None

        summary[turn_type] = {
            "predictions": len(pred_ids),
            "reference_turns": len(truth_ids),
            "matched": tp,
            "false_positives": fp,
            "missed_reference_turns": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "precision_wilson_95": wilson_interval(tp, tp + fp),
            "recall_wilson_95": wilson_interval(tp, tp + fn),
            "median_absolute_time_error_days": median_or_none("absolute_time_error_days"),
            "median_signed_confirmation_lag_days": median_or_none("signed_confirmation_lag_days"),
            "median_prediction_vs_label_confirmation_days": median_or_none(
                "prediction_vs_label_confirmation_days"
            ),
            "median_absolute_price_error_pct": median_or_none("absolute_price_error_pct"),
        }

    return {
        "maximum_time_error_days": maximum_time_error_days,
        "by_turn_type": summary,
        "matches": pd.DataFrame(matched_rows),
        "interpretation": (
            "Reference labels use future prices and are evaluation-only. "
            "Label confirmation time includes all information required by the "
            "reference definition. Prediction-vs-label confirmation lag is positive "
            "when the model confirms later than the reference became knowable. "
            "Matched predictions must be generated causally; metrics do not "
            "establish a tradable edge or calibrated probability."
        ),
    }

def block_bootstrap_turn_metrics(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    maximum_time_error_days: int = 45,
    block_days: int = 365,
    replicates: int = 200,
    seed: int = 20261205,
) -> dict[str, object]:
    """Estimate event-metric uncertainty by resampling contiguous time blocks.

    Each sampled block is scored independently, preventing matches across
    artificial bootstrap joins. A matching-tolerance embargo at each block
    edge avoids treating truncated boundary events as complete. Percentile
    intervals describe temporal-sample sensitivity, not forecast probability.
    """
    import random

    if not isinstance(block_days, int) or block_days <= 2 * maximum_time_error_days:
        raise ValueError("block_days must exceed twice the matching tolerance.")
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer.")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    required_pred = {"turn_type", "pivot_time", "pivot_price", "reversal_confirmed_at"}
    required_labels = {"turn_type", "pivot_time", "pivot_price"}
    if required_pred.difference(predictions.columns) or required_labels.difference(labels.columns):
        raise ValueError("Predictions or labels are missing required event columns.")
    if predictions.empty and labels.empty:
        return {"block_days": block_days, "replicates": 0, "by_turn_type": {}}

    pred_times = pd.to_datetime(predictions["pivot_time"], utc=True, errors="raise")
    label_times = pd.to_datetime(labels["pivot_time"], utc=True, errors="raise")
    all_times = pd.concat([pred_times, label_times], ignore_index=True).dropna()
    if all_times.empty:
        raise ValueError("At least one event timestamp is required.")
    start = all_times.min().floor("D")
    end = all_times.max().ceil("D") + pd.Timedelta(days=1)
    block_width = pd.Timedelta(days=block_days)
    tolerance = pd.Timedelta(days=maximum_time_error_days)
    blocks = []
    cursor = start
    # Use equal-length, non-overlapping calendar blocks. Drop the incomplete
    # tail rather than giving a short final block the same bootstrap weight.
    while cursor + block_width <= end:
        blocks.append((cursor, cursor + block_width))
        cursor += block_width
    if not blocks:
        return {"block_days": block_days, "replicates": 0, "by_turn_type": {}}

    pred = predictions.copy()
    truth = labels.copy()
    pred["_pivot_utc"] = pred_times
    truth["_pivot_utc"] = label_times
    rng = random.Random(seed)
    samples = {
        kind: {"precision": [], "recall": []}
        for kind in ("potential_bottom", "potential_top")
    }

    for _ in range(replicates):
        totals = {
            kind: {"tp": 0, "fp": 0, "fn": 0}
            for kind in samples
        }
        for block_index in (rng.randrange(len(blocks)) for _ in range(len(blocks))):
            left, right = blocks[block_index]
            p_mask = (pred["_pivot_utc"] >= left) & (pred["_pivot_utc"] < right)
            y_mask = (truth["_pivot_utc"] >= left) & (truth["_pivot_utc"] < right)
            p_block = pred.loc[p_mask].drop(columns=["_pivot_utc"])
            y_block = truth.loc[y_mask].drop(columns=["_pivot_utc"])
            scored = evaluate_turn_predictions(
                p_block, y_block, maximum_time_error_days=maximum_time_error_days
            )
            matches = scored["matches"]
            # Match on the full block (including edge buffers), but count only
            # events in its embargoed core. Thus a core event can match its
            # valid counterpart in the buffer without joining adjacent blocks.
            p_core = p_block.loc[
                (pd.to_datetime(p_block["pivot_time"], utc=True) >= left + tolerance)
                & (pd.to_datetime(p_block["pivot_time"], utc=True) < right - tolerance)
            ]
            y_core = y_block.loc[
                (pd.to_datetime(y_block["pivot_time"], utc=True) >= left + tolerance)
                & (pd.to_datetime(y_block["pivot_time"], utc=True) < right - tolerance)
            ]
            for kind in samples:
                p_times = set(pd.to_datetime(
                    p_core.loc[p_core["turn_type"] == kind, "pivot_time"], utc=True
                ))
                y_times = set(pd.to_datetime(
                    y_core.loc[y_core["turn_type"] == kind, "pivot_time"], utc=True
                ))
                kind_matches = (
                    matches.loc[matches["turn_type"] == kind]
                    if not matches.empty
                    else pd.DataFrame(columns=["prediction_pivot_time", "label_pivot_time"])
                )
                matched_p_times = set(pd.to_datetime(
                    kind_matches["prediction_pivot_time"], utc=True
                ))
                matched_y_times = set(pd.to_datetime(
                    kind_matches["label_pivot_time"], utc=True
                ))
                # A pair crossing the scored-core boundary is censored, not
                # counted as a false positive/negative or a true positive.
                tp = sum(
                    pd.Timestamp(pair.prediction_pivot_time) in p_times
                    and pd.Timestamp(pair.label_pivot_time) in y_times
                    for pair in kind_matches.itertuples(index=False)
                )
                censored_p = len(p_times.intersection(matched_p_times)) - tp
                censored_y = len(y_times.intersection(matched_y_times)) - tp
                totals[kind]["tp"] += tp
                totals[kind]["fp"] += len(p_times) - tp - censored_p
                totals[kind]["fn"] += len(y_times) - tp - censored_y
        for kind, counts in totals.items():
            precision_den = counts["tp"] + counts["fp"]
            recall_den = counts["tp"] + counts["fn"]
            if precision_den:
                samples[kind]["precision"].append(counts["tp"] / precision_den)
            if recall_den:
                samples[kind]["recall"].append(counts["tp"] / recall_den)

    def percentile(values: list[float], probability: float):
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * probability
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return round(ordered[lower], 6)
        fraction = position - lower
        return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 6)

    output = {}
    for kind, metrics in samples.items():
        output[kind] = {}
        for metric, values in metrics.items():
            output[kind][metric] = (
                percentile(values, 0.5),
                percentile(values, 0.025),
                percentile(values, 0.975),
            )
        output[kind]["valid_precision_replicates"] = len(metrics["precision"])
        output[kind]["valid_recall_replicates"] = len(metrics["recall"])
        output[kind]["interval_format"] = "median, percentile_2.5%, percentile_97.5%"
    return {
        "block_days": block_days,
        "replicates_requested": replicates,
        "seed": seed,
        "blocks_available": len(blocks),
        "matching_edge_embargo_days": maximum_time_error_days,
        "by_turn_type": output,
        "interpretation": (
            "Contiguous time-block resampling diagnostic. It addresses some "
            "temporal clustering but remains sensitive to block length, event "
            "definitions and small samples; intervals are not forecast probabilities."
        ),
    }
