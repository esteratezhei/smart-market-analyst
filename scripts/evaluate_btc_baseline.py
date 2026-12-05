"""Chronological out-of-sample benchmark evaluation for BTC.

This is a fixed EMA50/EMA200 reference strategy, not an optimized model and
not a live signal. The final 30% of each history is evaluated once.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest import (
    ema_trend_baseline,
    run_long_flat_backtest,
    structure_long_flat_baseline,
)
from historical_data import load_kraken_history_csv
from market_data import calculate_indicators
from market_structure import detect_market_structure

FEE_BPS = 10.0
SLIPPAGE_BPS = 5.0
OOS_FRACTION = 0.30


def evaluate_fold(
    candles: pd.DataFrame,
    ema_signal: pd.Series,
    structure_signal: pd.Series,
    start: int,
    end: int,
    interval: str,
) -> dict[str, object]:
    test_candles = candles.iloc[start:end].copy()
    previous_close = float(candles["close"].iloc[start - 1])

    def run_signal(signal: pd.Series) -> dict[str, float | int | str]:
        test_signal = signal.iloc[start:end].copy()
        return run_long_flat_backtest(
            test_candles,
            test_signal,
            fee_bps=FEE_BPS,
            slippage_bps=SLIPPAGE_BPS,
            initial_position=int(signal.iloc[start - 2]),
            initial_signal=int(signal.iloc[start - 1]),
            previous_close=previous_close,
        )[1]

    ema_metrics = run_signal(ema_signal)
    structure_metrics = run_signal(structure_signal)
    benchmark = run_long_flat_backtest(
        test_candles,
        pd.Series(1.0, index=test_candles.index),
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        initial_position=0,
        initial_signal=1,
        previous_close=previous_close,
    )[1]
    return {
        "interval": interval,
        "start_utc": test_candles.index[0].isoformat(),
        "end_utc": test_candles.index[-1].isoformat(),
        "bars": len(test_candles),
        "ema_strategy": ema_metrics,
        "structure_strategy": structure_metrics,
        "buy_and_hold": benchmark,
    }


def evaluate(interval: str, filename: str) -> dict[str, object]:
    candles = load_kraken_history_csv(ROOT / "data" / filename)
    indicators = calculate_indicators(candles)
    ema_signal = ema_trend_baseline(indicators)
    structure = detect_market_structure(candles, left_bars=3, right_bars=3)
    structure_signal = structure_long_flat_baseline(structure)

    holdout_start = int(len(candles) * (1.0 - OOS_FRACTION))
    if holdout_start < 250 or len(candles) - holdout_start < 100:
        raise ValueError(f"Insufficient history for {interval} holdout evaluation.")
    holdout = evaluate_fold(
        candles, ema_signal, structure_signal, holdout_start, len(candles), interval
    )

    # Five contiguous chronological test folds after a 50% initial context.
    walk_start = len(candles) // 2
    if walk_start < 250 or len(candles) - walk_start < 500:
        raise ValueError(f"Insufficient history for {interval} walk-forward folds.")
    boundaries = [
        walk_start + round((len(candles) - walk_start) * i / 5)
        for i in range(6)
    ]
    folds = [
        evaluate_fold(
            candles, ema_signal, structure_signal,
            boundaries[i], boundaries[i + 1], interval
        )
        for i in range(5)
    ]

    def summarize(strategy_key: str) -> dict[str, object]:
        returns = [
            float(fold[strategy_key]["total_return"]) for fold in folds
        ]
        buy_hold_returns = [
            float(fold["buy_and_hold"]["total_return"]) for fold in folds
        ]
        return {
            "median_net_return": float(pd.Series(returns).median()),
            "positive_folds": sum(value > 0 for value in returns),
            "outperformed_buy_hold_folds": sum(
                value > benchmark for value, benchmark
                in zip(returns, buy_hold_returns)
            ),
            "worst_fold_drawdown": min(
                float(fold[strategy_key]["max_drawdown"]) for fold in folds
            ),
        }

    return {
        "interval": interval,
        "rows_total": len(candles),
        "holdout": holdout,
        "walk_forward": {
            "initial_history_context_rows": walk_start,
            "fold_count": len(folds),
            "folds": folds,
            "ema_strategy": summarize("ema_strategy"),
            "structure_strategy": summarize("structure_strategy"),
        },
        "interpretation": (
            "Fixed EMA50/EMA200 and confirmed BOS/CHOCH long/flat references; "
            "chronological holdout and five walk-forward folds. No parameter "
            "optimization, no live signal, and no claim of predictive validity."
        ),
    }


def main() -> int:
    report = {
        "method": "EMA50/EMA200 and causal BOS/CHOCH long/flat; close signal, next-open execution",
        "cost_assumptions": {
            "fee_bps_per_turnover": FEE_BPS,
            "slippage_bps_per_turnover": SLIPPAGE_BPS,
        },
        "holdout_fraction": OOS_FRACTION,
        "walk_forward_folds": 5,
        "results": [
            evaluate("4h", "btc_4h.csv.gz"),
            evaluate("1d", "btc_1d.csv.gz"),
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
