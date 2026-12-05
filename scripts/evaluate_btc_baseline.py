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

from backtest import ema_trend_baseline, run_long_flat_backtest
from historical_data import load_kraken_history_csv
from market_data import calculate_indicators

FEE_BPS = 10.0
SLIPPAGE_BPS = 5.0
OOS_FRACTION = 0.30


def evaluate_fold(
    candles: pd.DataFrame,
    signal: pd.Series,
    start: int,
    end: int,
    interval: str,
) -> dict[str, object]:
    test_candles = candles.iloc[start:end].copy()
    test_signal = signal.iloc[start:end].copy()
    previous_close = float(candles["close"].iloc[start - 1])
    prior_held_position = int(signal.iloc[start - 2])
    first_test_signal = int(signal.iloc[start - 1])

    _, strategy = run_long_flat_backtest(
        test_candles,
        test_signal,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        initial_position=prior_held_position,
        initial_signal=first_test_signal,
        previous_close=previous_close,
    )
    _, benchmark = run_long_flat_backtest(
        test_candles,
        pd.Series(1.0, index=test_candles.index),
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        initial_position=0,
        initial_signal=1,
        previous_close=previous_close,
    )
    return {
        "interval": interval,
        "start_utc": test_candles.index[0].isoformat(),
        "end_utc": test_candles.index[-1].isoformat(),
        "bars": len(test_candles),
        "ema_strategy": strategy,
        "buy_and_hold": benchmark,
        "net_return_difference": (
            strategy["total_return"] - benchmark["total_return"]
        ),
    }


def evaluate(interval: str, filename: str) -> dict[str, object]:
    candles = load_kraken_history_csv(ROOT / "data" / filename)
    indicators = calculate_indicators(candles)
    signal = ema_trend_baseline(indicators)

    holdout_start = int(len(candles) * (1.0 - OOS_FRACTION))
    if holdout_start < 250 or len(candles) - holdout_start < 100:
        raise ValueError(f"Insufficient history for {interval} holdout evaluation.")
    holdout = evaluate_fold(
        candles, signal, holdout_start, len(candles), interval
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
        evaluate_fold(candles, signal, boundaries[i], boundaries[i + 1], interval)
        for i in range(5)
    ]
    strategy_returns = [float(fold["ema_strategy"]["total_return"]) for fold in folds]
    benchmark_returns = [float(fold["buy_and_hold"]["total_return"]) for fold in folds]

    return {
        "interval": interval,
        "rows_total": len(candles),
        "holdout": holdout,
        "walk_forward": {
            "initial_history_context_rows": walk_start,
            "fold_count": len(folds),
            "folds": folds,
            "median_strategy_net_return": float(pd.Series(strategy_returns).median()),
            "median_buy_hold_net_return": float(pd.Series(benchmark_returns).median()),
            "strategy_positive_folds": sum(value > 0 for value in strategy_returns),
            "strategy_outperformed_buy_hold_folds": sum(
                a > b for a, b in zip(strategy_returns, benchmark_returns)
            ),
            "worst_strategy_fold_drawdown": min(
                float(fold["ema_strategy"]["max_drawdown"]) for fold in folds
            ),
        },
        "interpretation": (
            "Fixed EMA50/EMA200 reference only; chronological holdout and "
            "five walk-forward folds. No parameter optimization, no live signal, "
            "and no claim of predictive validity."
        ),
    }


def main() -> int:
    report = {
        "method": "fixed EMA50 > EMA200 long/flat; signal at close, execute next open",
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
