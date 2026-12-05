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


def evaluate(interval: str, filename: str) -> dict[str, object]:
    candles = load_kraken_history_csv(ROOT / "data" / filename)
    indicators = calculate_indicators(candles)
    baseline_signal = ema_trend_baseline(indicators)
    split = int(len(candles) * (1.0 - OOS_FRACTION))
    if split < 250 or len(candles) - split < 100:
        raise ValueError(f"Insufficient history for {interval} out-of-sample evaluation.")

    test_candles = candles.iloc[split:].copy()
    test_signal = baseline_signal.iloc[split:].copy()
    previous_close = float(candles["close"].iloc[split - 1])
    prior_held_position = int(baseline_signal.iloc[split - 2])
    first_test_signal = int(baseline_signal.iloc[split - 1])

    strategy_ledger, strategy = run_long_flat_backtest(
        test_candles,
        test_signal,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        initial_position=prior_held_position,
        initial_signal=first_test_signal,
        previous_close=previous_close,
    )
    benchmark_signal = pd.Series(1.0, index=test_candles.index)
    benchmark_ledger, benchmark = run_long_flat_backtest(
        test_candles,
        benchmark_signal,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        initial_position=1,
        initial_signal=1,
        previous_close=previous_close,
    )

    return {
        "interval": interval,
        "rows_total": len(candles),
        "rows_train_context": split,
        "rows_out_of_sample": len(test_candles),
        "oos_start_utc": test_candles.index[0].isoformat(),
        "oos_end_utc": test_candles.index[-1].isoformat(),
        "strategy": strategy,
        "buy_and_hold": benchmark,
        "strategy_net_return_minus_buy_hold": (
            strategy["total_return"] - benchmark["total_return"]
        ),
        "strategy_bars_with_position": int(
            (strategy_ledger["position"] > 0).sum()
        ),
        "buy_hold_bars_with_position": int(
            (benchmark_ledger["position"] > 0).sum()
        ),
        "interpretation": (
            "Fixed reference benchmark only; one chronological holdout, "
            "not a validated predictive model or investment recommendation."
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
        "results": [
            evaluate("4h", "btc_4h.csv.gz"),
            evaluate("1d", "btc_1d.csv.gz"),
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
