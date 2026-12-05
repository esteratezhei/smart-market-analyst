"""Chronological evaluation of a fixed CHOCH-only cycle strategy.

No threshold tuning: CHOCH_UP enters, CHOCH_DOWN exits; close signal, next-open
execution. Reports holdout and five walk-forward folds against buy/hold and
EMA50/EMA200. Results are research diagnostics, not strategy approval.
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
from cycle_strategy import cycle_choch_long_flat
from historical_data import load_kraken_history_csv
from market_data import calculate_indicators
from market_structure import detect_market_structure

FEE_BPS = 10.0
SLIPPAGE_BPS = 5.0
HOLDOUT_FRACTION = 0.30
WALK_FORWARD_FOLDS = 5


def _run_fold(candles, signals, start, end):
    test_candles = candles.iloc[start:end]
    previous_close = float(candles["close"].iloc[start - 1])
    output = {}
    for name, signal in signals.items():
        output[name] = run_long_flat_backtest(
            test_candles,
            signal.iloc[start:end],
            fee_bps=FEE_BPS,
            slippage_bps=SLIPPAGE_BPS,
            initial_position=int(signal.iloc[start - 2]),
            initial_signal=int(signal.iloc[start - 1]),
            previous_close=previous_close,
        )[1]
    benchmark_signal = pd.Series(1.0, index=test_candles.index)
    output["buy_and_hold"] = run_long_flat_backtest(
        test_candles, benchmark_signal, fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS, initial_position=0, initial_signal=1,
        previous_close=previous_close,
    )[1]
    return output


def evaluate(interval: str, filename: str) -> dict[str, object]:
    candles = load_kraken_history_csv(ROOT / "data" / filename)
    indicators = calculate_indicators(candles)
    structure = detect_market_structure(candles, left_bars=3, right_bars=3)
    signals = {
        "cycle_choch": cycle_choch_long_flat(structure),
        "ema50_ema200": ema_trend_baseline(indicators),
    }
    holdout_start = int(len(candles) * (1.0 - HOLDOUT_FRACTION))
    if holdout_start < 250 or len(candles) - holdout_start < 100:
        raise ValueError(f"Insufficient history for {interval} holdout.")
    holdout = _run_fold(candles, signals, holdout_start, len(candles))

    walk_start = len(candles) // 2
    boundaries = [
        walk_start + round((len(candles) - walk_start) * i / WALK_FORWARD_FOLDS)
        for i in range(WALK_FORWARD_FOLDS + 1)
    ]
    folds = [
        _run_fold(candles, signals, boundaries[i], boundaries[i + 1])
        for i in range(WALK_FORWARD_FOLDS)
    ]

    def summarize(key):
        returns = [float(f[key]["total_return"]) for f in folds]
        bh = [float(f["buy_and_hold"]["total_return"]) for f in folds]
        return {
            "median_net_return": float(pd.Series(returns).median()),
            "positive_folds": sum(x > 0 for x in returns),
            "beat_buy_and_hold_folds": sum(x > y for x, y in zip(returns, bh)),
            "worst_fold_drawdown": min(float(f[key]["max_drawdown"]) for f in folds),
            "median_exposure_pct": float(pd.Series(
                [float(f[key]["exposure_pct"]) for f in folds]
            ).median()),
            "total_entries": sum(int(f[key]["entries"]) for f in folds),
            "total_exits": sum(int(f[key]["exits"]) for f in folds),
        }

    return {
        "interval": interval,
        "rows": len(candles),
        "holdout_start_utc": candles.index[holdout_start].isoformat(),
        "holdout": holdout,
        "walk_forward_folds": folds,
        "walk_forward_summary": {
            "cycle_choch": summarize("cycle_choch"),
            "ema50_ema200": summarize("ema50_ema200"),
            "buy_and_hold": summarize("buy_and_hold"),
        },
    }


def main() -> int:
    report = {
        "strategy": "fixed confirmed CHOCH_UP enter / CHOCH_DOWN exit; spot long/flat",
        "execution": "signal at close; next bar open; no leverage or shorting",
        "costs": {"fee_bps_per_turnover": FEE_BPS, "slippage_bps_per_turnover": SLIPPAGE_BPS},
        "holdout_fraction": HOLDOUT_FRACTION,
        "walk_forward_folds": WALK_FORWARD_FOLDS,
        "results": [evaluate("4h", "btc_4h.csv.gz"), evaluate("1d", "btc_1d.csv.gz")],
        "release_status": "research_only; not approved for live trading",
        "limitations": [
            "Single BTC venue and asset; archive ends 2026-09-30 before live reconciliation.",
            "A single chronological holdout contains few independent major-cycle turns.",
            "No probability calibration; fold metrics are descriptive and regime-dependent.",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
