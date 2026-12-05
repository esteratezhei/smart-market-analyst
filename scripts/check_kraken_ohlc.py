#!/usr/bin/env python3
"""Read-only smoke test for Kraken public OHLC data.

This checks source reachability and basic candle integrity. It does not store
market history, generate signals, or validate predictive performance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import pandas as pd
import requests

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from historical_data import load_kraken_history_csv, reconcile_archive_with_live

URL = "https://api.kraken.com/0/public/OHLC"
PAIR = "XBTUSD"
INTERVALS = (240, 1440)  # 4h and 1d; weekly candles will be aggregated from daily data.


def check_interval(interval: int) -> None:
    response = requests.get(
        URL,
        params={"pair": PAIR, "interval": interval},
        headers={"User-Agent": "SmartMarketAnalyst/4.0 data-health-check"},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    errors = payload.get("error") or []
    if errors:
        raise RuntimeError(f"Kraken returned API errors for {interval}m: {errors}")

    result = payload.get("result") or {}
    pair_keys = [key for key in result if key != "last"]
    if not pair_keys:
        raise RuntimeError(f"No pair data returned for interval {interval}m")

    rows = result[pair_keys[0]]
    if not isinstance(rows, list) or len(rows) < 3:
        raise RuntimeError(f"Too few candles returned for interval {interval}m")

    parsed = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 8:
            raise RuntimeError(f"Malformed OHLC row for interval {interval}m")
        ts = int(row[0])
        o, h, low, close, volume = map(float, (row[1], row[2], row[3], row[4], row[6]))
        trades = float(row[7])
        if not all(math.isfinite(value) for value in (o, h, low, close, volume, trades)):
            raise RuntimeError(f"Non-finite OHLCV value in interval {interval}m")
        if min(o, h, low, close) <= 0 or volume < 0:
            raise RuntimeError(f"Invalid price/volume in interval {interval}m")
        if h < max(o, low, close) or low > min(o, h, close):
            raise RuntimeError(f"Invalid OHLC relationship in interval {interval}m")
        parsed.append((ts, o, h, low, close, volume, trades))

    timestamps = [row[0] for row in parsed]
    if timestamps != sorted(set(timestamps)):
        raise RuntimeError(f"Duplicate or out-of-order timestamps for interval {interval}m")

    # Kraken's final OHLC row is the currently forming candle. Exclude it.
    last_closed_start = parsed[-2][0]
    interval_seconds = interval * 60
    now = datetime.now(timezone.utc).timestamp()
    candle_close_time = last_closed_start + interval_seconds
    if now - candle_close_time > interval_seconds * 2:
        raise RuntimeError(f"Latest closed candle is stale for interval {interval}m")

    live = pd.DataFrame(
        [row[1:] for row in parsed[:-1]],
        columns=["open", "high", "low", "close", "volume", "trades"],
        index=pd.to_datetime([row[0] for row in parsed[:-1]], unit="s", utc=True),
    )
    filename = "btc_4h.csv.gz" if interval == 240 else "btc_1d.csv.gz"
    archive = load_kraken_history_csv(REPOSITORY_ROOT / "data" / filename)
    combined, diagnostics = reconcile_archive_with_live(archive, live)
    print(
        f"OK interval={interval}m pair={pair_keys[0]} "
        f"api_rows={len(live)} overlap={diagnostics['overlap_rows']} "
        f"merged_rows={len(combined)} max_abs_error="
        f"{diagnostics['max_absolute_overlap_error']:.3g} "
        f"volume_diff_rows={diagnostics['volume_mismatch_rows']} "
        f"trade_count_diff_rows={diagnostics['trade_count_mismatch_rows']} "
        f"max_volume_diff_pct={diagnostics['max_volume_relative_error_pct']:.3g} "
        f"last_closed_utc={datetime.fromtimestamp(last_closed_start, timezone.utc).isoformat()}"
    )


def main() -> int:
    for interval in INTERVALS:
        check_interval(interval)
    print("Kraken OHLC smoke test passed. No signals or forecasts were generated.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"DATA HEALTH CHECK FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
