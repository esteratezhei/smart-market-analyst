import unittest

import pandas as pd

from market_data import (
    aggregate_complete_utc_weeks,
    calculate_indicators,
    parse_kraken_ohlc_payload,
    validate_ohlcv,
)


class MarketDataTests(unittest.TestCase):
    def test_parser_excludes_forming_candle(self):
        payload = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    [1767225600, "100", "110", "95", "105", "102", "12", 20],
                    [1767230000, "105", "112", "101", "108", "106", "14", 22],
                    [1767234400, "108", "115", "104", "113", "110", "16", 24],
                ],
                "last": 1767234400,
            },
        }
        frame = parse_kraken_ohlc_payload(payload)
        self.assertEqual(len(frame), 2)
        self.assertEqual(float(frame.iloc[-1]["close"]), 108.0)

    def test_weekly_aggregation_uses_only_complete_utc_weeks(self):
        idx = pd.date_range("2026-01-05", periods=8, freq="D", tz="UTC")
        daily = pd.DataFrame(
            {
                "open": range(100, 108),
                "high": range(110, 118),
                "low": range(90, 98),
                "close": range(105, 113),
                "volume": [1.0] * 8,
                "trades": [10] * 8,
            },
            index=idx,
        )
        now = pd.Timestamp("2026-01-12T00:00:00Z")
        weekly = aggregate_complete_utc_weeks(daily, now=now)
        self.assertEqual(len(weekly), 1)
        self.assertEqual(weekly.index[0], pd.Timestamp("2026-01-05T00:00:00Z"))
        self.assertEqual(float(weekly.iloc[0]["volume"]), 7.0)
        self.assertEqual(float(weekly.iloc[0]["high"]), 116.0)

    def test_validation_detects_invalid_ohlc(self):
        idx = pd.date_range("2026-01-01", periods=2, freq="D", tz="UTC")
        frame = pd.DataFrame(
            {
                "open": [100.0, 100.0],
                "high": [99.0, 105.0],
                "low": [95.0, 98.0],
                "close": [98.0, 103.0],
                "volume": [1.0, 1.0],
                "trades": [5.0, 5.0],
            },
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-03T00:00:00Z")
        )
        self.assertTrue(any("high" in item.lower() for item in errors))

    def test_rsi_handles_zero_loss_and_flat_series(self):
        idx = pd.date_range("2026-01-01", periods=40, freq="D", tz="UTC")
        rising = pd.DataFrame(
            {
                "open": range(100, 140),
                "high": range(101, 141),
                "low": range(99, 139),
                "close": range(100, 140),
                "volume": [1.0] * 40,
                "trades": [1] * 40,
            },
            index=idx,
        )
        rising_result = calculate_indicators(rising)
        self.assertEqual(float(rising_result["RSI14"].iloc[-1]), 100.0)

        flat = rising.copy()
        for col in ("open", "high", "low", "close"):
            flat[col] = 100.0
        flat_result = calculate_indicators(flat)
        self.assertEqual(float(flat_result["RSI14"].iloc[-1]), 50.0)


    def test_parser_rejects_invalid_timestamp(self):
        payload = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    ["not-a-timestamp", "100", "110", "95", "105", "102", "12", 20],
                    [1767230000, "105", "112", "101", "108", "106", "14", 22],
                    [1767234400, "108", "115", "104", "113", "110", "16", 24],
                ],
                "last": 1767234400,
            },
        }
        with self.assertRaises(RuntimeError):
            parse_kraken_ohlc_payload(payload)

    def test_validation_detects_future_candle(self):
        idx = pd.DatetimeIndex([pd.Timestamp("2026-01-03T00:00:00Z")])
        frame = pd.DataFrame(
            {"open": [100.0], "high": [105.0], "low": [95.0],
             "close": [102.0], "volume": [1.0], "trades": [5.0]},
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-01T00:00:00Z")
        )
        self.assertTrue(any("future" in item.lower() for item in errors))


    def test_validation_detects_duplicate_timestamps(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2026-01-01T00:00:00Z"),
            pd.Timestamp("2026-01-01T00:00:00Z"),
        ])
        frame = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [105.0, 106.0],
                "low": [95.0, 96.0],
                "close": [102.0, 103.0],
                "volume": [1.0, 1.0],
                "trades": [5.0, 6.0],
            },
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-03T00:00:00Z")
        )
        self.assertTrue(any("duplicate" in item.lower() for item in errors))


if __name__ == "__main__":
    unittest.main()
