import unittest

import numpy as np
import pandas as pd

from liquidity_proxies import detect_liquidity_proxies


def candles(n=30):
    index = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0},
        index=index,
    )
    return frame


class LiquidityProxyTests(unittest.TestCase):
    def test_detects_equal_high_sweep_only_after_both_pivots_confirm(self):
        frame = candles()
        frame.loc[frame.index[6], "high"] = 110.0
        frame.loc[frame.index[14], "high"] = 110.2
        frame.loc[frame.index[18], ["open", "high", "low", "close"]] = [
            105.0, 111.0, 104.5, 109.0
        ]
        result = detect_liquidity_proxies(
            frame, left_bars=2, right_bars=2, pool_tolerance_atr=0.6
        )
        self.assertEqual(result["liquidity_event"].iloc[18], "BUY_SIDE_SWEEP")
        self.assertAlmostEqual(result["liquidity_level"].iloc[18], 110.1, places=5)
        self.assertLess(result["pool_confirmed_at"].iloc[18], frame.index[18])

    def test_detects_equal_low_sweep(self):
        frame = candles()
        frame.loc[frame.index[6], "low"] = 100.0
        frame.loc[frame.index[14], "low"] = 100.2
        frame.loc[frame.index[18], ["open", "high", "low", "close"]] = [
            105.0, 105.5, 99.0, 101.0
        ]
        result = detect_liquidity_proxies(
            frame, left_bars=2, right_bars=2, pool_tolerance_atr=0.6
        )
        self.assertEqual(result["liquidity_event"].iloc[18], "SELL_SIDE_SWEEP")
        self.assertAlmostEqual(result["liquidity_level"].iloc[18], 100.1, places=5)

    def test_swept_pool_is_not_reused_without_a_new_pivot_pair(self):
        frame = candles()
        frame.loc[frame.index[6], "high"] = 110.0
        frame.loc[frame.index[14], "high"] = 110.2
        frame.loc[frame.index[18], ["open", "high", "low", "close"]] = [
            105.0, 115.0, 104.5, 109.0
        ]
        frame.loc[frame.index[22], ["open", "high", "low", "close"]] = [
            105.0, 111.0, 104.5, 109.0
        ]
        result = detect_liquidity_proxies(
            frame, left_bars=2, right_bars=2, pool_tolerance_atr=0.6
        )
        self.assertEqual(result["liquidity_event"].iloc[18], "BUY_SIDE_SWEEP")
        self.assertEqual(result["liquidity_event"].iloc[22], "")

    def test_detects_three_candle_fvg_only_at_third_close(self):
        frame = candles()
        frame.loc[frame.index[13], ["open", "high", "low", "close"]] = [
            100.5, 101.0, 99.5, 100.0
        ]
        frame.loc[frame.index[15], ["open", "high", "low", "close"]] = [
            102.2, 103.0, 102.0, 102.8
        ]
        result = detect_liquidity_proxies(frame)
        self.assertEqual(result["fvg_event"].iloc[15], "BULLISH_FVG")
        self.assertGreater(result["fvg_size_atr"].iloc[15], 0)
        self.assertEqual(result["fvg_event"].iloc[14], "")

    def test_prior_outputs_are_invariant_to_future_candle_changes(self):
        frame = candles()
        first = detect_liquidity_proxies(frame)
        changed = frame.copy()
        changed.iloc[20:, :] = changed.iloc[20:, :] * 1.03
        second = detect_liquidity_proxies(changed)
        pd.testing.assert_frame_equal(first.iloc[:20], second.iloc[:20])

    def test_rejects_invalid_ohlc(self):
        frame = candles()
        frame.iloc[10, frame.columns.get_loc("high")] = 100.0
        with self.assertRaises(ValueError):
            detect_liquidity_proxies(frame)


if __name__ == "__main__":
    unittest.main()
