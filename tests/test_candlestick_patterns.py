import unittest

import pandas as pd

from candlestick_patterns import detect_candlestick_patterns


def base_frame(n=30):
    index = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    close = [110 - i * 0.2 for i in range(n)]
    frame = pd.DataFrame(index=index)
    frame["open"] = [v + 0.1 for v in close]
    frame["close"] = close
    frame["high"] = frame[["open", "close"]].max(axis=1) + 0.4
    frame["low"] = frame[["open", "close"]].min(axis=1) - 0.4
    return frame


class CandlestickPatternTests(unittest.TestCase):
    def test_detects_doji(self):
        frame = base_frame()
        frame.loc[frame.index[10], ["open", "high", "low", "close"]] = [
            108.0, 109.0, 107.0, 108.02
        ]
        result = detect_candlestick_patterns(frame)
        self.assertIn("DOJI", result["candle_patterns"].iloc[10])

    def test_detects_hammer_with_prior_downtrend_context(self):
        frame = base_frame()
        frame.loc[frame.index[20], ["open", "high", "low", "close"]] = [
            105.0, 105.5, 102.5, 105.4
        ]
        result = detect_candlestick_patterns(frame)
        self.assertIn("HAMMER", result["candle_patterns"].iloc[20])
        self.assertEqual(result["trend_context"].iloc[20], "DOWN")
        self.assertEqual(result["pattern_direction"].iloc[20], 1)

    def test_detects_bullish_engulfing_in_downtrend(self):
        frame = base_frame()
        frame.loc[frame.index[19], ["open", "high", "low", "close"]] = [
            106.0, 106.1, 104.8, 105.0
        ]
        frame.loc[frame.index[20], ["open", "high", "low", "close"]] = [
            104.8, 106.3, 104.7, 106.2
        ]
        result = detect_candlestick_patterns(frame)
        self.assertIn("BULLISH_ENGULFING", result["candle_patterns"].iloc[20])

    def test_prior_outputs_are_invariant_to_future_changes(self):
        frame = base_frame()
        first = detect_candlestick_patterns(frame)
        changed = frame.copy()
        changed.iloc[21:, :] *= 1.04
        second = detect_candlestick_patterns(changed)
        pd.testing.assert_frame_equal(first.iloc[:21], second.iloc[:21])

    def test_rejects_invalid_ohlc(self):
        frame = base_frame()
        frame.iloc[10, frame.columns.get_loc("high")] = 1.0
        with self.assertRaises(ValueError):
            detect_candlestick_patterns(frame)


if __name__ == "__main__":
    unittest.main()
