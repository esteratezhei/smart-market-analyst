import unittest

import numpy as np
import pandas as pd

from chart_patterns import detect_double_patterns


class DoublePatternTests(unittest.TestCase):
    def _frame(self, highs, lows, closes):
        closes = np.asarray(closes, dtype=float)
        idx = pd.date_range("2024-01-01", periods=len(closes), freq="D", tz="UTC")
        return pd.DataFrame({
            "open": closes,
            "high": np.asarray(highs, dtype=float),
            "low": np.asarray(lows, dtype=float),
            "close": closes,
        }, index=idx)

    def test_double_top_only_completes_after_second_pivot_confirmation(self):
        frame = self._frame(
            [10.5, 12, 11, 9, 10, 12, 11, 10, 9],
            [9.5, 10, 9, 7, 8, 10, 9, 6, 5],
            [10, 11, 10, 8, 9, 11, 10, 6.5, 5.5],
        )
        result = detect_double_patterns(
            frame, left_bars=1, right_bars=1, min_separation=3,
            max_separation=10, similarity_atr=1.5, min_depth_atr=0.5,
        )
        events = result.index[result["pattern_event"] == "DOUBLE_TOP_BREAK"]
        self.assertEqual(len(events), 1)
        event_i = frame.index.get_loc(events[0])
        confirmed_at = result["second_pivot_confirmed_at"].iloc[event_i]
        self.assertLess(confirmed_at, events[0])
        self.assertLess(result["measured_target"].iloc[event_i],
                        result["neckline"].iloc[event_i])

    def test_double_bottom_only_completes_after_neckline_break(self):
        frame = self._frame(
            [10.5, 10, 11, 15, 14, 10, 11, 16, 17],
            [9.5, 8, 9, 13, 11, 8, 9, 9, 10],
            [10, 9, 10, 14, 12, 9, 10, 15.5, 16.5],
        )
        result = detect_double_patterns(
            frame, left_bars=1, right_bars=1, min_separation=3,
            max_separation=10, similarity_atr=1.5, min_depth_atr=0.5,
        )
        events = result.index[result["pattern_event"] == "DOUBLE_BOTTOM_BREAK"]
        self.assertEqual(len(events), 1)
        event_i = frame.index.get_loc(events[0])
        confirmed_at = result["second_pivot_confirmed_at"].iloc[event_i]
        self.assertLess(confirmed_at, events[0])
        self.assertGreater(result["measured_target"].iloc[event_i],
                           result["neckline"].iloc[event_i])

    def test_future_changes_do_not_rewrite_prior_pattern_outputs(self):
        frame = self._frame(
            [10.5, 12, 11, 9, 10, 12, 11, 10, 9],
            [9.5, 10, 9, 7, 8, 10, 9, 6, 5],
            [10, 11, 10, 8, 9, 11, 10, 6.5, 5.5],
        )
        baseline = detect_double_patterns(
            frame, left_bars=1, right_bars=1, min_separation=3,
            max_separation=10, similarity_atr=1.5, min_depth_atr=0.5,
        )
        altered = frame.copy()
        altered.iloc[-1, altered.columns.get_loc("close")] = 8.5
        altered.iloc[-1, altered.columns.get_loc("open")] = 8.5
        altered.iloc[-1, altered.columns.get_loc("high")] = 9
        altered.iloc[-1, altered.columns.get_loc("low")] = 8
        changed = detect_double_patterns(
            altered, left_bars=1, right_bars=1, min_separation=3,
            max_separation=10, similarity_atr=1.5, min_depth_atr=0.5,
        )
        pd.testing.assert_frame_equal(baseline.iloc[:-1], changed.iloc[:-1])

    def test_rejects_naive_timestamps_and_bad_ohlc(self):
        frame = self._frame([11, 12, 11], [9, 10, 9], [10, 11, 10])
        frame.index = frame.index.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            detect_double_patterns(frame)
        frame = self._frame([11, 12, 11], [9, 10, 9], [10, 11, 10])
        frame.iloc[0, frame.columns.get_loc("high")] = 1
        with self.assertRaisesRegex(ValueError, "high relationship"):
            detect_double_patterns(frame)


if __name__ == "__main__":
    unittest.main()
