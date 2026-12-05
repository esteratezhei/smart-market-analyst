import unittest

import pandas as pd

from head_shoulders import detect_head_shoulders


def head_shoulders_frame():
    index = pd.date_range("2024-01-01", periods=40, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
        index=index,
    )
    for i, value in ((5, 110.0), (15, 120.0), (25, 111.0)):
        frame.loc[index[i], "high"] = value
    for i, value in ((10, 95.0), (20, 96.0)):
        frame.loc[index[i], "low"] = value
    frame.loc[index[29], ["open", "high", "low", "close"]] = [99.0, 100.0, 93.0, 94.0]
    return frame


class HeadShouldersTests(unittest.TestCase):
    def test_top_pattern_breaks_only_after_right_shoulder_confirmation(self):
        frame = head_shoulders_frame()
        result = detect_head_shoulders(frame, left_bars=3, right_bars=3)
        self.assertEqual(result["pattern_event"].iloc[28], "")
        self.assertEqual(
            result["pattern_event"].iloc[29],
            "HEAD_AND_SHOULDERS_BREAK_DOWN",
        )
        self.assertLess(result["measured_target"].iloc[29], result["neckline"].iloc[29])

    def test_inverse_pattern_breaks_up_after_confirmed_right_shoulder(self):
        index = pd.date_range("2024-01-01", periods=40, freq="4h", tz="UTC")
        frame = pd.DataFrame(
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
            index=index,
        )
        for i, value in ((5, 90.0), (15, 80.0), (25, 89.0)):
            frame.loc[index[i], "low"] = value
        for i, value in ((10, 105.0), (20, 104.0)):
            frame.loc[index[i], "high"] = value
        frame.loc[index[29], ["open", "high", "low", "close"]] = [101.0, 107.0, 100.0, 106.0]
        result = detect_head_shoulders(frame, left_bars=3, right_bars=3)
        self.assertEqual(
            result["pattern_event"].iloc[29],
            "INVERSE_HEAD_AND_SHOULDERS_BREAK_UP",
        )
        self.assertGreater(result["measured_target"].iloc[29], result["neckline"].iloc[29])

    def test_prior_outputs_are_invariant_to_future_changes(self):
        frame = head_shoulders_frame()
        first = detect_head_shoulders(frame, left_bars=3, right_bars=3)
        changed = frame.copy()
        changed.iloc[32:, :] *= 1.04
        second = detect_head_shoulders(changed, left_bars=3, right_bars=3)
        pd.testing.assert_frame_equal(first.iloc[:32], second.iloc[:32])

    def test_rejects_invalid_ohlc(self):
        frame = head_shoulders_frame()
        frame.iloc[8, frame.columns.get_loc("high")] = 1.0
        with self.assertRaises(ValueError):
            detect_head_shoulders(frame)


if __name__ == "__main__":
    unittest.main()
