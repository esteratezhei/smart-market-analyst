import unittest

import pandas as pd

from triangle_patterns import detect_triangle_patterns


def converging_frame(n=55):
    index = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
        index=index,
    )
    for i, value in zip((8, 18, 28, 38), (120, 116, 112, 108)):
        frame.loc[index[i], "high"] = value
    for i, value in zip((13, 23, 33, 43), (80, 84, 88, 92)):
        frame.loc[index[i], "low"] = value
    return frame


class TrianglePatternTests(unittest.TestCase):
    def test_detects_symmetrical_triangle_only_after_confirmed_pivots(self):
        frame = converging_frame()
        result = detect_triangle_patterns(frame, left_bars=2, right_bars=2)
        self.assertIn("SYMMETRICAL_TRIANGLE", result["triangle_state"].iloc[46])

    def test_breakout_is_reported_at_close_after_prior_geometry(self):
        frame = converging_frame()
        frame.loc[frame.index[46], ["open", "high", "low", "close"]] = [
            100.0, 111.0, 99.5, 110.0
        ]
        result = detect_triangle_patterns(frame, left_bars=2, right_bars=2)
        self.assertEqual(
            result["triangle_event"].iloc[46],
            "SYMMETRICAL_TRIANGLE_BREAK_UP",
        )

    def test_prior_outputs_are_invariant_to_future_changes(self):
        frame = converging_frame()
        first = detect_triangle_patterns(frame, left_bars=2, right_bars=2)
        changed = frame.copy()
        changed.iloc[40:, :] *= 1.03
        second = detect_triangle_patterns(changed, left_bars=2, right_bars=2)
        pd.testing.assert_frame_equal(first.iloc[:40], second.iloc[:40])

    def test_rejects_invalid_ohlc(self):
        frame = converging_frame()
        frame.iloc[10, frame.columns.get_loc("high")] = 1.0
        with self.assertRaises(ValueError):
            detect_triangle_patterns(frame)


if __name__ == "__main__":
    unittest.main()
