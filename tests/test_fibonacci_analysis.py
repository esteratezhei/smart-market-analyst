import unittest

import numpy as np
import pandas as pd

from fibonacci_analysis import calculate_fibonacci_context


def fixture(direction="up"):
    index = pd.date_range("2024-01-01", periods=20, freq="4h", tz="UTC")
    candles = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
        index=index,
    )
    structure = pd.DataFrame(index=index)
    structure["swing_high"] = np.nan
    structure["swing_low"] = np.nan
    structure["swing_high_pivot_time"] = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
    structure["swing_low_pivot_time"] = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
    if direction == "up":
        candles.loc[index[2], "low"] = 95.0
        candles.loc[index[5], "high"] = 105.0
        structure.loc[index[3], ["swing_low", "swing_low_pivot_time"]] = [95.0, index[2]]
        structure.loc[index[6], ["swing_high", "swing_high_pivot_time"]] = [105.0, index[5]]
    else:
        candles.loc[index[2], "high"] = 105.0
        candles.loc[index[5], "low"] = 95.0
        structure.loc[index[3], ["swing_high", "swing_high_pivot_time"]] = [105.0, index[2]]
        structure.loc[index[6], ["swing_low", "swing_low_pivot_time"]] = [95.0, index[5]]
    return candles, structure


class FibonacciContextTests(unittest.TestCase):
    def test_up_impulse_levels_only_appear_after_both_pivots_confirm(self):
        candles, structure = fixture("up")
        result = calculate_fibonacci_context(candles, structure)
        self.assertEqual(result["swing_direction"].iloc[6], "")
        self.assertEqual(result["swing_direction"].iloc[7], "UP")
        self.assertAlmostEqual(result["retracement_0_500"].iloc[7], 100.0)
        self.assertAlmostEqual(result["extension_1_272"].iloc[7], 107.72)
        self.assertFalse(pd.isna(result["time_0_618"].iloc[7]))

    def test_down_impulse_levels(self):
        candles, structure = fixture("down")
        result = calculate_fibonacci_context(candles, structure)
        self.assertEqual(result["swing_direction"].iloc[7], "DOWN")
        self.assertAlmostEqual(result["retracement_0_500"].iloc[7], 100.0)
        self.assertAlmostEqual(result["extension_1_272"].iloc[7], 92.28)

    def test_prior_outputs_are_invariant_to_future_changes(self):
        candles, structure = fixture("up")
        first = calculate_fibonacci_context(candles, structure)
        changed = candles.copy()
        changed.iloc[12:, :] *= 1.03
        second = calculate_fibonacci_context(changed, structure)
        pd.testing.assert_frame_equal(first.iloc[:12], second.iloc[:12])

    def test_rejects_mismatched_structure_index(self):
        candles, structure = fixture("up")
        structure.index = structure.index + pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):
            calculate_fibonacci_context(candles, structure)


if __name__ == "__main__":
    unittest.main()
