import unittest

import numpy as np
import pandas as pd

from support_resistance import calculate_support_resistance


def fixture():
    index = pd.date_range("2024-01-01", periods=20, freq="4h", tz="UTC")
    candles = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
        index=index,
    )
    candles.loc[index[2], "high"] = 105.0
    candles.loc[index[5], "high"] = 105.2
    candles.loc[index[3], "low"] = 95.0
    candles.loc[index[6], "low"] = 95.2
    structure = pd.DataFrame(index=index)
    structure["swing_high"] = np.nan
    structure["swing_low"] = np.nan
    structure["swing_high_pivot_time"] = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
    structure["swing_low_pivot_time"] = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
    structure.loc[index[3], ["swing_high", "swing_high_pivot_time"]] = [105.0, index[2]]
    structure.loc[index[4], ["swing_low", "swing_low_pivot_time"]] = [95.0, index[3]]
    structure.loc[index[6], ["swing_high", "swing_high_pivot_time"]] = [105.2, index[5]]
    structure.loc[index[7], ["swing_low", "swing_low_pivot_time"]] = [95.2, index[6]]
    return candles, structure


class SupportResistanceTests(unittest.TestCase):
    def test_clusters_confirmed_pivots_and_excludes_same_bar_confirmation(self):
        candles, structure = fixture()
        result = calculate_support_resistance(
            candles, structure, atr_period=2, tolerance_atr=0.5, minimum_touches=2
        )
        self.assertTrue(np.isnan(result["support"].iloc[7]))
        self.assertAlmostEqual(result["support"].iloc[8], 95.1)
        self.assertAlmostEqual(result["resistance"].iloc[8], 105.1)
        self.assertEqual(result["support_touches"].iloc[8], 2)
        self.assertEqual(result["resistance_touches"].iloc[8], 2)

    def test_prior_outputs_are_invariant_to_future_changes(self):
        candles, structure = fixture()
        first = calculate_support_resistance(
            candles, structure, atr_period=2, tolerance_atr=0.5
        )
        changed = candles.copy()
        changed.iloc[12:, :] *= 1.05
        second = calculate_support_resistance(
            changed, structure, atr_period=2, tolerance_atr=0.5
        )
        pd.testing.assert_frame_equal(first.iloc[:12], second.iloc[:12])

    def test_rejects_mismatched_structure_index(self):
        candles, structure = fixture()
        structure.index = structure.index + pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):
            calculate_support_resistance(candles, structure, atr_period=2)


if __name__ == "__main__":
    unittest.main()
