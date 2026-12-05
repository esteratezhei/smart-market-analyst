import unittest

import pandas as pd

from cycle_strategy import cycle_choch_long_flat


class CycleChochStrategyTests(unittest.TestCase):
    def test_only_confirmed_choch_events_change_exposure(self):
        index = pd.date_range("2024-01-01", periods=7, freq="D", tz="UTC")
        structure = pd.DataFrame(
            {"structure_event": ["", "BOS_UP", "CHOCH_UP", "BOS_DOWN", "", "CHOCH_DOWN", "CHOCH_UP"]},
            index=index,
        )
        result = cycle_choch_long_flat(structure)
        self.assertEqual(result.tolist(), [0, 0, 1, 1, 1, 0, 1])

    def test_rejects_duplicate_or_naive_timestamps(self):
        index = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
        frame = pd.DataFrame({"structure_event": ["", "CHOCH_UP"]}, index=index)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            cycle_choch_long_flat(frame)

    def test_rejects_missing_event_column(self):
        index = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
        with self.assertRaisesRegex(ValueError, "structure_event"):
            cycle_choch_long_flat(pd.DataFrame({"x": [1, 2]}, index=index))
