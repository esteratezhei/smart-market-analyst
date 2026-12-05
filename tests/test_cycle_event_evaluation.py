import unittest

import pandas as pd

from scripts.evaluate_btc_cycle_events import filter_events_by_pivot_window


class EventPivotWindowTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame({
            "pivot_time": pd.to_datetime([
                "2021-12-31T00:00:00Z",
                "2022-01-01T00:00:00Z",
                "2023-06-01T00:00:00Z",
            ], utc=True),
            "turn_type": ["potential_bottom", "potential_top", "potential_bottom"],
        })

    def test_uses_half_open_utc_pivot_window(self):
        result = filter_events_by_pivot_window(
            self.events,
            pd.Timestamp("2022-01-01", tz="UTC"),
            pd.Timestamp("2023-01-01", tz="UTC"),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["turn_type"], "potential_top")

    def test_rejects_timezone_naive_window(self):
        with self.assertRaises(ValueError):
            filter_events_by_pivot_window(
                self.events,
                pd.Timestamp("2022-01-01"),
                pd.Timestamp("2023-01-01", tz="UTC"),
            )

    def test_rejects_reversed_window(self):
        with self.assertRaises(ValueError):
            filter_events_by_pivot_window(
                self.events,
                pd.Timestamp("2023-01-01", tz="UTC"),
                pd.Timestamp("2022-01-01", tz="UTC"),
            )

    def test_rejects_missing_pivot_time(self):
        with self.assertRaises(ValueError):
            filter_events_by_pivot_window(
                pd.DataFrame({"turn_type": ["potential_bottom"]}),
                pd.Timestamp("2022-01-01", tz="UTC"),
                pd.Timestamp("2023-01-01", tz="UTC"),
            )


if __name__ == "__main__":
    unittest.main()
