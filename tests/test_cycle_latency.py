import unittest

import pandas as pd

from cycle_latency import summarize_detection_latency


class DetectionLatencyTests(unittest.TestCase):
    def test_summarizes_latency_by_turn_type(self):
        events = pd.DataFrame({
            "turn_type": ["potential_bottom", "potential_bottom", "potential_top"],
            "pivot_time": pd.to_datetime([
                "2024-01-01T00:00:00Z",
                "2024-01-11T00:00:00Z",
                "2024-02-01T00:00:00Z",
            ], utc=True),
            "reversal_confirmed_at": pd.to_datetime([
                "2024-01-08T00:00:00Z",
                "2024-01-21T00:00:00Z",
                "2024-02-11T00:00:00Z",
            ], utc=True),
        })
        result = summarize_detection_latency(events)
        self.assertEqual(result["overall"]["events"], 3)
        self.assertEqual(result["overall"]["median_days"], 10.0)
        self.assertEqual(
            result["by_turn_type"]["potential_bottom"]["median_days"], 8.5
        )
        self.assertEqual(
            result["by_turn_type"]["potential_top"]["median_days"], 10.0
        )

    def test_rejects_confirmation_before_pivot(self):
        events = pd.DataFrame({
            "turn_type": ["potential_bottom"],
            "pivot_time": pd.to_datetime(["2024-01-02T00:00:00Z"], utc=True),
            "reversal_confirmed_at": pd.to_datetime(
                ["2024-01-01T00:00:00Z"], utc=True
            ),
        })
        with self.assertRaises(ValueError):
            summarize_detection_latency(events)

    def test_rejects_unknown_turn_type(self):
        events = pd.DataFrame({
            "turn_type": ["unknown"],
            "pivot_time": pd.to_datetime(["2024-01-01T00:00:00Z"], utc=True),
            "reversal_confirmed_at": pd.to_datetime(
                ["2024-01-02T00:00:00Z"], utc=True
            ),
        })
        with self.assertRaises(ValueError):
            summarize_detection_latency(events)


if __name__ == "__main__":
    unittest.main()
