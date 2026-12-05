import unittest

import pandas as pd

from cycle_validation import evaluate_turn_predictions, label_major_turns


class MajorTurnLabelTests(unittest.TestCase):
    def _synthetic_cycle(self):
        index = pd.date_range("2020-01-01", periods=400, freq="D", tz="UTC")
        first = pd.Series(range(100, 49, -1), dtype=float)
        second = pd.Series(range(50, 151), dtype=float)
        third = pd.Series(range(150, 0, -1), dtype=float).iloc[:149]
        close = pd.concat([first, second.iloc[1:], third.iloc[1:]], ignore_index=True)
        close = close.iloc[:len(index)].reset_index(drop=True)
        if len(close) < len(index):
            close = pd.concat([close, pd.Series([90.] * (len(index) - len(close)))], ignore_index=True)
        close = close.astype(float)
        return pd.DataFrame({
            "open": close.to_numpy(),
            "high": (close * 1.01).to_numpy(),
            "low": (close * 0.99).to_numpy(),
            "close": close.to_numpy(),
            "volume": 1.0,
        }, index=index)

    def test_labels_only_major_local_extrema_with_future_reversal(self):
        candles = self._synthetic_cycle()
        labels = label_major_turns(
            candles,
            left_window_days=20,
            right_window_days=20,
            forward_horizon_days=120,
            minimum_reversal_pct=0.25,
            minimum_separation_days=60,
        )
        self.assertIn("potential_bottom", set(labels["turn_type"]))
        self.assertIn("potential_top", set(labels["turn_type"]))
        self.assertTrue((labels["label_confirmed_at"] > labels["pivot_time"]).all())

    def test_requires_full_forward_horizon(self):
        candles = self._synthetic_cycle().iloc[:100]
        labels = label_major_turns(
            candles, left_window_days=10, right_window_days=10,
            forward_horizon_days=180,
        )
        self.assertTrue(labels.empty)

    def test_rejects_bad_reversal_threshold(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            label_major_turns(self._synthetic_cycle(), minimum_reversal_pct=1.0)


class TurnEvaluationTests(unittest.TestCase):
    def test_matches_each_prediction_to_at_most_one_reference_turn(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-01T00:00:00Z", "pivot_price": 100.},
        ])
        predictions = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 102., "reversal_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-06T00:00:00Z",
             "pivot_price": 101., "reversal_confirmed_at": "2020-01-11T00:00:00Z"},
        ])
        result = evaluate_turn_predictions(predictions, labels, maximum_time_error_days=10)
        bottom = result["by_turn_type"]["potential_bottom"]
        self.assertEqual(bottom["matched"], 1)
        self.assertEqual(bottom["false_positives"], 1)
        self.assertEqual(bottom["missed_reference_turns"], 0)
        self.assertEqual(bottom["median_absolute_time_error_days"], 4.0)
        self.assertEqual(bottom["median_signed_confirmation_lag_days"], 9.0)

    def test_matching_maximizes_valid_pairs_before_minimizing_error(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-02T00:00:00Z", "pivot_price": 100.},
            {"turn_type": "potential_bottom", "pivot_time": "2019-12-29T00:00:00Z", "pivot_price": 100.},
        ])
        predictions = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-01T00:00:00Z",
             "pivot_price": 100., "reversal_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 100., "reversal_confirmed_at": "2020-01-12T00:00:00Z"},
        ])
        result = evaluate_turn_predictions(predictions, labels, maximum_time_error_days=3)
        bottom = result["by_turn_type"]["potential_bottom"]
        self.assertEqual(bottom["matched"], 2)

    def test_unmatched_events_have_no_fabricated_error_metrics(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_top", "pivot_time": "2020-01-01T00:00:00Z", "pivot_price": 100.},
        ])
        predictions = pd.DataFrame(columns=[
            "turn_type", "pivot_time", "pivot_price", "reversal_confirmed_at"
        ])
        result = evaluate_turn_predictions(predictions, labels)
        top = result["by_turn_type"]["potential_top"]
        self.assertEqual(top["missed_reference_turns"], 1)
        self.assertIsNone(top["median_absolute_price_error_pct"])


if __name__ == "__main__":
    unittest.main()
