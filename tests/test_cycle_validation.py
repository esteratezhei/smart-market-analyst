import unittest

import pandas as pd

from cycle_validation import (
    evaluate_turn_predictions, label_directional_change_turns, label_major_turns,
    wilson_interval, block_bootstrap_turn_metrics,
)
from scripts.evaluate_btc_cycle_events import (
    apply_confirmation_cooldown, filter_predictions_known_by,
    filter_reference_labels_known_by,
)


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
        # The reference cannot be known until both the right-side local window
        # and the forward reversal condition have completed.
        self.assertTrue((
            labels["label_confirmed_at"] >= labels["pivot_time"] + pd.Timedelta(days=180)
        ).all())
        # The selected extreme is not knowable until the separation cluster
        # and the full forward horizon of any competing candidate have matured.
        self.assertTrue((
            labels["label_confirmed_at"] >= labels["pivot_time"] + pd.Timedelta(days=180)
        ).all())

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

    def test_directional_change_labels_use_close_only_confirmed_reversals(self):
        index = pd.date_range("2022-01-01", periods=9, freq="D", tz="UTC")
        close = [100, 90, 80, 90, 100, 110, 100, 90, 80]
        candles = pd.DataFrame({
            "open": close, "high": [x * 1.05 for x in close],
            "low": [x * 0.95 for x in close], "close": close,
        }, index=index)
        labels = label_directional_change_turns(candles, reversal_pct=0.20)
        self.assertEqual(labels["turn_type"].tolist(), [
            "potential_bottom", "potential_top"
        ])
        self.assertEqual(labels.iloc[0]["pivot_price"], 80.0)
        self.assertEqual(labels.iloc[0]["pivot_time"], index[2])
        self.assertGreater(labels.iloc[0]["label_confirmed_at"], labels.iloc[0]["pivot_time"])

    def test_directional_change_rejects_invalid_threshold(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            label_directional_change_turns(self._synthetic_cycle(), reversal_pct=0)


class TurnEvaluationTests(unittest.TestCase):
    def test_matches_each_prediction_to_at_most_one_reference_turn(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-01T00:00:00Z", "pivot_price": 100.,
             "label_confirmed_at": "2020-01-08T00:00:00Z"},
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
        self.assertEqual(bottom["median_prediction_vs_label_confirmation_days"], 2.0)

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

    def test_rejects_prediction_confirmed_before_its_pivot(self):
        predictions = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-10T00:00:00Z",
             "pivot_price": 100., "reversal_confirmed_at": "2020-01-09T00:00:00Z"},
        ])
        labels = pd.DataFrame(columns=["turn_type", "pivot_time", "pivot_price"])
        with self.assertRaisesRegex(ValueError, "confirmation cannot precede"):
            evaluate_turn_predictions(predictions, labels)

    def test_rejects_reference_label_confirmed_before_its_pivot(self):
        predictions = pd.DataFrame(columns=[
            "turn_type", "pivot_time", "pivot_price", "reversal_confirmed_at"
        ])
        labels = pd.DataFrame([
            {"turn_type": "potential_top", "pivot_time": "2020-01-10T00:00:00Z",
             "pivot_price": 110., "label_confirmed_at": "2020-01-09T00:00:00Z"},
        ])
        with self.assertRaisesRegex(ValueError, "label confirmation cannot precede"):
            evaluate_turn_predictions(predictions, labels)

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



class PredictionMaturityTests(unittest.TestCase):
    def test_requires_pivot_and_reversal_confirmation_before_cutoff(self):
        predictions = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 100., "reversal_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 101., "reversal_confirmed_at": "2020-01-20T00:00:00Z"},
            {"turn_type": "potential_top", "pivot_time": "2020-01-16T00:00:00Z",
             "pivot_price": 110., "reversal_confirmed_at": "2020-01-17T00:00:00Z"},
        ])
        result = filter_predictions_known_by(
            predictions, pd.Timestamp("2020-01-15T00:00:00Z")
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["pivot_price"], 100.)

    def test_rejects_timezone_naive_cutoff(self):
        predictions = pd.DataFrame(columns=["pivot_time", "reversal_confirmed_at"])
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            filter_predictions_known_by(predictions, pd.Timestamp("2020-01-15"))


class ReferenceLabelMaturityTests(unittest.TestCase):
    def test_requires_pivot_and_label_confirmation_before_cutoff(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 100., "label_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-12T00:00:00Z",
             "pivot_price": 90., "label_confirmed_at": "2020-01-20T00:00:00Z"},
            {"turn_type": "potential_top", "pivot_time": "2020-01-16T00:00:00Z",
             "pivot_price": 110., "label_confirmed_at": "2020-01-14T00:00:00Z"},
        ])
        result = filter_reference_labels_known_by(
            labels, pd.Timestamp("2020-01-15T00:00:00Z")
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["pivot_price"], 100.)

    def test_rejects_timezone_naive_cutoff(self):
        labels = pd.DataFrame(columns=["pivot_time", "label_confirmed_at"])
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            filter_reference_labels_known_by(labels, pd.Timestamp("2020-01-15"))



class ConfirmationCooldownTests(unittest.TestCase):
    def _predictions(self):
        return pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-01T00:00:00Z",
             "pivot_price": 100., "reversal_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-05T00:00:00Z",
             "pivot_price": 102., "reversal_confirmed_at": "2020-02-01T00:00:00Z"},
            {"turn_type": "potential_top", "pivot_time": "2020-01-06T00:00:00Z",
             "pivot_price": 110., "reversal_confirmed_at": "2020-01-20T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-03-01T00:00:00Z",
             "pivot_price": 90., "reversal_confirmed_at": "2020-04-15T00:00:00Z"},
        ])

    def test_suppresses_only_same_type_events_inside_cooldown(self):
        result = apply_confirmation_cooldown(self._predictions(), 60)
        self.assertEqual(len(result), 3)
        self.assertEqual(
            result["turn_type"].tolist(),
            ["potential_bottom", "potential_top", "potential_bottom"],
        )

    def test_zero_cooldown_preserves_every_row_and_order(self):
        predictions = self._predictions()
        result = apply_confirmation_cooldown(predictions, 0)
        pd.testing.assert_frame_equal(result, predictions)

    def test_negative_or_non_integer_cooldown_is_rejected(self):
        for value in (-1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                apply_confirmation_cooldown(self._predictions(), value)

    def test_missing_confirmation_time_is_rejected(self):
        predictions = self._predictions()
        predictions.loc[0, "reversal_confirmed_at"] = None
        with self.assertRaises(ValueError):
            apply_confirmation_cooldown(predictions, 30)




class WilsonIntervalTests(unittest.TestCase):
    def test_interval_is_bounded_and_contains_observed_rate(self):
        interval = wilson_interval(7, 10)
        self.assertEqual(len(interval), 2)
        self.assertLessEqual(interval[0], 0.7)
        self.assertGreaterEqual(interval[1], 0.7)
        self.assertGreaterEqual(interval[0], 0.0)
        self.assertLessEqual(interval[1], 1.0)

    def test_zero_trials_returns_none(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_rejects_invalid_counts(self):
        for successes, trials in ((-1, 4), (5, 4), (1, -1), (1.5, 4)):
            with self.subTest(successes=successes, trials=trials), self.assertRaises(ValueError):
                wilson_interval(successes, trials)

    def test_event_metrics_include_precision_and_recall_uncertainty(self):
        labels = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-01T00:00:00Z", "pivot_price": 100.},
            {"turn_type": "potential_bottom", "pivot_time": "2020-03-01T00:00:00Z", "pivot_price": 90.},
        ])
        predictions = pd.DataFrame([
            {"turn_type": "potential_bottom", "pivot_time": "2020-01-02T00:00:00Z",
             "pivot_price": 101., "reversal_confirmed_at": "2020-01-10T00:00:00Z"},
            {"turn_type": "potential_bottom", "pivot_time": "2020-06-01T00:00:00Z",
             "pivot_price": 80., "reversal_confirmed_at": "2020-06-10T00:00:00Z"},
        ])
        metrics = evaluate_turn_predictions(
            predictions, labels, maximum_time_error_days=5
        )["by_turn_type"]["potential_bottom"]
        self.assertEqual(metrics["matched"], 1)
        self.assertEqual(metrics["precision_wilson_95"], wilson_interval(1, 2))
        self.assertEqual(metrics["recall_wilson_95"], wilson_interval(1, 2))


class BlockBootstrapTests(unittest.TestCase):
    def _events(self):
        labels = pd.DataFrame([
            {"turn_type": kind, "pivot_time": f"2020-{month:02d}-{day:02d}T00:00:00Z",
             "pivot_price": price}
            for month in range(1, 13)
            for kind, day, price in (
                ("potential_bottom", 10, 100.),
                ("potential_top", 20, 120.),
            )
        ])
        predictions = pd.DataFrame([
            {"turn_type": kind, "pivot_time": f"2020-{month:02d}-{day + 1:02d}T00:00:00Z",
             "pivot_price": price + 1., "reversal_confirmed_at": f"2020-{month:02d}-28T00:00:00Z"}
            for month in range(1, 13)
            for kind, day, price in (
                ("potential_bottom", 10, 100.),
                ("potential_top", 20, 120.),
            )
        ])
        return predictions, labels

    def test_block_bootstrap_is_reproducible_and_returns_bounded_metrics(self):
        predictions, labels = self._events()
        first = block_bootstrap_turn_metrics(
            predictions, labels, maximum_time_error_days=2,
            block_days=90, replicates=30, seed=7,
        )
        second = block_bootstrap_turn_metrics(
            predictions, labels, maximum_time_error_days=2,
            block_days=90, replicates=30, seed=7,
        )
        self.assertEqual(first, second)
        bottom = first["by_turn_type"]["potential_bottom"]
        median, low, high = bottom["precision"]
        self.assertEqual(median, 1.0)
        self.assertLessEqual(0.0, low)
        self.assertLessEqual(low, high)
        self.assertLessEqual(high, 1.0)
        self.assertEqual(bottom["valid_precision_replicates"], 30)
        self.assertEqual(bottom["valid_recall_replicates"], 30)
        top = first["by_turn_type"]["potential_top"]
        self.assertEqual(top["precision"][0], 1.0)
        self.assertEqual(top["recall"][0], 1.0)
        self.assertEqual(top["valid_precision_replicates"], 30)
        self.assertEqual(top["valid_recall_replicates"], 30)

    def test_block_bootstrap_rejects_block_shorter_than_embargo(self):
        predictions, labels = self._events()
        with self.assertRaisesRegex(ValueError, "twice"):
            block_bootstrap_turn_metrics(
                predictions, labels, maximum_time_error_days=45,
                block_days=90, replicates=5,
            )

if __name__ == "__main__":
    unittest.main()
