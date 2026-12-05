import unittest

from decision_engine import build_decision_snapshot


class DecisionEngineGateTests(unittest.TestCase):
    def test_default_release_is_wait_without_probability_or_trade_levels(self):
        result = build_decision_snapshot(
            regimes={"4h": "mixed", "1d": "uptrend", "1w": "uptrend"}
        )
        self.assertEqual(result["overall_action"], "WAIT")
        self.assertEqual(result["tactical"]["action"], "WAIT")
        self.assertEqual(result["cycle"]["action"], "WAIT")
        self.assertIsNone(result["probability"])
        self.assertIsNone(result["trade_levels"])
        self.assertEqual(result["position_status"], "NO_POSITION")
        self.assertEqual(result["release_status"], "research_only_no_approved_edge")

    def test_invalid_data_blocks_both_horizons(self):
        result = build_decision_snapshot(
            data_errors=["stale candles"],
            approved_tactical_strategy_id="hypothetical-v1",
            approved_cycle_model_id="hypothetical-cycle-v1",
        )
        self.assertEqual(result["overall_action"], "WAIT")
        self.assertEqual(result["tactical"]["action"], "WAIT")
        self.assertEqual(result["cycle"]["action"], "WAIT")
        self.assertEqual(result["data_status"], "invalid")

    def test_warnings_block_both_horizons(self):
        result = build_decision_snapshot(
            data_warnings=["gap in candles"],
            approved_tactical_strategy_id="hypothetical-v1",
            approved_cycle_model_id="hypothetical-cycle-v1",
        )
        self.assertEqual(result["overall_action"], "WAIT")
        self.assertEqual(result["data_status"], "warning")
        self.assertTrue(result["tactical"]["blockers"])
        self.assertTrue(result["cycle"]["blockers"])

    def test_registered_ids_do_not_create_directional_signal_or_probability(self):
        result = build_decision_snapshot(
            approved_tactical_strategy_id="registered-research-only",
            approved_cycle_model_id="registered-cycle-research-only",
        )
        self.assertEqual(result["overall_action"], "WAIT")
        self.assertEqual(result["tactical"]["action"], "REQUIRES_STRATEGY_EXECUTION")
        self.assertEqual(result["cycle"]["action"], "MODEL_CONTEXT_ONLY")
        self.assertIsNone(result["probability"])
        self.assertIsNone(result["trade_levels"])

    def test_unapproved_models_are_blocked_even_when_data_is_valid(self):
        result = build_decision_snapshot(
            data_errors=(),
            data_warnings=(),
            regimes={"4h": "uptrend", "1d": "uptrend", "1w": "uptrend"},
        )
        self.assertEqual(result["data_status"], "valid")
        self.assertIn("مزیت آماری", result["tactical"]["blockers"][0])
        self.assertIn("خارج از نمونه", result["cycle"]["blockers"][0])


if __name__ == "__main__":
    unittest.main()
