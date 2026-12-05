import unittest

import numpy as np
import pandas as pd

from price_action import detect_price_action


class PriceActionTests(unittest.TestCase):
    def _frame(self, close, spread=0.01):
        close = np.asarray(close, dtype=float)
        idx = pd.date_range("2020-01-01", periods=len(close), freq="D", tz="UTC")
        return pd.DataFrame({
            "open": close,
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "volume": 1.0,
        }, index=idx)

    def test_requires_full_prior_window_and_is_causal(self):
        close = np.linspace(100, 160, 100)
        frame = self._frame(close)
        result = detect_price_action(frame, window=40)
        self.assertEqual(result.iloc[:40]["price_action_state"].tolist(),
                         ["داده ناکافی"] * 40)
        changed = frame.copy()
        for column in ("open", "high", "low", "close"):
            changed.iloc[-1, changed.columns.get_loc(column)] *= 1.5
        altered = detect_price_action(changed, window=40)
        pd.testing.assert_series_equal(
            result.iloc[:-1]["channel_upper"],
            altered.iloc[:-1]["channel_upper"],
        )

    def test_classifies_strong_uptrend_and_downtrend(self):
        up = self._frame(np.linspace(100, 180, 120), spread=0.025)
        down = self._frame(np.linspace(180, 100, 120), spread=0.025)
        up_result = detect_price_action(up, window=60)
        down_result = detect_price_action(down, window=60)
        self.assertIn(up_result.iloc[-1]["price_action_state"],
                      ["کانال صعودی", "روند صعودی"])
        self.assertIn(down_result.iloc[-1]["price_action_state"],
                      ["کانال نزولی", "روند نزولی"])

    def test_classifies_flat_market_as_range(self):
        close = 100 + np.sin(np.arange(120) * 0.45) * 1.0
        result = detect_price_action(self._frame(close, spread=0.015), window=60)
        self.assertEqual(result.iloc[-1]["price_action_state"], "محدوده خنثی / رنج")

    def test_current_bar_breakout_is_compared_to_prior_channel(self):
        close = np.linspace(100, 130, 100)
        frame = self._frame(close, spread=0.01)
        frame.iloc[-1, frame.columns.get_loc("close")] = 150
        frame.iloc[-1, frame.columns.get_loc("open")] = 150
        frame.iloc[-1, frame.columns.get_loc("high")] = 151
        frame.iloc[-1, frame.columns.get_loc("low")] = 149
        result = detect_price_action(frame, window=60)
        self.assertEqual(result.iloc[-1]["breakout"], "شکست صعودی")

    def test_rejects_bad_time_index_and_invalid_ohlc(self):
        frame = self._frame(np.linspace(100, 120, 30))
        frame.index = frame.index.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            detect_price_action(frame, window=20)
        frame = self._frame(np.linspace(100, 120, 30))
        frame.iloc[0, frame.columns.get_loc("high")] = 1
        with self.assertRaisesRegex(ValueError, "high relationship"):
            detect_price_action(frame, window=20)

    def test_rejects_too_small_window(self):
        with self.assertRaisesRegex(ValueError, "at least 20"):
            detect_price_action(self._frame(np.linspace(100, 120, 30)), window=10)


if __name__ == "__main__":
    unittest.main()
