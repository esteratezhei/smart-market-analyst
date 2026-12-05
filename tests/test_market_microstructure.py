import unittest
from datetime import datetime, timezone

from market_microstructure import (
    combine_microstructure_snapshot,
    parse_kraken_order_book,
    parse_kraken_recent_trades,
)


class KrakenMicrostructureTests(unittest.TestCase):
    def setUp(self):
        self.depth = {
            "error": [],
            "result": {
                "XXBTZUSD": {
                    "bids": [["100", "2", "1000"], ["99.95", "1", "1000"], ["99.5", "4", "1000"]],
                    "asks": [["100.1", "1", "1000"], ["100.2", "2", "1000"], ["101", "3", "1000"]],
                }
            },
        }
        self.trades = {
            "error": [],
            "result": {
                "XXBTZUSD": {
                    "trades": [
                        ["100", "2", "1000", "b", "l", ""],
                        ["101", "1", "1001", "s", "l", ""],
                    ],
                    "last": "1001",
                }
            },
        }

    def test_order_book_depth_and_imbalance(self):
        result = parse_kraken_order_book(self.depth)
        self.assertAlmostEqual(result["mid"], 100.05)
        self.assertGreater(result["spread_bps"], 0)
        self.assertGreater(result["bands"]["0.10%"]["bid_depth_usd"], 0)
        self.assertGreater(result["bands"]["0.10%"]["imbalance"], 0)

    def test_recent_trade_cvd_uses_side_and_notional(self):
        result = parse_kraken_recent_trades(self.trades)
        self.assertEqual(result["trade_count"], 2)
        self.assertEqual(result["buy_volume_btc"], 2)
        self.assertEqual(result["sell_volume_btc"], 1)
        self.assertEqual(result["cvd_btc"], 1)
        self.assertEqual(result["cvd_usd"], 99)

    def test_parses_native_kraken_trades_array_payload(self):
        payload = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    ["100", "0.5", "1000", "b", "l", ""],
                    ["101", "0.25", "1001", "s", "l", ""],
                ],
                "last": "1001",
            },
        }
        parsed = parse_kraken_recent_trades(payload)
        self.assertEqual(parsed["trade_count"], 2)
        self.assertAlmostEqual(parsed["cvd_btc"], 0.25)

    def test_snapshot_marks_stale_trade_sample(self):
        book = parse_kraken_order_book(self.depth)
        trades = parse_kraken_recent_trades(self.trades)
        fresh = combine_microstructure_snapshot(
            book, trades, fetched_at=datetime.fromtimestamp(1002, timezone.utc)
        )
        stale = combine_microstructure_snapshot(
            book, trades, fetched_at=datetime.fromtimestamp(1400, timezone.utc)
        )
        self.assertFalse(fresh["trades_stale"])
        self.assertTrue(stale["trades_stale"])

    def test_rejects_crossed_book_and_bad_trade_side(self):
        crossed = {
            "error": [],
            "result": {"XXBTZUSD": {"bids": [["101", "1", "1"]], "asks": [["100", "1", "1"]]}}
        }
        with self.assertRaises(ValueError):
            parse_kraken_order_book(crossed)
        bad = {
            "error": [],
            "result": {"XXBTZUSD": {"trades": [["100", "1", "1000", "x"]]}}
        }
        with self.assertRaises(ValueError):
            parse_kraken_recent_trades(bad)


if __name__ == "__main__":
    unittest.main()
