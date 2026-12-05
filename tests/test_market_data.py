import unittest

import pandas as pd

from market_data import (
    aggregate_complete_utc_weeks,
    calculate_indicators,
    parse_kraken_ohlc_payload,
    validate_ohlcv,
)


class MarketDataTests(unittest.TestCase):
    def test_parser_excludes_forming_candle(self):
        payload = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    [1767225600, "100", "110", "95", "105", "102", "12", 20],
                    [1767230000, "105", "112", "101", "108", "106", "14", 22],
                    [1767234400, "108", "115", "104", "113", "110", "16", 24],
                ],
                "last": 1767234400,
            },
        }
        frame = parse_kraken_ohlc_payload(payload)
        self.assertEqual(len(frame), 2)
        self.assertEqual(float(frame.iloc[-1]["close"]), 108.0)

    def test_weekly_aggregation_uses_only_complete_utc_weeks(self):
        idx = pd.date_range("2026-01-05", periods=8, freq="D", tz="UTC")
        daily = pd.DataFrame(
            {
                "open": range(100, 108),
                "high": range(110, 118),
                "low": range(90, 98),
                "close": range(105, 113),
                "volume": [1.0] * 8,
                "trades": [10] * 8,
            },
            index=idx,
        )
        now = pd.Timestamp("2026-01-12T00:00:00Z")
        weekly = aggregate_complete_utc_weeks(daily, now=now)
        self.assertEqual(len(weekly), 1)
        self.assertEqual(weekly.index[0], pd.Timestamp("2026-01-05T00:00:00Z"))
        self.assertEqual(float(weekly.iloc[0]["volume"]), 7.0)
        self.assertEqual(float(weekly.iloc[0]["high"]), 116.0)

    def test_weekly_aggregation_excludes_past_weeks_with_missing_days(self):
        idx = pd.date_range("2026-01-05", periods=15, freq="D", tz="UTC")
        idx = idx.delete(3)
        daily = pd.DataFrame(
            {
                "open": [100.] * len(idx), "high": [110.] * len(idx),
                "low": [90.] * len(idx), "close": [105.] * len(idx),
                "volume": [1.] * len(idx), "trades": [10.] * len(idx),
            },
            index=idx,
        )
        weekly = aggregate_complete_utc_weeks(
            daily, now=pd.Timestamp("2026-01-26T00:00:00Z")
        )
        self.assertNotIn(pd.Timestamp("2026-01-05T00:00:00Z"), weekly.index)
        self.assertIn(pd.Timestamp("2026-01-12T00:00:00Z"), weekly.index)

    def test_validation_detects_invalid_ohlc(self):
        idx = pd.date_range("2026-01-01", periods=2, freq="D", tz="UTC")
        frame = pd.DataFrame(
            {
                "open": [100.0, 100.0],
                "high": [99.0, 105.0],
                "low": [95.0, 98.0],
                "close": [98.0, 103.0],
                "volume": [1.0, 1.0],
                "trades": [5.0, 5.0],
            },
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-03T00:00:00Z")
        )
        self.assertTrue(any("high" in item.lower() for item in errors))

    def test_rsi_handles_zero_loss_and_flat_series(self):
        idx = pd.date_range("2026-01-01", periods=40, freq="D", tz="UTC")
        rising = pd.DataFrame(
            {
                "open": range(100, 140),
                "high": range(101, 141),
                "low": range(99, 139),
                "close": range(100, 140),
                "volume": [1.0] * 40,
                "trades": [1] * 40,
            },
            index=idx,
        )
        rising_result = calculate_indicators(rising)
        self.assertEqual(float(rising_result["RSI14"].iloc[-1]), 100.0)

        flat = rising.copy()
        for col in ("open", "high", "low", "close"):
            flat[col] = 100.0
        flat_result = calculate_indicators(flat)
        self.assertEqual(float(flat_result["RSI14"].iloc[-1]), 50.0)


    def test_parser_rejects_invalid_timestamp(self):
        payload = {
            "error": [],
            "result": {
                "XXBTZUSD": [
                    ["not-a-timestamp", "100", "110", "95", "105", "102", "12", 20],
                    [1767230000, "105", "112", "101", "108", "106", "14", 22],
                    [1767234400, "108", "115", "104", "113", "110", "16", 24],
                ],
                "last": 1767234400,
            },
        }
        with self.assertRaises(RuntimeError):
            parse_kraken_ohlc_payload(payload)

    def test_validation_blocks_stale_latest_candle(self):
        idx = pd.date_range("2026-01-01", periods=2, freq="D", tz="UTC")
        frame = pd.DataFrame(
            {"open": [100.0, 101.0], "high": [105.0, 106.0],
             "low": [95.0, 96.0], "close": [102.0, 103.0],
             "volume": [1.0, 1.0], "trades": [5.0, 6.0]},
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-06T00:00:00Z")
        )
        self.assertTrue(any("stale" in item.lower() for item in errors))

    def test_validation_rejects_naive_timestamps(self):
        idx = pd.date_range("2026-01-01", periods=2, freq="D")
        frame = pd.DataFrame(
            {"open": [100.0, 101.0], "high": [105.0, 106.0],
             "low": [95.0, 96.0], "close": [102.0, 103.0],
             "volume": [1.0, 1.0], "trades": [5.0, 6.0]},
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-03T00:00:00Z")
        )
        self.assertTrue(any("timezone-aware" in item.lower() for item in errors))

    def test_validation_detects_future_candle(self):
        idx = pd.DatetimeIndex([pd.Timestamp("2026-01-03T00:00:00Z")])
        frame = pd.DataFrame(
            {"open": [100.0], "high": [105.0], "low": [95.0],
             "close": [102.0], "volume": [1.0], "trades": [5.0]},
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-01T00:00:00Z")
        )
        self.assertTrue(any("future" in item.lower() for item in errors))


    def test_validation_detects_duplicate_timestamps(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2026-01-01T00:00:00Z"),
            pd.Timestamp("2026-01-01T00:00:00Z"),
        ])
        frame = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [105.0, 106.0],
                "low": [95.0, 96.0],
                "close": [102.0, 103.0],
                "volume": [1.0, 1.0],
                "trades": [5.0, 6.0],
            },
            index=idx,
        )
        errors, _ = validate_ohlcv(
            frame, 1440, now=pd.Timestamp("2026-01-03T00:00:00Z")
        )
        self.assertTrue(any("duplicate" in item.lower() for item in errors))


class HistoricalArchiveTests(unittest.TestCase):
    def test_headerless_kraken_archive_csv_loads_as_utc(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO(
            "1767225600,100,110,95,105,12.5,20\n"
            "1767312000,105,112,101,108,14.5,22\n"
        )
        frame = load_kraken_ohlcvt_csv(csv)
        self.assertEqual(len(frame), 2)
        self.assertEqual(str(frame.index.tz), "UTC")
        self.assertEqual(float(frame.iloc[0]["close"]), 105.0)

    def test_archive_loader_rejects_duplicate_timestamps(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO(
            "1767225600,100,110,95,105,12.5,20\n"
            "1767225600,105,112,101,108,14.5,22\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_kraken_ohlcvt_csv(csv)

    def test_archive_loader_rejects_invalid_ohlc_relationship(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO("1767225600,100,99,95,105,12.5,20\n")
        with self.assertRaisesRegex(ValueError, "high"):
            load_kraken_ohlcvt_csv(csv)

    def test_archive_loader_does_not_fill_missing_intervals(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO(
            "1767225600,100,110,95,105,12.5,20\n"
            "1767398400,105,112,101,108,14.5,22\n"
        )
        frame = load_kraken_ohlcvt_csv(csv)
        self.assertEqual(len(frame), 2)
        self.assertEqual(
            (frame.index[1] - frame.index[0]).total_seconds(), 172800
        )

    def test_archive_loader_rejects_out_of_order_timestamps(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO(
            "1767312000,100,110,95,105,12.5,20\n"
            "1767225600,105,112,101,108,14.5,22\n"
        )
        with self.assertRaisesRegex(ValueError, "ascending"):
            load_kraken_ohlcvt_csv(csv)


    def test_archive_loader_rejects_unexpected_column_count(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO("1767225600,100,110,95,105,12.5,20,extra\n")
        with self.assertRaisesRegex(ValueError, "exactly 7 columns"):
            load_kraken_ohlcvt_csv(csv)

    def test_archive_loader_rejects_fractional_trade_count(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO("1767225600,100,110,95,105,12.5,20.5\n")
        with self.assertRaisesRegex(ValueError, "whole numbers"):
            load_kraken_ohlcvt_csv(csv)


class KrakenArchiveBootstrapTests(unittest.TestCase):
    def test_bootstrap_extracts_only_btc_4h_and_daily(self):
        import json
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile
        from scripts.bootstrap_kraken_btc_history import bootstrap_archive

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            archive_path = temp / "sample.zip"
            row_4h = (
                "1767225600,100,110,95,105,12.5,20\n"
                "1767240000,105,112,101,108,14.5,22\n"
            )
            row_1d = (
                "1767225600,100,110,95,105,120.5,200\n"
                "1767312000,105,112,101,108,140.5,220\n"
            )
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("XBTUSD_240.csv", row_4h)
                archive.writestr("XBTUSD_1440.csv", row_1d)
                archive.writestr("ETHUSD_240.csv", row_4h)

            output_dir = temp / "data"
            metadata = bootstrap_archive(archive_path, output_dir)
            self.assertEqual(metadata["intervals"]["240"]["rows"], 2)
            self.assertEqual(metadata["intervals"]["1440"]["rows"], 2)
            self.assertTrue((output_dir / "btc_4h.csv.gz").exists())
            self.assertTrue((output_dir / "btc_1d.csv.gz").exists())
            saved = json.loads(
                (output_dir / "kraken_btc_history_metadata.json").read_text()
            )
            self.assertEqual(saved["pair"], "XBT/USD")

    def test_bootstrap_fails_clearly_if_expected_btc_file_missing(self):
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile
        from scripts.bootstrap_kraken_btc_history import bootstrap_archive

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            archive_path = temp / "sample.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("ETHUSD_240.csv", "1767225600,100,110,95,105,1,1\n")
            with self.assertRaisesRegex(ValueError, "XBTUSD_240.csv"):
                bootstrap_archive(archive_path, temp / "data")

    def test_archive_loader_rejects_non_finite_values(self):
        from io import StringIO
        from historical_data import load_kraken_ohlcvt_csv

        csv = StringIO("1767225600,inf,110,95,105,12.5,20\n")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_kraken_ohlcvt_csv(csv)



class NormalizedHistoryTests(unittest.TestCase):
    def test_normalized_history_csv_with_header_loads(self):
        from io import StringIO
        from historical_data import load_kraken_history_csv

        csv = StringIO(
            "time,open,high,low,close,volume,trades\n"
            "2026-01-01T00:00:00+00:00,100,110,95,105,12.5,20\n"
            "2026-01-01T04:00:00+00:00,105,112,101,108,14.5,22\n"
        )
        frame = load_kraken_history_csv(csv)
        self.assertEqual(len(frame), 2)
        self.assertEqual(str(frame.index.tz), "UTC")
        self.assertEqual(float(frame.iloc[-1]["close"]), 108.0)

class ArchiveLiveReconciliationTests(unittest.TestCase):
    def test_reconciles_matching_overlap_and_prefers_live_rows(self):
        from historical_data import reconcile_archive_with_live
        idx = pd.date_range("2026-01-01", periods=5, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "open": [100.,101.,102.,103.,104.], "high": [105.,106.,107.,108.,109.],
            "low": [99.,100.,101.,102.,103.], "close": [102.,103.,104.,105.,106.],
            "volume": [10.,11.,12.,13.,14.], "trades": [20.,21.,22.,23.,24.],
        }, index=idx)
        live = frame.iloc[2:].copy()
        extra_index = pd.DatetimeIndex([idx[-1] + pd.Timedelta(hours=4)])
        extra = pd.DataFrame({
            "open": [106.], "high": [110.], "low": [105.],
            "close": [107.], "volume": [15.], "trades": [25.],
        }, index=extra_index)
        live = pd.concat([live, extra])
        merged, info = reconcile_archive_with_live(frame, live)
        self.assertEqual(len(merged), 6)
        self.assertEqual(float(merged.iloc[-1]["close"]), 107.0)
        self.assertEqual(info["overlap_rows"], 3)

    def test_rejects_mismatched_overlap(self):
        from historical_data import reconcile_archive_with_live
        idx = pd.date_range("2026-01-01", periods=5, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "open": [100.]*5, "high": [105.]*5, "low": [95.]*5,
            "close": [101.]*5, "volume": [10.]*5, "trades": [20.]*5,
        }, index=idx)
        live = frame.iloc[2:].copy()
        live.iloc[0, live.columns.get_loc("close")] = 103.
        with self.assertRaisesRegex(ValueError, "overlap mismatch"):
            reconcile_archive_with_live(frame, live)

    def test_volume_and_trade_count_differences_are_reported_but_live_wins(self):
        from historical_data import reconcile_archive_with_live
        idx = pd.date_range("2026-01-01", periods=5, freq="4h", tz="UTC")
        archive = pd.DataFrame({
            "open": [100.]*5, "high": [105.]*5, "low": [95.]*5,
            "close": [101.]*5, "volume": [10.]*5, "trades": [20.]*5,
        }, index=idx)
        live = archive.iloc[2:].copy()
        live.iloc[0, live.columns.get_loc("volume")] = 12.
        live.iloc[0, live.columns.get_loc("trades")] = 25.
        merged, info = reconcile_archive_with_live(archive, live)
        self.assertEqual(float(merged.loc[idx[2], "volume"]), 12.)
        self.assertEqual(int(merged.loc[idx[2], "trades"]), 25)
        self.assertEqual(info["volume_mismatch_rows"], 1)
        self.assertEqual(info["trade_count_mismatch_rows"], 1)

    def test_requires_minimum_overlap(self):
        from historical_data import reconcile_archive_with_live
        idx = pd.date_range("2026-01-01", periods=5, freq="4h", tz="UTC")
        frame = pd.DataFrame({
            "open": [100.]*5, "high": [105.]*5, "low": [95.]*5,
            "close": [101.]*5, "volume": [10.]*5, "trades": [20.]*5,
        }, index=idx)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            reconcile_archive_with_live(frame, frame.iloc[:2])


class BacktestCoreTests(unittest.TestCase):
    def _candles(self):
        idx = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
        return pd.DataFrame({
            "open": [100., 110., 120., 130.],
            "high": [105., 115., 125., 135.],
            "low": [95., 105., 115., 125.],
            "close": [100., 110., 120., 130.],
            "volume": [1., 1., 1., 1.],
        }, index=idx)

    def test_signal_is_executed_no_earlier_than_next_open(self):
        from backtest import run_long_flat_backtest
        candles = self._candles()
        signal = pd.Series([1., 1., 1., 1.], index=candles.index)
        ledger, _ = run_long_flat_backtest(
            candles, signal, fee_bps=0, slippage_bps=0
        )
        self.assertEqual(list(ledger["position"]), [0., 1., 1., 1.])
        self.assertEqual(float(ledger.iloc[0]["net_return"]), 0.0)

    def test_initial_position_carries_into_first_out_of_sample_bar(self):
        from backtest import run_long_flat_backtest
        candles = self._candles()
        signal = pd.Series([0., 0., 0., 0.], index=candles.index)
        ledger, _ = run_long_flat_backtest(
            candles, signal, fee_bps=0, slippage_bps=0,
            initial_position=1, previous_close=90.0,
        )
        self.assertEqual(list(ledger["position"]), [1., 0., 0., 0.])
        self.assertAlmostEqual(float(ledger.iloc[0]["gap_return"]), 100.0 / 90.0 - 1.0)
        self.assertEqual(ledger.iloc[0]["turnover"], 0.0)

    def test_oos_first_open_charges_cost_when_initial_signal_changes_position(self):
        from backtest import run_long_flat_backtest
        candles = self._candles()
        signal = pd.Series([0., 0., 0., 0.], index=candles.index)
        ledger, _ = run_long_flat_backtest(
            candles, signal, fee_bps=10, slippage_bps=5,
            initial_position=1, initial_signal=0, previous_close=100.0,
        )
        self.assertEqual(float(ledger.iloc[0]["position"]), 0.0)
        self.assertEqual(float(ledger.iloc[0]["turnover"]), 1.0)
        self.assertAlmostEqual(float(ledger.iloc[0]["cost"]), 0.0015)
        self.assertEqual(int(_["exits"]), 1)

    def test_transaction_costs_reduce_equity(self):
        from backtest import run_long_flat_backtest
        candles = self._candles()
        signal = pd.Series([1., 1., 1., 1.], index=candles.index)
        _, free_metrics = run_long_flat_backtest(
            candles, signal, fee_bps=0, slippage_bps=0
        )
        _, paid_metrics = run_long_flat_backtest(
            candles, signal, fee_bps=10, slippage_bps=5
        )
        self.assertLess(paid_metrics["total_return"], free_metrics["total_return"])

    def test_rejects_non_binary_or_misaligned_exposure(self):
        from backtest import run_long_flat_backtest
        candles = self._candles()
        invalid = pd.Series([0., 0.5, 1., 1.], index=candles.index)
        with self.assertRaisesRegex(ValueError, "0 and 1"):
            run_long_flat_backtest(candles, invalid)


class MarketStructureTests(unittest.TestCase):
    def test_swing_is_reported_only_after_confirmation_and_breaks_are_causal(self):
        from market_structure import detect_market_structure
        idx = pd.date_range("2026-01-01", periods=8, freq="4h", tz="UTC")
        candles = pd.DataFrame({
            "open":   [4.2, 6.5, 8.5, 6.5, 5.5, 7.5, 9.0, 10.0],
            "high":   [5., 8., 10., 7., 6., 9., 12., 11.],
            "low":    [4., 6., 7., 5., 4., 6., 8., 2.],
            "close":  [4.5, 7., 9., 6., 5., 8., 11., 3.],
            "volume": [1.] * 8,
        }, index=idx)
        structure = detect_market_structure(
            candles, left_bars=2, right_bars=2
        )
        self.assertTrue(pd.isna(structure.loc[idx[2], "swing_high"]))
        self.assertEqual(float(structure.loc[idx[4], "swing_high"]), 10.0)
        self.assertEqual(structure.loc[idx[4], "swing_high_pivot_time"], idx[2])
        self.assertEqual(structure.loc[idx[6], "structure_event"], "BOS_UP")
        self.assertEqual(structure.loc[idx[7], "structure_event"], "CHOCH_DOWN")
        self.assertEqual(int(structure.loc[idx[7], "trend_state"]), -1)

    def test_rejects_non_causal_zero_confirmation_window(self):
        from market_structure import detect_market_structure
        idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
        candles = pd.DataFrame({
            "open": [10., 11., 12.], "high": [11., 12., 13.],
            "low": [9., 10., 11.], "close": [10., 11., 12.],
        }, index=idx)
        with self.assertRaisesRegex(ValueError, "at least one"):
            detect_market_structure(candles, left_bars=0, right_bars=1)


class MarketRegimeTests(unittest.TestCase):
    def _inputs(self, structure_state, ema50_values, ema200_values):
        idx = pd.date_range("2026-01-01", periods=25, freq="D", tz="UTC")
        indicators = pd.DataFrame({
            "close": [110.] * 25,
            "EMA50": ema50_values,
            "EMA200": ema200_values,
        }, index=idx)
        structure = pd.DataFrame(
            {"trend_state": [structure_state] * 25}, index=idx
        )
        return indicators, structure

    def test_requires_all_three_bullish_evidence_sources(self):
        from market_regime import classify_market_regime
        indicators, structure = self._inputs(
            1, [100. + i for i in range(25)], [130.] * 25
        )
        result = classify_market_regime(indicators, structure)
        self.assertEqual(result["regime"], "گذار یا شواهد مختلط")
        indicators["EMA200"] = 105.
        result = classify_market_regime(indicators, structure)
        self.assertEqual(result["regime"], "روند صعودی هم‌راستا")
        self.assertEqual(result["direction"], 1)

    def test_conflicting_structure_and_ema_remains_mixed(self):
        from market_regime import classify_market_regime
        indicators, structure = self._inputs(
            -1, [150. - i for i in range(25)], [120.] * 25
        )
        result = classify_market_regime(indicators, structure)
        self.assertEqual(result["regime"], "گذار یا شواهد مختلط")
        self.assertEqual(result["direction"], 0)

    def test_rejects_misaligned_timeframes(self):
        from market_regime import classify_market_regime
        indicators, structure = self._inputs(
            1, [100. + i for i in range(25)], [90.] * 25
        )
        structure.index = structure.index + pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "indexes must match"):
            classify_market_regime(indicators, structure)


class StructuralTurnEventTests(unittest.TestCase):
    def test_choch_events_attach_latest_confirmed_pivot(self):
        from cycle_events import detect_structural_turns
        idx = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
        structure = pd.DataFrame({
            "structure_event": ["", "", "CHOCH_UP", "", "CHOCH_DOWN"],
            "swing_high": [float("nan"), 120., float("nan"), float("nan"), float("nan")],
            "swing_low": [float("nan"), float("nan"), 80., float("nan"), float("nan")],
            "swing_high_pivot_time": [pd.NaT, idx[0], pd.NaT, pd.NaT, pd.NaT],
            "swing_low_pivot_time": [pd.NaT, pd.NaT, idx[1], pd.NaT, pd.NaT],
        }, index=idx)
        turns = detect_structural_turns(structure)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns.iloc[0]["turn_type"], "potential_bottom")
        self.assertEqual(float(turns.iloc[0]["pivot_price"]), 80.0)
        self.assertEqual(turns.iloc[0]["pivot_time"], idx[1])
        self.assertEqual(turns.iloc[0]["bars_from_pivot_confirmation"], 0)
        self.assertEqual(turns.iloc[1]["turn_type"], "potential_top")
        self.assertEqual(float(turns.iloc[1]["pivot_price"]), 120.0)

    def test_ignores_continuation_bos_without_choch(self):
        from cycle_events import detect_structural_turns
        idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
        structure = pd.DataFrame({
            "structure_event": ["", "BOS_UP", "BOS_DOWN"],
            "swing_high": [float("nan"), 120., float("nan")],
            "swing_low": [80., float("nan"), float("nan")],
            "swing_high_pivot_time": [pd.NaT, idx[0], pd.NaT],
            "swing_low_pivot_time": [idx[0], pd.NaT, pd.NaT],
        }, index=idx)
        turns = detect_structural_turns(structure)
        self.assertTrue(turns.empty)


class StructureBaselineTests(unittest.TestCase):
    def test_structure_events_create_causal_long_flat_exposure(self):
        from backtest import structure_long_flat_baseline
        idx = pd.date_range("2026-01-01", periods=6, freq="D", tz="UTC")
        structure = pd.DataFrame({
            "structure_event": ["", "BOS_UP", "", "CHOCH_DOWN", "", "CHOCH_UP"],
        }, index=idx)
        exposure = structure_long_flat_baseline(structure)
        self.assertEqual(list(exposure), [0., 1., 1., 0., 0., 1.])

    def test_structure_baseline_rejects_duplicate_timestamps(self):
        from backtest import structure_long_flat_baseline
        idx = pd.DatetimeIndex([
            "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        ])
        structure = pd.DataFrame({"structure_event": ["", "BOS_UP"]}, index=idx)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            structure_long_flat_baseline(structure)


class CycleTimingSummaryTests(unittest.TestCase):
    def test_requires_minimum_historical_intervals(self):
        from cycle_events import summarize_turn_intervals
        turns = pd.DataFrame({
            "turn_type": ["potential_bottom"] * 4,
            "pivot_time": pd.date_range("2020-01-01", periods=4, freq="90D", tz="UTC"),
        })
        result = summarize_turn_intervals(turns, "potential_bottom")
        self.assertFalse(result["sufficient"])
        self.assertEqual(result["interval_count"], 3)

    def test_reports_robust_interval_range_when_sample_is_sufficient(self):
        from cycle_events import summarize_turn_intervals
        turns = pd.DataFrame({
            "turn_type": ["potential_bottom"] * 6,
            "pivot_time": pd.date_range("2020-01-01", periods=6, freq="100D", tz="UTC"),
        })
        result = summarize_turn_intervals(turns, "potential_bottom")
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["interval_count"], 5)
        self.assertAlmostEqual(result["median_days"], 100.0)
        self.assertAlmostEqual(result["q25_days"], 100.0)
        self.assertAlmostEqual(result["q75_days"], 100.0)


if __name__ == "__main__":
    unittest.main()
