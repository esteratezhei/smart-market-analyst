import unittest

from analysis_journal import (
    JOURNAL_COLUMNS, append_analysis_record, empty_journal,
    load_journal_csv, serialize_journal_csv,
)


def sample_record(record_id="r1"):
    row = {column: "" for column in JOURNAL_COLUMNS}
    row.update({
        "schema_version": "1",
        "record_id": record_id,
        "recorded_at_utc": "2026-12-06T12:00:00+00:00",
        "symbol": "XBT/USD",
        "timeframe": "1d",
        "last_candle_at_utc": "2026-12-06T00:00:00+00:00",
        "reference_price": 90000.0,
        "overall_action": "WAIT",
        "forecast_status": "WAIT_no_approved_model",
    })
    return row


class AnalysisJournalTests(unittest.TestCase):
    def test_append_and_csv_round_trip(self):
        journal = append_analysis_record(empty_journal(), sample_record())
        restored = load_journal_csv(serialize_journal_csv(journal))
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored.iloc[0]["record_id"], "r1")
        self.assertEqual(restored.iloc[0]["overall_action"], "WAIT")

    def test_duplicate_record_id_is_idempotent(self):
        journal = append_analysis_record(empty_journal(), sample_record())
        repeated = append_analysis_record(journal, sample_record())
        self.assertEqual(len(repeated), 1)

    def test_rejects_timezone_naive_timestamps(self):
        row = sample_record()
        row["recorded_at_utc"] = "2026-12-06 12:00:00"
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            append_analysis_record(empty_journal(), row)

    def test_rejects_invalid_reference_price(self):
        row = sample_record()
        row["reference_price"] = float("nan")
        with self.assertRaisesRegex(ValueError, "مثبت"):
            append_analysis_record(empty_journal(), row)

    def test_rejects_missing_csv_columns(self):
        with self.assertRaisesRegex(ValueError, "ستون‌های لازم"):
            load_journal_csv(b"record_id,symbol\nr1,XBT/USD\n")

    def test_rejects_duplicate_ids_in_uploaded_csv(self):
        journal = append_analysis_record(empty_journal(), sample_record())
        duplicate = append_analysis_record(journal, sample_record("r2"))
        duplicate.loc[1, "record_id"] = "r1"
        with self.assertRaisesRegex(ValueError, "تکراری"):
            load_journal_csv(serialize_journal_csv(duplicate))


if __name__ == "__main__":
    unittest.main()
