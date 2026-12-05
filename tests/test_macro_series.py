import unittest
from datetime import datetime, timezone

import pandas as pd

from macro_series import parse_fred_macro_csv


class FredMacroSeriesTests(unittest.TestCase):
    def test_parses_latest_series_and_derived_cpi_inflation(self):
        rows = ["observation_date,FEDFUNDS,CPIAUCSL,UNRATE,DGS2,DTWEXBGS"]
        for month, timestamp in enumerate(pd.date_range("2025-01-01", periods=14, freq="MS"), start=1):
            cpi = 300 + month
            rows.append(f"{timestamp:%Y-%m-%d},4.5,{cpi},4.1,4.0,120")
        parsed = parse_fred_macro_csv(
            "\n".join(rows),
            now=datetime(2026, 3, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(parsed["FEDFUNDS"]["value"], 4.5)
        self.assertEqual(parsed["CPIAUCSL"]["status"], "fresh")
        self.assertIsNotNone(parsed["CPI_YOY"]["value"])
        self.assertEqual(parsed["DGS2"]["status"], "stale")

    def test_cpi_yoy_requires_exact_same_month_previous_year(self):
        rows = ["observation_date,CPIAUCSL"]
        for month, timestamp in enumerate(pd.date_range("2025-01-01", periods=14, freq="MS"), start=1):
            if timestamp.strftime("%Y-%m") == "2025-02":
                continue
            rows.append(f"{timestamp:%Y-%m-%d},{300 + month}")
        parsed = parse_fred_macro_csv(
            "\n".join(rows),
            now=datetime(2026, 3, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(parsed["CPI_YOY"]["status"], "insufficient")
        self.assertIsNone(parsed["CPI_YOY"]["value"])

    def test_missing_series_is_unavailable_not_zero(self):
        parsed = parse_fred_macro_csv(
            "observation_date,FEDFUNDS\n2026-01-01,3.5",
            now=datetime(2026, 1, 5, tzinfo=timezone.utc),
        )
        self.assertEqual(parsed["UNRATE"]["status"], "unavailable")
        self.assertIsNone(parsed["UNRATE"]["value"])

    def test_rejects_naive_clock_and_bad_dates(self):
        with self.assertRaises(ValueError):
            parse_fred_macro_csv(
                "observation_date,FEDFUNDS\n2026-01-01,3.5",
                now=datetime(2026, 1, 5),
            )
        with self.assertRaises(ValueError):
            parse_fred_macro_csv(
                "observation_date,FEDFUNDS\nnot-a-date,3.5",
                now=datetime(2026, 1, 5, tzinfo=timezone.utc),
            )


if __name__ == "__main__":
    unittest.main()
