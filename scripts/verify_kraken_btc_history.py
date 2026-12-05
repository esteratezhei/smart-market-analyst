"""Verify the committed Kraken BTC historical bootstrap dataset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from historical_data import load_kraken_history_csv

DATA_DIR = ROOT / "data"
METADATA_PATH = DATA_DIR / "kraken_btc_history_metadata.json"


def main() -> None:
    if not METADATA_PATH.is_file():
        raise SystemExit("Missing Kraken BTC history metadata.")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if metadata.get("pair") != "XBT/USD":
        raise SystemExit("Unexpected pair in historical metadata.")
    if metadata.get("archive_coverage_through") != "2026-09-30":
        raise SystemExit("Unexpected archive coverage date.")
    if metadata.get("archive_sha256") != (
        "bc273e9027470b07d790a7fa4df9bb43f0dfc527c20c6ecae48402e123e7b1c7"
    ):
        raise SystemExit("Historical archive checksum metadata does not match.")

    expected = {
        "240": {
            "file": "btc_4h.csv.gz",
            "rows": 27362,
            "first_utc": "2013-10-06T20:00:00+00:00",
            "last_utc": "2026-09-30T20:00:00+00:00",
        },
        "1440": {
            "file": "btc_1d.csv.gz",
            "rows": 4731,
            "first_utc": "2013-10-06T00:00:00+00:00",
            "last_utc": "2026-09-30T00:00:00+00:00",
        },
    }

    intervals = metadata.get("intervals", {})
    for interval, expected_item in expected.items():
        recorded = intervals.get(interval, {})
        for key in ("file", "rows", "first_utc", "last_utc"):
            if recorded.get(key) != expected_item[key]:
                raise SystemExit(
                    f"Metadata mismatch for {interval}m {key}: "
                    f"{recorded.get(key)!r} != {expected_item[key]!r}"
                )

        path = DATA_DIR / expected_item["file"]
        if not path.is_file():
            raise SystemExit(f"Missing historical data file: {path.name}")
        frame = load_kraken_history_csv(path)
        if len(frame) != expected_item["rows"]:
            raise SystemExit(
                f"{path.name}: expected {expected_item['rows']} rows, got {len(frame)}"
            )
        if frame.index[0].isoformat() != expected_item["first_utc"]:
            raise SystemExit(f"{path.name}: first timestamp mismatch")
        if frame.index[-1].isoformat() != expected_item["last_utc"]:
            raise SystemExit(f"{path.name}: last timestamp mismatch")
        print(
            f"PASS {path.name}: {len(frame):,} valid rows; "
            f"{frame.index[0]} -> {frame.index[-1]}"
        )

    print("Kraken BTC historical dataset verification passed.")


if __name__ == "__main__":
    main()
