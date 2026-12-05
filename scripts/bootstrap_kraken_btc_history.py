"""Extract only BTC/USD 4h and daily candles from Kraken's official OHLCVT ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import sys

import pandas as pd

# Make the repository root importable when this file is executed by path.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from historical_data import load_kraken_ohlcvt_csv

OFFICIAL_ARCHIVE_SHA256 = (
    "bc273e9027470b07d790a7fa4df9bb43f0dfc527c20c6ecae48402e123e7b1c7"
)
TARGETS = {
    240: "btc_4h.csv.gz",
    1440: "btc_1d.csv.gz",
}


def _find_member(names: list[str], interval: int) -> str:
    expected = f"XBTUSD_{interval}.csv"
    matches = [name for name in names if Path(name).name.lower() == expected.lower()]
    if len(matches) != 1:
        candidates = [
            name for name in names
            if "xbt" in Path(name).name.lower()
            and Path(name).suffix.lower() == ".csv"
        ]
        raise ValueError(
            f"Expected exactly one {expected} archive member; found {len(matches)}. "
            f"BTC CSV candidates: {candidates[:30]}"
        )
    return matches[0]


def bootstrap_archive(archive_path: str | Path, output_dir: str | Path) -> dict:
    archive_path = Path(archive_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "source": "Kraken official historical OHLCVT archive",
        "pair": "XBT/USD",
        "archive_coverage_through": "2026-09-30",
        "archive_sha256": OFFICIAL_ARCHIVE_SHA256,
        "intervals": {},
        "note": "Missing trade intervals are preserved; no synthetic candles are added.",
    }

    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        for interval, output_name in TARGETS.items():
            member = _find_member(names, interval)
            with archive.open(member, "r") as stream:
                frame = load_kraken_ohlcvt_csv(stream)

            output_path = output_dir / output_name
            frame.to_csv(
                output_path,
                index_label="time",
                compression="gzip",
                float_format="%.12g",
            )

            deltas = frame.index.to_series().diff().dropna()
            gap_count = int((deltas > pd.Timedelta(minutes=interval * 1.5)).sum())
            metadata["intervals"][str(interval)] = {
                "archive_member": member,
                "file": output_name,
                "rows": int(len(frame)),
                "first_utc": frame.index[0].isoformat(),
                "last_utc": frame.index[-1].isoformat(),
                "gaps_over_1_5_intervals": gap_count,
            }

    metadata_path = output_dir / "kraken_btc_history_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()
    result = bootstrap_archive(args.archive, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
