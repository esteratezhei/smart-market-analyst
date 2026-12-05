"""Smoke-check the public FRED graph CSV endpoint without making trading claims."""
from __future__ import annotations

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


import json

import requests

from macro_series import FRED_CSV_URL, parse_fred_macro_csv


def main() -> None:
    try:
        response = requests.get(
            FRED_CSV_URL,
            headers={"User-Agent": "Mozilla/5.0 SmartMarketAnalyst/4.0"},
            timeout=12,
        )
        response.raise_for_status()
        parsed = parse_fred_macro_csv(response.text)
        summary = {
            key: {
                "status": value["status"],
                "observation_date": value["observation_date"],
                "value_available": value["value"] is not None,
            }
            for key, value in parsed.items()
        }
        print(json.dumps({"source": FRED_CSV_URL, "series": summary}, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(json.dumps({
            "source": FRED_CSV_URL,
            "status": "unavailable",
            "error": str(exc),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
