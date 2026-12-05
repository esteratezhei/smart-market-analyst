"""Non-blocking live smoke check for official macro calendars."""
from __future__ import annotations

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


from datetime import datetime, timezone
import json

import requests

from macro_calendar import (
    BLS_CALENDAR_URL,
    FOMC_CALENDAR_URL,
    parse_bls_ics,
    parse_fomc_calendar,
)


def main() -> None:
    now = datetime.now(timezone.utc)
    result: dict[str, object] = {"checked_at": now.isoformat(), "sources": {}}
    for name, url, parser in (
        ("BLS", BLS_CALENDAR_URL, parse_bls_ics),
        ("FOMC", FOMC_CALENDAR_URL, parse_fomc_calendar),
    ):
        try:
            response = requests.get(
                url, headers={"User-Agent": "SmartMarketAnalyst/4.0"}, timeout=20
            )
            response.raise_for_status()
            events = parser(response.text, now=now)
            result["sources"][name] = {
                "status": "ok",
                "events_found": len(events),
                "next_event": events[0] if events else None,
            }
        except Exception as exc:
            result["sources"][name] = {
                "status": "unavailable",
                "error": str(exc),
            }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
