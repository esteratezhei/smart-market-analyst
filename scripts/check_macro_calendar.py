"""Non-blocking live smoke check for official macro calendars."""
from __future__ import annotations

from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


from datetime import datetime, timedelta, timezone
import json

import requests

from macro_calendar import (
    BLS_CALENDAR_URL,
    BLS_SCHEDULE_URL_TEMPLATE,
    FOMC_CALENDAR_URL,
    parse_bls_ics,
    parse_bls_schedule_html,
    parse_fomc_calendar,
)


def main() -> None:
    now = datetime.now(timezone.utc)
    result: dict[str, object] = {"checked_at": now.isoformat(), "sources": {}}

    try:
        response = requests.get(
            BLS_CALENDAR_URL,
            headers={"User-Agent": "SmartMarketAnalyst/4.0"},
            timeout=12,
        )
        response.raise_for_status()
        events = parse_bls_ics(response.text, now=now, days_ahead=45)
        source = "BLS official iCalendar"
    except Exception as ics_error:
        try:
            cursor = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
            end_date = now + timedelta(days=45)
            events = []
            while cursor <= end_date:
                url = BLS_SCHEDULE_URL_TEMPLATE.format(
                    year=cursor.year, month=cursor.month
                )
                response = requests.get(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 SmartMarketAnalyst/4.0"},
                    timeout=12,
                )
                response.raise_for_status()
                events.extend(
                    parse_bls_schedule_html(response.text, now=now, days_ahead=45)
                )
                if cursor.month == 12:
                    cursor = datetime(cursor.year + 1, 1, 1, tzinfo=timezone.utc)
                else:
                    cursor = datetime(cursor.year, cursor.month + 1, 1, tzinfo=timezone.utc)
            unique = {(event["starts_at_utc"], event["title"]): event for event in events}
            events = sorted(unique.values(), key=lambda event: event["starts_at_utc"])
            source = "BLS official monthly HTML schedule"
        except Exception as html_error:
            result["sources"]["BLS"] = {
                "status": "unavailable",
                "ics_error": str(ics_error),
                "html_error": str(html_error),
            }
        else:
            result["sources"]["BLS"] = {
                "status": "ok",
                "source": source,
                "events_found": len(events),
                "next_event": events[0] if events else None,
            }
    else:
        result["sources"]["BLS"] = {
            "status": "ok",
            "source": source,
            "events_found": len(events),
            "next_event": events[0] if events else None,
        }

    try:
        response = requests.get(
            FOMC_CALENDAR_URL,
            headers={"User-Agent": "SmartMarketAnalyst/4.0"},
            timeout=20,
        )
        response.raise_for_status()
        events = parse_fomc_calendar(response.text, now=now)
        result["sources"]["FOMC"] = {
            "status": "ok",
            "events_found": len(events),
            "next_event": events[0] if events else None,
        }
    except Exception as exc:
        result["sources"]["FOMC"] = {
            "status": "unavailable",
            "error": str(exc),
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
