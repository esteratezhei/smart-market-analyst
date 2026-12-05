"""Parser for official BLS iCalendar macro-release events.

This module schedules event-risk awareness only. It does not infer a macro
directional signal or substitute event calendars for point-in-time data.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


BLS_CALENDAR_URL = "https://www.bls.gov/schedule/news_release/bls.ics"
RELEVANT_TERMS = (
    "consumer price index", "employment situation", "producer price index",
    "unemployment", "real earnings", "productivity and costs",
)


def _unfold_ics(text: str) -> list[str]:
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for line in raw:
        if line.startswith((" ", "\t")) and lines:
            lines[-1] += line[1:]
        else:
            lines.append(line)
    return lines


def _unescape(value: str) -> str:
    return (
        value.replace("\\n", " ")
        .replace("\\N", " ")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
    )


def _parse_ics_datetime(property_line: str) -> datetime | None:
    try:
        key, value = property_line.split(":", 1)
        params = key.split(";")[1:]
        if re.fullmatch(r"\d{8}", value):
            return datetime.combine(date.fromisoformat(
                f"{value[:4]}-{value[4:6]}-{value[6:8]}"
            ), time.min, tzinfo=timezone.utc)
        if value.endswith("Z"):
            return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        tz_name = next(
            (p.split("=", 1)[1] for p in params if p.startswith("TZID=")),
            "America/New_York",
        )
        zone = ZoneInfo(tz_name)
        return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=zone).astimezone(timezone.utc)
    except (ValueError, ZoneInfoNotFoundError, IndexError):
        return None


def parse_bls_ics(
    ics_text: str,
    *,
    now: datetime | None = None,
    days_ahead: int = 45,
) -> list[dict[str, str]]:
    """Parse relevant upcoming BLS events from a downloaded ICS payload."""
    if not isinstance(ics_text, str) or "BEGIN:VCALENDAR" not in ics_text:
        raise ValueError("Invalid BLS iCalendar payload.")
    if days_ahead < 1:
        raise ValueError("days_ahead must be positive.")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    now = now.astimezone(timezone.utc)
    end = now + timedelta(days=days_ahead)

    events: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in _unfold_ics(ics_text):
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT":
            if current is None:
                continue
            start_line = current.get("DTSTART", "")
            start = _parse_ics_datetime(start_line) if start_line else None
            summary = _unescape(current.get("SUMMARY", "")).strip()
            if start is not None and now <= start <= end and summary:
                normalized = summary.casefold()
                if any(term in normalized for term in RELEVANT_TERMS):
                    events.append({
                        "title": summary,
                        "starts_at_utc": start.isoformat(),
                        "source": "BLS official release calendar",
                    })
            current = None
        elif current is not None and ":" in line:
            key, value = line.split(":", 1)
            if key.startswith("DTSTART"):
                current["DTSTART"] = line
            elif key == "SUMMARY":
                current["SUMMARY"] = value

    return sorted(events, key=lambda event: event["starts_at_utc"])
