"""Parser for official BLS iCalendar macro-release events.

This module schedules event-risk awareness only. It does not infer a macro
directional signal or substitute event calendars for point-in-time data.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from html import unescape as html_unescape
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


BLS_CALENDAR_URL = "https://www.bls.gov/schedule/news_release/bls.ics"
BLS_SCHEDULE_URL_TEMPLATE = "https://blsmon1.bls.gov/schedule/{year}/{month:02d}_sched_list.htm"
FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
RELEVANT_TERMS = (
    "consumer price index", "employment situation", "producer price index",
    "unemployment", "real earnings", "productivity and costs",
    "job openings and labor turnover", "employment cost index",
    "employer costs for employee compensation", "import and export price indexes",
    "import/export price indexes",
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


def parse_bls_schedule_html(
    html_text: str,
    *,
    now: datetime | None = None,
    days_ahead: int = 45,
) -> list[dict[str, str]]:
    """Parse official BLS month-list pages when the iCalendar feed is blocked."""
    if not isinstance(html_text, str) or not re.search(
        r"Schedule of Selected Releases|Schedule of Releases", html_text, re.IGNORECASE
    ):
        raise ValueError("Invalid official BLS monthly schedule page.")
    if days_ahead < 1:
        raise ValueError("days_ahead must be positive.")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    now = now.astimezone(timezone.utc)
    end = now + timedelta(days=days_ahead)

    plain = re.sub(r"<[^>]+>", " ", html_text)
    plain = re.sub(r"\s+", " ", html_unescape(plain))
    weekdays = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    months = (
        "January|February|March|April|May|June|July|August|September|October|November|December"
    )
    row_pattern = re.compile(
        rf"\b{weekdays},?\s+({months})\s+(\d{{1,2}}),?\s+(\d{{4}})"
        rf"\s+(\d{{1,2}}:\d{{2}})\s*(AM|PM)\s+(.*?)"
        rf"(?=\s+{weekdays},?\s+(?:{months})\s+\d{{1,2}},?\s+\d{{4}}"
        rf"(?:\s+\d{{1,2}}:\d{{2}}\s*(?:AM|PM))?|\s+NOTE:|\s+Last Modified Date:|$)",
        re.IGNORECASE,
    )

    events: list[dict[str, str]] = []
    for match in row_pattern.finditer(plain):
        month, day, year, clock, meridiem, title = match.groups()
        try:
            local = datetime.strptime(
                f"{month} {day} {year} {clock} {meridiem}",
                "%B %d %Y %I:%M %p",
            ).replace(tzinfo=ZoneInfo("America/New_York"))
        except (ValueError, ZoneInfoNotFoundError):
            continue
        start = local.astimezone(timezone.utc)
        normalized = title.casefold()
        if now <= start <= end and any(term in normalized for term in RELEVANT_TERMS):
            events.append({
                "title": title.strip(),
                "starts_at_utc": start.isoformat(),
                "source": "BLS official monthly release schedule",
            })
    unique = {
        (event["starts_at_utc"], event["title"]): event
        for event in events
    }
    return sorted(unique.values(), key=lambda event: event["starts_at_utc"])


def parse_fomc_calendar(
    html_text: str,
    *,
    now: datetime | None = None,
    years_ahead: int = 2,
) -> list[dict[str, str]]:
    """Extract official FOMC meeting windows; no unlisted decision time is inferred."""
    if not isinstance(html_text, str) or "FOMC Meetings" not in html_text:
        raise ValueError("Invalid Federal Reserve FOMC calendar page.")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware.")
    current_year = now.astimezone(timezone.utc).year
    plain = re.sub(r"<[^>]+>", " ", html_text)
    plain = re.sub(r"\s+", " ", _unescape(plain))
    months = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    meetings: list[dict[str, str]] = []
    for year in range(current_year, current_year + years_ahead + 1):
        heading = re.search(rf"\b{year}\s+FOMC Meetings\b", plain)
        if not heading:
            continue
        next_heading = re.search(r"\b20\d{2}\s+FOMC Meetings\b", plain[heading.end():])
        section_end = heading.end() + next_heading.start() if next_heading else len(plain)
        section = plain[heading.end():section_end]
        for month_index, month in enumerate(months, start=1):
            match = re.search(rf"\b{month}\s+(\d{{1,2}})\s*-\s*(\d{{1,2}})", section)
            if not match:
                continue
            start_day, end_day = int(match.group(1)), int(match.group(2))
            try:
                start = date(year, month_index, start_day)
                end = date(year, month_index, end_day)
            except ValueError:
                continue
            if end < now.astimezone(timezone.utc).date():
                continue
            meetings.append({
                "title": "FOMC meeting",
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "tentative": "true" if year > current_year else "false",
                "source": "Federal Reserve official FOMC calendar",
            })
    unique = {item["start_date"]: item for item in meetings}
    return sorted(unique.values(), key=lambda item: item["start_date"])
