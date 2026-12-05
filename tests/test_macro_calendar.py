import unittest
from datetime import datetime, timezone

from macro_calendar import parse_bls_ics, parse_bls_schedule_html


class MacroCalendarTests(unittest.TestCase):
    def test_parses_and_sorts_relevant_events_in_utc(self):
        payload = """BEGIN:VCALENDAR
VERSION:2.0
BEGIN:VEVENT
DTSTART;TZID=America/New_York:20261210T083000
SUMMARY:Consumer Price Index
END:VEVENT
BEGIN:VEVENT
DTSTART:20261204T133000Z
SUMMARY:Employment Situation
END:VEVENT
BEGIN:VEVENT
DTSTART:20261208T140000Z
SUMMARY:Unrelated release
END:VEVENT
END:VCALENDAR
"""
        events = parse_bls_ics(
            payload,
            now=datetime(2026, 12, 1, tzinfo=timezone.utc),
            days_ahead=20,
        )
        self.assertEqual([e["title"] for e in events], [
            "Employment Situation", "Consumer Price Index"
        ])
        self.assertEqual(events[0]["starts_at_utc"], "2026-12-04T13:30:00+00:00")
        self.assertEqual(events[1]["starts_at_utc"], "2026-12-10T13:30:00+00:00")

    def test_unfolds_long_summary_and_unescapes_commas(self):
        payload = """BEGIN:VCALENDAR
BEGIN:VEVENT
DTSTART:20261210T133000Z
SUMMARY:Consumer Price Index for Urban Consumers\\,
 including seasonal adjustment
END:VEVENT
END:VCALENDAR
"""
        events = parse_bls_ics(
            payload,
            now=datetime(2026, 12, 1, tzinfo=timezone.utc),
            days_ahead=20,
        )
        self.assertEqual(len(events), 1)
        self.assertIn(",", events[0]["title"])

    def test_parses_official_bls_monthly_html_fallback_and_eastern_time(self):
        html = """
        <h1>Schedule of Selected Releases</h1>
        <table>
        <tr><td>Tuesday, December 08, 2026 08:30 AM</td><td>Productivity and Costs (R) for Third Quarter 2026</td></tr>
        <tr><td>Thursday, December 10, 2026 08:30 AM</td><td>Consumer Price Index for November 2026</td></tr>
        <tr><td>Tuesday, December 15, 2026 08:30 AM</td><td>Producer Price Index for November 2026</td></tr>
        <tr><td>Friday, December 25, 2026</td><td>Christmas Day</td></tr>
        </table>
        NOTE: All times on calendar are Eastern Time.
        """
        events = parse_bls_schedule_html(
            html,
            now=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
            days_ahead=20,
        )
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0]["title"], "Productivity and Costs (R) for Third Quarter 2026")
        self.assertEqual(events[0]["starts_at_utc"], "2026-12-08T13:30:00+00:00")
        self.assertEqual(events[1]["starts_at_utc"], "2026-12-10T13:30:00+00:00")
        self.assertEqual(events[2]["title"], "Producer Price Index for November 2026")

    def test_monthly_html_parser_rejects_unrelated_or_malformed_page(self):
        with self.assertRaises(ValueError):
            parse_bls_schedule_html("<html><body>not a schedule</body></html>")
        with self.assertRaises(ValueError):
            parse_bls_schedule_html(
                "<h1>Schedule of Selected Releases</h1>",
                now=datetime(2026, 12, 5),
            )

    def test_parses_future_fomc_meeting_windows_without_inventing_times(self):
        html = """
        <h3>2026 FOMC Meetings</h3>
        <p>January</p><p>27-28</p>
        <p>December</p><p>8-9*</p>
        <h3>2025 FOMC Meetings</h3>
        <p>December</p><p>9-10*</p>
        <h3>2027 FOMC Meetings</h3>
        <p>January</p><p>26-27</p>
        <p>March</p><p>16-17</p>
        """
        from macro_calendar import parse_fomc_calendar
        meetings = parse_fomc_calendar(
            html, now=datetime(2026, 12, 5, tzinfo=timezone.utc)
        )
        self.assertEqual(
            [(m["start_date"], m["end_date"]) for m in meetings],
            [("2026-12-08", "2026-12-09"),
             ("2027-01-26", "2027-01-27"),
             ("2027-03-16", "2027-03-17")],
        )
        self.assertEqual(meetings[0]["tentative"], "false")
        self.assertEqual(meetings[1]["tentative"], "true")
        self.assertNotIn("starts_at_utc", meetings[0])

    def test_rejects_naive_now_and_invalid_calendar(self):
        with self.assertRaises(ValueError):
            parse_bls_ics("not a calendar")
        with self.assertRaises(ValueError):
            parse_bls_ics(
                "BEGIN:VCALENDAR\\nEND:VCALENDAR",
                now=datetime(2026, 12, 1),
            )


if __name__ == "__main__":
    unittest.main()
