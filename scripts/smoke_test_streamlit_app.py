"""Live-data Streamlit smoke test for the V4 dashboard.

Runs the real Streamlit script through AppTest. This deliberately exercises
archive loading, Kraken reconciliation, analysis rendering, and the WAIT gate.
It does not approve a trading strategy or require directional signals.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def main() -> None:
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app_v4.py"), default_timeout=150).run()

    if app.exception:
        details = "\n".join(str(item.value) for item in app.exception)
        raise AssertionError(f"Streamlit app raised an uncaught exception:\n{details}")

    titles = [str(item.value) for item in app.title]
    buttons = [str(item.label) for item in app.button]
    if "تازه‌سازی" not in buttons:
        raise AssertionError(f"Manual refresh control missing: {buttons!r}")
    headings = [str(item.value) for item in app.subheader]
    required_headings = ["سلامت و کیفیت داده", "ساختار بازارِ تأییدشده", "خروجی موتور تصمیم‌گیری", "هم‌سویی چندتایم‌فریم"]
    missing_headings = [heading for heading in required_headings if heading not in headings]
    if missing_headings:
        raise AssertionError(f"Dashboard sections were not rendered: {missing_headings!r}")
    if not any("تحلیلگر هوشمند بازار" in title for title in titles):
        raise AssertionError(f"Dashboard title was not rendered: {titles!r}")

    errors = [str(item.value) for item in app.error]
    if any("دریافت یا پردازش داده ناموفق بود" in message for message in errors):
        raise AssertionError(
            "Dashboard could not load/reconcile market data: " + " | ".join(errors)
        )
    decision_messages = [str(item.value) for item in app.info] + [str(item.value) for item in app.warning]
    if not any("WAIT" in message for message in decision_messages):
        raise AssertionError(
            "Expected the conservative WAIT decision gate to be visible; "
            f"rendered messages were: {decision_messages!r}"
        )

    print("PASS: Streamlit V4 dashboard rendered with live/reconciled data.")
    print("PASS: refresh control and core analysis sections are present.")
    print("PASS: conservative WAIT gate is visible; no unapproved trade signal.")


if __name__ == "__main__":
    main()
