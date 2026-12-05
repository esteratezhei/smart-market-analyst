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
    if not any("تحلیلگر هوشمند بازار" in title for title in titles):
        raise AssertionError(f"Dashboard title was not rendered: {titles!r}")

    errors = [str(item.value) for item in app.error]
    if any("دریافت یا پردازش داده ناموفق بود" in message for message in errors):
        raise AssertionError(
            "Dashboard could not load/reconcile market data: " + " | ".join(errors)
        )
    if not any("WAIT" in message for message in errors):
        raise AssertionError(
            "Expected the conservative WAIT decision gate to be visible; "
            f"rendered errors were: {errors!r}"
        )

    print("PASS: Streamlit V4 dashboard rendered with live/reconciled data.")
    print("PASS: conservative WAIT gate is visible; no unapproved trade signal.")


if __name__ == "__main__":
    main()
