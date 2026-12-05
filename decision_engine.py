"""Conservative decision gate for the BTC research dashboard.

This module deliberately refuses to emit BUY/SELL until a strategy has a
registered, independently validated approval record. Descriptive indicators
and pattern events are not sufficient evidence of a tradable edge.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def build_decision_snapshot(
    *,
    data_errors: Sequence[str] = (),
    data_warnings: Sequence[str] = (),
    regimes: Mapping[str, str] | None = None,
    approved_tactical_strategy_id: str | None = None,
    approved_cycle_model_id: str | None = None,
) -> dict[str, Any]:
    """Return separate tactical and cycle decisions with explicit blockers.

    Approval IDs are intentionally absent in the current research release.
    No indicator vote, pattern label, or score can bypass this gate.
    """
    regime_map = dict(regimes or {})
    errors = [str(item) for item in data_errors]
    warnings = [str(item) for item in data_warnings]
    data_ready = not errors and not warnings

    tactical_blockers: list[str] = []
    if errors:
        tactical_blockers.append("داده نامعتبر است؛ تحلیل متوقف می‌شود.")
    if warnings:
        tactical_blockers.append("هشدار کیفیت داده وجود دارد؛ ورود مجاز نیست.")
    if not approved_tactical_strategy_id:
        tactical_blockers.append(
            "هیچ استراتژی معاملاتی با مزیت آماری مستقل و پایدار تأیید نشده است."
        )

    cycle_blockers: list[str] = []
    if errors:
        cycle_blockers.append("داده نامعتبر است؛ ارزیابی چرخه متوقف می‌شود.")
    if warnings:
        cycle_blockers.append("کیفیت داده برای نتیجه چرخه‌ای کافی نیست.")
    if not approved_cycle_model_id:
        cycle_blockers.append(
            "مدل کف/سقف ماژور هنوز از نظر دقت زمانی و مکانی خارج از نمونه تأیید نشده است."
        )

    # Current release has no approved strategy/model IDs. The explicit
    # status is WAIT, never an inferred directional trade call.
    tactical_ready = data_ready and bool(approved_tactical_strategy_id)
    cycle_ready = data_ready and bool(approved_cycle_model_id)
    return {
        "overall_action": "WAIT",
        "data_status": "valid" if data_ready else ("invalid" if errors else "warning"),
        "regimes": regime_map,
        "tactical": {
            "action": "WAIT" if not tactical_ready else "REQUIRES_STRATEGY_EXECUTION",
            "approved_strategy_id": approved_tactical_strategy_id,
            "blockers": tactical_blockers,
        },
        "cycle": {
            "action": "WAIT" if not cycle_ready else "MODEL_CONTEXT_ONLY",
            "approved_model_id": approved_cycle_model_id,
            "blockers": cycle_blockers,
        },
        "position_status": "NO_POSITION",
        "probability": None,
        "trade_levels": None,
        "release_status": "research_only_no_approved_edge",
    }
