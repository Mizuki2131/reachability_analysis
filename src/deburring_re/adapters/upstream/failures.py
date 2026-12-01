"""4359c37 异常文本适配；历史 primary_reason 仍保留，新增终止/触发字段。"""

from __future__ import annotations
from typing import Any


def outcome_reasons(outcome: dict[str, Any]) -> dict[str, Any]:
    failure = outcome.get("failure") or {}
    reason = failure.get("primary_reason")
    chain = failure.get("exception_chain", [])
    no_paths = reason == "geometry_recovery_no_cut_paths" or any(
        "没有可规划的刀具切削路径" in item.get("message", "") for item in chain
    )
    trigger = failure.get("first_blocking_failure")
    if trigger is None and failure:
        trigger = {
            "category": reason,
            "stage": failure.get("stage"),
            "evidence_scope": "exception_only_no_per_region_inference",
        }
    recovery = outcome.get("geometry_recovery") or {}
    return {
        "trigger_reason": trigger,
        "terminal_reason": "no_cut_paths_after_recovery" if no_paths else reason,
        "recovery_action": recovery.get("records", []),
    }
