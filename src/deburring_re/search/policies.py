"""以原始安装位置的完整链结果为门槛，保留全部合格位置。"""

from __future__ import annotations

from typing import Any

from deburring_re.configuration import AnalysisError

BASELINE_CANDIDATE_POLICY = "all_passed_or_more_regions_than_origin"
ORIGIN = (0, 0, 0)


def origin_reference(
    result: dict[str, Any], required: tuple[str, ...]
) -> dict[str, Any]:
    """从本轮原点完整链的最终验证结果确定区域数，不把超时或错误当作零。"""
    if result["planning_status"] not in ("passed", "partial", "failed"):
        raise AnalysisError(
            "原始基座完整链结果未决或出错，尚不能确定预筛保留门槛；证据已保存"
        )
    regions = sorted(set(result.get("passed_regions", [])) & set(required))
    if regions and result.get("planned_subset_trajp_status") != "passed":
        raise AnalysisError("原始基座保留区域缺少最终轨迹验证，不能作为筛选门槛")
    return {
        "schema_version": 1,
        "position_ach_mm": list(ORIGIN),
        "planning_status": result["planning_status"],
        "retained_region_count": len(regions),
        "retained_region_ids": regions,
        "required_region_ids": list(required),
        "count_basis": "original_base_full_chain_final_validated_regions",
        "evidence_path": result["evidence_path"],
        "policy": BASELINE_CANDIDATE_POLICY,
    }


def candidate_decision(
    row: dict[str, Any], reference_count: int, required: tuple[str, ...]
) -> dict[str, Any]:
    """全通过位置保留，部分通过位置须严格多于原点完整链已验证区域数。"""
    passed = {
        key
        for key, value in row.get("region_status", {}).items()
        if value["status"] == "passed"
    } & set(required)
    all_passed = bool(required) and len(passed) == len(required)
    selected = all_passed or len(passed) > reference_count
    return {
        "relative_passed_region_count": len(passed),
        "origin_reference_region_count": reference_count,
        "baseline_candidate_selected": selected,
        "baseline_selection_reason": (
            "all_required_regions_point_screen_passed"
            if all_passed
            else (
                "point_screen_region_count_above_origin_full_chain"
                if selected
                else (
                    "relative_screen_not_evaluated"
                    if row["relative_status"] == "not_evaluated"
                    else "point_screen_region_count_not_above_origin_full_chain"
                )
            )
        ),
    }


__all__ = [
    "BASELINE_CANDIDATE_POLICY",
    "ORIGIN",
    "candidate_decision",
    "origin_reference",
]
