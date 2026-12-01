"""从报告投影导出派生表；与只读投影分离。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
from deburring_re.infrastructure.tables import write_rows


def export_summaries(data: dict[str, Any], root: Path) -> None:
    rows, offsets = data["rows"], data["offsets"]
    attempts, failures = data["attempts"], data["failure_summary"]
    region_matrix = data["region_matrix"]
    write_rows(root / "normal_reachability/candidate_status.csv", rows)
    write_rows(
        root / "base_summary.csv",
        [
            {
                k: row.get(k)
                for k in (
                    "query_id",
                    "mount_axis",
                    "base_rotation_delta_matrix",
                    "position_key",
                    "position_ach_mm",
                    "base_translation_world_mm",
                    "run_state",
                    "relative_status",
                    "relative_coverage",
                    "relative_passed_region_count",
                    "origin_reference_region_count",
                    "baseline_candidate_selected",
                    "baseline_candidate_rank",
                    "baseline_selection_reason",
                    "baseline_verified_region_count",
                    "baseline_status",
                    "planning_status",
                    "primary_reason",
                    "seven_real_scene_status",
                )
            }
            for row in rows
        ],
    )
    write_rows(root / "offset_summary.csv", offsets)
    write_rows(root / "region_by_offset.csv", region_matrix)
    write_rows(root / "failure_summary.csv", failures)
    write_rows(
        root / "partial_plan_summary.csv",
        [
            {
                "base_candidate_id": item["base_candidate_id"],
                "case_id": item["case_id"],
                "scope": item["evaluation_scope"],
                "planning_status": item["planning_status"],
                "verified_region_count": len(item.get("passed_regions", [])),
                "passed_regions": item.get("passed_regions", []),
                "missing_required_regions": item.get("missing_required_regions", []),
                "trajectory_path": item.get("trajectory_path"),
                "evidence_path": item["evidence_path"],
            }
            for item in attempts
            if item["planning_status"] == "partial"
        ],
    )
