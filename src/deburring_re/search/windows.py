from __future__ import annotations
from typing import Any
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.search.grid import point_id, window


def seven_windows(
    store: ResultStore, required: tuple[str, ...]
) -> list[dict[str, Any]]:
    """仅查询已保存正常图，不外推缺失位置或混用固定环境结论。"""
    results = []
    all_required = set(required)
    for center, row in store.records.items():
        indices = window(center)
        present = [store.records.get(p) for p in indices]
        common = all_required.copy()
        known = 0
        for item in present:
            if item is None:
                common.clear()
                continue
            if item["relative_status"] in ("passed", "partial", "unresolved"):
                known += 1
            common &= {
                rid
                for rid, state in item.get("region_status", {}).items()
                if state["status"] == "passed"
            }
        if any(item is None for item in present):
            state = "outside_window_domain"
        elif common == all_required and required:
            state = "passed_relative_point_screen"
        else:
            state = "unresolved"
        results.append(
            {
                "base_candidate_id": point_id(center),
                "position_ach_mm": list(center[:3]),
                "position_key": list(center),
                "mount_axis": row.get("mount_axis"),
                "base_rotation_delta_matrix": row["base_rotation_delta_matrix"],
                "base_translation_world_mm": row["base_translation_world_mm"],
                "source_query_ids": [point_id(p) for p in indices],
                "offsets_camera_x_mm": list(range(-150, 151, 50)),
                "window_status": state,
                "source_relative_status": [
                    None if item is None else item["relative_status"]
                    for item in present
                ],
                "common_relative_regions": sorted(common),
                "common_region_coverage": (
                    len(common) / len(required) if required else None
                ),
                "known_query_count": known,
                "real_scene_status": "not_evaluated",
                "window_evidence_level": "cut_point_phi_project_fk_limits_self_only",
            }
        )
    return results
