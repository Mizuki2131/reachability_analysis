"""validation.artifacts：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
from deburring_re.infrastructure.io import plain, save_npz, write_json


def save_plan(plan: Any, path: Path) -> dict[str, Any]:
    """保存实际几何及已存在的稠密关节曲线，失败也可查看目标路径。"""
    segments = []
    arrays = {}
    for i, segment in enumerate(plan.segments):
        key = f"segment_{i:03d}"
        arrays[key] = segment.t_robot_base_tool
        segments.append(
            {
                "array_key": key,
                "segment_id": segment.segment_id,
                "kind": segment.kind,
                "execution_mode": segment.execution_mode,
                "source_region_ids": list(segment.source_region_ids),
                "source_region_id": segment.source_region_id,
                "free_motion_range": segment.free_motion_range,
            }
        )
    save_npz(path / "plan_poses.npz", **arrays)
    metadata = {
        "capture_id": plan.capture_id,
        "frame_id": plan.frame_id,
        "segments": segments,
        "detection_count": plan.detection_count,
        "planned_region_count": plan.planned_region_count,
        "rejected_detection_count": plan.rejected_detection_count,
        "metrics": plain(plan.metrics),
    }
    write_json(path / "geometry_plan.json", metadata)
    if plan.joint_trajectory_rad is not None:
        save_npz(
            path / "joint_trajectory_125hz.npz",
            **{
                key: value
                for key, value in {
                    "joint_positions_rad": plan.joint_trajectory_rad,
                    "time_from_start_s": plan.joint_trajectory_time_from_start_s,
                    "cartesian_reference_position_mm": plan.joint_trajectory_cartesian_reference_position_mm,
                    "curobo_required_sample_mask": plan.joint_trajectory_curobo_mask,
                }.items()
                if value is not None
            },
        )
    return metadata
