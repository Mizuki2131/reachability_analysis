"""全域六安装方向搜索参数，保持旧三平移配置兼容。"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any
from deburring_re.configuration import AnalysisError, exact
from deburring_re.search.mounts import MOUNT_AXES


@dataclass(frozen=True)
class PoseSearchSpec:
    mount_axes: tuple[str, ...]
    initial_step_mm: int
    coarse_budget_fraction: float
    refinement_steps_mm: tuple[int, ...]
    refinement_centers_per_mount: int
    floor_z_world_mm: float
    representative_side_obstacle: str
    representative_side_axis: int
    representative_side_sign: int
    excluded_obstacles: tuple[str, ...]
    reach_margin_mm: float
    domain_world_limits_mm: tuple[tuple[float, float], ...] | None


def load_pose_spec(raw: dict[str, Any], max_positions: int) -> PoseSearchSpec:
    exact(raw, set(PoseSearchSpec.__dataclass_fields__), "pose_search")
    if tuple(raw["mount_axes"]) != MOUNT_AXES:
        raise AnalysisError(f"六个安装方向必须按 {MOUNT_AXES} 明确列出")
    if not 6 <= max_positions <= 20000:
        raise AnalysisError("六方向总位姿预算必须在 6..20000，六方向共用总上限")
    if (
        type(raw["initial_step_mm"]) is not int
        or raw["initial_step_mm"] < 50
        or raw["initial_step_mm"] % 50
    ):
        raise AnalysisError("全域初始步长必须为至少50mm的50mm倍数")
    if not 0.1 <= raw["coarse_budget_fraction"] <= 1:
        raise AnalysisError("coarse_budget_fraction 必须在0.1..1")
    if (
        type(raw["refinement_centers_per_mount"]) is not int
        or raw["refinement_centers_per_mount"] < 0
    ):
        raise AnalysisError("每方向细化中心数量必须为非负整数")
    steps = raw["refinement_steps_mm"]
    if any(type(v) is not int or v < 50 or v % 50 for v in steps) or any(
        a <= b for a, b in zip([raw["initial_step_mm"], *steps], steps)
    ):
        raise AnalysisError("细化步长必须为递减的50mm倍数")
    if raw["representative_side_axis"] not in (0, 1, 2) or raw[
        "representative_side_sign"
    ] not in (-1, 1):
        raise AnalysisError("代表半空间需指定世界轴0/1/2及正负侧")
    if raw["excluded_obstacles"] != ["wall"]:
        raise AnalysisError("本工况只排除 wall，其余工件/台面/固定障碍保留")
    if (
        any(
            isinstance(raw[k], bool) or not math.isfinite(raw[k])
            for k in ("floor_z_world_mm", "reach_margin_mm")
        )
        or raw["reach_margin_mm"] < 0
    ):
        raise AnalysisError("地面高度和非负运动学边界裕量必须有限")
    limits = raw["domain_world_limits_mm"]
    if limits is not None and (
        len(limits) != 3
        or any(
            len(p) != 2 or not all(math.isfinite(v) for v in p) or p[0] > p[1]
            for p in limits
        )
    ):
        raise AnalysisError("domain_world_limits_mm 为 null 或三对有序世界坐标")
    return PoseSearchSpec(
        **{
            **raw,
            "mount_axes": tuple(raw["mount_axes"]),
            "refinement_steps_mm": tuple(steps),
            "excluded_obstacles": tuple(raw["excluded_obstacles"]),
            "domain_world_limits_mm": (
                None if limits is None else tuple(tuple(p) for p in limits)
            ),
        }
    )
