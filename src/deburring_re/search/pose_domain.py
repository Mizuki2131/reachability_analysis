"""按任务目标与 URDF 几何上界构建全域，先覆盖六方向再局部细化。"""

from __future__ import annotations
from itertools import product
import math
from typing import Any
import numpy as np
from deburring_re.configuration import AnalysisError
from deburring_re.search.grid import PositionGrid, Point
from deburring_re.search.mounts import MOUNT_AXES, mount_rotation


class PoseGrid:
    def __init__(self, basis, world_bounds, target_bounds, reach, spec, side_plane):
        self.basis = np.asarray(basis)
        self.world_bounds = np.asarray(world_bounds)
        self.target_bounds = np.asarray(target_bounds)
        self.reach_mm = float(reach)
        self.spec = spec
        self.side_plane = float(side_plane)
        self.steps = (spec.initial_step_mm,) * 3
        self.planning_workspace_world_bounds = np.stack(
            (self.world_bounds[0] - reach - 250, self.world_bounds[1] + reach + 250)
        )
        self.planning_workspace_world_bounds[0, 2] = spec.floor_z_world_mm

    def world(self, point: Point):
        return self.basis @ np.asarray(point[:3], dtype=float)

    def rotation(self, point: Point):
        return mount_rotation(point[3])

    def allowed(self, point: Point):
        if len(point) != 4 or not 0 <= point[3] < 6:
            return False
        b = self.world(point)
        if (
            np.any(b < self.world_bounds[0] - 1e-7)
            or np.any(b > self.world_bounds[1] + 1e-7)
            or b[2] < self.spec.floor_z_world_mm - 1e-7
        ):
            return False
        if (
            self.spec.representative_side_sign
            * (b[self.spec.representative_side_axis] - self.side_plane)
            < -1e-7
        ):
            return False
        distance = np.maximum(
            np.maximum(self.target_bounds[0] - b, b - self.target_bounds[1]), 0
        )
        return bool(np.linalg.norm(distance) <= self.reach_mm + 1e-7)


def create_domain(
    prepared: Any, model: Any, config: Any, obstacles: Any, spec: Any, budget: int
):
    targets = prepared.ee_targets_mm
    if not len(targets):
        raise AnalysisError("没有 EEF 切削目标，无法确定搜索域")
    # 任一旋转关节只改变方向，末端距根不超过所有固定原点平移长度之和。
    reach = (
        sum(float(np.linalg.norm(j.origin[:3, 3])) for j in model._joints) * 1000
        + spec.reach_margin_mm
    )
    target_bounds = np.stack(
        (targets[:, :3, 3].min(axis=0), targets[:, :3, 3].max(axis=0))
    )
    bounds = np.stack((target_bounds[0] - reach, target_bounds[1] + reach))
    bounds[0, 2] = max(bounds[0, 2], spec.floor_z_world_mm)
    table = next(
        (o for o in obstacles.obstacles if o.name == spec.representative_side_obstacle),
        None,
    )
    if table is None or not hasattr(table, "corner_a_mm"):
        raise AnalysisError("代表半空间必须明确引用现场的台面/输送台 box")
    side_plane = float(
        (np.asarray(table.corner_a_mm) + table.corner_b_mm)[
            spec.representative_side_axis
        ]
        / 2
    )
    axis = spec.representative_side_axis
    if spec.representative_side_sign > 0:
        bounds[0, axis] = max(bounds[0, axis], side_plane)
    else:
        bounds[1, axis] = min(bounds[1, axis], side_plane)
    if spec.domain_world_limits_mm is not None:
        override = np.asarray(spec.domain_world_limits_mm).T
        bounds = np.stack(
            (np.maximum(bounds[0], override[0]), np.minimum(bounds[1], override[1]))
        )
    if np.any(bounds[0] > bounds[1]):
        raise AnalysisError("地面/代表半空间/显式范围的交集为空")
    base = PositionGrid.create(
        config.geometry.t_robot_base_mecheye_camera,
        (50, 50, 50),
        ((-10000, 10000),) * 3,
    )
    grid = PoseGrid(base.basis, bounds, target_bounds, reach, spec, side_plane)
    corners = np.asarray(list(product(*bounds.T))) @ np.linalg.inv(grid.basis).T
    parameter_bounds = np.stack((corners.min(axis=0), corners.max(axis=0)))
    step = spec.initial_step_mm
    coarse_budget = max(6, int(budget * spec.coarse_budget_fraction))
    rejected = 0
    while True:
        axes = [
            range(math.floor(lo / step) * step, math.ceil(hi / step) * step + 1, step)
            for lo, hi in zip(*parameter_bounds)
        ]
        points = []
        rejected = 0
        for ach in product(*axes):
            if grid.allowed((*ach, 0)):
                points.extend((*ach, mount) for mount in range(6))
            else:
                rejected += 6
        # 原始安装是统一门槛参考，不按其它安装方向各算一轮搜索。
        origin = (0, 0, 0, 0)
        if origin not in points and grid.allowed(origin):
            points.append(origin)
        if len(points) <= coarse_budget:
            break
        step += 50
    if not points:
        raise AnalysisError("全域规则网格中没有合法位置；请检查范围")
    if origin not in points:
        raise AnalysisError("原始基座不在所声明代表域，无法使用原点完整链门槛")
    grid.steps = (step,) * 3
    domain = {
        "schema_version": 1,
        "mode": "global_six_axis_mounts",
        "max_pose_queries": budget,
        "mounts": [
            {
                "axis": axis,
                "index": i,
                "rotation_world_from_base": mount_rotation(i).tolist(),
            }
            for i, axis in enumerate(MOUNT_AXES)
        ],
        "world_bounds_mm": bounds.tolist(),
        "parameter_bounds_ach_mm": parameter_bounds.tolist(),
        "eef_target_bounds_world_mm": target_bounds.tolist(),
        "urdf_reach_upper_bound_mm": reach,
        "reach_bound_method": "sum_norm_urdf_joint_origin_translations_plus_margin",
        "coarse_step_mm": step,
        "requested_coarse_step_mm": spec.initial_step_mm,
        "coarse_pose_count": len(points),
        "coarse_unique_translation_count": len({p[:3] for p in points}),
        "coarse_budget": coarse_budget,
        "refinement_budget": budget - len(points),
        "coarse_excluded_pose_count": rejected,
        "floor_z_world_mm": spec.floor_z_world_mm,
        "representative_halfspace": {
            "axis": "XYZ"[spec.representative_side_axis],
            "axis_index": spec.representative_side_axis,
            "sign": spec.representative_side_sign,
            "plane_world_mm": side_plane,
            "obstacle": spec.representative_side_obstacle,
            "meaning": "user_selected_representative_installation_domain_not_a_proven_scene_symmetry",
        },
        "planning_workspace_world_mm": grid.planning_workspace_world_bounds.tolist(),
        "sampling_is_continuous_exhaustive_proof": False,
    }
    return grid, points, domain
