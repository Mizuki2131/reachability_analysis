"""validation.scene：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from dataclasses import replace
from typing import Any
import numpy as np
from deburring_re.configuration import AnalysisError


def translated_config(
    config: Any,
    b: np.ndarray,
    offset_mm: int,
    rotation: np.ndarray | None = None,
    workspace_world_bounds=None,
) -> Any:
    """固定旋转，只平移相机外参和实际工件偏移。"""
    from ai_trim.configuration.trim_plan import _validate_config

    camera = config.geometry.t_robot_base_mecheye_camera.copy()
    camera[:3, 3] -= b
    if rotation is not None:
        camera[:3, :] = rotation.T @ camera[:3, :]
    translation = config.conveyor.translation_mm.copy()
    translation[0] += offset_mm
    result = replace(
        config,
        geometry=replace(config.geometry, t_robot_base_mecheye_camera=camera),
        conveyor=replace(config.conveyor, translation_mm=translation),
    )
    if workspace_world_bounds is not None:
        from itertools import product

        corners = np.asarray(list(product(*np.asarray(workspace_world_bounds).T)))
        points = (corners - b) @ rotation
        result = replace(
            result,
            planning=replace(
                result.planning,
                parameters=replace(
                    result.planning.parameters,
                    workspace_min_mm=points.min(axis=0),
                    workspace_max_mm=points.max(axis=0),
                ),
            ),
        )
    _validate_config(result)
    return result


def translated_obstacles(
    obstacles: Any, b: np.ndarray, rotation: np.ndarray | None = None
) -> Any:
    """现场障碍固定于W，在候选B系中统一减基座平移。"""
    from ai_trim.configuration.environment_obstacles import (
        BoxObstacle,
        CylinderObstacle,
        SphereObstacle,
    )

    r = np.eye(3) if rotation is None else np.asarray(rotation)
    if (
        not np.array_equal(np.abs(r).sum(axis=0), np.ones(3))
        or not np.array_equal(np.abs(r).sum(axis=1), np.ones(3))
        or not np.isin(r, [-1, 0, 1]).all()
    ):
        raise AnalysisError("静态 AABB 换系只支持声明的六个带符号置换旋转")

    def local(value):
        return tuple((np.asarray(value) - b) @ r)

    result = []
    for item in obstacles.obstacles:
        if isinstance(item, BoxObstacle):
            result.append(
                replace(
                    item,
                    corner_a_mm=local(item.corner_a_mm),
                    corner_b_mm=local(item.corner_b_mm),
                )
            )
        elif isinstance(item, CylinderObstacle):
            result.append(
                replace(
                    item,
                    center_a_mm=local(item.center_a_mm),
                    center_b_mm=local(item.center_b_mm),
                )
            )
        elif isinstance(item, SphereObstacle):
            result.append(replace(item, center_mm=local(item.center_mm)))
        else:
            raise AnalysisError("未知环境碰撞实体")
    return replace(obstacles, obstacles=tuple(result))


def translated_perception(
    perception: Any, b: np.ndarray, rotation: np.ndarray | None = None
) -> Any:
    """共享相机系只读数据，现场支撑平面的B系偏置增加n·b。"""
    plane = perception.support_plane
    if plane is None:
        raise AnalysisError("实际感知缺少桌面平面")
    if rotation is None:
        new_plane = replace(
            plane,
            offset_robot_base=plane.offset_robot_base
            + float(plane.normal_robot_base @ b),
        )
    else:
        from deburring_re.adapters.upstream.scene_frames import OrientedSupportPlane

        new_plane = OrientedSupportPlane(
            plane.frame_id,
            rotation.T @ plane.normal_robot_base,
            plane.offset_robot_base + float(plane.normal_robot_base @ b),
            plane.inlier_count,
        )
    return replace(
        perception,
        regions=[replace(region) for region in perception.regions],
        rejected=list(perception.rejected),
        support_plane=new_plane,
    )


def pose_search_obstacles(obstacles: Any, spec: Any) -> Any:
    """仅移除明确 wall，加入真实地面体；桌面仍由同源感知平面提供。"""
    from ai_trim.configuration.environment_obstacles import BoxObstacle

    present = {item.name for item in obstacles.obstacles}
    if not set(spec.excluded_obstacles) <= present:
        raise AnalysisError("找不到需要排除的 wall，拒绝静默改变场景")
    items = [
        item for item in obstacles.obstacles if item.name not in spec.excluded_obstacles
    ]
    if any(item.name == "ground" for item in items):
        raise AnalysisError("ground 名称已存在")
    items.append(
        BoxObstacle(
            "ground",
            (-10000.0, -10000.0, spec.floor_z_world_mm - 10000.0),
            (10000.0, 10000.0, spec.floor_z_world_mm),
        )
    )
    return replace(obstacles, obstacles=tuple(items))


def placement_contacts(
    config: Any, obstacles: Any, b: np.ndarray, rotation: np.ndarray, floor_z: float
) -> tuple[Any, Any]:
    """原支座固定于现场；只对真正的原安装接触或平装地面接触豁免静止 base_link。"""
    upright = np.array_equal(rotation, np.eye(3))
    original = upright and np.array_equal(b, np.zeros(3))
    floor_mount = upright and abs(float(b[2]) - floor_z) < 1e-7
    items = []
    for item in obstacles.obstacles:
        if item.name == "base" and not original:
            item = replace(item, name="original_mount")
        if item.name == "ground" and floor_mount:
            item = replace(item, name="base")
        items.append(item)
    contacts = config.collision.allowed_contacts if original or floor_mount else ()
    return replace(
        config, collision=replace(config.collision, allowed_contacts=contacts)
    ), replace(obstacles, obstacles=tuple(items))
