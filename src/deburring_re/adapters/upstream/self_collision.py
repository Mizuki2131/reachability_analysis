"""分析专用自碰撞FK复用；共享原只读几何，查询工作区逐调用独占。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ai_trim.geometry.tool_mount import ToolGeometry
from ai_trim.planning.collision.robot_spheres import _chain_transforms_m
from ai_trim.planning.collision.self_collision import (
    SelfCollisionChecker,
    SelfCollisionError,
    SelfCollisionResult,
    _boxes_separated_batch,
    _convex_intersection_batch,
    load_cached_self_collision_checker,
)


class AnalysisSelfCollisionChecker(SelfCollisionChecker):
    """以私有属性字典引用原不可变模型，不修改上游几何缓存中的实例。"""

    def __init__(self, source: SelfCollisionChecker) -> None:
        """引用实际模型的只读数组和原生函数；查询不共享可变工作区。"""
        self.__dict__.update(vars(source))

    def check(
        self,
        joints_rad: np.ndarray,
        *,
        transform_query: Callable[..., np.ndarray] | None = None,
    ) -> SelfCollisionResult:
        """检查每个状态的全部非安装部件对，未收敛按碰撞拒绝。

        参数
        ----
        joints_rad
            真实有限 (n,6) 关节角，单位 rad。
        返回
        ----
        SelfCollisionResult
            全部状态的通过掩码及碰撞部件对。
        异常
        ----
        SelfCollisionError
            状态数组结构错误。
        """
        q = np.asarray(joints_rad, dtype=np.float64)
        if q.ndim != 2 or q.shape[1:] != (6,) or not np.isfinite(q).all():
            raise SelfCollisionError("自碰撞检测需要有限 (n,6) 真实关节数组")
        passed = np.ones(len(q), dtype=bool)
        records: list[list[tuple[str, str]]] = [[] for _ in q]
        unresolved = 0
        witnesses: dict[tuple[int, int], np.ndarray] = {}
        # 同步分批保留世界顶点，AABB和窄相位共享；不展开整条稠密轨迹的大数组。
        for start in range(0, len(q), 64):
            values = q[start : start + 64]
            transforms = (
                _chain_transforms_m if transform_query is None else transform_query
            )
            cad = transforms(self._origins, self._axes, values)
            tool = transforms(self._tool_origins, self._tool_axes, values)[:, -1]
            component_transforms = (*np.moveaxis(cad, 1, 0), tool, tool)
            rotations = np.stack([t[:, :3, :3] for t in component_transforms], axis=1)
            centers = np.stack(
                [
                    np.einsum("nij,j->ni", t[:, :3, :3], center) + t[:, :3, 3]
                    for t, center in zip(
                        component_transforms, self._box_centers, strict=True
                    )
                ],
                axis=1,
            )
            world = tuple(
                np.matmul(vertices[None], np.swapaxes(t[:, :3, :3], -1, -2))
                + t[:, None, :3, 3]
                for vertices, t in zip(
                    self._vertices,
                    component_transforms,
                    strict=True,
                )
            )
            lower = np.stack([vertices.min(axis=1) for vertices in world], axis=1)
            upper = np.stack([vertices.max(axis=1) for vertices in world], axis=1)
            for a, b in self._pairs:
                overlap = np.all(
                    (lower[:, a] <= upper[:, b] + self._distance_m)
                    & (lower[:, b] <= upper[:, a] + self._distance_m),
                    axis=1,
                )
                indices = np.flatnonzero(overlap)
                if not len(indices):
                    continue
                # 盒体包住完整凸体；面法向间隙仅证明分离，不确定时仍执行原GJK。
                separated = _boxes_separated_batch(
                    rotations[indices, a],
                    rotations[indices, b],
                    centers[indices, b] - centers[indices, a],
                    self._box_extents[a],
                    self._box_extents[b],
                    self._distance_m,
                )
                indices = indices[~separated]
                if not len(indices):
                    continue
                if self._native_many is None:
                    collisions, uncertain, witness = _convex_intersection_batch(
                        world[a][indices],
                        world[b][indices],
                        self._distance_m,
                        witnesses.get((a, b)),
                    )
                    if witness is not None:
                        witnesses[a, b] = witness
                else:
                    collisions, uncertain, evaluated = self._native_many(
                        [(world[a][i], world[b][i]) for i in indices],
                        indices,
                        self._distance_m,
                        False,
                    )
                    if not evaluated.all():
                        raise SelfCollisionError("完整自碰撞查询遗漏原生GJK部件对")
                for local in indices[collisions]:
                    index = start + int(local)
                    records[index].append((self.names[a], self.names[b]))
                    passed[index] = False
                unresolved += int(uncertain.sum())
        passed.setflags(write=False)
        return SelfCollisionResult(
            passed, tuple(tuple(row) for row in records), unresolved
        )


def load_analysis_self_collision_checker(
    urdf_path: Path,
    tool: ToolGeometry,
    calibrated_urdf_text: str,
    *,
    clearance_mm: float,
    numerical_margin_mm: float,
    backend: str = "python",
) -> AnalysisSelfCollisionChecker:
    """在原只读几何缓存外创建分析视图，原检查器及其API保持不变。"""
    return AnalysisSelfCollisionChecker(
        load_cached_self_collision_checker(
            urdf_path,
            tool,
            calibrated_urdf_text,
            clearance_mm=clearance_mm,
            numerical_margin_mm=numerical_margin_mm,
            backend=backend,
        )
    )


__all__ = ["AnalysisSelfCollisionChecker", "load_analysis_self_collision_checker"]
