"""rm4d.queries：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Any
import numpy as np
from deburring_re.configuration import AnalysisError
from deburring_re.search.grid import Point, PositionGrid
from deburring_re.infrastructure.io import file_digest, read_json
from deburring_re.rm4d.coordinates import coordinates
from deburring_re.rm4d.artifacts import map_identity


class RawRm4dMap:
    """只读运动学提议地图，完整姿态/环境/连续路径另验。"""

    def __init__(
        self, path: Path, model_identity: dict[str, Any], configuration: dict[str, Any]
    ) -> None:
        from deburring_re.infrastructure.io import file_digest

        self.meta = read_json(path.with_suffix(".json"))
        expected = map_identity(configuration, model_identity)
        for key, value in expected.items():
            if self.meta.get(key) != value:
                raise AnalysisError(f"RM4D身份/参数不符：{key}；请重新build-map")
        if self.meta["array_sha256"] != file_digest(path):
            raise AnalysisError("RM4D数组哈希不符")
        with np.load(path, allow_pickle=False) as archive:
            self.observed = archive["observed"]
        self.observed.setflags(write=False)
        self.configuration = configuration
        self.map_base = np.asarray(self.meta["t_robot_base_rm4d_base_m"])
        self.map_inverse = np.linalg.inv(self.map_base)
        self.low = np.array(
            [
                configuration["z_limits_mm"][0],
                0,
                configuration["xy_limits_mm"][0],
                configuration["xy_limits_mm"][0],
            ]
        )
        self.steps = np.array(
            [
                configuration["resolution_mm"],
                math.radians(configuration["angle_resolution_deg"]),
                configuration["resolution_mm"],
                configuration["resolution_mm"],
            ]
        )

    def score(
        self,
        ee_poses_world_mm: np.ndarray,
        b_world_mm: np.ndarray,
        rotation_world: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """对全部实际切削目标查表，命中只作为排序分数。"""
        poses = ee_poses_world_mm.copy()
        poses[:, :3, 3] -= b_world_mm
        if rotation_world is not None:
            transform = np.eye(4)
            transform[:3, :3] = rotation_world.T
            poses = transform @ poses
        poses[:, :3, 3] *= 0.001
        poses = self.map_inverse @ poses
        index = np.floor((coordinates(poses) - self.low) / self.steps).astype(int)
        index[:, 1] = np.minimum(index[:, 1], self.observed.shape[1] - 1)
        valid = np.all((index >= 0) & (index < np.array(self.observed.shape)), axis=1)
        hits = np.zeros(len(index), dtype=bool)
        hits[valid] = self.observed[tuple(index[valid].T)]
        return {
            "target_count": len(hits),
            "hit_count": int(hits.sum()),
            "coverage": float(hits.mean()) if len(hits) else None,
            "all_observed": bool(len(hits) and hits.all()),
            "unobserved_count": int((~hits).sum()),
            "interpretation": "kinematic_proposal_only",
        }

    def inverse_seeds(
        self, target_mm: np.ndarray, grid: PositionGrid, count: int
    ) -> list[Point]:
        """由地图提出原域以外种子，避免只沿一个连通区域探索。"""
        if not count:
            return []
        z_axis = self.map_inverse[:3, :3] @ target_mm[:3, 2]
        theta = math.acos(float(np.clip(z_axis[2], -1, 1)))
        psi = math.atan2(z_axis[1], z_axis[0])
        angle_index = min(int(theta / self.steps[1]), self.observed.shape[1] - 1)
        occupied = np.argwhere(self.observed[:, angle_index])
        if not len(occupied):
            return []
        # 只确定性抽样提议；后续用整条路径的实际查表分数重新排序。
        indices = np.linspace(
            0, len(occupied) - 1, min(len(occupied), count * 64), dtype=int
        )
        cells = occupied[indices]
        xyz = (cells + 0.5) * self.configuration["resolution_mm"] + np.array(
            [self.low[0], self.low[2], self.low[3]]
        )
        local = np.column_stack(
            (
                -math.cos(psi) * xyz[:, 1] + math.sin(psi) * xyz[:, 2],
                -math.sin(psi) * xyz[:, 1] - math.cos(psi) * xyz[:, 2],
                xyz[:, 0],
            )
        )
        local = local @ self.map_base[:3, :3].T + self.map_base[:3, 3] * 1000
        bases = target_mm[:3, 3] - local
        parameters = bases @ np.linalg.inv(grid.basis).T
        points = np.rint(parameters / np.asarray(grid.steps)).astype(int) * np.asarray(
            grid.steps
        )
        unique = list(
            dict.fromkeys(
                tuple(int(v) for v in point)
                for point in points
                if grid.allowed(tuple(point))
            )
        )
        return unique


ReachabilityMap = RawRm4dMap
