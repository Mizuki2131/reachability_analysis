"""固定旋转的三平移网格、连续七档窗口与增量前沿。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Iterable

import numpy as np

Point = tuple[int, ...]


@dataclass(frozen=True)
class PositionGrid:
    """a沿相机X，c为水平横向，h为纯世界Z，均只改变位置。"""

    basis: np.ndarray
    steps: Point
    guards: tuple[tuple[int, int], ...]

    @classmethod
    def create(
        cls, camera: np.ndarray, steps: Iterable[int], guards: Iterable[Iterable[int]]
    ) -> PositionGrid:
        """从实际相机外参建立位置参数基。"""
        u = np.asarray(camera, dtype=float)[:3, 0]
        v = np.array([-u[1], u[0], 0.0])
        v /= np.linalg.norm(v)
        steps = tuple(steps)
        return cls(
            np.column_stack((u, v, [0.0, 0.0, 1.0])),
            (math.gcd(steps[0], 50), steps[1], steps[2]),
            tuple(tuple(pair) for pair in guards),
        )

    def world(self, point: Point) -> np.ndarray:
        """计算W系基座平移，安装旋转保持单位增量。"""
        return self.basis @ np.asarray(point, dtype=float)

    def rotation(self, point: Point) -> np.ndarray:
        return np.eye(3)

    def allowed(self, point: Point) -> bool:
        """检查计算资源护栏，非现场安装许可判定。"""
        return all(
            low <= x <= high for x, (low, high) in zip(point, self.guards, strict=True)
        )

    def initial(self, limits: Iterable[Iterable[int]]) -> list[Point]:
        """枚举包含边界的初始域，a轴内部补齐50 mm查询层。"""
        return list(
            product(
                *(
                    range(low, high + 1, step)
                    for (low, high), step in zip(limits, self.steps, strict=True)
                )
            )
        )

    def neighbors(self, point: Point, steps: Point | None = None) -> list[Point]:
        """返回六个平移邻格，用于实际通过前沿的外扩。"""
        answer = []
        for axis, step in enumerate(self.steps if steps is None else steps):
            for sign in (-1, 1):
                p = list(point)
                p[axis] += sign * step
                if self.allowed(tuple(p)):
                    answer.append(tuple(p))
        return answer


def point_id(point: Point) -> str:
    """整数毫米坐标形成稳定ID，粗细网格重合点只计算一次。"""
    prefix = ""
    if len(point) == 4:
        from deburring_re.search.mounts import MOUNT_IDS

        prefix = MOUNT_IDS[point[3]] + "_"
    elif len(point) != 3:
        raise ValueError("位置键必须为 a/c/h，或 a/c/h/安装方向索引")
    return prefix + "_".join(
        f'{name}{"p" if x>=0 else "m"}{abs(x):05d}'
        for name, x in zip("ach", point[:3], strict=True)
    )


def window(point: Point) -> tuple[Point, ...]:
    """返回b-d*u对应的七个精确源索引。"""
    return tuple(
        (point[0] - d, point[1], point[2], *point[3:]) for d in range(-150, 151, 50)
    )
