"""rm4d.coordinates：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import numpy as np


def coordinates(matrices_m: np.ndarray) -> np.ndarray:
    """按原CODE的z/theta/x*/y*定义去除首轴/腕轴冗余。"""
    z_axis = matrices_m[:, :3, 2]
    theta = np.arccos(np.clip(z_axis[:, 2], -1, 1))
    psi = np.arctan2(z_axis[:, 1], z_axis[:, 0])
    x, y = matrices_m[:, 0, 3] * 1000, matrices_m[:, 1, 3] * 1000
    return np.column_stack(
        (
            matrices_m[:, 2, 3] * 1000,
            theta,
            -np.cos(psi) * x - np.sin(psi) * y,
            np.sin(psi) * x - np.cos(psi) * y,
        )
    )
