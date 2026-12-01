"""完整刚体位姿换算；不依赖感知、IK 或碰撞后端。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from deburring_re.contracts import EefTarget


def tcp_to_eef(
    t_world_tool_mm: np.ndarray,
    t_eef_tool_mm: np.ndarray,
    base_translation_world_mm: np.ndarray | None = None,
    base_rotation_world: np.ndarray | None = None,
) -> np.ndarray:
    """T_B_E = inverse(T_W_B) @ T_W_K @ inverse(T_E_K)，基座仅平移。"""
    result = np.asarray(t_world_tool_mm) @ np.linalg.inv(t_eef_tool_mm)
    if base_translation_world_mm is not None:
        result[..., :3, 3] -= np.asarray(base_translation_world_mm)
    if base_rotation_world is not None:
        inverse = np.eye(4)
        inverse[:3, :3] = np.asarray(base_rotation_world).T
        result = inverse @ result
    return result


def eef_target(matrix_mm: np.ndarray, frame_id: str) -> EefTarget:
    return EefTarget(
        tuple(float(x) for x in matrix_mm[:3, 3]),
        tuple(float(x) for x in Rotation.from_matrix(matrix_mm[:3, :3]).as_quat()),
        frame_id,
    )
