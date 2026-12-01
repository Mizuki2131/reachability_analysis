"""adapters.upstream.poses：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation
from ai_trim.execution.jaka_a12_runtime.models import Pose


def pose_from_matrix_mm(matrix: np.ndarray, frame_id: str) -> Pose:
    """从真实目标构造原规划器Pose。"""
    return Pose(
        tuple(float(v) for v in matrix[:3, 3]),
        tuple(float(v) for v in Rotation.from_matrix(matrix[:3, :3]).as_quat()),
        frame_id,
    )
