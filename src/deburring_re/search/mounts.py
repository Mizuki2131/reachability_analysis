"""六个离散安装方向：基座 +Z 在现场 W 中的方向，绕该轴不另作搜索。"""

from __future__ import annotations
import numpy as np

MOUNT_AXES = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
MOUNT_IDS = ("zp", "zm", "xp", "xm", "yp", "ym")


def mount_rotation(index: int) -> np.ndarray:
    # 精确的带符号置换矩阵，静态 AABB 在换系后仍是精确 AABB。
    return np.asarray(
        (
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
            ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
            ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
            ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
            ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        )[index],
        dtype=float,
    )
