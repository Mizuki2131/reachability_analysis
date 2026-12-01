"""侧装/吊装桌面平面。显式子类放宽坐标朝向，不改变上游契约或物理法向。"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ai_trim.contracts_perception import SupportPlane


@dataclass(frozen=True)
class OrientedSupportPlane(SupportPlane):
    def __post_init__(self) -> None:
        normal = np.asarray(self.normal_robot_base, dtype=float).copy()
        if (
            normal.shape != (3,)
            or not np.isfinite(normal).all()
            or not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6)
            or not np.isfinite(self.offset_robot_base)
            or not self.frame_id
            or self.inlier_count <= 0
        ):
            raise ValueError("换系桌面平面必须具有有限单位法向和有效来源")
        normal.setflags(write=False)
        object.__setattr__(self, "normal_robot_base", normal)
