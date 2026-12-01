"""从latest实际URDF/限制建立独立FK，不静默采用历史控制器DH。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from deburring_re.infrastructure.io import digest, file_digest


def project_model(
    project: Path, limits_path: Path | None = None
) -> tuple[Any, str, dict[str, Any]]:
    """加载与原TOPP-RA同一模型；身份明确为项目URDF而非实机校准。"""
    from ai_trim.configuration.jaka_a12_limits import load_jaka_a12_hardware_limits
    from ai_trim.execution.jaka_a12_runtime.controllers.toppra_types import (
        _SerialKinematics,
    )

    path = project / "data/description/jaka_a12.urdf"
    limits_path = (
        project / "config/jaka_a12_limits.yaml" if limits_path is None else limits_path
    )
    limits = load_jaka_a12_hardware_limits(limits_path)
    text = path.read_text(encoding="utf-8")
    model = _SerialKinematics.from_urdf(
        text,
        base_frame="base_link",
        tip_frame="J6",
        expected_joint_names=limits.joint_names,
        hardware_limits=limits,
    )
    map_base = np.eye(4)
    for joint in model._joints:
        map_base = map_base @ joint.origin
        if joint.joint_type != "fixed":
            if not np.allclose(joint.axis, [0, 0, 1], rtol=0, atol=1e-12):
                raise ValueError("本A12 RM4D要求首轴在其本地frame中为+Z")
            break
    identity = {
        "source": "latest_project_urdf",
        "controller_dh": "not_loaded",
        "urdf_path": str(path),
        "urdf_sha256": file_digest(path),
        "limits_path": str(limits_path),
        "limits_sha256": file_digest(limits_path),
        "map_tip_frame": "J6",
        "reported_target_frame": "robot_ee",
        "joint_names": limits.joint_names,
        "t_robot_base_rm4d_base_m": map_base.tolist(),
    }
    identity["sha256"] = digest(identity)
    return model, text, identity


def pose_matrix(pose: Any) -> np.ndarray:
    """Pose毫米坐标转换为FK使用的米制矩阵。"""
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(pose.orientation_xyzw).as_matrix()
    t[:3, 3] = np.asarray(pose.position_mm) * 0.001
    return t


def residual(model: Any, q: np.ndarray, target_m: np.ndarray) -> tuple[float, float]:
    """独立FK的位置毫米/姿态弧度残差。"""
    actual = model.forward(q)
    return float(np.linalg.norm(actual[:3, 3] - target_m[:3, 3]) * 1000), float(
        Rotation.from_matrix(actual[:3, :3].T @ target_m[:3, :3]).magnitude()
    )
