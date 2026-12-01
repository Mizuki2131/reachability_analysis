"""rm4d.artifacts：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
from deburring_re.infrastructure.io import file_digest, digest


def map_identity(
    configuration: dict[str, Any], model_identity: dict[str, Any]
) -> dict[str, Any]:
    """地图身份包含构造配置与模型，禁止借用Rizon10地图。"""
    return {
        "schema_version": 2,
        "backend_id": "numpy_rm4d_v2",
        "build_strategy": "fk_observed",
        "builder_sha256": digest(
            {
                name: file_digest(Path(__file__).parents[1] / name)
                for name in (
                    "rm4d/artifacts.py",
                    "rm4d/builder.py",
                    "rm4d/coordinates.py",
                    "preprocess/symmetry.py",
                    "adapters/kinematics.py",
                )
            }
        ),
        "robot": "jaka_a12",
        "model_sha256": model_identity["sha256"],
        "tip_frame": "J6",
        "map_base_frame": "actual_first_joint_zero_frame",
        "t_robot_base_rm4d_base_m": model_identity["t_robot_base_rm4d_base_m"],
        "length_unit": "mm",
        "angle_unit": "rad",
        "canonicalization": "CODE_rm4d_z_theta_rotated_negative_xy",
        "configuration": {k: v for k, v in configuration.items() if k != "path"},
    }
