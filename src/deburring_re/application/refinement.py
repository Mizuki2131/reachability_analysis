"""精查后端与持久证据身份的装配。"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any
import numpy as np

from deburring_re.configuration import ROOT
from deburring_re.infrastructure.io import digest, file_digest, plain
from deburring_re.adapters.upstream.self_collision import (
    load_analysis_self_collision_checker,
)
from deburring_re.refinement.poses import PoseRefiner


def create_pose_refiner(
    config: Any,
    urdf_text: str,
    provider: Any,
    cache: Any,
    *,
    store: Any = None,
    settings: Any = None,
    model_identity: Any = None,
) -> PoseRefiner:
    project = config.common.config_path.parent.parent
    checker = load_analysis_self_collision_checker(
        project / "data/description/jaka_a12.urdf",
        config.tool,
        urdf_text,
        clearance_mm=config.collision.self_collision_clearance_mm,
        numerical_margin_mm=config.collision.outward_margin_mm,
        backend=config.collision.self_collision_backend,
    )
    safe = np.deg2rad(
        config.motion_planning.global_safe_joint_target.target_joint_position_deg
    )
    identity = "session_only_" + cache.identity
    if store is not None:
        if settings is None or model_identity is None:
            raise ValueError("持久位姿证据需要完整模型与实现身份")
        package = Path(__file__).parents[1]
        files = set()
        for folder in ("refinement", "adapters", "infrastructure"):
            files.update((package / folder).rglob("*.py"))
        files.update(
            (package / name)
            for name in (
                "contracts.py",
                "preprocess/targets.py",
                "application/refinement.py",
            )
        )
        files.add(ROOT / "phi_service/service.py")
        # 模型、CAD 与原生后端一起固化；墙和工件不参与该身份。
        for folder in ("src", "data/description", "tools/jaka-build"):
            files.update(
                p
                for p in (settings.project / folder).rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix not in (".pyc", ".o")
            )
        identity_data = {
            "schema_version": 1,
            "scope": "kinematic_limits_self_only",
            "model": model_identity,
            "wheel_sha256": file_digest(settings.wheel),
            "phi_runtime": provider.bridge.identity,
            "tool": plain(config.tool),
            "collision": {
                name: getattr(config.collision, name)
                for name in (
                    "self_collision_clearance_mm",
                    "outward_margin_mm",
                    "self_collision_backend",
                )
            },
            "limits": [
                provider.model.lower_limits.tolist(),
                provider.model.upper_limits.tolist(),
            ],
            "period_reference_q_rad": safe.tolist(),
            "position_tolerance_mm": provider.position_tolerance,
            "orientation_tolerance_rad": provider.orientation_tolerance,
            "algorithm": "phi_project_fk_one_legal_period_per_root_self_only_v1",
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "torch", "trimesh")
            },
            "files": {str(p): file_digest(p) for p in sorted(files)},
        }
        identity = store.register(identity_data)
    return PoseRefiner(
        provider,
        lambda q: cache.self_states(
            q, lambda values: checker.check(values, transform_query=cache.transforms)
        ),
        safe,
        identity=identity,
        store=store,
    )
