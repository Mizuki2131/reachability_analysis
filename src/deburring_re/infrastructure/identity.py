"""infrastructure.identity：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import subprocess
import sys
from typing import Any
from deburring_re.configuration import ROOT, Settings
from deburring_re.infrastructure.io import digest, file_digest


def source_identity(settings: Settings) -> dict[str, Any]:
    """记录实际使用的源码、模型、配置、wheel和真实帧内容。"""
    project = settings.project
    paths = set()
    for folder in ("src", "config", "data/description", "tools/jaka-build"):
        for path in (project / folder).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in (".pyc", ".o")
            ):
                paths.add(path)
    for name in (
        "pyproject.toml",
        "uv.lock",
        "data/models/manifest.yaml",
        "data/models/best_point_f1@10px_epoch_95.pth",
    ):
        paths.add(project / name)
    for folder in ("src", "phi_service"):
        paths.update(
            path
            for path in (ROOT / folder).rglob("*")
            if path.is_file() and path.suffix in (".py", ".js", ".html")
        )
    paths.update(
        (
            settings.path,
            ROOT / settings.raw["tool_config"],
            ROOT / settings.raw["scene_config"],
            ROOT / "pyproject.toml",
            settings.wheel,
        )
    )
    paths.update(
        settings.capture / name
        for name in ("metadata.json", "image.png", "points_mm.npy")
    )
    hashes = {str(path): file_digest(path) for path in sorted(paths)}
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=project, text=True
    ).strip()
    return {
        "git_commit": commit,
        "files": hashes,
        "sha256": digest(hashes),
        "runtime_python": sys.version,
        "robot_model": "latest_project_urdf",
        "controller_connections": 0,
        "motion_commands_sent": 0,
    }
