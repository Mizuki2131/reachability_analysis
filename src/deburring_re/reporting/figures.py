"""reporting.figures：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from collections import Counter
import os
from pathlib import Path
from typing import Any
import numpy as np
from deburring_re.configuration import ROOT


def _static_figures(data: dict[str, Any], folder: Path) -> None:
    """从完整记录生成基座图、切片、实际全链失败统计和七档矩阵。"""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = data["rows"]
    color = {
        "passed": "#16804a",
        "partial": "#d69c23",
        "failed": "#c33232",
        "unresolved": "#8894a5",
        "error": "#202d41",
        "not_evaluated": "#c8d1dd",
    }
    for field, name in (
        ("baseline_status", "base_map_normal.png"),
        ("seven_real_scene_status", "base_map_seven_verified.png"),
    ):
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        for status in color:
            points = np.asarray(
                [
                    r["base_translation_world_mm"]
                    for r in rows
                    if r.get(field, "not_evaluated") == status
                ]
            )
            if len(points):
                ax.scatter(
                    *points.T, s=14, c=color[status], label=f"{status}: {len(points)}"
                )
        ax.set(
            xlabel="World X (mm)",
            ylabel="World Y (mm)",
            zlabel="World Z (mm)",
            title=f"{field} | sampled positions: {len(rows)}",
        )
        if rows:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / name, dpi=150)
        plt.close(fig)
    slices = folder / "height_slices"
    slices.mkdir(parents=True, exist_ok=True)
    for height in sorted({r["position_ach_mm"][2] for r in rows}):
        fig, ax = plt.subplots(figsize=(8, 6))
        group = [r for r in rows if r["position_ach_mm"][2] == height]
        for status in color:
            points = np.array(
                [
                    r["position_ach_mm"][:2]
                    for r in group
                    if r["relative_status"] == status
                ]
            )
            if len(points):
                ax.scatter(
                    *points.T, c=color[status], label=f"{status}: {len(points)}", s=22
                )
        ax.set(
            xlabel="a (mm)",
            ylabel="c (mm)",
            title=f"h={height} mm | relative point screen; environment/continuity unverified",
            aspect="equal",
        )
        if group:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(slices / f"h_{height:+05d}.png", dpi=130)
        plt.close(fig)
    counts = Counter(row["primary_reason"] for row in data["failure_summary"])
    fig, ax = plt.subplots(figsize=(11, max(3, len(counts) * 0.35)))
    if counts:
        names, numbers = zip(*counts.most_common())
        ax.barh(names, numbers, color="#c86440")
        ax.invert_yaxis()
    else:
        ax.text(
            0.5,
            0.5,
            "No full-planning failure records",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set(
        xlabel="Actual full-planning attempts (deduplicated evidence)",
        title="Primary failure reasons; unexecuted positions excluded",
    )
    fig.tight_layout()
    fig.savefig(folder / "failure_reason_counts.png", dpi=150)
    plt.close(fig)
    bases = sorted({r["base_candidate_id"] for r in data["region_matrix"]})
    states = np.full((max(1, len(bases)), 7), -1.0)
    for i, base in enumerate(bases):
        for result in data["attempts"]:
            if result["base_candidate_id"] == base and result[
                "offset_camera_x_mm"
            ] in range(-150, 151, 50):
                j = (result["offset_camera_x_mm"] + 150) // 50
                states[i, j] = (
                    1
                    if result["planning_status"] == "passed"
                    else (
                        0
                        if result["planning_status"] in ("failed", "partial")
                        else -0.5
                    )
                )
    fig, ax = plt.subplots(figsize=(9, max(3, len(bases) * 0.4)))
    from matplotlib.colors import ListedColormap, BoundaryNorm

    colors = ListedColormap(["#e5eaf0", "#8894a5", "#d69c23", "#16804a"])
    if bases:
        ax.imshow(
            states,
            aspect="auto",
            cmap=colors,
            norm=BoundaryNorm([-1.1, -0.75, -0.25, 0.5, 1.1], 4),
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No real-scene seven-offset evaluations yet",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_xticks(range(7), range(-150, 151, 50))
    ax.set_yticks(range(len(bases)), bases, fontsize=7)
    ax.set(
        xlabel="Workpiece camera X offset (mm)",
        title="Real-scene TrajP + MoveJ endpoints | grey: unknown; pale: not evaluated",
    )
    fig.tight_layout()
    fig.savefig(folder / "reachability_matrix.png", dpi=150)
    plt.close(fig)
