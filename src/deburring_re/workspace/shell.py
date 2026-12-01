"""从已保存TCP采样提取半透明可达空间外壳，保留原50mm局部雅可比数据。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from deburring_re.configuration import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from deburring_re.infrastructure.discovery import latest_output


def read_json(path: Path) -> Any:
    """只读已保存的真实数据。"""
    return json.loads(path.read_text(encoding="utf-8"))


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    """加载不含pickle的数值结果。"""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def file_hash(path: Path) -> str:
    """记录输入及渲染实现身份。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_ready(value: Any) -> Any:
    """把数值数组递归转换为严格JSON，空能力值保持null。"""
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    """保存可复核的严格JSON。"""
    path.write_text(
        json.dumps(json_ready(value), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def build_occupancy(
    points: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用实际TCP而非凸包构造占据矩阵，四周保留零值背景。"""
    index = np.floor(points / spacing).astype(np.int32)
    lower = index.min(axis=0) - 3
    shape = index.max(axis=0) - lower + 4
    mask = np.zeros(shape, dtype=bool)
    mask[tuple((index - lower).T)] = True
    return mask, lower, index - lower


def close_with_void_protection(
    raw: np.ndarray, spacing: float, iterations: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """只闭合一层局部采样缝隙，保护大空洞和封闭空腔，不做全空洞填充。"""
    structure = ndi.generate_binary_structure(3, 1)
    clearance = ndi.distance_transform_edt(~raw) * spacing
    # 距实际命中至少两个壳体网格的空域及其一层空边界保持为空。
    cores = clearance >= 2 * spacing
    protected = ndi.binary_dilation(cores, structure=structure) & ~raw
    # fill_holes仅用于识别已有封闭空腔，不把其结果用作输出占据。
    cavities = ndi.binary_fill_holes(raw) & ~raw
    labels, _ = ndi.label(cavities, structure=structure)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 8
    keep[0] = False
    protected |= keep[labels]
    closed = raw.copy()
    if iterations:
        closed |= ndi.binary_closing(raw, structure=structure, iterations=iterations)
    closed[protected] = False
    if not np.all(closed[raw]) or np.any(closed[protected]):
        raise ValueError("闭运算改变了已有命中或侵入了受保护空洞")
    return (
        closed,
        protected,
        {
            "structure": "3D 6-connected cross",
            "iterations": iterations,
            "void_core_clearance_mm": 2 * spacing,
            "protected_enclosed_minimum_cells": 8,
            "protected_enclosed_cavity_count": int(keep.sum()),
            "protected_empty_cell_count": int(protected.sum()),
            "added_cell_count": int((closed & ~raw).sum()),
            "maximum_added_cell_distance_mm": (
                float(clearance[closed & ~raw].max()) if np.any(closed & ~raw) else 0.0
            ),
            "all_observed_cells_preserved": True,
            "all_protected_void_cells_preserved": True,
            "global_hole_fill": False,
            "convex_hull": False,
        },
    )


def extract_mesh(
    mask: np.ndarray, lower: np.ndarray, spacing: float, name: str, color: str
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """使用Lewiner marching cubes提取包括内部边界在内的三角面。"""
    if not mask.any():
        return {
            "type": "mesh3d",
            "name": name,
            "x": [],
            "y": [],
            "z": [],
            "i": [],
            "j": [],
            "k": [],
            "color": color,
            "opacity": 0.20,
        }, {"vertices_mm": np.empty((0, 3)), "faces": np.empty((0, 3), np.int32)}
    from skimage.measure import marching_cubes

    vertices, faces, _, _ = marching_cubes(
        mask.astype(np.float32),
        level=0.5,
        spacing=(spacing,) * 3,
        allow_degenerate=False,
        method="lewiner",
        step_size=1,
    )
    # 矩阵值位于体素中心，补回世界原点和半格偏移；轴顺序始终是X/Y/Z。
    vertices = vertices.astype(np.float64) + (lower + 0.5) * spacing
    if (
        not np.isfinite(vertices).all()
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Marching cubes网格索引或坐标无效")
    trace = go.Mesh3d(
        x=vertices[:, 0].round(5).tolist(),
        y=vertices[:, 1].round(5).tolist(),
        z=vertices[:, 2].round(5).tolist(),
        i=faces[:, 0].tolist(),
        j=faces[:, 1].tolist(),
        k=faces[:, 2].tolist(),
        name=name,
        color=color,
        opacity=0.20,
        flatshading=False,
        showlegend=False,
        lighting={"ambient": 0.7, "diffuse": 0.65, "specular": 0.12, "roughness": 0.9},
        hovertemplate=name + "<br>(%{x:.0f}, %{y:.0f}, %{z:.0f}) mm<extra></extra>",
    ).to_plotly_json()
    return trace, {"vertices_mm": vertices, "faces": faces}


def validate_source(
    samples: dict[str, np.ndarray],
    voxels: dict[str, np.ndarray],
    configuration: dict[str, Any],
    assets: dict[str, Any],
) -> dict[str, Any]:
    """核对体素及真实关节姿态与冻结URDF关节链，避免重采样或重算雅可比。"""
    indices, inverse = np.unique(
        np.floor(samples["tool_tip_mm"] / configuration["voxel_size_mm"]).astype(
            np.int32
        ),
        axis=0,
        return_inverse=True,
    )
    if not np.array_equal(indices, voxels["voxel_index"]) or not np.array_equal(
        np.bincount(inverse), voxels["sample_count"]
    ):
        raise ValueError("原TCP样本与原体素不一致")
    for field, reducer in (
        ("best_ratio", np.maximum.at),
        ("worst_ratio", np.minimum.at),
    ):
        values = np.full(len(indices), -np.inf if field == "best_ratio" else np.inf)
        reducer(values, inverse, samples["ratio"])
        if not np.array_equal(values, voxels[field]):
            raise ValueError(f"原可操作度{field}与实际状态不一致")
    checked = np.unique(np.linspace(0, len(samples["joints_rad"]) - 1, 128, dtype=int))
    q = samples["joints_rad"][checked]
    transform = np.tile(np.eye(4), (len(q), 1, 1))
    for j, (origin, axis) in enumerate(
        zip(assets["joint_origins_m"], assets["joint_axes"], strict=True)
    ):
        transform = transform @ np.asarray(origin)
        rotation = Rotation.from_rotvec(q[:, j, None] * np.asarray(axis)).as_matrix()
        transform[:, :3, :3] = transform[:, :3, :3] @ rotation
    tcp = np.asarray(assets["tool_transform_mm"], dtype=float).copy()
    tcp[:3, 3] *= 0.001
    tips = (transform @ tcp)[:, :3, 3] * 1000
    error = float(np.max(np.abs(tips - samples["tool_tip_mm"][checked])))
    if error > 1e-5:
        raise ValueError(f"简化连杆关节链与保存TCP不一致：{error}mm")
    return {
        "status": "passed",
        "source_voxel_counts_exact": True,
        "source_best_worst_ratios_exact": True,
        "robot_fk_checked_states": len(checked),
        "robot_fk_max_error_mm": error,
    }


def generate(
    source: Path,
    output: Path,
    shell_voxel_mm: float = 75.0,
    closing_iterations: int = 1,
) -> Path:
    """只从已保存数据生成新版独立外壳图；保留原图和全部数值指标。"""
    source, output = source.resolve(), output.resolve()
    if (
        output == source
        or not np.isfinite(shell_voxel_mm)
        or shell_voxel_mm <= 0
        or closing_iterations not in (0, 1)
    ):
        raise ValueError("使用独立输出目录、正壳体网格尺寸及0或1层闭运算")
    source_files = [
        source / name
        for name in (
            "summary.json",
            "samples.npz",
            "voxels.npz",
            "visual_assets.json",
            "workspace_config.json",
            "index.html",
        )
    ]
    source_hashes = {str(path): file_hash(path) for path in source_files}
    samples = read_arrays(source / "samples.npz")
    voxels = read_arrays(source / "voxels.npz")
    config = read_json(source / "workspace_config.json")
    summary = read_json(source / "summary.json")
    assets = read_json(source / "visual_assets.json")
    validation = validate_source(samples, voxels, config, assets)
    raw, lower, sample_cells = build_occupancy(samples["tool_tip_mm"], shell_voxel_mm)
    closed, protected, morphology = close_with_void_protection(
        raw, shell_voxel_mm, closing_iterations
    )
    output.mkdir(parents=True, exist_ok=True)
    traces, arrays = {}, {}
    for name, mask in (("raw", raw), ("closed", closed)):
        traces[name], mesh_arrays = extract_mesh(
            mask,
            lower,
            shell_voxel_mm,
            "原始采样占据表面" if name == "raw" else "可达空间外壳",
            "#65bedc",
        )
        arrays.update({f"{name}_{key}": value for key, value in mesh_arrays.items()})
    best_grid = np.full(raw.shape, np.nan)
    values = np.full(raw.shape, -np.inf)
    np.maximum.at(values, tuple(sample_cells.T), samples["ratio"])
    best_grid[raw] = values[raw]
    high = {}
    for threshold in (0.10, 0.15, 0.20):
        mask = raw & (best_grid >= threshold)
        name = f"{threshold:.2f}"
        trace, mesh_arrays = extract_mesh(
            mask, lower, shell_voxel_mm, f"有实际姿态ρ≥{name}的区域", "#149b74"
        )
        trace["opacity"] = 0.38
        high[name] = {"trace": trace, "voxel_count": int(mask.sum())}
        arrays.update(
            {f"high_{name}_{key}": value for key, value in mesh_arrays.items()}
        )
    representatives = np.unique(
        np.concatenate([voxels["best_sample_index"], voxels["worst_sample_index"]])
    )
    remap = np.full(len(samples["joints_rad"]), -1, dtype=np.int32)
    remap[representatives] = np.arange(len(representatives))
    effective = read_json(source / "effective_config/effective_config.json")
    target = np.deg2rad(
        effective["motion_planning"]["global_safe_joint_target"][
            "target_joint_position_deg"
        ]
    )
    initial_sample = int(
        np.argmin(np.linalg.norm(samples["joints_rad"] - target, axis=1))
    )
    initial_cell = np.floor(
        samples["tool_tip_mm"][initial_sample] / config["voxel_size_mm"]
    ).astype(np.int32)
    initial_voxel = int(
        np.flatnonzero(np.all(voxels["voxel_index"] == initial_cell, axis=1))[0]
    )
    metadata = {
        "schema_version": 1,
        "source": str(source),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_sample_count": int(summary["sample_count"]),
        "self_collision_free_samples": len(samples["ratio"]),
        "source_voxel_count": len(voxels["centers_mm"]),
        "source_voxel_size_mm": config["voxel_size_mm"],
        "shell_voxel_size_mm": shell_voxel_mm,
        "shell_grid_shape": raw.shape,
        "shell_grid_lower_index": lower,
        "raw_shell_cell_count": int(raw.sum()),
        "closed_shell_cell_count": int(closed.sum()),
        "closed_connected_components": int(ndi.label(closed)[1]),
        "morphology": morphology,
        "mesh_counts": {
            name: {"vertices": len(trace["x"]), "triangles": len(trace["i"])}
            for name, trace in traces.items()
        },
        "binary_semantics": "1=an_actual_TCP_sample_exists; 0=unobserved_not_proven_unreachable",
        "closed_semantics": "visual_estimate_only; no_dexterity_assigned_to_added_cells",
        "feasibility_scope": config["feasibility_scope"],
        "environment_collision": summary["environment_collision"],
        "characteristic_length_mm": config["characteristic_length_mm"],
        "color_green_ratio": config["color_green_ratio"],
        "source_sha256": source_hashes,
        "render_source_sha256": {
            str(path): file_hash(path)
            for path in (
                Path(__file__),
                Path(__file__).parent / "workspace_shell_viewer/index.html",
                Path(__file__).parent / "workspace_shell_viewer/workspace.js",
            )
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-image", "plotly")
        },
        "validation": validation,
    }
    payload = {
        "metadata": metadata,
        "meshes": traces,
        "high": high,
        "shell_grid": {
            "spacing_mm": shell_voxel_mm,
            "lower": lower,
            "shape": raw.shape,
            "raw_flat": np.flatnonzero(raw),
            "closed_flat": np.flatnonzero(closed),
            "added_indices": np.argwhere(closed & ~raw),
        },
        "voxels": {
            name: voxels[name]
            for name in (
                "voxel_index",
                "centers_mm",
                "sample_count",
                "best_ratio",
                "mean_ratio",
                "worst_ratio",
                "near_singular_fraction",
            )
        },
        "best_state": remap[voxels["best_sample_index"]],
        "worst_state": remap[voxels["worst_sample_index"]],
        "states": {
            "q_rad": samples["joints_rad"][representatives].round(10),
            "tip_mm": samples["tool_tip_mm"][representatives].round(6),
        },
        "assets": {
            name: assets[name]
            for name in ("joint_origins_m", "joint_axes", "tool_transform_mm")
        },
        "tool": summary["tool_geometry"],
        "initial_voxel": initial_voxel,
    }
    np.savez_compressed(
        output / "occupancy.npz",
        raw=raw,
        closed=closed,
        protected_empty=protected,
        lower_index=lower,
        spacing_mm=np.asarray(shell_voxel_mm),
        best_ratio_observed_only=best_grid,
    )
    np.savez_compressed(output / "meshes.npz", **arrays)
    np.savez_compressed(output / "local_capability.npz", **voxels)
    page = (Path(__file__).parent / "workspace_shell_viewer/index.html").read_text(
        encoding="utf-8"
    )
    script = (Path(__file__).parent / "workspace_shell_viewer/workspace.js").read_text(
        encoding="utf-8"
    )
    serialized = json.dumps(
        json_ready(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    page = (
        page.replace("__PLOTLY__", get_plotlyjs())
        .replace("__DATA__", serialized)
        .replace("__VIEWER__", script)
    )
    (output / "index.html").write_text(page, encoding="utf-8")
    write_json(output / "summary.json", metadata)
    validation.update(
        {
            "observed_cells_preserved": bool(np.all(closed[raw])),
            "protected_voids_preserved": bool(not closed[protected].any()),
            "added_cells_have_no_rho": bool(np.isnan(best_grid[closed & ~raw]).all()),
            "all_source_files_unchanged": all(
                file_hash(path) == source_hashes[str(path)] for path in source_files
            ),
        }
    )
    write_json(output / "numerical_validation.json", validation)
    (output / "README.md").write_text(
        "# 半透明可达空间外壳\n\n打开[index.html](index.html)离线旋转、缩放及移动XYZ切片。左图为浅青色Mesh3d外壳，内部显示固定基座、XYZ轴及由冻结URDF关节链计算的简化连杆和新工具。选择体素会显示该体素实际最佳/最差采样姿态，右图可点击查询50mm截面及其原始ρ。\n\n"
        f"壳体：{shell_voxel_mm:g}mm网格，{closing_iterations}层六邻接闭运算；原始局部数据保持{config['voxel_size_mm']:g}mm。已保护离原命中两格以上的空域及一层边界，并完整保留原封闭空腔中至少8格的空洞。没有使用凸包或全空洞填充。可切换原始占据表面核对。灰色片只代表闭运算补齐，不能查询到ρ；高可操作度区域只取实际观测姿态，不对补齐区域赋值。\n\n"
        "有限样本的0只表示未命中，不能据此证明物理不可达；未引入新IK或场景碰撞判断。此图沿用原图的关节限位及本体/工具自碰撞范围，不含工件、桌面和固定环境碰撞。渲染不会改变原输入或启动路径规划。\n\n"
        "occupancy.npz保存原始/闭运算/空洞保护矩阵；meshes.npz保存全部三角网格；local_capability.npz逐值保留原体素指标及代表姿态的原始索引。输入和渲染代码哈希、依赖版本见summary.json，真实数据核验见numerical_validation.json。\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            json_ready(
                {
                    "output": str(output / "index.html"),
                    "raw_cells": int(raw.sum()),
                    "closed_cells": int(closed.sum()),
                    "mesh_counts": metadata["mesh_counts"],
                    "morphology": morphology,
                    "validation": validation,
                }
            ),
            ensure_ascii=False,
        )
    )
    return output


def main() -> int:
    """提供独立可复现入口，不修改原图及长搜索源码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shell-voxel-mm", type=float, default=75.0)
    parser.add_argument("--closing-iterations", type=int, choices=(0, 1), default=1)
    arguments = parser.parse_args()
    source = arguments.source or latest_output("jacobian_workspace")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    generate(
        source,
        arguments.output or ROOT / "Output" / f"workspace_shell_{stamp}",
        arguments.shell_voxel_mm,
        arguments.closing_iterations,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
