"""独立计算新刀具A12的雅可比工作空间，生成可离线查看的三维图。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from deburring_re.configuration import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import numpy as np
import yaml
from loguru import logger
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from deburring_re.configuration import AnalysisError, load_settings, exact
from deburring_re.infrastructure.io import (
    file_digest,
    plain,
    read_json,
    save_npz,
    write_json,
)
from deburring_re.adapters.kinematics import project_model
from deburring_re.adapters.upstream.configuration import load_runtime_config
from deburring_re.adapters.upstream import verify_upstream_baseline
from deburring_re.adapters.upstream.visual_assets import save_visual_assets


def load_configuration(path: Path) -> dict[str, Any]:
    """严格加载独立视图配置，不修改分析器的有效配置。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    exact(
        raw,
        {
            "schema_version",
            "analysis_config",
            "output_root",
            "sample_count",
            "batch_size",
            "random_seed",
            "voxel_size_mm",
            "characteristic_length_mm",
            "near_singular_ratio",
            "rank_relative_tolerance",
            "color_green_ratio",
            "maximum_display_voxels",
            "feasibility_scope",
        },
        "jacobian_workspace",
    )
    if (
        raw["schema_version"] != 1
        or raw["feasibility_scope"] != "joint_limits_and_full_tool_self_collision"
    ):
        raise AnalysisError("工作空间只支持schema 1及完整本体/新工具自碰撞范围")
    for key in ("sample_count", "batch_size", "maximum_display_voxels"):
        if type(raw[key]) is not int or raw[key] < 1:
            raise AnalysisError(f"{key}必须是正整数")
    if raw["sample_count"] & (raw["sample_count"] - 1):
        raise AnalysisError("Sobol采样数必须为2的幂")
    if type(raw["random_seed"]) is not int or raw["random_seed"] < 0:
        raise AnalysisError("random_seed必须为非负整数")
    for key in (
        "voxel_size_mm",
        "characteristic_length_mm",
        "near_singular_ratio",
        "rank_relative_tolerance",
        "color_green_ratio",
    ):
        if isinstance(raw[key], bool) or not np.isfinite(raw[key]) or raw[key] <= 0:
            raise AnalysisError(f"{key}必须是有限正数")
    if (
        not 0
        < raw["rank_relative_tolerance"]
        < raw["near_singular_ratio"]
        < raw["color_green_ratio"]
        <= 1
    ):
        raise AnalysisError("秩容差、近奇异阈值、绿色阈值须依次递增且不超过1")
    return raw


def tool_jacobian_batch(
    model: Any,
    joints_rad: np.ndarray,
    tool_transform_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从实际URDF逐关节传播轴与原点，计算工具尖端几何雅可比。

    返回
    ----
    tuple
        工具FK(n,4,4)、工具尖端Jv(n,3,6)米/弧度、Jw(n,3,6)。
    """
    q = np.asarray(joints_rad, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
        raise AnalysisError("雅可比需要有限(n,6)真实关节状态")
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    origins = np.empty((len(q), 6, 3))
    axes = np.empty_like(origins)
    index = 0
    for joint in model._joints:
        transform = transform @ joint.origin
        if joint.joint_type == "fixed":
            continue
        if joint.joint_type not in ("revolute", "continuous"):
            raise AnalysisError("此视图仅支持项目A12的六个旋转关节")
        origins[:, index] = transform[:, :3, 3]
        axes[:, index] = np.einsum("nij,j->ni", transform[:, :3, :3], joint.axis)
        rotation = Rotation.from_rotvec(q[:, index, None] * joint.axis).as_matrix()
        transform[:, :3, :3] = transform[:, :3, :3] @ rotation
        index += 1
    if index != 6:
        raise AnalysisError("实际项目URDF不是六轴串联链")
    tool = transform @ tool_transform_m
    linear = np.cross(axes, tool[:, None, :3, 3] - origins).transpose(0, 2, 1)
    angular = axes.transpose(0, 2, 1)
    return tool, linear, angular


def validate_jacobian(
    model: Any,
    q: np.ndarray,
    tool_transform_m: np.ndarray,
) -> dict[str, Any]:
    """用独立项目FK的中心差分核对实际采样状态的平移及角速度雅可比。"""
    actual, linear, angular = tool_jacobian_batch(model, q, tool_transform_m)
    expected = model.forward_batch(q) @ tool_transform_m
    fk_error = float(np.max(np.abs(actual - expected)))
    epsilon = 1e-6
    linear_error = 0.0
    angular_error = 0.0
    for axis in range(6):
        plus, minus = q.copy(), q.copy()
        plus[:, axis] += epsilon
        minus[:, axis] -= epsilon
        high = model.forward_batch(plus) @ tool_transform_m
        low = model.forward_batch(minus) @ tool_transform_m
        numeric_linear = (high[:, :3, 3] - low[:, :3, 3]) / (2 * epsilon)
        numeric_angular = Rotation.from_matrix(
            high[:, :3, :3] @ np.swapaxes(low[:, :3, :3], -1, -2)
        ).as_rotvec() / (2 * epsilon)
        linear_error = max(
            linear_error, float(np.max(np.abs(numeric_linear - linear[:, :, axis])))
        )
        angular_error = max(
            angular_error, float(np.max(np.abs(numeric_angular - angular[:, :, axis])))
        )
    if max(fk_error, linear_error, angular_error) > 1e-7:
        raise AnalysisError("工具雅可比未通过项目FK中心差分验证")
    return {
        "actual_sample_count": len(q),
        "finite_difference_step_rad": epsilon,
        "max_fk_matrix_error": fk_error,
        "max_linear_jacobian_error_m_per_rad": linear_error,
        "max_angular_jacobian_error": angular_error,
        "status": "passed",
    }


def aggregate_voxels(
    xyz_mm: np.ndarray,
    score: np.ndarray,
    configuration: dict[str, Any],
) -> dict[str, np.ndarray]:
    """同一50mm体素按真实采样姿态保存最好、平均、最差指标及可追溯索引。"""
    size = configuration["voxel_size_mm"]
    index, inverse = np.unique(
        np.floor(xyz_mm / size).astype(np.int32), axis=0, return_inverse=True
    )
    count = np.bincount(inverse)
    best = np.full(len(index), -np.inf)
    worst = np.full(len(index), np.inf)
    np.maximum.at(best, inverse, score)
    np.minimum.at(worst, inverse, score)
    sample_indices = np.arange(len(score), dtype=np.int64)
    best_index = np.full(len(index), len(score), dtype=np.int64)
    worst_index = best_index.copy()
    np.minimum.at(
        best_index,
        inverse,
        np.where(score == best[inverse], sample_indices, len(score)),
    )
    np.minimum.at(
        worst_index,
        inverse,
        np.where(score == worst[inverse], sample_indices, len(score)),
    )
    return {
        "voxel_index": index,
        "centers_mm": (index + 0.5) * size,
        "sample_count": count,
        "best_ratio": best,
        "worst_ratio": worst,
        "mean_ratio": np.bincount(inverse, weights=score) / count,
        "near_singular_fraction": np.bincount(
            inverse, weights=score <= configuration["near_singular_ratio"]
        )
        / count,
        "best_sample_index": best_index,
        "worst_sample_index": worst_index,
    }


def render_outputs(
    output: Path,
    configuration: dict[str, Any],
    summary: dict[str, Any],
    voxels: dict[str, np.ndarray],
    samples: dict[str, np.ndarray],
) -> None:
    """输出自包含交互HTML和可导出的PNG，显示降采样不改变保存数组。"""
    from plotly.offline import get_plotlyjs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    total = len(voxels["centers_mm"])
    cap = configuration["maximum_display_voxels"]
    display = np.arange(total)
    if total > cap:
        rng = np.random.default_rng(configuration["random_seed"])
        display = np.sort(rng.choice(total, cap, replace=False))
        display[0] = int(np.argmin(voxels["best_ratio"]))
        display[-1] = int(np.argmax(voxels["best_ratio"]))
        display = np.unique(display)
    best = voxels["best_sample_index"][display]
    worst = voxels["worst_sample_index"][display]
    data = {
        "summary": summary,
        "configuration": configuration,
        "centers_mm": voxels["centers_mm"][display].tolist(),
        "best_ratio": voxels["best_ratio"][display].round(7).tolist(),
        "mean_ratio": voxels["mean_ratio"][display].round(7).tolist(),
        "worst_ratio": voxels["worst_ratio"][display].round(7).tolist(),
        "near_singular_fraction": voxels["near_singular_fraction"][display]
        .round(5)
        .tolist(),
        "sample_count": voxels["sample_count"][display].tolist(),
        "best_q_rad": samples["joints_rad"][best].round(8).tolist(),
        "worst_q_rad": samples["joints_rad"][worst].round(8).tolist(),
        "best_tip_mm": samples["tool_tip_mm"][best].round(5).tolist(),
        "worst_tip_mm": samples["tool_tip_mm"][worst].round(5).tolist(),
        "display_voxel_count": len(display),
        "assets": read_json(output / "visual_assets.json"),
    }
    template = (Path(__file__).parent / "workspace_viewer/index.html").read_text(
        encoding="utf-8"
    )
    script = (Path(__file__).parent / "workspace_viewer/workspace.js").read_text(
        encoding="utf-8"
    )
    content = (
        template.replace("__PLOTLY__", get_plotlyjs())
        .replace(
            "__DATA__",
            json.dumps(
                plain(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("</", "<\\/"),
        )
        .replace("__VIEWER__", script)
    )
    (output / "index.html").write_text(content, encoding="utf-8")

    colors = ["#d73027", "#f4c343", "#169b62"]
    cmap = LinearSegmentedColormap.from_list("singular_to_dexterous", colors)
    norm = Normalize(0, configuration["color_green_ratio"], clip=True)
    xyz = voxels["centers_mm"][display]
    figure = plt.figure(figsize=(14, 9), layout="constrained")
    axis = figure.add_subplot(111, projection="3d")
    cloud = axis.scatter(
        *xyz.T,
        c=voxels["best_ratio"][display],
        cmap=cmap,
        norm=norm,
        s=2,
        alpha=0.65,
        rasterized=True,
    )
    axis.scatter(0, 0, 0, c="#26384b", s=40, marker="s")
    axis.set(
        xlabel="Base X / mm",
        ylabel="Base Y / mm",
        zlabel="Base Z / mm",
        title="A12 + new tool | sampled self-collision-free workspace\nBest normalized Jacobian ratio per 50 mm voxel",
    )
    axis.set_box_aspect(np.ptp(xyz, axis=0))
    axis.view_init(elev=20, azim=-48)
    figure.colorbar(
        cloud, ax=axis, shrink=0.65, label="sigma_min / sigma_max; J = [Jv / 1m; Jw]"
    )
    figure.savefig(output / "jacobian_workspace.png", dpi=180)
    plt.close(figure)
    # 对每个体素保存实际指标的CSV；所有姿态状态另存NPZ，可重算聚合。
    table = np.column_stack(
        (
            voxels["centers_mm"],
            voxels["sample_count"],
            voxels["best_ratio"],
            voxels["mean_ratio"],
            voxels["worst_ratio"],
            voxels["near_singular_fraction"],
        )
    )
    np.savetxt(
        output / "workspace_voxels.csv",
        table,
        delimiter=",",
        header="x_mm,y_mm,z_mm,sample_count,best_ratio,mean_ratio,worst_ratio,near_singular_fraction",
        comments="",
        fmt="%.9g",
    )


def generate(path: Path) -> Path:
    """用项目A12与新工具计算有限采样工作空间，不调用IK或任何设备。"""
    from ai_trim.configuration.environment_obstacles import (
        load_environment_obstacles_config,
    )
    from ai_trim.planning.collision.self_collision import (
        load_cached_self_collision_checker,
    )

    configuration = load_configuration(path)
    settings = load_settings(ROOT / configuration["analysis_config"])
    upstream_baseline = verify_upstream_baseline(settings.project)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = (
        ROOT / configuration["output_root"] / f"jacobian_workspace_{stamp}"
    ).resolve()
    output.mkdir(parents=True)
    logger.add(str(output / "calculation.log"), encoding="utf-8")
    config, _ = load_runtime_config(settings, output)
    model, urdf, identity = project_model(
        settings.project, config.motion_planning.jaka_a12_limits_path
    )
    tool = config.tool.t_robot_ee_tool.copy()
    tool[:3, 3] *= 0.001
    checker = load_cached_self_collision_checker(
        settings.project / "data/description/jaka_a12.urdf",
        config.tool,
        urdf,
        clearance_mm=config.collision.self_collision_clearance_mm,
        numerical_margin_mm=config.collision.outward_margin_mm,
        backend=config.collision.self_collision_backend,
    )
    sampler = qmc.Sobol(6, scramble=True, seed=configuration["random_seed"])
    unit = sampler.random_base2(int(math.log2(configuration["sample_count"])))
    q = qmc.scale(unit, model.lower_limits, model.upper_limits)
    from deburring_re.workspace.self_evidence import pair_bits, complete_samples

    all_passed = np.zeros(len(q), dtype=bool)
    all_pair_bits = np.zeros(len(q), dtype=np.uint64)
    checked_pairs = [(checker.names[a], checker.names[b]) for a, b in checker._pairs]
    validation = validate_jacobian(model, q[:128], tool)
    started = time.perf_counter()
    rows: dict[str, list[np.ndarray]] = {
        key: []
        for key in ("joints_rad", "tool_tip_mm", "ratio", "singular_values", "rank")
    }
    rejected = 0
    unresolved_pairs = 0
    batch_size = configuration["batch_size"]
    write_json(
        output / "progress.json", {"stage": "sampling", "total": len(q), "completed": 0}
    )
    logger.info(
        "雅可比工作空间：{}个真实模型状态，新刀具尖端，体素{}mm，结果{}",
        len(q),
        configuration["voxel_size_mm"],
        output,
    )
    for start in range(0, len(q), batch_size):
        values = q[start : start + batch_size]
        checked = checker.check(values)
        all_passed[start : start + len(values)] = checked.passed
        all_pair_bits[start : start + len(values)] = pair_bits(
            checked.pairs, checked_pairs
        )
        rejected += int((~checked.passed).sum())
        unresolved_pairs += checked.unresolved_count
        valid = values[checked.passed]
        if len(valid):
            pose, linear, angular = tool_jacobian_batch(model, valid, tool)
            jacobian = np.concatenate(
                (linear / (configuration["characteristic_length_mm"] * 0.001), angular),
                axis=1,
            )
            singular = np.linalg.svd(jacobian, compute_uv=False)
            ratio = np.divide(
                singular[:, -1],
                singular[:, 0],
                out=np.zeros(len(valid)),
                where=singular[:, 0] > 0,
            )
            rank = (
                singular > singular[:, :1] * configuration["rank_relative_tolerance"]
            ).sum(axis=1)
            for key, value in {
                "joints_rad": valid,
                "tool_tip_mm": pose[:, :3, 3] * 1000,
                "ratio": ratio,
                "singular_values": singular,
                "rank": rank.astype(np.uint8),
            }.items():
                rows[key].append(value)
        completed = min(start + batch_size, len(q))
        write_json(
            output / "progress.json",
            {
                "stage": "sampling",
                "total": len(q),
                "completed": completed,
                "self_collision_rejected": rejected,
                "wall_s": time.perf_counter() - started,
            },
        )
        if start % (batch_size * 16) == 0 or completed == len(q):
            logger.info(
                "雅可比采样 [{}/{}]，自碰撞剔除{}，耗时{:.1f}s",
                completed,
                len(q),
                rejected,
                time.perf_counter() - started,
            )
    if not rows["ratio"]:
        raise AnalysisError("实际采样状态未通过本体与新刀具自碰撞检查")
    samples = {key: np.concatenate(value) for key, value in rows.items()}
    all_samples = complete_samples(
        model, q, tool, configuration, samples, all_passed, all_pair_bits
    )
    save_npz(output / "all_samples.npz", **all_samples)
    voxels = aggregate_voxels(samples["tool_tip_mm"], samples["ratio"], configuration)
    save_npz(output / "samples.npz", **samples)
    save_npz(output / "voxels.npz", **voxels)
    obstacles = load_environment_obstacles_config(
        settings.project / "config/environment_obstacles.yaml"
    )
    save_visual_assets(settings, config, obstacles, output)
    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_workspace": str(output),
        "upstream_baseline": upstream_baseline,
        "checked_collision_pairs": checked_pairs,
        "robot_identity": identity,
        "tool_geometry": config.tool,
        "coordinate_frame": "robot_base",
        "displayed_point": "new_tool_tip",
        "metric": "sigma_min_over_sigma_max_of_dimensionless_geometric_jacobian",
        "jacobian_normalization": "J_normalized = [Jv_m_per_rad / L_m; Jw]",
        "characteristic_length_mm": configuration["characteristic_length_mm"],
        "nominal_robot_dof": 6,
        "sample_count": len(q),
        "self_collision_free_sample_count": len(samples["ratio"]),
        "self_collision_rejected_count": rejected,
        "self_collision_unresolved_pair_count": unresolved_pairs,
        "voxel_count": len(voxels["centers_mm"]),
        "voxel_size_mm": configuration["voxel_size_mm"],
        "position_min_mm": samples["tool_tip_mm"].min(axis=0),
        "position_max_mm": samples["tool_tip_mm"].max(axis=0),
        "ratio_min_max": [float(samples["ratio"].min()), float(samples["ratio"].max())],
        "ratio_percentiles": dict(
            zip(
                ("p01", "p10", "p50", "p90", "p99"),
                np.quantile(samples["ratio"], [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
                strict=True,
            )
        ),
        "near_singular_sample_count": int(
            (samples["ratio"] <= configuration["near_singular_ratio"]).sum()
        ),
        "sampling_wall_s": time.perf_counter() - started,
        "jacobian_validation": validation,
        "environment_collision": "not_evaluated",
        "fixed_cut_orientation": "not_constrained",
        "full_path_feasibility": "not_evaluated",
        "unobserved_cells": "unknown_not_unreachable",
        "source_hashes": {
            str(p): file_digest(p)
            for p in (
                Path(__file__),
                path,
                Path(__file__).parent / "workspace_viewer/index.html",
                Path(__file__).parent / "workspace_viewer/workspace.js",
                settings.project / "data/description/jaka_a12.urdf",
                config.motion_planning.jaka_a12_limits_path,
                ROOT / settings.raw["tool_config"],
                settings.project / "config/curobo_collision.yaml",
            )
        },
        "controller_connections": 0,
        "motion_commands_sent": 0,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "workspace_config.json", configuration)
    render_outputs(output, configuration, summary, voxels, samples)
    write_json(
        output / "progress.json",
        {
            "stage": "completed",
            "total": len(q),
            "completed": len(q),
            "voxel_count": len(voxels["centers_mm"]),
            "html": str(output / "index.html"),
        },
    )
    write_json(
        ROOT / "Output/jacobian_workspace_latest.json",
        {
            "output": str(output),
            "html": str(output / "index.html"),
            "png": str(output / "jacobian_workspace.png"),
        },
    )
    logger.info("雅可比三维视图已生成：{}", output / "index.html")
    return output


def main() -> int:
    """提供独立计算入口；输出目录与现有基座搜索结果完全分开。"""
    parser = argparse.ArgumentParser(description="A12新刀具尖端雅可比灵活度工作空间")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/jacobian_workspace.yaml"
    )
    arguments = parser.parse_args()
    try:
        print(generate(arguments.config.resolve()))
        return 0
    except (AnalysisError, OSError, ValueError) as exc:
        logger.error("工作空间计算失败：{}", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
