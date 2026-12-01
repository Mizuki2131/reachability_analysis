"""独立补回雅可比空间中的碰撞姿态，按有限采样体素显示灰色碰撞层。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import yaml
from loguru import logger
from scipy.stats import qmc

from deburring_re.configuration import ROOT
from deburring_re.workspace.jacobian import aggregate_voxels
from deburring_re.configuration import AnalysisError, exact, load_settings
from deburring_re.infrastructure.io import (
    digest,
    file_digest,
    plain,
    read_json,
    save_npz,
    write_json,
)
from deburring_re.adapters.kinematics import project_model
from deburring_re.adapters.upstream.configuration import load_runtime_config
from deburring_re.preprocess.task import prepare_scene
from deburring_re.adapters.upstream import verify_upstream_baseline
from deburring_re.adapters.upstream.visual_assets import save_visual_assets
from deburring_re.infrastructure.discovery import source_directory


def load_configuration(path: Path) -> dict[str, Any]:
    """加载独立碰撞层配置，原雅可比结果只读。"""
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    exact(
        value,
        {
            "schema_version",
            "source_workspace",
            "self_collision_source",
            "analysis_config",
            "output_root",
            "batch_size",
            "maximum_display_voxels",
            "collision_scope",
            "scene_case",
        },
        "workspace_collision",
    )
    if (
        value["schema_version"] != 2
        or value["collision_scope"] != "full_robot_tool_self_and_scene"
        or value["scene_case"] != "original_base_baseline_workpiece"
    ):
        raise AnalysisError("只支持schema 2：原基座/基准工件位置的自碰撞与完整场景碰撞")
    for name in ("batch_size", "maximum_display_voxels"):
        if type(value[name]) is not int or value[name] <= 0:
            raise AnalysisError(f"{name}须为正整数")
    return value


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    """读取真实数组，不使用pickle。"""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def reconstruct_samples(
    source_config: dict[str, Any],
    model: Any,
    previous_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按原Sobol参数恢复同一批真实状态，逐行匹配原已验证可行状态。"""
    count = source_config["sample_count"]
    sampler = qmc.Sobol(6, scramble=True, seed=source_config["random_seed"])
    q = qmc.scale(
        sampler.random_base2(count.bit_length() - 1),
        model.lower_limits,
        model.upper_limits,
    )
    original_rows = {row.tobytes(): index for index, row in enumerate(q)}
    if len(original_rows) != count:
        raise AnalysisError("原Sobol状态中出现重复行，不能按身份复用")
    try:
        free_indices = np.asarray(
            [original_rows[row.tobytes()] for row in previous_q], dtype=np.int64
        )
    except KeyError as exc:
        raise AnalysisError("当前环境无法精确重建原采样，禁止混用历史雅可比") from exc
    if not np.array_equal(q[free_indices], previous_q) or np.any(
        np.diff(free_indices) <= 0
    ):
        raise AnalysisError("原无碰撞样本顺序或身份不一致")
    return q, free_indices


def aggregate_collision_voxels(
    samples: dict[str, np.ndarray],
    free_indices: np.ndarray,
    original_voxels: dict[str, np.ndarray],
    voxel_size: float,
) -> dict[str, np.ndarray]:
    """保存每个体素的可行/碰撞计数和两种姿态来源，保留原无碰撞雅可比。"""
    index, inverse = np.unique(
        np.floor(samples["tool_tip_mm"] / voxel_size).astype(np.int32),
        axis=0,
        return_inverse=True,
    )
    total = np.bincount(inverse)
    collided = np.bincount(inverse, weights=samples["collision_mask"]).astype(np.int64)
    free = total - collided
    lookup = {tuple(row): i for i, row in enumerate(index)}
    original_rows = np.asarray(
        [lookup[tuple(row)] for row in original_voxels["voxel_index"]], dtype=np.int64
    )
    if not np.array_equal(free[original_rows], original_voxels["sample_count"]):
        raise AnalysisError("原可行体素与全状态体素的计数不一致")
    n = len(index)
    witness = np.full(n, len(inverse), dtype=np.int64)
    np.minimum.at(
        witness,
        inverse,
        np.where(samples["collision_mask"], np.arange(len(inverse)), len(inverse)),
    )
    witness[witness == len(inverse)] = -1
    best_index = np.full(n, -1, dtype=np.int64)
    worst_index = best_index.copy()
    best_index[original_rows] = free_indices[original_voxels["best_sample_index"]]
    worst_index[original_rows] = free_indices[original_voxels["worst_sample_index"]]
    result = {
        "voxel_index": index,
        "centers_mm": (index + 0.5) * voxel_size,
        "sample_count": total,
        "free_count": free,
        "collision_count": collided,
        # 0=本次样本全可行，1=两种姿态均存在，2=本次样本全碰撞。
        "status_code": np.where(free == 0, 2, np.where(collided > 0, 1, 0)).astype(
            np.uint8
        ),
        "best_sample_index": best_index,
        "worst_sample_index": worst_index,
        "collision_sample_index": witness,
    }
    for key in ("best_ratio", "mean_ratio", "worst_ratio", "near_singular_fraction"):
        result[key] = np.full(n, np.nan)
        result[key][original_rows] = original_voxels[key]
    return result


def render(
    output: Path,
    configuration: dict[str, Any],
    source_config: dict[str, Any],
    summary: dict[str, Any],
    samples: dict[str, np.ndarray],
    voxels: dict[str, np.ndarray],
) -> None:
    """灰色标注碰撞体素；混合体素可切换为原雅可比色，不把碰撞外推到全部姿态。"""
    from plotly.offline import get_plotlyjs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    selected = np.arange(len(voxels["centers_mm"]))
    if len(selected) > configuration["maximum_display_voxels"]:
        selected = np.sort(
            np.random.default_rng(source_config["random_seed"]).choice(
                selected, configuration["maximum_display_voxels"], replace=False
            )
        )

    def state_rows(key: str, field: str) -> np.ndarray:
        indices = voxels[key][selected]
        source = samples[field]
        result = np.full((len(selected), *source.shape[1:]), np.nan)
        valid = indices >= 0
        result[valid] = source[indices[valid]]
        return result

    data = {
        key: voxels[key][selected]
        for key in (
            "centers_mm",
            "sample_count",
            "free_count",
            "collision_count",
            "status_code",
            "best_ratio",
            "mean_ratio",
            "worst_ratio",
            "near_singular_fraction",
        )
    }
    data.update(
        {
            "summary": summary,
            "configuration": source_config,
            "display_voxel_count": len(selected),
            "assets": read_json(output / "visual_assets.json"),
            "best_q_rad": state_rows("best_sample_index", "joints_rad").round(8),
            "worst_q_rad": state_rows("worst_sample_index", "joints_rad").round(8),
            "collision_q_rad": state_rows("collision_sample_index", "joints_rad").round(
                8
            ),
            "best_tip_mm": state_rows("best_sample_index", "tool_tip_mm").round(5),
            "worst_tip_mm": state_rows("worst_sample_index", "tool_tip_mm").round(5),
            "collision_tip_mm": state_rows(
                "collision_sample_index", "tool_tip_mm"
            ).round(5),
            "collision_pair_bits": state_rows(
                "collision_sample_index", "collision_pair_bits"
            ),
            "environment_link_bits": state_rows(
                "collision_sample_index", "environment_link_bits"
            ),
            "environment_link_names": summary["environment_link_names"],
            "collision_pairs": summary["checked_collision_pairs"],
        }
    )
    data["summary"]["display_voxel_count"] = len(selected)
    folder = Path(__file__).parent / "workspace_collision_viewer"
    html = (
        (folder / "index.html")
        .read_text(encoding="utf-8")
        .replace("__PLOTLY__", get_plotlyjs())
        .replace(
            "__DATA__",
            json.dumps(
                plain(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("</", "<\\/"),
        )
        .replace("__VIEWER__", (folder / "workspace.js").read_text(encoding="utf-8"))
    )
    (output / "index.html").write_text(html, encoding="utf-8")
    xyz = voxels["centers_mm"]
    cmap = LinearSegmentedColormap.from_list(
        "jacobian_red_green", ["#d73027", "#f4c343", "#169b62"]
    )
    norm = Normalize(0, source_config["color_green_ratio"], clip=True)
    figure = plt.figure(figsize=(16, 8), layout="constrained")
    for number, priority in enumerate((False, True), 1):
        axis = figure.add_subplot(1, 2, number, projection="3d")
        cut = xyz[:, 0] >= 0
        color = cut & (
            (voxels["free_count"] > 0) if priority else (voxels["collision_count"] == 0)
        )
        grey = cut & ~color
        axis.scatter(
            *xyz[grey].T,
            c=np.where(
                voxels["status_code"][grey, None] == 2,
                np.array([[0.48, 0.51, 0.55]]),
                np.array([[0.72, 0.74, 0.77]]),
            ),
            s=2,
            alpha=0.35,
            rasterized=True,
        )
        cloud = axis.scatter(
            *xyz[color].T,
            c=voxels["best_ratio"][color],
            cmap=cmap,
            norm=norm,
            s=4,
            alpha=0.85,
            rasterized=True,
        )
        axis.set(
            xlabel="Base X / mm",
            ylabel="Base Y / mm",
            zlabel="Base Z / mm",
            title=(
                "Prefer any collision sample: grey"
                if not priority
                else "Prefer a collision-free sample: Jacobian colors"
            ),
        )
        axis.set_box_aspect(np.ptp(xyz[cut], axis=0))
        axis.view_init(elev=18, azim=170)
    figure.colorbar(
        cloud,
        ax=figure.axes[:2],
        shrink=0.6,
        label="sigma_min / sigma_max of normalized J",
    )
    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color="#7b828c",
                label="All sampled poses collide",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color="#b8bdc4",
                label="Mixed collision / free poses",
            ),
        ],
        loc="lower center",
        ncol=2,
    )
    figure.savefig(output / "collision_workspace.png", dpi=170)
    plt.close(figure)
    table = np.column_stack(
        [
            voxels[key]
            for key in (
                "centers_mm",
                "sample_count",
                "free_count",
                "collision_count",
                "status_code",
                "best_ratio",
                "mean_ratio",
                "worst_ratio",
            )
        ]
    )
    np.savetxt(
        output / "workspace_collision_voxels.csv",
        table,
        delimiter=",",
        header="x_mm,y_mm,z_mm,sample_count,free_count,collision_count,status_code,best_ratio,mean_ratio,worst_ratio",
        comments="",
        fmt="%.9g",
    )


def query_environment(
    q: np.ndarray,
    config: Any,
    settings: Any,
    urdf: str,
    output: Path,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """使用原真实感知与完整球包络，逐状态检查工件、桌面及固定障碍。"""
    from itertools import product
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    import torch
    from ai_trim.configuration.environment_obstacles import (
        load_environment_obstacles_config,
    )
    from ai_trim.planning.collision.ik_gate import IkCollisionGate
    from ai_trim.planning.collision.curobo_scene import _support_plane_cuboid_geometry

    if not torch.cuda.is_available():
        raise AnalysisError("完整场景碰撞需要可用CUDA/GPU；本入口不使用替代假场景")
    write_json(
        output / "progress.json",
        {"stage": "prepare_real_scene", "total": len(q), "completed": 0},
    )
    prepared = prepare_scene(config, settings, output)
    # PointDINO会重建Loguru配置，因此在真实感知之后重新建立本轮文件日志。
    logger.add(str(output / "calculation.log"), encoding="utf-8")
    obstacles = load_environment_obstacles_config(
        settings.project / "config/environment_obstacles.yaml"
    )
    gate = IkCollisionGate(config, prepared.perception, urdf)
    envelope = gate._envelope
    names = np.asarray(
        [
            name
            for name, spheres in zip(
                (*envelope.link_names, "tool_base", "tool_tip"),
                (*envelope.spheres_by_link_m, *envelope.tool_spheres_robot_ee_m),
                strict=True,
            )
            for _ in range(len(spheres))
        ]
    )
    link_names = list(dict.fromkeys(names.tolist()))
    if len(link_names) > 16:
        raise AnalysisError("环境碰撞部件超出uint16证据范围")
    groups = [names == name for name in link_names]
    rejected = np.zeros(len(q), dtype=bool)
    bits = np.zeros(len(q), dtype=np.uint16)
    costs_max = np.zeros(len(q), dtype=np.float32)
    began = time.perf_counter()
    last_progress = began - 10
    for start in range(0, len(q), batch_size):
        end = min(start + batch_size, len(q))
        # 使用发布前同类0mm完整查询，保留固定基座安装接触规则，不放行刀尖接触。
        costs = gate._query.collision_cost_with_contacts(
            gate._envelope.world_spheres_m(q[start:end], storage_dtype=np.float32),
            clearance_mm=0.0,
        )
        hit = costs > 0
        rejected[start:end] = hit.any(axis=1)
        costs_max[start:end] = costs.max(axis=1)
        for number, group in enumerate(groups):
            bits[start:end] |= hit[:, group].any(axis=1).astype(np.uint16) << number
        now = time.perf_counter()
        if now - last_progress >= 5 or end == len(q):
            write_json(
                output / "progress.json",
                {
                    "stage": "full_scene_collision",
                    "completed": end,
                    "total": len(q),
                    "environment_collision_count": int(rejected[:end].sum()),
                    "environment_wall_s": now - began,
                },
            )
            last_progress = now
        if start % (batch_size * 256) == 0 or end == len(q):
            logger.info(
                "完整环境碰撞 [{}/{}]，环境拒绝{}，耗时{:.1f}s",
                end,
                len(q),
                int(rejected[:end].sum()),
                now - began,
            )
    save_npz(
        output / "environment_costs.npz",
        max_query_cost=costs_max,
        environment_collision_mask=rejected,
        environment_link_bits=bits,
    )
    save_visual_assets(settings, config, obstacles, output)
    assets = read_json(output / "visual_assets.json")
    dimensions, pose, plane_metadata = _support_plane_cuboid_geometry(
        prepared.perception.support_plane, gate._points
    )
    vertices = np.asarray(list(product((-0.5, 0.5), repeat=3))) * dimensions
    vertices = vertices @ Rotation.from_quat(
        pose[3:], scalar_first=True
    ).as_matrix().T + np.asarray(pose[:3])
    assets["environment_meshes"].append(
        {
            "name": "detected_support_plane",
            "vertices_mm": vertices.tolist(),
            "faces": ConvexHull(vertices).simplices.tolist(),
        }
    )
    indices = np.linspace(
        0, len(gate._points) - 1, min(10000, len(gate._points)), dtype=int
    )
    assets["processed_scene_points_mm"] = gate._points[indices].round(3).tolist()
    write_json(output / "visual_assets.json", assets)
    metadata = {
        "scene_case": "original_base_baseline_workpiece",
        "base_translation_world_mm": [0, 0, 0],
        "workpiece_camera_x_offset_mm": 0,
        "baseline_translation_camera_mm": config.conveyor.translation_mm.tolist(),
        "capture_id": prepared.frame.capture_id,
        "geometry_identity_sha256": prepared.manifest["geometry_identity_sha256"],
        "environment_link_names": link_names,
        "processed_scene_point_count": len(gate._points),
        "fixed_obstacles": plain(obstacles),
        "support_plane": plane_metadata,
        "point_cloud_voxel_surface_validation": gate._query.point_cloud_mesh_validation,
        "clearance_mm": 0.0,
        "tool_contact_policy": "full_tool_no_workpiece_contact",
        "allowed_fixed_mount_contacts": plain(config.collision.allowed_contacts),
        "environment_wall_s": time.perf_counter() - began,
        "gpu_name": torch.cuda.get_device_name(0),
        "query": "original_full_sphere_query_with_fixed_mount_contacts",
        "source_sha256": prepared.manifest["source_sha256"],
    }
    write_json(output / "scene_query.json", metadata)
    return rejected, bits, metadata


def generate(path: Path) -> Path:
    """复用同批自碰撞证据与原雅可比，补充完整真实环境碰撞并生成新图。"""
    configuration = load_configuration(path)
    source = source_directory(configuration["source_workspace"], "jacobian_workspace")
    self_source = (
        source
        if configuration["self_collision_source"] is None
        else (ROOT / configuration["self_collision_source"]).resolve()
    )
    previous = read_json(source / "summary.json")
    source_config = read_json(source / "workspace_config.json")
    original = load_arrays(source / "samples.npz")
    self_samples = load_arrays(self_source / "all_samples.npz")
    self_summary = read_json(self_source / "summary.json")
    settings = load_settings(ROOT / configuration["analysis_config"])
    baseline = verify_upstream_baseline(settings.project)
    output = (
        ROOT
        / configuration["output_root"]
        / (
            "jacobian_workspace_scene_collision_"
            + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        )
    ).resolve()
    output.mkdir(parents=True)
    logger.add(str(output / "calculation.log"), encoding="utf-8")
    config, _ = load_runtime_config(settings, output)
    model, urdf, identity = project_model(
        settings.project, config.motion_planning.jaka_a12_limits_path
    )
    if digest(identity) != digest(previous["robot_identity"]) or digest(
        config.tool
    ) != digest(previous["tool_geometry"]):
        raise AnalysisError("机器人或新刀具身份与原图不一致，禁止复用")
    collision_path = settings.project / "config/curobo_collision.yaml"
    if previous["source_hashes"].get(str(collision_path)) != file_digest(
        collision_path
    ):
        raise AnalysisError("碰撞参数与原图不一致")
    if (
        digest(self_summary["upstream_baseline"]) != digest(baseline)
        or Path(self_summary["source_workspace"]).resolve() != source
    ):
        raise AnalysisError("自碰撞结果的源码或原图身份不匹配")
    q, original_free_indices = reconstruct_samples(
        source_config, model, original["joints_rad"]
    )
    if not np.array_equal(q, self_samples["joints_rad"]) or not np.array_equal(
        np.flatnonzero(~self_samples["collision_mask"]), original_free_indices
    ):
        raise AnalysisError("已有自碰撞结果与原采样不一致")
    started = time.perf_counter()
    env_collision, env_bits, scene = query_environment(
        q, config, settings, urdf, output, configuration["batch_size"]
    )
    self_collision = self_samples["collision_mask"]
    combined = self_collision | env_collision
    free_indices = np.flatnonzero(~combined)
    ratios = self_samples["dexterity_ratio"]
    # 环境改变后重新聚合剩余可行姿态，原雅可比逐状态复用，不重复求导或SVD。
    feasible_voxels = aggregate_voxels(
        self_samples["tool_tip_mm"][free_indices], ratios[free_indices], source_config
    )
    samples = {
        "joints_rad": q,
        "tool_tip_mm": self_samples["tool_tip_mm"],
        "collision_mask": combined,
        "self_collision_mask": self_collision,
        "environment_collision_mask": env_collision,
        "collision_pair_bits": self_samples["collision_pair_bits"],
        "environment_link_bits": env_bits,
        "dexterity_ratio": ratios,
        "source_free_global_indices": original_free_indices,
        "scene_free_global_indices": free_indices,
    }
    voxels = aggregate_collision_voxels(
        samples, free_indices, feasible_voxels, source_config["voxel_size_mm"]
    )
    save_npz(output / "all_samples.npz", **samples)
    save_npz(output / "voxels.npz", **voxels)
    summary = {
        "schema_version": 2,
        "source_workspace": str(source),
        "self_collision_source": str(self_source),
        "robot_identity": identity,
        "upstream_baseline": baseline,
        "sample_count": len(q),
        "self_collision_free_sample_count": int((~self_collision).sum()),
        "self_collision_rejected_count": int(self_collision.sum()),
        "environment_collision_sample_count": int(env_collision.sum()),
        "collision_free_sample_count": len(free_indices),
        "collision_sample_count": int(combined.sum()),
        "self_and_environment_collision_count": int(
            (self_collision & env_collision).sum()
        ),
        "self_collision_unresolved_pair_count": self_summary[
            "self_collision_unresolved_pair_count"
        ],
        "voxel_count": len(voxels["sample_count"]),
        "all_free_sample_voxel_count": int((voxels["status_code"] == 0).sum()),
        "mixed_sample_voxel_count": int((voxels["status_code"] == 1).sum()),
        "all_collision_sample_voxel_count": int((voxels["status_code"] == 2).sum()),
        "checked_collision_pairs": self_summary["checked_collision_pairs"],
        "environment_link_names": scene["environment_link_names"],
        "position_min_mm": samples["tool_tip_mm"].min(axis=0),
        "position_max_mm": samples["tool_tip_mm"].max(axis=0),
        "sampling_wall_s": time.perf_counter() - started,
        "original_free_jacobians_reused": True,
        "self_collision_results_reused": True,
        "all_source_rows_exactly_matched": True,
        "collision_scope": configuration["collision_scope"],
        "environment_collision": "evaluated_all_sampled_states",
        "scene": scene,
        "full_path_feasibility": "not_evaluated",
        "grey_semantics": "sampled_self_or_environment_collision_exists; mixed_voxels_not_infeasibility_proof",
        "unobserved_cells": "unknown_not_unreachable",
        "source_hashes": {
            str(p): file_digest(p)
            for p in (
                Path(__file__),
                path,
                source / "summary.json",
                source / "samples.npz",
                self_source / "summary.json",
                self_source / "all_samples.npz",
                Path(__file__).parent / "workspace_collision_viewer/index.html",
                Path(__file__).parent / "workspace_collision_viewer/workspace.js",
                settings.project / "config/environment_obstacles.yaml",
                settings.project / "config/curobo_collision.yaml",
                settings.project / "config/trim_plan.yaml",
            )
        },
        "controller_connections": 0,
        "motion_commands_sent": 0,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "configuration.json", configuration)
    render(output, configuration, source_config, summary, samples, voxels)
    write_json(output / "summary.json", summary)
    write_json(
        output / "progress.json",
        {
            "stage": "completed",
            "completed": len(q),
            "total": len(q),
            "html": str(output / "index.html"),
        },
    )
    write_json(
        ROOT / "Output/jacobian_workspace_collision_latest.json",
        {
            "output": str(output),
            "html": str(output / "index.html"),
            "png": str(output / "collision_workspace.png"),
        },
    )
    logger.info("自碰撞与真实场景灰色碰撞图：{}", output / "index.html")
    return output


def main() -> int:
    """从独立配置生成新的碰撞图，原图及原长搜索保持原样。"""
    parser = argparse.ArgumentParser(description="A12雅可比空间补充灰色自碰撞层")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/jacobian_workspace_collision.yaml"
    )
    arguments = parser.parse_args()
    try:
        print(generate(arguments.config.resolve()))
        return 0
    except (AnalysisError, OSError, ValueError) as exc:
        logger.error("碰撞工作空间生成失败：{}", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
