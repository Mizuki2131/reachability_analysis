"""从真实采集、现有配置和新刀具尺寸整理可复核的泡沫修边场景。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import yaml

from deburring_re.configuration import ROOT as LOCAL, WORKSPACE

os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / ".cache/matplotlib"))


def read_yaml(path: Path) -> dict[str, Any]:
    """读取 UTF-8 YAML 映射。"""
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"配置必须是映射：{path}")
    return value


def file_identity(path: Path) -> dict[str, Any]:
    """分块计算资源身份，不把大点云整体读入哈希缓冲区。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path_workspace": str(path.relative_to(WORKSPACE)),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def write_json(path: Path, value: Any) -> None:
    """保存没有 NaN/Infinity 的可移植场景数据。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def derive_tool(dimensions: dict[str, float]) -> tuple[dict[str, Any], np.ndarray]:
    """按原 ToolGeometry 轴定义推导两段向量和安装矩阵。"""
    if not all(math.isfinite(float(value)) for value in dimensions.values()):
        raise ValueError("刀具尺寸必须有限")
    for key in (
        "base_length_mm",
        "tip_length_mm",
        "base_cylinder_diameter_mm",
        "tip_cylinder_diameter_mm",
    ):
        if dimensions[key] <= 0:
            raise ValueError(f"刀具尺寸必须为正：{key}")
    theta = math.radians(dimensions["tip_angle_to_ee_positive_z_deg"])
    azimuth = math.radians(dimensions["tip_azimuth_in_ee_xy_deg"])
    first = np.array([0.0, 0.0, dimensions["base_length_mm"]])
    second = dimensions["tip_length_mm"] * np.array(
        [
            math.sin(theta) * math.cos(azimuth),
            math.sin(theta) * math.sin(azimuth),
            math.cos(theta),
        ]
    )
    first, second = np.round(first, 12), np.round(second, 12)
    z_axis = second / np.linalg.norm(second)
    x_axis = -first + np.dot(first, z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-8:
        raise ValueError("刀具两段共线，无法定义工具 X 轴")
    x_axis /= np.linalg.norm(x_axis)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    matrix[:3, 3] = first + second
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-12):
        raise ValueError("工具旋转矩阵不正交")
    if not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-12):
        raise ValueError("工具旋转矩阵不属于 SO(3)")
    return {
        "schema_version": 1,
        "length_unit": "mm",
        "mounting_frame_id": "robot_ee",
        "tool_frame_id": "tool",
        "base_to_bend_vector_mm": first.tolist(),
        "bend_to_tip_vector_mm": second.tolist(),
        "base_cylinder_diameter_mm": dimensions["base_cylinder_diameter_mm"],
        "tip_cylinder_diameter_mm": dimensions["tip_cylinder_diameter_mm"],
    }, matrix


def save_preview(
    points_base_mm: np.ndarray,
    cases: list[dict[str, Any]],
    obstacles: list[dict[str, Any]],
    tool: dict[str, Any],
) -> None:
    """绘制真实原始点云俯视投影、七档位置和工具安装几何。"""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/deburring-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    figure, axes = plt.subplots(
        1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    ax = axes[0]
    base_case = next(case for case in cases if case["offset_mm"] == 0)
    p = points_base_mm + np.asarray(base_case["translation_robot_base_mm"])
    ax.scatter(
        p[:, 0],
        p[:, 1],
        s=0.6,
        color="#7c8e9f",
        alpha=0.4,
        label="Raw observed scene, baseline pose",
    )
    for obstacle in obstacles:
        if obstacle["type"] == "box":
            lo = np.minimum(obstacle["corner_a_mm"], obstacle["corner_b_mm"])
            hi = np.maximum(obstacle["corner_a_mm"], obstacle["corner_b_mm"])
            ax.add_patch(
                Rectangle(
                    lo[:2],
                    *(hi - lo)[:2],
                    fill=False,
                    edgecolor="#a64b31",
                    linewidth=1.2,
                )
            )
            ax.text(
                *((lo + hi)[:2] / 2),
                obstacle["name"],
                ha="center",
                fontsize=8,
                color="#8b3927",
            )
        elif obstacle["type"] == "cylinder":
            center = np.asarray(obstacle["center_a_mm"])[:2]
            ax.add_patch(Circle(center, obstacle["diameter_mm"] / 2, color="#a64b31"))
            ax.annotate(
                obstacle["name"],
                center,
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8,
            )
    center = np.median(p, axis=0)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(cases)))
    for case, color in zip(cases, colors):
        position = center + case["delta_robot_base_mm"]
        ax.scatter(position[0], position[1], color=color, s=38)
        ax.annotate(
            f'{case["offset_mm"]:+g} mm',
            position[:2],
            xytext=(10, 0),
            textcoords="offset points",
            fontsize=8,
        )
    ax.scatter([0], [0], marker="+", s=150, color="#152744", label="Robot base origin")
    ax.set(
        xlabel="Robot base X (mm)",
        ylabel="Robot base Y (mm)",
        title="Camera-X sweep in robot base frame",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    first = np.asarray(tool["base_to_bend_vector_mm"])
    second = np.asarray(tool["bend_to_tip_vector_mm"])
    # 横轴是 robot_ee XY 平面中方位 135° 的径向坐标。
    bend = np.array([0, first[2]])
    tip = np.array([np.linalg.norm(second[:2]), first[2] + second[2]])
    ax.plot(
        [0, bend[0]], [0, bend[1]], color="#385c8c", linewidth=20, solid_capstyle="butt"
    )
    ax.plot(
        [bend[0], tip[0]],
        [bend[1], tip[1]],
        color="#1b9a8c",
        linewidth=14,
        solid_capstyle="butt",
    )
    ax.scatter([0, bend[0], tip[0]], [0, bend[1], tip[1]], color="#152744", zorder=3)
    ax.annotate("robot_ee", (0, 0), xytext=(10, 0), textcoords="offset points")
    ax.annotate("tool origin", tip, xytext=(8, 0), textcoords="offset points")
    ax.text(12, 45, "98.8 mm / diameter 64 mm", fontsize=9)
    ax.text(20, 125, "102.3 mm / diameter 52 mm", fontsize=9)
    ax.set(
        xlabel="Radial coordinate at ee azimuth 135 deg (mm)",
        ylabel="robot_ee +Z (mm)",
        title="Tool centerlines (widths are illustrative)",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-45, 145)
    ax.set_ylim(195, -30)
    ax.grid(alpha=0.2)
    figure.suptitle(
        "Scene model only - reachability has not been evaluated", fontsize=13
    )
    figure.text(
        0.04,
        0.025,
        "Cloud includes raw table/guardrail observations. Colored markers show shifted raw-cloud medians, not inferred workpiece centers.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    figure.savefig(LOCAL / "model/scene_overview.png", dpi=160)
    plt.close(figure)


def main() -> int:
    """生成工具配置、源配置快照、场景模型、偏移清单和示意图。"""
    settings = read_yaml(LOCAL / "config/scene.yaml")
    if settings["schema_version"] != 1:
        raise ValueError("不支持的场景 schema")
    base_placement = settings["base_placement"]
    if (
        set(base_placement)
        != {
            "mode",
            "reference_frame_id",
            "translation_axes",
            "fixed_rotation_delta_matrix",
        }
        or base_placement["mode"] != "translation_only"
        or base_placement["reference_frame_id"] != "scene_world"
        or base_placement["translation_axes"] != ["x", "y", "z"]
        or not np.array_equal(base_placement["fixed_rotation_delta_matrix"], np.eye(3))
    ):
        raise ValueError("基座搜索仅允许 scene_world 中 xyz 平移，安装朝向必须保持原值")
    source = WORKSPACE / settings["planning_project_workspace"]
    capture = WORKSPACE / settings["capture_dir_workspace"]
    config_names = [
        "trim_plan.yaml",
        "tool.yaml",
        "transforms.yaml",
        "environment_obstacles.yaml",
        "curobo_collision.yaml",
        "trim_common.yaml",
        "jaka_a12_limits.yaml",
        "pointdino.yaml",
        "trim_pipeline.yaml",
        "trim_pipeline_simulate.yaml",
        "trim_execute.yaml",
    ]
    plan = read_yaml(source / "config/trim_plan.yaml")
    sweep = settings["translation_sweep"]
    baseline = np.asarray(plan["conveyor"]["translation_mm"], dtype=float)
    if plan["conveyor"]["frame_id"] != sweep["frame_id"] or sweep["axis"] != "x":
        raise ValueError("本场景要求在相机 frame 的 translation_mm.x 上扫描")
    if not np.array_equal(baseline, sweep["expected_baseline_translation_mm"]):
        raise ValueError("源 translation_mm 已改变，需重新审阅场景基线")
    if sweep["offsets_mm"] != list(range(-150, 151, 50)):
        raise ValueError("场景必须覆盖 -150 至 +150 mm、步长 50 mm 的七档")
    transforms = read_yaml(source / "config/transforms.yaml")
    transform = np.asarray(
        transforms["transforms"][plan["geometry"]["transform_name"]]["matrix_mm"]
    )
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-8
    ):
        raise ValueError("相机外参不满足 SO(3)")
    metadata = json.loads((capture / "metadata.json").read_text(encoding="utf-8"))
    points = np.load(capture / "points_mm.npy", mmap_mode="r", allow_pickle=False)
    if (
        metadata["capture_id"] != settings["capture_id"]
        or list(points.shape) != metadata["points_shape"]
    ):
        raise ValueError("采集 ID 或点云尺寸不一致")
    profile = metadata["image_profile"]
    if (
        points.shape != (profile["height_px"], profile["width_px"], 3)
        or metadata["points_pixel_grid_id"] != profile["pixel_grid_id"]
    ):
        raise ValueError("点云与图像不满足同像素网格契约")
    if (
        metadata["points_unit"] != "mm"
        or metadata["points_frame_id"] != sweep["frame_id"]
    ):
        raise ValueError("点云单位或 frame 不符合场景")
    with (capture / "image.png").open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (
        profile["width_px"],
        profile["height_px"],
    ):
        raise ValueError("实际 PNG 尺寸与元数据不一致")
    finite = np.isfinite(points).all(axis=-1)
    valid = np.asarray(points[finite])
    if not len(valid) or np.any(np.all(valid == 0, axis=1)):
        raise ValueError("真实点云为空或含原点无效点")
    if np.any(np.isinf(points)) or np.any((~finite) & (~np.isnan(points).all(axis=-1))):
        raise ValueError("无效点必须是三个分量均为 NaN")
    model_dir = LOCAL / "model"
    snapshots = model_dir / "source_config"
    snapshots.mkdir(parents=True, exist_ok=True)
    dimensions = settings["tool_dimensions"]
    tool, tool_transform = derive_tool(dimensions)
    configured_tool = read_yaml(LOCAL / "config/tool.yaml")
    for key, value in tool.items():
        actual = configured_tool.get(key)
        if isinstance(value, list):
            if not np.allclose(actual, value, rtol=0, atol=1e-9):
                raise ValueError(f"scene/tool 尺寸不一致：{key}")
        elif actual != value:
            raise ValueError(f"scene/tool 参数不一致：{key}")
    write_json(model_dir / "derived_tool.json", tool)
    for name in config_names:
        (snapshots / name).write_bytes((source / "config" / name).read_bytes())
    cases = []
    for offset in sweep["offsets_mm"]:
        delta = np.array([offset, 0, 0], dtype=float)
        translation = baseline + delta
        cases.append(
            {
                "case_id": f"camera_x_{'m' if offset < 0 else 'p'}{abs(offset):03d}",
                "offset_mm": offset,
                "translation_camera_mm": translation.tolist(),
                "translation_robot_base_mm": (rotation @ translation).tolist(),
                "delta_robot_base_mm": (rotation @ delta).tolist(),
            }
        )
    with (model_dir / "translation_sweep.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case_id",
                "offset_camera_x_mm",
                "translation_camera_x_mm",
                "translation_camera_y_mm",
                "translation_camera_z_mm",
                "delta_robot_base_x_mm",
                "delta_robot_base_y_mm",
                "delta_robot_base_z_mm",
            ]
        )
        for case in cases:
            writer.writerow(
                [
                    case["case_id"],
                    case["offset_mm"],
                    *case["translation_camera_mm"],
                    *case["delta_robot_base_mm"],
                ]
            )
    obstacles = read_yaml(source / "config/environment_obstacles.yaml")
    wheel = WORKSPACE / settings["phi_wheel_workspace"]
    with ZipFile(wheel) as archive:
        wheel_metadata = archive.read("phi_ik-0.1.0.dist-info/WHEEL").decode("utf-8")
    if "Tag: cp312-cp312-linux_x86_64" not in wheel_metadata:
        raise ValueError("Phi wheel ABI 与预期不符")
    resources = [
        capture / name for name in ("image.png", "points_mm.npy", "metadata.json")
    ]
    resources += [source / "config" / name for name in config_names]
    resources += [
        LOCAL / "config/scene.yaml",
        LOCAL / "config/tool.yaml",
        Path(__file__),
        source / "pyproject.toml",
        source / "uv.lock",
        source / "data/description/jaka_a12.urdf",
        source / "data/models/manifest.yaml",
        source / "data/models/best_point_f1@10px_epoch_95.pth",
        source / "src/ai_trim/execution/jaka_a12_runtime/jaka/linux/libjakakin.so",
        source / "src/ai_trim/execution/jaka_a12_runtime/jaka/linux/libjakaAPI.so",
        wheel,
    ]
    resources += sorted((source / "data/description/meshes").rglob("*.STL"))
    resources += sorted((source / "src/ai_trim").rglob("*.py"))
    resources += sorted((source / "src/ai_trim").rglob("*.cpp"))
    manifest = {
        "schema_version": 1,
        "resources": [file_identity(path) for path in resources],
    }
    asset = read_yaml(source / "data/models/manifest.yaml")["assets"][
        "best_point_f1@10px_epoch_95.pth"
    ]
    weight_identity = next(
        item
        for item in manifest["resources"]
        if item["path_workspace"].endswith("/best_point_f1@10px_epoch_95.pth")
    )
    if (
        weight_identity["size_bytes"] != asset["size_bytes"]
        or weight_identity["sha256"] != asset["sha256"]
    ):
        raise ValueError("实际 PointDINO 权重与原模型 manifest 不一致")
    write_json(model_dir / "source_manifest.json", manifest)
    model = {
        "schema_version": 1,
        "scene_id": settings["scene_id"],
        "stage": "geometric_scene_prepared",
        "reachability_evaluation": "not_run",
        "kinematic_identity": settings["kinematic_identity"],
        "controller_dh_snapshot": None,
        "base_placement": base_placement,
        "T_scene_world_robot_base_reference_matrix_mm": np.eye(4).tolist(),
        "capture": {
            "capture_id": settings["capture_id"],
            "path_workspace": settings["capture_dir_workspace"],
            "image_size_px": [profile["width_px"], profile["height_px"]],
            "pixel_grid_id": profile["pixel_grid_id"],
            "cloud_shape": list(points.shape),
            "cloud_dtype": str(points.dtype),
            "finite_point_count": len(valid),
            "invalid_point_count": int(points.shape[0] * points.shape[1] - len(valid)),
            "raw_aabb_camera_mm": {
                "min": valid.min(axis=0).tolist(),
                "max": valid.max(axis=0).tolist(),
            },
            "processed_collision_cloud": "requires_original_perception_pipeline",
        },
        "T_robot_base_mecheye_camera_matrix_mm": transform.tolist(),
        "tool_config_local": "config/tool.yaml",
        "tool": tool,
        "derived_tool": {
            "T_robot_ee_tool_matrix_mm": tool_transform.tolist(),
            "tip_axial_extent_tool_mm": [
                -float(np.linalg.norm(tool["bend_to_tip_vector_mm"])),
                0.0,
            ],
            "cut_endpoint_extension_mm": tool["tip_cylinder_diameter_mm"] / 4,
        },
        "fixed_environment": obstacles,
        "workspace_mm": {
            "min": plan["planning"]["parameters"]["workspace_min_mm"],
            "max": plan["planning"]["parameters"]["workspace_max_mm"],
        },
        "global_safe_joint_target_deg": plan["motion_planning"][
            "global_safe_joint_target"
        ]["target_joint_position_deg"],
        "cases": cases,
        "phi_wheel_tag": "cp312-cp312-linux_x86_64",
        "source_manifest_local": "model/source_manifest.json",
    }
    write_json(model_dir / "scene_model.json", model)
    stride = max(1, math.ceil(len(valid) / settings["preview"]["maximum_raw_points"]))
    preview = valid[::stride] @ rotation.T + transform[:3, 3]
    save_preview(preview, cases, obstacles["obstacles"], tool)
    print(
        f"场景整理完成：{model_dir}；真实有效点 {len(valid)}；偏移档数 {len(cases)}；尚未运行可达性分析。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
