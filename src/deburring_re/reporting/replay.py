"""用保存的实际网格/关节曲线回放MuJoCo；不运行物理步进或设备操作。"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from deburring_re.configuration import AnalysisError, ROOT
from deburring_re.infrastructure.io import read_json, write_json


def numbers(values: Any) -> str:
    """无单位转换的有限数组文本。"""
    return " ".join(f"{float(x):.16g}" for x in np.asarray(values).ravel())


def build_mjcf(
    assets: dict[str, Any],
    base_mm: np.ndarray,
    path: Path,
    workpiece_world_mm: np.ndarray | None = None,
    base_rotation_world: np.ndarray | None = None,
) -> None:
    """从本轮固化几何和原URDF链生成米制MJCF，仅用于查看。"""
    root = ET.Element("mujoco", model="saved_a12_foam_reachability")
    ET.SubElement(
        root, "compiler", angle="radian", autolimits="true", inertiafromgeom="true"
    )
    ET.SubElement(root, "option", gravity="0 0 0")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1600", offheight="1000")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1")
    if workpiece_world_mm is not None:
        for point in workpiece_world_mm:
            ET.SubElement(
                world,
                "geom",
                type="sphere",
                pos=numbers(point * 0.001),
                size=".0015",
                rgba=".8 .72 .58 .65",
                contype="0",
                conaffinity="0",
            )
    for index, item in enumerate(assets["environment_meshes"]):
        name = f"environment_{index}"
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=numbers(np.asarray(item["vertices_mm"]) * 0.001),
            face=" ".join(str(int(x)) for x in np.asarray(item["faces"]).ravel()),
        )
        ET.SubElement(
            world,
            "geom",
            type="mesh",
            mesh=name,
            rgba=".55 .62 .70 .22",
            contype="0",
            conaffinity="0",
        )
    bodies = [
        ET.SubElement(
            world,
            "body",
            name="robot_base",
            pos=numbers(base_mm * 0.001),
            quat=numbers(
                Rotation.from_matrix(
                    np.eye(3) if base_rotation_world is None else base_rotation_world
                ).as_quat()[[3, 0, 1, 2]]
            ),
        )
    ]
    for index, (origin, axis) in enumerate(
        zip(assets["joint_origins_m"], assets["joint_axes"], strict=True)
    ):
        origin = np.asarray(origin)
        q = Rotation.from_matrix(origin[:3, :3]).as_quat()[[3, 0, 1, 2]]
        body = ET.SubElement(
            bodies[-1],
            "body",
            name=f"link_{index+1}",
            pos=numbers(origin[:3, 3]),
            quat=numbers(q),
        )
        ET.SubElement(
            body,
            "joint",
            name=f"joint_{index+1}",
            type="hinge",
            axis=numbers(axis),
            range=numbers(
                [
                    assets["joint_lower_limits_rad"][index],
                    assets["joint_upper_limits_rad"][index],
                ]
            ),
        )
        bodies.append(body)
    for index, item in enumerate(assets["robot_meshes"]):
        name = f"robot_mesh_{index}"
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=numbers(item["vertices_m"]),
            face=" ".join(str(int(x)) for x in np.asarray(item["faces"]).ravel()),
        )
        rgba = ".9 .5 .12 1" if item["name"].startswith("tool") else ".5 .65 .8 1"
        ET.SubElement(
            bodies[item["link_index"]],
            "geom",
            type="mesh",
            mesh=name,
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode", xml_declaration=True)


def replay(
    result_dir: Path,
    base_id: str,
    case_id: str,
    *,
    allow_partial: bool = False,
    export_only: bool = False,
) -> Path:
    """读取实际结果生成模型；交互查看由显式replay命令触发。"""
    row = read_json(
        result_dir / "normal_reachability/queries" / base_id / "result.json"
    )
    if case_id == "baseline":
        outcome = row.get("baseline_result")
    else:
        path = result_dir / "bases" / base_id / "cases" / case_id / "result.json"
        outcome = read_json(path) if path.exists() else None
    if outcome is None:
        raise AnalysisError("该位置/工况没有保存完整规划尝试")
    if outcome.get("trajp_complete_status") != "passed" and not allow_partial:
        raise AnalysisError(
            "该轨迹未通过完整TrajP范围；查看失败轨迹需显式--allow-partial"
        )
    evidence = result_dir / outcome["evidence_path"]
    trajectory = evidence / "joint_trajectory_125hz.npz"
    if not trajectory.exists():
        raise AnalysisError("该尝试没有实际生成关节轨迹，不能伪造回放")
    with np.load(trajectory, allow_pickle=False) as archive:
        q = archive["joint_positions_rad"]
        times = archive["time_from_start_s"]
    replay_root = (
        result_dir
        if result_dir.resolve().is_relative_to(ROOT)
        else ROOT / "Output" / f"replay_{result_dir.name}"
    )
    model_path = replay_root / "replay" / base_id / case_id / "scene.xml"
    shared = read_json(result_dir / "perception/shared_geometry_manifest.json")
    with np.load(result_dir / "perception/cloud.npz", allow_pickle=False) as archive:
        points = archive["visualization_points_mm"]
        points = points[
            np.unique(
                np.linspace(0, len(points) - 1, min(2000, len(points)), dtype=int)
            )
        ]
    camera = np.asarray(shared["t_world_camera_mm"])
    translation = np.asarray(shared["baseline_translation_camera_mm"])
    translation[0] += outcome["offset_camera_x_mm"]
    world_points = (
        points @ camera[:3, :3].T + camera[:3, 3] + camera[:3, :3] @ translation
    )
    build_mjcf(
        read_json(result_dir / "visual_assets.json"),
        np.asarray(row["base_translation_world_mm"]),
        model_path,
        world_points,
        np.asarray(row.get("base_rotation_delta_matrix", np.eye(3))),
    )
    write_json(
        model_path.parent / "provenance.json",
        {
            "source_result": outcome,
            "trajectory_path": str(trajectory),
            "playback": "actual_saved_q_samples_no_interpolation_no_physics_step",
            "scope": "TrajP_only_MoveJ_curve_not_available",
            "processed_workpiece_display_point_count": len(world_points),
        },
    )
    if export_only:
        return model_path
    try:
        import mujoco
        import mujoco.viewer
    except ImportError as exc:
        raise AnalysisError(
            "MuJoCo尚未安装；离线HTML已自带轨迹回放，也可安装本工程replay可选依赖"
        ) from exc
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    start = time.monotonic()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = np.asarray(
            row["base_translation_world_mm"]
        ) * 0.001 + np.array([0, -0.5, 0.4])
        viewer.cam.distance = 3
        while viewer.is_running():
            elapsed = (time.monotonic() - start) % max(float(times[-1]), 0.001)
            index = min(int(np.searchsorted(times, elapsed)), len(q) - 1)
            data.qpos[:] = q[index]
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.016)
    return model_path
