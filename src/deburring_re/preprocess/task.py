"""preprocess.task：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from deburring_re.configuration import AnalysisError, Settings
from deburring_re.infrastructure.io import (
    digest,
    file_digest,
    plain,
    read_json,
    save_npz,
    write_json,
)
from deburring_re.contracts import PreparedScene, readonly
from types import MappingProxyType


def prepare_scene(config: Any, settings: Settings, output: Path) -> PreparedScene:
    """同一原感知pipeline一次计算，原工具姿态和切削调整实现不另写。"""
    from ai_trim.io.capture_store import load_camera_frame
    from ai_trim.perception import create_perception_pipeline
    from ai_trim.geometry import ToolPosePlanner, ToolPosePlanningInput
    from ai_trim.planning.base import PathPlanningInput
    from ai_trim.planning.radial_surface_astar_smooth_transfer import (
        _prepare_cut_paths,
        prepare_surface_voxels,
    )
    from ai_trim.planning.trim_planner import _apply_tool_pose_rejections
    from ai_trim.planning.path_planner import translate_cut_pose_paths
    from ai_trim.workflows.artifact_savers import (
        save_perception_cloud_arrays,
        save_perception_manifest,
        save_perception_region_arrays,
        save_perception_overlay,
    )

    frame = load_camera_frame(settings.capture)
    pipeline = create_perception_pipeline(config)
    try:
        perception = pipeline.predict(frame)
    finally:
        pipeline.close()
    folder = output / "perception"
    folder.mkdir(parents=True, exist_ok=True)
    # 首次推理成功即保存真实感知证据；后续姿态/几何失败也不会丢失。
    if not (folder / "perception.json").exists():
        save_perception_cloud_arrays(perception, folder / "cloud.npz")
        save_perception_region_arrays(perception, folder / "regions.npz")
        save_perception_manifest(
            perception,
            folder / "perception.json",
            cloud_arrays_filename="cloud.npz",
            region_arrays_filename="regions.npz",
        )
        save_perception_overlay(frame, perception, folder / "perception_overlay.png")
    required = tuple(region.region_id for region in perception.regions)
    if not required:
        raise AnalysisError("原感知链未生成有效区域；请查看感知失败证据")
    planner = ToolPosePlanner(config.tool_pose_planning.parameters)
    geometry = config.geometry
    poses = planner.generate(
        ToolPosePlanningInput(
            frame,
            perception,
            geometry.t_robot_base_mecheye_camera,
            config.tool.t_robot_ee_tool,
            geometry.camera_frame_id,
            geometry.sample_interval_mm,
            geometry.point_smoothing_window,
            geometry.normal_smoothing_window,
            geometry.normal_orientation,
            config.planning.parameters.target_order_direction,
            config.tool_pose_planning.parameters.enable_boundary_travel_gate,
            config.tool_pose_planning.parameters.enable_cut_side_gate,
        )
    )
    tool_perception = _apply_tool_pose_rejections(perception, poses)
    delta = (
        geometry.t_robot_base_mecheye_camera[:3, :3] @ config.conveyor.translation_mm
    )
    compensated = translate_cut_pose_paths(poses.cut_pose_paths, delta)
    _, cuts = _prepare_cut_paths(
        PathPlanningInput(
            tool_perception,
            compensated,
            poses.cut_side_references_robot_base,
            geometry.t_robot_base_mecheye_camera,
            delta,
            geometry.robot_base_frame_id,
            config.tool.tool_frame_id,
            config.tool.t_robot_ee_tool,
            None,
            None,
            config.tool.axial_extent_z_min_mm,
            config.tool.axial_extent_z_max_mm,
            config.tool.tip_cylinder_diameter_mm,
            planner.constraints.cut_side_orientation,
        ),
        config.planning.parameters,
    )
    cloud = perception.downsampled_cloud
    lengths = {}
    for region in perception.regions:
        indices = cloud.point_index_by_original_flat_index[region.boundary_indices]
        if np.any(indices < 0):
            raise AnalysisError("原始区域边界缺少同源体素映射")
        points = cloud.points_mm[indices]
        lengths[region.region_id] = float(
            np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        )
    identity = {
        key: file_digest(settings.capture / key)
        for key in ("metadata.json", "image.png", "points_mm.npy")
    }
    cut_hashes = {key: digest(path) for key, path in cuts.items()}
    manifest = {
        "schema_version": 1,
        "capture_id": frame.capture_id,
        "source_sha256": identity,
        "detections": plain(perception.detections),
        "required_region_scope": "perception_valid_regions",
        "required_regions": list(required),
        "perception_rejections": [
            {
                "detection_id": r.detection.detection_id,
                "source_region_id": r.source_region_id,
                "stage": r.stage,
                "reason": r.reason,
            }
            for r in perception.rejected
        ],
        "tool_pose_rejections": plain(poses.rejected_regions),
        "cut_path_sha256": cut_hashes,
        "cut_length_mm": lengths,
        "cut_length_basis": "fixed_original_perception_boundary_arc_length_before_tool_extension",
        "baseline_translation_camera_mm": config.conveyor.translation_mm.tolist(),
        "t_world_camera_mm": geometry.t_robot_base_mecheye_camera.tolist(),
        "tool": plain(config.tool),
        "support_plane": plain(perception.support_plane),
    }
    manifest["geometry_identity_sha256"] = digest(
        {k: v for k, v in manifest.items() if k != "detections"}
    )
    folder = output / "perception"
    folder.mkdir(parents=True, exist_ok=True)
    previous = folder / "shared_geometry_manifest.json"
    if (
        previous.exists()
        and read_json(previous)["geometry_identity_sha256"]
        != manifest["geometry_identity_sha256"]
    ):
        raise AnalysisError("恢复运行时实际感知/切削参考变化，拒绝混用旧位置结果")
    write_json(previous, manifest)
    save_npz(folder / "cut_reference_paths.npz", **cuts)
    for array in (frame.image, frame.points_mm, perception.visualization_points_mm):
        if array is not None:
            array.setflags(write=False)
    result = PreparedScene(
        frame,
        perception,
        MappingProxyType({name: readonly(path) for name, path in cuts.items()}),
        required,
        lengths,
        prepare_surface_voxels(
            perception, config.planning.parameters.surface_voxel_size_mm
        ),
        manifest,
        readonly(config.tool.t_robot_ee_tool),
    )
    from deburring_re.preprocess.targets import tcp_to_eef

    arrays, regions = {}, []
    for i, region in enumerate(required):
        if region not in cuts:
            regions.append(
                {"region_id": region, "status": "tool_pose_rejected", "target_count": 0}
            )
            continue
        tcp_key, eef_key = f"tcp_{i:03d}", f"eef_{i:03d}"
        arrays[tcp_key] = cuts[region]
        arrays[eef_key] = tcp_to_eef(cuts[region], result.t_eef_tool_mm)
        regions.append(
            {
                "region_id": region,
                "tcp_array": tcp_key,
                "eef_array": eef_key,
                "target_count": len(cuts[region]),
                "target_id_template": f"{manifest['geometry_identity_sha256']}:{region}:{{local_index}}",
            }
        )
    save_npz(output / "prepared/targets.npz", **arrays)
    write_json(
        output / "prepared/task.json",
        {
            "schema_version": 1,
            "task_id": manifest["geometry_identity_sha256"],
            "required_regions": list(required),
            "regions": regions,
            "targets_file": "targets.npz",
            "targets_sha256": file_digest(output / "prepared/targets.npz"),
            "length_unit": "mm",
            "frame": "world_baseline",
            "eef_frame": "J6",
            "t_eef_tool_mm": result.t_eef_tool_mm,
            "source_geometry": "../perception/shared_geometry_manifest.json",
        },
    )
    return result
