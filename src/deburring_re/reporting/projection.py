"""reporting.projection：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from pathlib import Path
from deburring_re.contracts import ReportProjection
from typing import Any
import numpy as np
from deburring_re.infrastructure.io import read_json


def _case_details(
    root: Path, evidence: Path, b: np.ndarray, rotation: np.ndarray | None = None
) -> dict[str, Any]:
    """加载实际已保存目标/轨迹，显示抽样不改变原始文件。"""
    data = {
        "paths": [],
        "joints_rad": [],
        "times_s": [],
        "joint_source": None,
        "evidence_path": str(evidence.relative_to(root)),
        "failure": None,
        "region_rejections": [],
    }
    if (evidence / "result.json").exists():
        data["result"] = read_json(evidence / "result.json")
    if (evidence / "failure.json").exists():
        data["failure"] = read_json(evidence / "failure.json")
    if (evidence / "region_rejections.json").exists():
        data["region_rejections"] = read_json(evidence / "region_rejections.json")
    if (evidence / "geometry_plan.json").exists() and (
        evidence / "plan_poses.npz"
    ).exists():
        meta = read_json(evidence / "geometry_plan.json")
        with np.load(evidence / "plan_poses.npz", allow_pickle=False) as archive:
            for segment in meta["segments"]:
                local = archive[segment["array_key"]][:, :3, 3]
                points = local @ (np.eye(3) if rotation is None else rotation).T + b
                ranges = [
                    (
                        (
                            "cut"
                            if segment["kind"] == "cut"
                            else (
                                "movej_reference"
                                if segment["execution_mode"] == "move_j"
                                else "contact_transition"
                            )
                        ),
                        0,
                        len(points) - 1,
                    )
                ]
                if segment.get("free_motion_range") is not None:
                    first, last = segment["free_motion_range"]
                    ranges = [
                        ("exit", 0, first),
                        ("free_core", first, last),
                        ("entry", last, len(points) - 1),
                    ]
                for phase, first, last in ranges:
                    if last > first:
                        data["paths"].append(
                            {
                                **segment,
                                "phase": phase,
                                "xyz_world_mm": np.round(
                                    points[first : last + 1], 4
                                ).tolist(),
                            }
                        )
    trajectory = evidence / "joint_trajectory_125hz.npz"
    if trajectory.exists():
        with np.load(trajectory, allow_pickle=False) as archive:
            q = archive["joint_positions_rad"]
            times = archive["time_from_start_s"]
            indices = np.unique(np.linspace(0, len(q) - 1, min(800, len(q)), dtype=int))
            data.update(
                joints_rad=q[indices].tolist(),
                times_s=times[indices].tolist(),
                joint_source=(
                    "final_validated_trajectory"
                    if data.get("result", {}).get("trajp_complete_status") == "passed"
                    else "partial_or_failed_trajectory"
                ),
                actual_sample_count=len(q),
                display_sample_count=len(indices),
                trajectory_file=str(trajectory.relative_to(root)),
            )
    elif (evidence / "phi_layer_nodes.npz").exists():
        with np.load(evidence / "phi_layer_nodes.npz", allow_pickle=False) as archive:
            q = archive["joints_rad"]
            passed = (
                archive["self_passed"]
                if "self_passed" in archive
                else np.zeros(len(q), dtype=bool)
            )
            indices = np.flatnonzero(passed)[:1]
            if len(indices):
                data.update(
                    joints_rad=q[indices].tolist(),
                    times_s=[0.0],
                    joint_source="relative_candidate_self_checked_only",
                )
    return data


def viewer_data(root: Path) -> dict[str, Any]:
    """只读取当前结果目录，关联全部位置、七档来源和失败证据。"""
    rows = [
        read_json(path)
        for path in sorted(root.glob("normal_reachability/queries/*/result.json"))
    ]
    windows = (
        read_json(root / "seven_offset_selection/windows.json")
        if (root / "seven_offset_selection/windows.json").exists()
        else []
    )
    details = {}
    attempts = []
    seen = set()
    offsets = []
    region_matrix = []
    shared = (
        read_json(root / "perception/shared_geometry_manifest.json")
        if (root / "perception/shared_geometry_manifest.json").exists()
        else {}
    )
    for row in rows:
        key = row["query_id"]
        b = np.asarray(row["base_translation_world_mm"])
        rotation = np.asarray(row.get("base_rotation_delta_matrix", np.eye(3)))
        cases = {}
        if row.get("baseline_result") is not None:
            item = row["baseline_result"]
            cases["baseline"] = _case_details(
                root, root / item["evidence_path"], b, rotation
            )
            cases["baseline"]["result"] = item
        if row.get("evidence", {}).get("relative_exact"):
            cases["relative"] = _case_details(
                root, root / row["evidence"]["relative_exact"], b, rotation
            )
        for name, case in list(cases.items()):
            audit = root / case["evidence_path"] / "candidate_audit/001"
            if (audit / "geometry/geometry_plan.json").exists():
                diagnostic = _case_details(root, audit / "geometry", b, rotation)
                diagnostic["failure"] = case.get("failure")
                diagnostic["region_rejections"] = case.get("region_rejections", [])
                diagnostic["region_context"] = {
                    key: value
                    for key, value in case.get("result", {}).items()
                    if key
                    in (
                        "evaluation_scope",
                        "required_regions",
                        "passed_regions",
                        "missing_required_regions",
                        "region_status",
                    )
                }
                diagnostic["result"] = {
                    "evaluation_scope": "candidate_audit",
                    "offset_camera_x_mm": case.get("result", {}).get(
                        "offset_camera_x_mm", 0
                    ),
                    "audit": (
                        read_json(audit / "candidate_audit.json")
                        if (audit / "candidate_audit.json").exists()
                        else None
                    ),
                }
                cases[name + "_failed_transition"] = diagnostic
        base = root / "bases" / key / "result.json"
        if base.exists():
            actual = read_json(base)
            row["seven_real_scene_status"] = actual["real_scene_status"]
            for case_id, item in actual["cases"].items():
                cases[case_id] = _case_details(
                    root, root / item["evidence_path"], b, rotation
                )
                offsets.append({"base_candidate_id": key, **item})
                for region in shared.get("required_regions", []):
                    region_matrix.append(
                        {
                            "base_candidate_id": key,
                            "case_id": case_id,
                            "source_region_id": region,
                            "status": (
                                "passed"
                                if region in item["passed_regions"]
                                else "not_verified"
                            ),
                            "case_status": item["planning_status"],
                        }
                    )
        for case in cases.values():
            result = case.get("result", {})
            evidence = case["evidence_path"]
            if evidence not in seen and result.get("evaluation_scope") in (
                "baseline_scene",
                "real_scene",
            ):
                attempts.append(result)
                seen.add(evidence)
        details[key] = cases
    cloud = []
    if shared and (root / "perception/cloud.npz").exists():
        with np.load(root / "perception/cloud.npz", allow_pickle=False) as archive:
            points = archive["visualization_points_mm"]
            indices = np.unique(
                np.linspace(0, len(points) - 1, min(12000, len(points)), dtype=int)
            )
            t = np.asarray(shared["t_world_camera_mm"])
            delta = t[:3, :3] @ np.asarray(shared["baseline_translation_camera_mm"])
            cloud = np.round(
                points[indices] @ t[:3, :3].T + t[:3, 3] + delta, 3
            ).tolist()
    shared_paths = []
    if (root / "perception/cut_reference_paths.npz").exists():
        with np.load(
            root / "perception/cut_reference_paths.npz", allow_pickle=False
        ) as archive:
            shared_paths = [
                {
                    "source_region_id": name,
                    "kind": "cut",
                    "execution_mode": "reference_only",
                    "xyz_world_mm": archive[name][:, :3, 3].tolist(),
                }
                for name in archive.files
            ]
    failures = [
        {
            "base_candidate_id": row["base_candidate_id"],
            "case_id": row["case_id"],
            "scope": row["evaluation_scope"],
            "planning_status": row["planning_status"],
            "primary_reason": row["failure"]["primary_reason"],
            "stage": row["failure"].get("stage"),
            "evidence_path": row["evidence_path"],
        }
        for row in attempts
        if row.get("failure")
    ]
    summary = (
        read_json(root / "summary.json")
        if (root / "summary.json").exists()
        else {
            "analysis_state": "partial_or_interrupted",
            "final_query_count": len(rows),
        }
    )
    return {
        "schema_version": 1,
        "analysis_id": root.name,
        "summary": summary,
        "origin_reference": (
            read_json(root / "origin_reference.json")
            if (root / "origin_reference.json").exists()
            else None
        ),
        "manifest": (
            read_json(root / "manifest.json")
            if (root / "manifest.json").exists()
            else {}
        ),
        "rows": rows,
        "windows": windows,
        "details": details,
        "cloud_world_mm": cloud,
        "shared_paths": shared_paths,
        "shared_geometry": shared,
        "assets": (
            read_json(root / "visual_assets.json")
            if (root / "visual_assets.json").exists()
            else {}
        ),
        "attempts": attempts,
        "failure_summary": failures,
        "region_matrix": region_matrix,
        "offsets": offsets,
    }


def project_report(root: Path) -> ReportProjection:
    """仅加载已提交文件，不修复台账、不计算新判定、不写文件。"""
    return ReportProjection(str(root.resolve()), viewer_data(root))
