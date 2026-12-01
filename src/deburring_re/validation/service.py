"""validation.service：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import json
import time
import traceback
from typing import Any
import numpy as np
from ai_trim.execution.jaka_a12_runtime.models import (
    JointPosition,
    LifecycleState,
    Pose,
    RobotState,
)
from deburring_re.infrastructure.cache import SessionCache
from deburring_re.configuration import Settings
from deburring_re.search.grid import Point, point_id
from deburring_re.adapters.upstream.geometry_recovery import (
    GeometryRecoveryRunner,
)
from deburring_re.infrastructure.io import (
    digest,
    file_digest,
    plain,
    write_json,
)
from deburring_re.adapters.phi.provider import PhiProvider
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.contracts import PreparedScene
from deburring_re.validation.scene import (
    translated_config,
    translated_obstacles,
    translated_perception,
)
from deburring_re.adapters.upstream.poses import pose_from_matrix_mm
from deburring_re.validation.outcomes import exception_details
from deburring_re.infrastructure.budget import planning_timeout
from deburring_re.infrastructure.tables import write_rows
from deburring_re.validation.artifacts import save_plan


def full_evaluate(
    point: Point,
    offset_mm: int,
    scope: str,
    store: ResultStore,
    prepared: PreparedScene,
    config: Any,
    execution: Any,
    obstacles: Any,
    provider: PhiProvider,
    cache: SessionCache,
    settings: Settings,
) -> dict[str, Any]:
    """运行原几何、合并/退刀恢复、分支图、BLIT*、TOPP-RA及fresh稠密复核。"""
    from ai_trim.planning import TrimPlanner
    from ai_trim.workflows.artifact_core import ArtifactWriter
    from ai_trim.workflows.pipeline_planning import (
        TrimPlanningComputationResult,
        attach_joint_trajectory_with_ik_recovery,
    )
    from ai_trim.performance import (
        PerformanceRecorder,
        activate_performance_recorder,
        deactivate_performance_recorder,
    )
    from deburring_re.adapters.upstream.worker import (
        AnalysisPostPerceptionWorker,
    )

    b = store.grid.world(point)
    case_id = f'camera_x_{"m" if offset_mm<0 else "p"}{abs(offset_mm):03d}'
    directory = store.attempt_dir(
        point, scope, None if scope == "baseline_scene" else case_id
    )
    rotation = store.grid.rotation(point)
    oriented = len(point) == 4
    current_config = translated_config(
        config,
        b,
        offset_mm,
        rotation if oriented else None,
        getattr(store.grid, "planning_workspace_world_bounds", None),
    )
    world_obstacles = obstacles
    if oriented:
        from deburring_re.validation.scene import placement_contacts

        current_config, world_obstacles = placement_contacts(
            current_config,
            obstacles,
            b,
            rotation,
            settings.pose_search.floor_z_world_mm,
        )
    current_obstacles = translated_obstacles(world_obstacles, b, rotation)
    current_perception = translated_perception(
        prepared.perception, b, rotation if oriented else None
    )
    scene_identity = {
        "base_translation_world_mm": b.tolist(),
        "base_rotation_delta_matrix": rotation.tolist(),
        "offset_camera_x_mm": offset_mm,
        "config": plain(current_config),
        "obstacles": plain(current_obstacles),
        "support_plane": plain(current_perception.support_plane),
        "source_geometry_sha256": prepared.manifest["geometry_identity_sha256"],
        "cartesian_geometry_reference": (
            "fixed_scene_world_then_transform_to_candidate_base"
            if oriented
            else "original_robot_base"
        ),
    }
    scene_identity["sha256"] = digest(scene_identity)
    write_json(directory / "scene_identity.json", scene_identity)
    store.stage(point, scope, "geometry", run_state="running")
    cache.owner = point_id(point)
    provider.context = {"query_id": point_id(point), "case_id": case_id, "scope": scope}
    recorder = PerformanceRecorder()
    token = activate_performance_recorder(recorder)
    writer = ArtifactWriter(performance_recorder=recorder)
    worker = None
    planner = None
    computation = None
    stage = "initialize"
    started = time.perf_counter()
    geometry_history = []
    geometry_recovery = None

    def rejection_metadata(perception: Any) -> list[dict[str, Any]]:
        if geometry_recovery is not None:
            return geometry_recovery.rejection_metadata(perception)
        return [
            {
                "source_region_id": r.source_region_id,
                "stage": r.stage,
                "reason": r.reason,
            }
            for r in perception.rejected
        ]

    def save_geometry_revision(value: Any) -> None:
        geometry_history.append(value)
        folder = directory / "geometry_revisions" / f"{len(geometry_history):03d}"
        save_plan(value.plan, folder)
        write_json(
            folder / "region_rejections.json",
            rejection_metadata(value.perception),
        )

    outcome = {
        "schema_version": 1,
        "base_candidate_id": point_id(point),
        "case_id": case_id,
        "offset_camera_x_mm": offset_mm,
        "evaluation_scope": scope,
        "scene_sha256": scene_identity["sha256"],
        "planning_status": "unresolved",
        "trajp_complete_status": "not_evaluated",
        "movej_boundary_status": "not_evaluated",
        "full_cycle_status": "unknown_movej_path",
        "passed_regions": [],
        "required_regions": list(prepared.required_regions),
        "physical_infeasibility_proven": False,
        "trajectory_path": None,
        "failure": None,
        "levels": {f"L{i}": "not_evaluated" for i in range(6)},
    }

    def observe_failure(exc: Any, plan: Any, snapshot: dict[str, Any]) -> None:
        if (
            settings.raw["candidate_audit"]["policy"] == "off"
            or outcome.get("candidate_audit") is not None
        ):
            return
        from deburring_re.adapters.upstream.candidate_audit import (
            audit_transition,
        )

        folder = directory / "candidate_audit/001"
        save_plan(plan, folder / "geometry")
        audit_index = exc.waypoint_index
        diagnostics = exc.diagnostics or {}
        if isinstance(diagnostics.get("global_waypoint_index"), int):
            audit_index = diagnostics["global_waypoint_index"]
        elif diagnostics.get("failed_blocks"):
            actual = diagnostics["failed_blocks"][0].get("global_waypoint_index")
            if isinstance(actual, int):
                audit_index = actual
        outcome["candidate_audit"] = audit_transition(
            worker,
            provider,
            snapshot,
            audit_index,
            current_config,
            folder,
            max_duration_s=settings.raw["candidate_audit"]["max_duration_s"],
            scan_all_edges=settings.raw["candidate_audit"]["policy"]
            == "full_failed_transition",
        )
        outcome["candidate_audit"][
            "source_exception_waypoint_index"
        ] = exc.waypoint_index

    try:
        with planning_timeout(settings.search["full_plan_timeout_s"]):
            worker = AnalysisPostPerceptionWorker(
                writer,
                current_config,
                execution,
                None,
                session_dir=directory,
                ik_provider_factory=provider.factory,
                environment_obstacles=current_obstacles,
                self_collision_query=cache.self_states,
                transform_query=cache.transforms,
                surface_voxels=prepared.surface_voxels,
                geometry_observer=save_geometry_revision,
                failure_observer=observe_failure,
                world_geometry_config=(
                    translated_config(
                        config,
                        np.zeros(3),
                        offset_mm,
                        np.eye(3),
                        store.grid.planning_workspace_world_bounds,
                    )
                    if oriented
                    else None
                ),
                base_translation_world_mm=b,
                base_rotation_world=rotation,
            )
            geometry_recovery = GeometryRecoveryRunner(
                worker.plan_geometry,
                directory / "geometry_recovery",
                failure_transform=worker.geometry_failure_to_base,
            )
            planner = TrimPlanner(
                current_config,
                load_perception=False,
                geometry_runner=geometry_recovery.plan_geometry,
            )
            safe = np.deg2rad(
                config.motion_planning.global_safe_joint_target.target_joint_position_deg
            )
            tcp = provider.model.forward(safe)
            tcp_mm = tcp.copy()
            tcp_mm[:3, 3] *= 1000
            state = RobotState(
                0.0,
                LifecycleState.DISCONNECTED,
                JointPosition(tuple(float(v) for v in safe)),
                pose_from_matrix_mm(
                    tcp_mm, current_config.geometry.robot_base_frame_id
                ),
            )
            stage = "geometry"
            result = planner.plan_from_perception(
                prepared.frame,
                current_perception,
                t_robot_base_controller_tcp_current=tcp_mm,
                t_robot_base_controller_tcp_global_safe=tcp_mm,
            )
            computation = TrimPlanningComputationResult(
                prepared.frame,
                {"source_type": "offline", "capture_dir": str(settings.capture)},
                None,
                result.perception,
                result.conveyor_payload,
                result.plan,
            )
            save_plan(computation.plan, directory)
            geometry_regions = {
                rid
                for segment in computation.plan.segments
                if segment.kind == "cut"
                for rid in segment.source_region_ids
            }
            outcome["levels"]["L0"] = (
                "passed"
                if set(prepared.required_regions) <= geometry_regions
                else "partial"
            )
            write_json(
                directory / "region_rejections.json",
                rejection_metadata(result.perception),
            )
            stage = "continuous_ik_blitstar_toppra_dense"
            store.stage(point, scope, stage)

            def preserve_partial(value: Any) -> None:
                save_plan(value.plan, directory)

            computation = attach_joint_trajectory_with_ik_recovery(
                worker,
                computation,
                planner,
                current_state=state,
                t_controller_tcp_tool=current_config.tool.t_robot_ee_tool,
                controller_tcp_frame_id=execution.controller_tcp_frame_id,
                t_robot_base_controller_tcp_current=tcp_mm,
                t_robot_base_controller_tcp_global_safe=tcp_mm,
                after_fk_failure_artifacts=preserve_partial,
            )
            plan = computation.plan
            save_plan(plan, directory)
            write_json(
                directory / "region_rejections.json",
                rejection_metadata(computation.perception),
            )
            stage = "movej_endpoints"
            # MoveJ仅核验真实关节端点；不据端点推断控制器实际曲线通过。
            boundary = plan.joint_movej_transition_paths_rad or {}
            boundary_q = (
                np.concatenate(list(boundary.values())) if boundary else safe[None]
            )
            policy = worker._collision_policy_or_raise()
            gate = worker._collision_gate
            self_pass = policy.check_self_states(boundary_q, fresh=True)
            env_pass = gate.check_candidates(boundary_q, clearance_mm=0.0)
            write_json(
                directory / "movej_boundary_validation.json",
                {
                    "joint_positions_rad": boundary_q,
                    "self_passed": self_pass,
                    "environment_passed": env_pass,
                    "scope": "endpoints_only_actual_MoveJ_curve_unknown",
                },
            )
            passed_regions = sorted(
                {
                    rid
                    for segment in plan.segments
                    if segment.kind == "cut"
                    for rid in segment.source_region_ids
                }
            )
            missing = sorted(set(prepared.required_regions) - set(passed_regions))
            outcome["levels"].update(
                {f"L{i}": "passed" if not missing else "partial" for i in range(1, 6)}
            )
            outcome["valid_region_coverage"] = len(
                set(passed_regions) & set(prepared.required_regions)
            ) / len(prepared.required_regions)
            outcome["original_cut_length_mm"] = sum(prepared.lengths_mm.values())
            outcome["verified_cut_length_mm"] = sum(
                prepared.lengths_mm.get(r, 0) for r in passed_regions
            )
            outcome["cut_length_coverage"] = (
                outcome["verified_cut_length_mm"] / outcome["original_cut_length_mm"]
                if outcome["original_cut_length_mm"] > 0
                else None
            )
            complete = not missing and bool(self_pass.all() and env_pass.all())
            outcome.update(
                planning_status="passed" if complete else "partial",
                trajp_complete_status="passed" if not missing else "partial",
                movej_boundary_status=(
                    "passed_endpoints_only"
                    if (self_pass & env_pass).all()
                    else "failed"
                ),
                passed_regions=passed_regions,
                missing_required_regions=missing,
                trajectory_path=str(
                    (directory / "joint_trajectory_125hz.npz").relative_to(store.root)
                ),
                planned_subset_trajp_status="passed",
            )
            if not complete:
                outcome["failure"] = {
                    "primary_reason": (
                        "required_regions_rejected"
                        if missing
                        else "movej_endpoint_collision"
                    ),
                    "message": (
                        "原规划链仅完成部分必需区域"
                        if missing
                        else "首尾MoveJ端点未通过静态碰撞"
                    ),
                    "stage": "required_region_coverage" if missing else stage,
                    "missing_required_regions": missing,
                    "rejected_required_regions": [
                        r
                        for r in rejection_metadata(computation.perception)
                        if r["source_region_id"] in set(missing)
                    ],
                    "physical_infeasibility_proven": False,
                }
    except Exception as exc:
        outcome["failure"] = exception_details(exc, stage)
        outcome["planning_status"] = outcome["failure"]["planning_status"]
        (directory / "exception.log").write_text(
            "".join(traceback.format_exception(exc)), encoding="utf-8"
        )
        if geometry_history:
            save_plan(geometry_history[-1].plan, directory)
        elif computation is not None:
            save_plan(computation.plan, directory)
        if outcome["failure"]["primary_reason"] == "phi_service_error":
            outcome["fatal_service_error"] = True
    except BaseException as exc:
        outcome["failure"] = exception_details(exc, stage)
        outcome["planning_status"] = "unresolved"
        outcome["failure"]["primary_reason"] = "planning_interrupted"
        outcome["interrupted"] = True
        raise
    finally:
        outcome["wall_s"] = time.perf_counter() - started
        if geometry_recovery is not None:
            outcome["geometry_recovery"] = geometry_recovery.snapshot()
            write_json(
                directory / "geometry_recovery/summary.json",
                outcome["geometry_recovery"],
            )
        outcome["stage_timings_s"] = {}
        for record in recorder.snapshot():
            outcome["stage_timings_s"][record.stage] = (
                outcome["stage_timings_s"].get(record.stage, 0.0)
                + record.elapsed_ms / 1000
            )
        if worker is not None:
            targets = worker.planning_target_snapshot()
            target_snapshot_id = digest(targets)
            write_json(directory / "flattened_targets.json", targets)
            point_rows = []
            for index, target in enumerate(targets["targets"]):
                sources = [
                    segment
                    for segment in targets["flattened_segments"]
                    if segment["start_target_index"]
                    <= index
                    <= segment["end_target_index"]
                ]
                point_rows.append(
                    {
                        "target_id": f"{directory.relative_to(store.root)}:{target_snapshot_id}:{index}",
                        "attempt_id": str(directory.relative_to(store.root)),
                        "target_snapshot_id": target_snapshot_id,
                        "geometry_revision": len(geometry_history),
                        "target_bindings": [
                            {
                                "segment_id": s["segment_id"],
                                "local_index": index - s["start_target_index"],
                                "source_region_ids": s["source_region_ids"],
                            }
                            for s in sources
                        ],
                        "flattened_target_index": index,
                        "target_position_mm": target["position_mm"],
                        "target_orientation_xyzw": target["orientation_xyzw"],
                        "source_segments": [s["segment_id"] for s in sources],
                        "source_region_ids": list(
                            dict.fromkeys(
                                r for s in sources for r in s["source_region_ids"]
                            )
                        ),
                        "phi_query_metadata": provider.describe_target(Pose(**target)),
                        "planned_subset_trajp_status": outcome.get(
                            "planned_subset_trajp_status", "not_evaluated"
                        ),
                    }
                )
            write_rows(directory / "point_status.csv", point_rows)
            failure = outcome.get("failure")
            if failure is not None:
                index = failure.get("waypoint_index")
                if isinstance(index, int) and 0 <= index < len(targets["targets"]):
                    failure["failed_robot_ee_target"] = targets["targets"][index]
            upstream = []
            for path in sorted(directory.glob("collision_gate_attempt_*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("ik_failure") is not None:
                    item = payload["ik_failure"]
                    upstream.append(
                        {
                            "evidence_file": path.name,
                            **{
                                key: item.get(key)
                                for key in (
                                    "segment_id",
                                    "source_region_ids",
                                    "waypoint_index",
                                    "stage",
                                    "reason",
                                )
                            },
                        }
                    )
            if failure is not None and upstream:
                failure["first_blocking_failure"] = upstream[0]
                failure["upstream_failure_evidence"] = [
                    item["evidence_file"] for item in upstream
                ]
                if failure.get("primary_reason") == "required_regions_rejected":
                    failure["stage"] = upstream[0]["stage"]
                first_targets = (
                    directory / "candidate_audit/001/flattened_targets_at_failure.json"
                )
                if first_targets.exists() and outcome.get("candidate_audit"):
                    actual = json.loads(first_targets.read_text(encoding="utf-8"))
                    index = outcome["candidate_audit"]["target_indices"][-1]
                    if 0 <= index < len(actual["targets"]):
                        failure["failed_robot_ee_target"] = actual["targets"][index]
                        failure["failed_target_index"] = index
                        failure["failed_target_source"] = (
                            "candidate_audit/001/flattened_targets_at_failure.json"
                        )
            write_json(
                directory / "candidate_audit.json",
                outcome.get(
                    "candidate_audit",
                    {
                        "status": "not_requested_or_no_unreachable_exception",
                        "policy": settings.raw["candidate_audit"]["policy"],
                    },
                ),
            )
            write_json(
                directory / "final_validation.json",
                {
                    "planned_subset_trajp_status": outcome.get(
                        "planned_subset_trajp_status", "not_evaluated"
                    ),
                    "required_region_trajp_status": outcome["trajp_complete_status"],
                    "movej_boundary_status": outcome["movej_boundary_status"],
                    "full_cycle_status": outcome["full_cycle_status"],
                    "control_period_s": config.motion_planning.control_period_s,
                    "validated_trajectory_identity": worker._validated_trajectory_identity,
                    "collision_policy": "original_full_or_body_plus_remaining_tool_by_phase_fresh_queries",
                    "full_cycle_claim": False,
                },
            )
        if outcome["failure"] is not None:
            write_json(directory / "failure.json", outcome["failure"])
        from deburring_re.adapters.upstream.failures import outcome_reasons

        outcome.update(outcome_reasons(outcome))
        outcome["attempt_id"] = str(directory.relative_to(store.root))
        outcome["evidence_path"] = str(directory.relative_to(store.root))
        outcome["artifact_sha256"] = {
            path.name: file_digest(path)
            for path in directory.iterdir()
            if path.is_file() and path.name != "result.json"
        }
        write_json(directory / "result.json", outcome)
        if scope == "real_scene":
            write_json(
                store.root
                / "bases"
                / point_id(point)
                / "cases"
                / case_id
                / "result.json",
                outcome,
            )
        writer.shutdown()
        if planner is not None:
            planner.close()
        if worker is not None:
            worker.close()
        deactivate_performance_recorder(token)
        store.save(
            point,
            run_state="interrupted" if outcome.get("interrupted") else "completed",
        )
    return outcome
