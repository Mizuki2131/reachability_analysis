"""refinement.relative：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import time
from typing import Any, TYPE_CHECKING
import numpy as np
from deburring_re.infrastructure.cache import SessionCache
from deburring_re.search.grid import Point, point_id
from deburring_re.infrastructure.io import plain, save_npz, write_json

if TYPE_CHECKING:
    from deburring_re.adapters.phi.provider import PhiProvider
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.contracts import PreparedScene

from deburring_re.preprocess.targets import eef_target, tcp_to_eef
from deburring_re.refinement.poses import PoseRefiner
from deburring_re.validation.outcomes import exception_details
from deburring_re.infrastructure.tables import write_rows


def relative_evaluate(
    point: Point,
    store: ResultStore,
    prepared: PreparedScene,
    config: Any,
    urdf_text: str,
    provider: PhiProvider,
    cache: SessionCache,
    *,
    refiner: PoseRefiner | None = None,
) -> dict[str, Any]:
    """全切削目标的精确Phi/FK/限位/自碰撞筛选；环境及连续链另验。"""
    started = time.perf_counter()
    b = store.grid.world(point)
    directory = store.attempt_dir(point, "relative_exact")
    store.stage(point, "relative_exact", "phi_point_screen", run_state="running")
    cache.owner = point_id(point)
    if refiner is None:
        # 兼容旧 API；应用层装配时创建一次并共享给全部相对位置。
        from deburring_re.application.refinement import create_pose_refiner

        refiner = create_pose_refiner(config, urdf_text, provider, cache)
    region_status = {}
    rows = []
    all_nodes = []
    node_passed = []
    node_offsets = [0]
    try:
        for region_id in prepared.required_regions:
            if region_id not in prepared.cut_paths:
                region_status[region_id] = {
                    "status": "failed",
                    "reason": "tool_pose_rejected",
                    "evaluated_level": "L0",
                }
                continue
            path = prepared.cut_paths[region_id]
            matrices = tcp_to_eef(
                path, prepared.t_eef_tool_mm, b, store.grid.rotation(point)
            )
            status = "passed"
            first_failure = None
            for index, matrix in enumerate(matrices):
                provider.context = {
                    "query_id": point_id(point),
                    "scope": "relative_exact",
                    "region_id": region_id,
                    "waypoint_index": index,
                }
                checked = refiner.check(
                    eef_target(matrix, config.geometry.robot_base_frame_id)
                )
                q = checked.joints_rad
                root_metadata = checked.root_metadata
                passed = checked.status == "passed"
                reason = checked.reason
                all_nodes.extend(q)
                node_passed.extend(checked.self_passed)
                node_offsets.append(len(all_nodes))
                row = {
                    "region_id": region_id,
                    "waypoint_index": index,
                    "phase": "cut",
                    "status": "passed" if passed else "unresolved",
                    "reason": reason,
                    "target_xyz_mm": matrix[:3, 3].tolist(),
                    "phi_project_fk_root_count": checked.root_count,
                    "phi_raw_count": (
                        None if root_metadata is None else root_metadata["raw_count"]
                    ),
                    "phi_nominal_independent_root_count": (
                        None
                        if root_metadata is None
                        else root_metadata["nominal_independent_root_count"]
                    ),
                    "all_legal_periodic_node_count": checked.legal_periodic_node_count,
                    "tested_periodic_candidate_count": len(q),
                    "self_passed_count": (int(checked.self_passed.sum())),
                    "self_unresolved_pair_count": (checked.unresolved_pair_count),
                    "collision_pairs": (plain(checked.collision_pairs)),
                    "pose_query_id": checked.pose_query_id,
                    "check_identity": checked.check_identity,
                    "reuse_source": checked.reuse_source,
                    "target_orientation_xyzw": list(checked.target.orientation_xyzw),
                    "node_offset_start": node_offsets[-2],
                    "node_offset_end": node_offsets[-1],
                }
                rows.append(row)
                if not passed:
                    status = "unresolved"
                    first_failure = row
                    # 本区域已不能由当前候选集完成筛选，其余点明确记录为未评估。
                    for rest in range(index + 1, len(matrices)):
                        rows.append(
                            {
                                "region_id": region_id,
                                "waypoint_index": rest,
                                "phase": "cut",
                                "status": "not_evaluated",
                                "reason": "earlier_waypoint_unresolved",
                                "target_xyz_mm": matrices[rest, :3, 3].tolist(),
                            }
                        )
                    break
            region_status[region_id] = {
                "status": status,
                "reason": None if first_failure is None else first_failure["reason"],
                "first_failure": first_failure,
                "evaluated_level": "L1_kinematic_self_only",
            }
        passed_regions = [
            r for r, s in region_status.items() if s["status"] == "passed"
        ]
        all_passed = len(passed_regions) == len(prepared.required_regions)
        status = (
            "passed" if all_passed else "partial" if passed_regions else "unresolved"
        )
        first = next(
            (
                s.get("first_failure")
                for s in region_status.values()
                if s["status"] != "passed" and s.get("first_failure")
            ),
            None,
        )
        outcome = {
            "status": status,
            "region_status": region_status,
            "passed_regions": passed_regions,
            "region_coverage": len(passed_regions) / len(prepared.required_regions),
            "cut_length_coverage": (
                sum(prepared.lengths_mm[r] for r in passed_regions)
                / sum(prepared.lengths_mm.values())
                if sum(prepared.lengths_mm.values()) > 0
                else None
            ),
            "primary_reason": (
                None
                if all_passed
                else first["reason"] if first else "tool_pose_rejected"
            ),
            "evidence_scope": "all_cut_targets_phi_project_fk_one_legal_period_per_root_self_only",
            "continuous_path_status": "not_evaluated",
            "environment_status": "not_evaluated",
            "physical_infeasibility_proven": False,
            "wall_s": time.perf_counter() - started,
        }
        write_rows(directory / "point_status.csv", rows)
        save_npz(
            directory / "phi_layer_nodes.npz",
            joints_rad=np.asarray(all_nodes).reshape((-1, 6)),
            self_passed=np.asarray(node_passed, dtype=bool),
            offsets=np.asarray(node_offsets, dtype=np.int64),
        )
        write_json(directory / "result.json", outcome)
        if not all_passed:
            write_json(
                directory / "failure.json",
                {
                    "stage": "relative_point_screen",
                    "primary_reason": outcome["primary_reason"],
                    "first_failure": first,
                    "region_status": region_status,
                    "physical_infeasibility_proven": False,
                },
            )
        row = store.records[point]
        row["levels"]["L0"] = "partial"
        row["relative_sublevel_status"] = "phi_project_fk_limits_self_only"
        # L1还包含真实环境；相对筛选不伪造其完整通过，单独记录子层结果。
        row["region_status"] = region_status
        row["timing_s"]["relative_exact"] = outcome["wall_s"]
        row["evidence"]["relative_exact"] = str(directory.relative_to(store.root))
        store.save(
            point,
            run_state="completed",
            relative_status=status,
            relative_coverage=outcome["region_coverage"],
            primary_reason=outcome["primary_reason"],
        )
        return outcome
    except BaseException as exc:
        failure = exception_details(exc, "relative_point_screen")
        write_json(directory / "failure.json", failure)
        write_rows(directory / "point_status.csv", rows)
        store.save(
            point,
            run_state=(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "completed"
            ),
            relative_status=(
                "unresolved" if isinstance(exc, KeyboardInterrupt) else "error"
            ),
            failure=failure,
            primary_reason=failure["primary_reason"],
        )
        raise
