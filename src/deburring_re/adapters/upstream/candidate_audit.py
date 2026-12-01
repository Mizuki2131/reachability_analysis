"""在真实失败上下文中审计全部Phi根/合法周期及首个断点邻边。"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ai_trim.execution.jaka_a12_runtime.models import Pose

from deburring_re.infrastructure.io import save_npz, write_json
from deburring_re.adapters.kinematics import pose_matrix
from deburring_re.adapters.phi.provider import PhiProvider


class CandidateAuditTimeout(Exception):
    """诊断自身时间限额，保持原规划失败原因。"""


def audit_transition(
    worker: Any,
    provider: PhiProvider,
    snapshot: dict[str, Any],
    index: int,
    config: Any,
    folder: Path,
    *,
    max_duration_s: float | None,
    scan_all_edges: bool,
) -> dict[str, Any]:
    """原相位/环境内枚举所有返回根，不设置候选数/束宽截断。

    只审计失败索引前后一条实际目标边；已发现见证或时间不足时明确标记
    未穷尽的边。自由核心不以直线关节边代替原BLIT*。该有限诊断不证明
    整个连续空间不可达，也不能替代最终曲线复核。
    """
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    deadline = float("inf") if max_duration_s is None else started + max_duration_s
    result = {
        "schema_version": 1,
        "scope": "first_failed_actual_target_transition",
        "target_indices": [index - 1, index],
        "candidate_count_truncation": None,
        "beam_width_truncation": None,
        "edge_scan_complete": False,
        "physical_infeasibility_proven": False,
        "status": "unresolved",
        "node_counts": [],
        "tested_edge_count": 0,
        "passed_edge_count": 0,
    }
    write_json(folder / "flattened_targets_at_failure.json", snapshot)
    targets = tuple(Pose(**row) for row in snapshot["targets"])
    if not 0 < index < len(targets):
        result.update(
            status="unavailable_target_index", wall_s=time.perf_counter() - started
        )
        write_json(folder / "candidate_audit.json", result)
        return result
    policy = worker._collision_policy_or_raise()
    nodes = []
    masks = []
    pairs = []
    edge_passed = []

    def check_deadline() -> None:
        if time.perf_counter() >= deadline:
            raise CandidateAuditTimeout

    def check_states(q: np.ndarray, matrices: np.ndarray) -> np.ndarray:
        passed = []
        for offset in range(0, len(q), 64):
            check_deadline()
            values = q[offset : offset + 64]
            refs = matrices if matrices.ndim == 2 else matrices[offset : offset + 64]
            passed.extend(
                policy.check_candidates(
                    values,
                    refs,
                    lambda a: worker._query_collision("collision_candidate_audit", a),
                    lambda a: worker._query_body_non_tip_tool_collision(
                        "collision_candidate_audit_body", a
                    ),
                )
            )
        return np.asarray(passed, dtype=bool)

    try:
        for target_index in (index - 1, index):
            check_deadline()
            target = targets[target_index]
            roots = provider.roots(target)
            q = np.asarray(provider.lift(roots), dtype=float).reshape((-1, 6))
            nodes.append(q)
            result["node_counts"].append(
                {
                    "target_index": target_index,
                    "independent_project_fk_roots": len(roots),
                    "all_legal_periodic_nodes": len(q),
                }
            )
            masks.append(
                check_states(q, pose_matrix(target))
                if len(q)
                else np.zeros(0, dtype=bool)
            )
        core_ranges = policy.core_waypoint_ranges(targets)
        if any(start < index <= end for start, end in core_ranges):
            result["status"] = "free_core_requires_original_blitstar"
        else:
            source, target = nodes
            first = pose_matrix(targets[index - 1])
            last = pose_matrix(targets[index])
            rotations = Slerp(
                [0, 1], Rotation.from_matrix(np.stack((first[:3, :3], last[:3, :3])))
            )
            max_jump = (
                config.motion_planning.ik_path_selection.max_waypoint_joint_step_rad
            )
            step = config.motion_planning.joint_blitstar.max_edge_joint_step_rad
            complete = True
            found = False
            for i in np.flatnonzero(masks[0]):
                check_deadline()
                eligible = np.flatnonzero(
                    masks[1]
                    & np.all(np.abs(target - source[i]) <= max_jump + 1e-12, axis=1)
                )
                for j in eligible:
                    check_deadline()
                    count = max(
                        2,
                        int(np.ceil(np.max(np.abs(target[j] - source[i])) / step)) + 1,
                    )
                    alpha = np.linspace(0, 1, count)
                    q = source[i] + alpha[:, None] * (target[j] - source[i])
                    refs = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
                    refs[:, :3, 3] = first[:3, 3] + alpha[:, None] * (
                        last[:3, 3] - first[:3, 3]
                    )
                    refs[:, :3, :3] = rotations(alpha).as_matrix()
                    passed = bool(check_states(q, refs).all())
                    pairs.append((int(i), int(j)))
                    edge_passed.append(passed)
                    if passed:
                        found = True
                        if not scan_all_edges:
                            complete = False
                            break
                if found and not scan_all_edges:
                    break
            result.update(
                status=(
                    "witness_found" if found else "completed_no_sampled_edge_witness"
                ),
                edge_scan_complete=complete,
            )
    except CandidateAuditTimeout:
        result["status"] = "budget_unresolved"
    finally:
        arrays = {}
        for i, q in enumerate(nodes):
            arrays[f"layer_{i}_q_rad"] = q
            if i < len(masks):
                arrays[f"layer_{i}_passed"] = masks[i]
        arrays["tested_edge_pairs"] = np.asarray(pairs, dtype=np.int64).reshape((-1, 2))
        arrays["tested_edge_passed"] = np.asarray(edge_passed, dtype=bool)
        save_npz(folder / "candidate_graph.npz", **arrays)
        result.update(
            tested_edge_count=len(pairs),
            passed_edge_count=int(sum(edge_passed)),
            wall_s=time.perf_counter() - started,
            max_duration_s=max_duration_s,
        )
        write_json(folder / "candidate_audit.json", result)
    return result
