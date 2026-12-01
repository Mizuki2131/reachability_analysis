"""validation.outcomes：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from typing import Any
from deburring_re.infrastructure.io import plain
from deburring_re.contracts import IKServiceError as PhiServiceError


def exception_details(exc: BaseException, stage: str) -> dict[str, Any]:
    """保存真实异常链与原规划诊断，不把搜索失败称为不可达证明。"""
    chain = []
    seen = set()
    current = exc
    details = {}
    status = "failed"
    code = "path_planning_failed"
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__
        chain.append(
            {"type": f"{type(current).__module__}.{name}", "message": str(current)}
        )
        for key in (
            "segment_id",
            "source_region_ids",
            "waypoint_index",
            "rejection_stage",
            "reason",
            "diagnostics",
        ):
            if hasattr(current, key):
                details[key] = plain(getattr(current, key))
        if isinstance(current, PhiServiceError):
            status = "error"
            code = "phi_service_error"
        elif isinstance(current, TimeoutError) and status != "error":
            status = "unresolved"
            code = "planning_budget_exhausted"
        elif name == "DenseFkTrackingError":
            code = "dense_fk_failed"
        elif name == "GeometryRecoveryExhausted":
            code = "geometry_recovery_no_cut_paths"
        elif name == "UnreachablePathError" and code == "path_planning_failed":
            code = (
                "dense_collision_failed"
                if getattr(current, "rejection_stage", None) == "collision"
                else "ik_or_connectivity_failed"
            )
        elif name in ("CollisionQueryError", "SelfCollisionError", "ModelAssetError"):
            status = "error"
            code = "asset_or_collision_backend_error"
        current = current.__cause__ or current.__context__
    return {
        "primary_reason": code,
        "message": str(exc),
        "stage": stage,
        "planning_status": status,
        "physical_infeasibility_proven": False,
        "evidence_scope": "actual_algorithm_and_budget",
        "exception_chain": chain,
        **details,
    }
