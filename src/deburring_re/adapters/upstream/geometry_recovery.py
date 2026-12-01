"""分析专用几何恢复：从原异常上下文定位来源，逐区域剔除后调用原几何链。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
import traceback
from typing import Any

import numpy as np
from loguru import logger

from ai_trim.contracts import CameraFrame, PerceptionResult, RejectedDetection
from ai_trim.planning import (
    IkPathRejection,
    TrimPlannerDiagnostics,
    TrimPlannerError,
    TrimPlannerResult,
)
from ai_trim.planning.base import PathPlanningError, PathPlanningInput

from deburring_re.infrastructure.io import write_json

_PATH_MODULE = "ai_trim.planning.radial_surface_astar_smooth_transfer"
_TRANSFER_MODULE = "ai_trim.planning.radial_surface_transfers"
_CRUISE_MODULE = "ai_trim.planning.radial_surface_cruise"


class GeometryRecoveryExhausted(TrimPlannerError):
    """本次几何恢复已逐次剔除到没有剩余切削区域。"""


@dataclass(frozen=True)
class GeometryFailure:
    """从真实几何异常调用帧提取的有限恢复上下文，不持有异常或调用帧。"""

    perception: PerceptionResult
    """已应用原IK/工具姿态拒绝的本轮真实区域集。"""
    region_id: str
    """本次只移除的一个原始来源区域。"""
    kind: str
    """端点越界或区域间径向调平耗尽。"""
    phase: str
    """进刀、出刀或段间连接。"""
    selection: str
    """从实际端点归属或确定的连接目标选择来源。"""
    group_region_ids: tuple[str, ...]
    """所选端点所属的实际切削合并组，仅移除其中对应来源。"""
    endpoint_mm: list[float] | None
    """工作空间拒绝时的真实曲线端点，非端点错误为None。"""
    reason: str
    """原几何异常文本。"""


def locate_geometry_failure(exc: TrimPlannerError) -> GeometryFailure | None:
    """仅匹配两类已知几何错误，并从原调用帧读取真实切削组和输入。

    参数
    ----
    exc
        原计划器包装的几何异常，须保留真实traceback。
    返回
    ----
    GeometryFailure | None
        可以明确归属的失败；源码上下文不匹配时不尝试删除区域。
    """
    frames: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[PathPlanningError] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, PathPlanningError):
            errors.append(current)
            tb = current.__traceback__
            while tb is not None:
                key = (
                    tb.tb_frame.f_globals.get("__name__", ""),
                    tb.tb_frame.f_code.co_name,
                )
                if key[0] in (_PATH_MODULE, _TRANSFER_MODULE, _CRUISE_MODULE):
                    frames.setdefault(key, dict(tb.tb_frame.f_locals))
                tb = tb.tb_next
        # 只读本次显式异常因果链，避免拾取正在处理的旧IK拒绝上下文。
        current = current.__cause__
    fallback = next(
        (error for error in errors if "空驶连接自动径向调平失败；" in str(error)), None
    )
    endpoint_error = any(
        str(error) == "进出刀曲线端点的末端或工具轴向端点超出工作空间"
        for error in errors
    )
    if fallback is None and not endpoint_error:
        return None
    bounded = frames.get((_CRUISE_MODULE, "_bounded_transition_handle"), {})
    endpoint = bounded.get("origin_mm") if endpoint_error else None
    endpoint_mm = (
        None if endpoint is None else np.asarray(endpoint, dtype=float).tolist()
    )
    transfer = frames.get((_TRANSFER_MODULE, "_build_transfer_result"))
    if fallback is not None:
        if (
            transfer is None
            or (_CRUISE_MODULE, "_connect_cut_endpoints_with_fallback") not in frames
        ):
            return None
        connect = frames.get((_CRUISE_MODULE, "_connect_cut_endpoints"), {})
        # 原连接先构造exit_curve，成功后才构造entry_curve。
        exit_failed = endpoint_error and bool(connect) and "exit_curve" not in connect
        group = transfer.get("start_group" if exit_failed else "end_group")
        group_ids = getattr(group, "region_ids", ())
        if not isinstance(group_ids, tuple) or not group_ids:
            return None
        region_id = group_ids[-1] if exit_failed else group_ids[0]
        planning_input = transfer.get("planning_input")
        phase = (
            "transfer_exit"
            if exit_failed
            else "transfer_entry" if endpoint_error else "transfer"
        )
        selection = (
            "failed_endpoint_source" if endpoint_error else "destination_source_first"
        )
        reason = str(fallback)
        kind = "radial_connection_fallback_exhausted"
    else:
        build = frames.get((_PATH_MODULE, "_build_segments"))
        if build is None or transfer is not None:
            return None
        groups = build.get("cut_path_groups")
        if not isinstance(groups, list) or not groups:
            return None
        exit_failed = "last_path" in build
        group_ids = getattr(groups[-1] if exit_failed else groups[0], "region_ids", ())
        if not isinstance(group_ids, tuple) or not group_ids:
            return None
        region_id = group_ids[-1] if exit_failed else group_ids[0]
        planning_input = build.get("planning_input")
        phase = "exit" if exit_failed else "entry"
        selection = "failed_endpoint_source"
        reason = "进出刀曲线端点的末端或工具轴向端点超出工作空间"
        kind = "endpoint_workspace_rejected"
    if not isinstance(planning_input, PathPlanningInput) or not isinstance(
        region_id, str
    ):
        return None
    if not any(
        region.region_id == region_id for region in planning_input.perception.regions
    ):
        return None
    return GeometryFailure(
        planning_input.perception,
        region_id,
        kind,
        phase,
        selection,
        group_ids,
        endpoint_mm,
        reason,
    )


class GeometryRecoveryRunner:
    """只包裹本分析实例的geometry_runner，不修改原类、模块或全局函数。"""

    def __init__(
        self,
        runner: Callable[..., TrimPlannerResult],
        directory: Path,
        failure_transform: Callable[[GeometryFailure], GeometryFailure] | None = None,
    ) -> None:
        self._runner = runner
        self._failure_transform = failure_transform
        self.directory = directory
        self.records: list[dict[str, Any]] = []
        self._rejections: dict[str, RejectedDetection] = {}
        self._calls = 0
        self._remaining: list[str] = []

    def snapshot(self) -> dict[str, Any]:
        """返回可落盘的实际恢复记录，不包含云、调用帧或异常对象。"""
        return {
            "schema_version": 1,
            "policy": "analysis_only_remove_one_source_and_replan_known_geometry_failures",
            "geometry_call_count": self._calls,
            "removed_region_ids": list(self._rejections),
            "remaining_region_ids": self._remaining,
            "recovery_count": len(self.records),
            "records": self.records,
        }

    def _apply_previous_rejections(
        self, perception: PerceptionResult
    ) -> PerceptionResult:
        """同一完整工况内禁止后续IK重规划重新加入几何已拒绝的来源。"""
        existing = {(item.stage, item.reason) for item in perception.rejected}
        return replace(
            perception,
            regions=[
                region
                for region in perception.regions
                if region.region_id not in self._rejections
            ],
            rejected=[
                *perception.rejected,
                *(
                    item
                    for key, item in self._rejections.items()
                    if (item.stage, item.reason) not in existing
                ),
            ],
        )

    def rejection_metadata(self, perception: PerceptionResult) -> list[dict[str, Any]]:
        """在分析产物中补全几何拒绝来源，保持原path_planning数据契约。"""
        sources = {item.reason: key for key, item in self._rejections.items()}
        return [
            {
                "source_region_id": item.source_region_id or sources.get(item.reason),
                "stage": item.stage,
                "reason": item.reason,
            }
            for item in perception.rejected
        ]

    def plan_geometry(
        self,
        frame: CameraFrame,
        perception: PerceptionResult,
        *,
        t_robot_base_controller_tcp_current: np.ndarray | None,
        t_robot_base_controller_tcp_global_safe: np.ndarray | None,
        ik_path_rejections: tuple[IkPathRejection, ...],
        diagnostics: TrimPlannerDiagnostics,
        after_conveyor: Callable[[dict[str, object]], None] | None,
    ) -> TrimPlannerResult:
        """失败时保存实际上下文、移除一个来源再调用原链，直到成功或无区域。

        参数
        ----
        frame, perception
            原规划器传入的真实帧与当前区域集；其余参数原样交给原几何链。
        返回
        ----
        TrimPlannerResult
            通过原全部几何门控的计划，包含累计区域拒绝记录。
        异常
        ----
        GeometryRecoveryExhausted
            已剔除到无切削区域。未匹配的原异常继续向上传播。
        """
        self._calls += 1
        active = self._apply_previous_rejections(perception)
        self._remaining = [region.region_id for region in active.regions]
        while True:
            try:
                result = self._runner(
                    frame,
                    active,
                    t_robot_base_controller_tcp_current=t_robot_base_controller_tcp_current,
                    t_robot_base_controller_tcp_global_safe=t_robot_base_controller_tcp_global_safe,
                    ik_path_rejections=ik_path_rejections,
                    diagnostics=diagnostics,
                    after_conveyor=after_conveyor,
                )
            except TrimPlannerError as exc:
                failure = locate_geometry_failure(exc)
                if failure is not None and self._failure_transform is not None:
                    failure = self._failure_transform(failure)
                if failure is None or failure.region_id in self._rejections:
                    raise
                before = [region.region_id for region in failure.perception.regions]
                region = next(
                    region
                    for region in failure.perception.regions
                    if region.region_id == failure.region_id
                )
                number = len(self.records) + 1
                folder = self.directory / f"{number:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "exception.log").write_text(
                    "".join(traceback.format_exception(exc)), encoding="utf-8"
                )
                rejection = RejectedDetection(
                    detection=region.detection,
                    stage="path_planning",
                    reason=f"可达性分析几何恢复剔除区域 {region.region_id}；阶段={failure.phase}；{failure.reason}",
                    segmented_indices=region.segmented_indices,
                    boundary_indices=region.boundary_indices,
                    boundary_normals=region.boundary_normals,
                    points_frame_id=region.points_frame_id,
                    quality_metrics={"analysis_geometry_recovery_attempt": number},
                )
                self._rejections[region.region_id] = rejection
                active = self._apply_previous_rejections(failure.perception)
                self._remaining = [region.region_id for region in active.regions]
                record = {
                    "recovery_index": number,
                    "geometry_call_index": self._calls,
                    "kind": failure.kind,
                    "phase": failure.phase,
                    "selection": failure.selection,
                    "removed_region_id": region.region_id,
                    "group_region_ids": failure.group_region_ids,
                    "endpoint_mm": failure.endpoint_mm,
                    "reason": failure.reason,
                    "regions_before": before,
                    "regions_after": self._remaining,
                    "evidence_path": str(folder.relative_to(self.directory.parent)),
                }
                self.records.append(record)
                write_json(folder / "recovery.json", record)
                write_json(self.directory / "summary.json", self.snapshot())
                logger.warning(
                    "分析几何恢复第{}次：{}，剔除{}，剩余{}个区域",
                    number,
                    failure.phase,
                    region.region_id,
                    len(self._remaining),
                )
                if not self._remaining:
                    raise GeometryRecoveryExhausted(
                        "分析几何恢复剔除后已没有可规划的刀具切削路径"
                    ) from exc
                continue
            self._remaining = [region.region_id for region in result.perception.regions]
            write_json(self.directory / "summary.json", self.snapshot())
            return result


__all__ = [
    "GeometryRecoveryExhausted",
    "GeometryRecoveryRunner",
    "locate_geometry_failure",
]
