"""分析专用Phi轨迹适配；算法继承4359c37，初始化与诊断留在本工程。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import math

import numpy as np
from loguru import logger

from ai_trim.configuration.motion_execution import MotionExecutionConfig
from ai_trim.configuration.motion_planning import MotionPlanningConfig
from ai_trim.configuration.path_planning import PathPlanningConfig
from ai_trim.contracts import TrimPlan
from ai_trim.execution.base import TrajectoryExecutionError
from ai_trim.execution.jaka_a12_runtime import (
    DhParameters,
    JakaRuntimeError,
    PlanningError,
    Pose,
)
from ai_trim.execution.jaka_a12_runtime.controllers.toppra import ToppraPlanner
from ai_trim.execution.jaka_a12_runtime.jaka import JakaDevice
from ai_trim.execution.jaka_a12_runtime.jaka.local_kinematics import JakaLocalKinematics
from ai_trim.execution.jaka_a12_traj_p import TrimTrajectoryExecutor
from ai_trim.execution.jaka_a12_traj_p_types import _FlattenedSegment
from ai_trim.execution.local_planning import LocalTrimTrajectoryPlanner
from ai_trim.geometry.tool_mount import ToolGeometry
from ai_trim.paths import project_path


class AnalysisTrajectoryPlanner(LocalTrimTrajectoryPlanner):
    """继承原全部规划门控，只替换显式供应方初始化并保留真实目标。"""

    def __init__(
        self,
        config: MotionExecutionConfig,
        planning_config: MotionPlanningConfig,
        dh_parameters: DhParameters | None,
        *,
        candidate_filter: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        collision_path_preparer: (
            Callable[[TrimPlan, tuple[Pose, ...], tuple[_FlattenedSegment, ...]], None]
            | None
        ) = None,
        joint_path_optimizer: (
            Callable[[np.ndarray, tuple[Pose, ...]], object] | None
        ) = None,
        joint_core_ranges: (
            Callable[[tuple[Pose, ...]], tuple[tuple[int, int], ...]] | None
        ) = None,
        joint_core_connect: (
            Callable[
                [np.ndarray, np.ndarray, int, str, float],
                tuple[np.ndarray, dict[str, float]] | None,
            ]
            | None
        ) = None,
        joint_core_adopt: (
            Callable[
                [np.ndarray, tuple[Pose, ...], tuple[dict[str, float], ...]], object
            ]
            | None
        ) = None,
        path_planning_config: PathPlanningConfig | None = None,
        tool_geometry: ToolGeometry | None = None,
        joint_core_connection_filter: (
            Callable[[np.ndarray, np.ndarray], np.ndarray] | None
        ) = None,
        ik_provider_factory: (
            Callable[[DhParameters | None, str], JakaLocalKinematics] | None
        ) = None,
    ) -> None:
        """创建不连接控制器的轨迹计算器。

        参数
        ----
        config : MotionExecutionConfig
            只读取 frame 和控制周期契约。
        planning_config : MotionPlanningConfig
            已校验的 IK/TOPP-RA 参数。
        dh_parameters : DhParameters
            主进程从真实或显式虚拟控制器读取的 DH 快照。
        candidate_filter : Callable | None
            逐候选纯数组门控；pipeline 本地统计圆柱点数，只将空驶核心委托 GPU。
        collision_path_preparer : Callable | None
            复用实际展平 waypoint 和段索引，绑定本轮工艺检测区间。
        joint_path_optimizer : Callable | None
            对整条初始 IK 关节路径的空驶核心执行批量 BLIT* 优化。
        joint_core_ranges, joint_core_connect, joint_core_adopt : Callable | None
            分支图的真实核心索引、cuRobo 连接及已验证路径归档回调。
        path_planning_config : PathPlanningConfig | None
            优化后重算笛卡尔路径统计和步长门控所需的路径参数。
        tool_geometry : ToolGeometry | None
            优化后重算工作空间门控所需的刀具几何。
        joint_core_connection_filter : Callable | None
            只拒绝有严格几何证书的端点对；其余仍调用原完整搜索。

        异常
        ----
        TrajectoryExecutionError
            运动配置或 DH 校准失败。
        """
        TrimTrajectoryExecutor.__init__(self, config, planning_config)
        self._path_planning_config = path_planning_config
        self._tool_geometry = tool_geometry
        self._collision_path_preparer = collision_path_preparer
        self._analysis_targets: tuple[Pose, ...] = ()
        self._analysis_flattened: tuple[_FlattenedSegment, ...] = ()
        if dh_parameters is None and ik_provider_factory is None:
            raise TrajectoryExecutionError("无DH的项目URDF离线规划必须显式提供IK供应方")
        base_frame = str(config.device.parameters["base_frame"])
        device = (
            JakaLocalKinematics(dh_parameters, base_frame)
            if ik_provider_factory is None
            else ik_provider_factory(dh_parameters, base_frame)
        )
        if not isinstance(device, JakaLocalKinematics):
            raise TrajectoryExecutionError("离线IK供应方必须实现本地A12运动学契约")
        self._toppra = self._create_toppra(device, dh_parameters)
        if candidate_filter is not None:
            self._toppra.set_collision_candidate_filter(candidate_filter)
        if joint_path_optimizer is not None:
            self._toppra.set_joint_path_optimizer(joint_path_optimizer)
        if planning_config.joint_blitstar.strategy == "cut_branch_graph":
            if path_planning_config is None or tool_geometry is None:
                raise TrajectoryExecutionError(
                    "加工分支图需要真实刀具几何与位姿步长配置"
                )
            if not all(
                callback is not None
                for callback in (
                    joint_core_ranges,
                    joint_core_connect,
                    joint_core_adopt,
                )
            ):
                raise TrajectoryExecutionError("关节连接图必须同时提供三种回调")
            self._toppra.set_joint_connection_graph(
                joint_core_ranges,
                joint_core_connect,
                joint_core_adopt,
                planning_config.joint_blitstar.max_complete_path_options,
                planning_config.joint_blitstar.max_edge_joint_step_rad,
                tool_geometry.t_robot_ee_tool,
                path_planning_config.parameters.max_position_step_mm,
                path_planning_config.parameters.max_rotation_step_rad,
                joint_core_connection_filter,
            )

    def _create_toppra(
        self,
        device: JakaDevice | JakaLocalKinematics,
        dh_parameters: DhParameters | None,
    ) -> ToppraPlanner:
        """用明确的真实 DH 快照构建本地 IK/TOPP-RA，不在本方法读取硬件。"""
        planning_config = self._require_planning_config()
        expected_period_s = 0.008 * int(
            self._config.device.parameters["servo_step_num"]
        )
        if not math.isclose(
            planning_config.control_period_s,
            expected_period_s,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise TrajectoryExecutionError(
                "规划阶段 control_period_s 必须等于 JAKA servo_step_num 对应的 "
                f"{expected_period_s:.6f}s"
            )
        try:
            toppra = ToppraPlanner(
                model_name="jaka_a12",
                urdf_path=project_path("data/description/jaka_a12.urdf"),
                base_frame="base_link",
                tip_frame="J6",
                hardware_limits_path=planning_config.jaka_a12_limits_path,
                expected_joint_names=tuple(f"joint_{index}" for index in range(1, 7)),
                cut_motion_velocity_fraction=(
                    planning_config.cut_motion_velocity_fraction
                ),
                cut_motion_acceleration_fraction=(
                    planning_config.cut_motion_acceleration_fraction
                ),
                non_cut_motion_velocity_fraction=(
                    planning_config.non_cut_motion_velocity_fraction
                ),
                non_cut_motion_acceleration_fraction=(
                    planning_config.non_cut_motion_acceleration_fraction
                ),
                max_position_error_mm=planning_config.max_position_error_mm,
                max_orientation_error_rad=planning_config.max_orientation_error_rad,
                max_dense_fk_cut_position_error_mm=(
                    planning_config.max_dense_fk_cut_position_error_mm
                ),
                max_dense_fk_non_cut_position_error_mm=(
                    planning_config.max_dense_fk_non_cut_position_error_mm
                ),
                dense_fk_cut_correction_max_iterations=(
                    planning_config.dense_fk_cut_correction_max_iterations
                ),
                dense_fk_correction_max_points_per_iteration=(
                    planning_config.dense_fk_correction_max_points_per_iteration
                ),
                ik_path_selection=planning_config.ik_path_selection,
                local_repair=planning_config.local_repair,
                device=device,
                toppra_grid_points_per_waypoint=(
                    planning_config.toppra_grid_points_per_waypoint
                ),
            )
            if dh_parameters is not None:
                toppra.calibrate_dh_parameters(dh_parameters)
        except (JakaRuntimeError, PlanningError, TypeError, ValueError) as exc:
            raise TrajectoryExecutionError(
                "规划阶段初始化 JAKA IK/TOPP-RA 失败"
            ) from exc
        logger.info(
            "规划阶段 JAKA IK/TOPP-RA 已初始化，运动学来源：{}",
            "controller_dh" if dh_parameters is not None else "project_urdf",
        )
        return toppra

    def close(self) -> None:
        """释放本地求解器和场景回调；本类从未建立设备连接。"""
        self._collision_path_preparer = None
        self._analysis_targets = ()
        self._analysis_flattened = ()
        super().close()

    def _prepare_collision_targets(
        self,
        plan: TrimPlan,
        targets: tuple[Pose, ...],
        flattened_segments: tuple[_FlattenedSegment, ...],
    ) -> None:
        """复用实际 IK 展平结果绑定工艺策略，不重复简化几何。"""
        self._analysis_targets = targets
        self._analysis_flattened = flattened_segments
        if self._collision_path_preparer is not None:
            self._collision_path_preparer(plan, targets, flattened_segments)

    def planning_target_snapshot(self) -> dict[str, object]:
        """返回实际展平目标及原段范围，供离线失败定位，不重新展平。"""
        return {
            "targets": [asdict(pose) for pose in self._analysis_targets],
            "flattened_segments": [
                asdict(segment) for segment in self._analysis_flattened
            ],
        }


__all__ = ["AnalysisTrajectoryPlanner"]
