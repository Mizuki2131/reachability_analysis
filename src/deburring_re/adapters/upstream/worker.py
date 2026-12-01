"""可达性分析的独立后感知适配，原恢复链和最终发布身份核验保持继承。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ai_trim.configuration.environment_obstacles import EnvironmentObstaclesConfig
from ai_trim.configuration.motion_execution import MotionExecutionConfig
from ai_trim.configuration.trim_plan import TrimPlanningConfig
from ai_trim.contracts import CameraFrame, PerceptionResult, SurfaceVoxelData, TrimPlan
from ai_trim.execution import PlannedJointTrajectoryResult, UnreachablePathError
from ai_trim.execution.jaka_a12_runtime import DhParameters, RobotState
from ai_trim.execution.jaka_a12_runtime.jaka.local_kinematics import JakaLocalKinematics
from ai_trim.paths import project_path
from ai_trim.performance import measure_stage
from ai_trim.planning import IkPathRejection, TrimPlannerDiagnostics, TrimPlannerResult
from ai_trim.planning.collision.phase_replay import CollisionPhaseError
from ai_trim.planning.collision.robot_spheres import load_convex_sphere_envelope
from ai_trim.planning.collision.self_collision import SelfCollisionResult
from ai_trim.workflows.artifact_core import ArtifactWriter
from ai_trim.workflows.post_perception_worker import PostPerceptionWorker

from deburring_re.adapters.upstream.baseline import verify_upstream_baseline
from deburring_re.adapters.upstream.collision import (
    AnalysisCollisionGate,
    AnalysisCollisionPolicy,
)
from deburring_re.adapters.upstream.trajectory import (
    AnalysisTrajectoryPlanner,
)


class AnalysisPostPerceptionWorker(PostPerceptionWorker):
    """仅本实例启用Phi、换系、诊断及缓存，绝不替换上游模块或类。"""

    def __init__(
        self,
        writer: ArtifactWriter,
        config: TrimPlanningConfig,
        execution_config: MotionExecutionConfig,
        dh_parameters: DhParameters | None,
        *,
        session_dir: Path,
        ik_provider_factory: (
            Callable[[DhParameters | None, str], JakaLocalKinematics] | None
        ) = None,
        environment_obstacles: EnvironmentObstaclesConfig | None = None,
        self_collision_query: (
            Callable[
                [np.ndarray, Callable[[np.ndarray], SelfCollisionResult]],
                SelfCollisionResult,
            ]
            | None
        ) = None,
        transform_query: Callable[..., np.ndarray] | None = None,
        surface_voxels: SurfaceVoxelData | None = None,
        geometry_observer: Callable[[TrimPlannerResult], None] | None = None,
        failure_observer: (
            Callable[[UnreachablePathError, TrimPlan, dict[str, object]], None] | None
        ) = None,
        world_geometry_config: TrimPlanningConfig | None = None,
        base_translation_world_mm: np.ndarray | None = None,
        base_rotation_world: np.ndarray | None = None,
    ) -> None:
        """校验原基线后初始化原worker；重建始终分派到本类Phi工厂。"""
        verify_upstream_baseline()
        self._ik_provider_factory = ik_provider_factory
        self._environment_obstacles = environment_obstacles
        self._shared_self_query = self_collision_query
        self._transform_query = transform_query
        self._geometry_observer = geometry_observer
        self._failure_observer = failure_observer
        super().__init__(
            writer, config, execution_config, dh_parameters, session_dir=session_dir
        )
        self._surface_voxels = surface_voxels
        if world_geometry_config is not None:
            from deburring_re.adapters.upstream.world_geometry import (
                WorldGeometryPlanner,
            )

            self._geometry.close()
            self._geometry = WorldGeometryPlanner(
                world_geometry_config, base_translation_world_mm, base_rotation_world
            )

    def geometry_failure_to_base(self, failure):
        """仅六方向安装模式的几何内核使用固定现场系。"""
        from deburring_re.adapters.upstream.world_geometry import WorldGeometryPlanner

        return (
            self._geometry.failure_to_base(failure)
            if isinstance(self._geometry, WorldGeometryPlanner)
            else failure
        )

    def _build_trajectory(
        self, dh_parameters: DhParameters | None
    ) -> AnalysisTrajectoryPlanner:
        """创建依赖显式同步碰撞查询的本地关节规划器。"""
        return AnalysisTrajectoryPlanner(
            self._execution_config,
            self._effective_config.motion_planning,
            dh_parameters,
            ik_provider_factory=self._ik_provider_factory,
            candidate_filter=lambda joints, target: self._collision_policy_or_raise().check_candidates(
                joints,
                target,
                lambda values: self._query_collision("collision_candidates", values),
                lambda values: self._query_body_non_tip_tool_collision(
                    "collision_candidates_body_non_tip_tool", values
                ),
            ),
            collision_path_preparer=lambda plan, targets, flattened: self._collision_policy_or_raise().prepare_targets(
                plan,
                targets,
                flattened,
                self._collision_core_ranges,
            ),
            joint_path_optimizer=lambda joints, poses: self._collision_policy_or_raise().optimize_travel_core(
                joints,
                poses,
                lambda values: self._query_collision("collision_blitstar", values),
            ),
            joint_core_ranges=lambda poses: self._collision_policy_or_raise().core_waypoint_ranges(
                poses
            ),
            joint_core_connect=lambda start, goal, count, search_mode, deadline: self._collision_policy_or_raise().search_core_connection(
                start,
                goal,
                count,
                search_mode,
                lambda values: self._query_collision("collision_blitstar", values),
                deadline,
            ),
            joint_core_adopt=lambda joints, poses, metrics: self._collision_policy_or_raise().adopt_joint_graph_path(
                joints,
                poses,
                metrics,
            ),
            path_planning_config=self._config.planning,
            tool_geometry=self._config.tool,
            joint_core_connection_filter=lambda starts, goals: self._collision_policy_or_raise().connection_barrier_mask(
                starts, goals
            ),
        )

    def _prepare_collision_stage(self) -> None:
        """按当前感知结果顺序建立刀具球包络、GPU 场景和自碰撞策略。"""
        if self._perception is None:
            raise CollisionPhaseError("碰撞阶段缺少最终感知结果")
        with measure_stage("planning.prepare_collision_envelope"):
            if self._envelope is None:
                collision = self._config.collision
                self._envelope = load_convex_sphere_envelope(
                    project_path("data/description/jaka_a12.urdf"),
                    maximum_radius_mm=collision.maximum_radius_mm,
                    outward_margin_mm=collision.outward_margin_mm,
                    relative_volume_tolerance=collision.relative_volume_tolerance,
                    tool_geometry=self._config.tool,
                    tip_cylinder_detection_length_mm=(
                        collision.tip_cylinder_detection_length_mm
                    ),
                    calibrated_urdf_text=self._urdf_text,
                )
        with measure_stage("planning.initialize_collision_gate"):
            if self._collision_gate is None:
                self._collision_gate = AnalysisCollisionGate(
                    self._config,
                    self._perception,
                    self._urdf_text,
                    sphere_envelope=self._envelope,
                    environment_obstacles=self._environment_obstacles,
                )
                chain = self._collision_gate.calibrated_joint_chain()
                self._collision_policy = AnalysisCollisionPolicy(
                    self._effective_config,
                    self._perception,
                    chain["joint_origins_m"],
                    chain["joint_axes"],
                    *self._trajectory.joint_limits_rad(),
                    self._urdf_text,
                    self_collision_query=self._shared_self_query,
                    transform_query=self._transform_query,
                )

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
        """调用原几何链并保存实际版本，供分析实例的恢复包装器使用。"""
        result = super().plan_geometry(
            frame,
            perception,
            t_robot_base_controller_tcp_current=t_robot_base_controller_tcp_current,
            t_robot_base_controller_tcp_global_safe=t_robot_base_controller_tcp_global_safe,
            ik_path_rejections=ik_path_rejections,
            diagnostics=diagnostics,
            after_conveyor=after_conveyor,
        )
        if self._geometry_observer is not None:
            self._geometry_observer(result)
        return result

    def plan_trajectory(
        self,
        plan: TrimPlan,
        *,
        current_state: RobotState,
        t_controller_tcp_tool: np.ndarray,
        controller_tcp_frame_id: str,
    ) -> PlannedJointTrajectoryResult:
        """继承原局部修复及fresh复核，失败后额外保存分析诊断。"""
        try:
            return super().plan_trajectory(
                plan,
                current_state=current_state,
                t_controller_tcp_tool=t_controller_tcp_tool,
                controller_tcp_frame_id=controller_tcp_frame_id,
            )
        except UnreachablePathError as exc:
            if self._failure_observer is not None:
                self._failure_observer(exc, plan, self.planning_target_snapshot())
            raise

    def calibrated_dh_parameters(self) -> DhParameters | None:
        """明确记录项目URDF模式没有加载控制器DH快照。"""
        return self._dh_parameters

    def planning_target_snapshot(self) -> dict[str, object]:
        """交接实际规划目标，失败时保留索引与段来源。"""
        return self._trajectory.planning_target_snapshot()

    def close(self) -> None:
        """幂等释放本轮离线规划资源与回调，不保留跨场景GPU引用。"""
        self._trajectory.close()
        self._geometry.close()
        self._collision_policy = None
        self._validated_collision_policy = None
        self._collision_gate = None
        self._geometry_observer = None
        self._failure_observer = None
        self._surface_voxels = None
        self._perception = None
        self._envelope = None


__all__ = ["AnalysisPostPerceptionWorker"]
