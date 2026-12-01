"""分析专用换系环境与会话自碰撞缓存，继承原工艺和GPU查询门控。"""

from __future__ import annotations

from collections.abc import Callable
from threading import current_thread

import numpy as np

from ai_trim.configuration.environment_obstacles import (
    EnvironmentObstaclesConfig,
    load_environment_obstacles_config,
)
from ai_trim.configuration.trim_plan import TrimPlanningConfig
from ai_trim.contracts import PerceptionResult
from ai_trim.paths import project_path
from ai_trim.planning.collision.curobo_scene import (
    CollisionQueryError,
    CuRoboSceneQuery,
)
from ai_trim.planning.collision.ik_gate import IkCollisionGate
from ai_trim.planning.collision.ik_policy import IkCollisionPolicy, _cached_rows
from ai_trim.planning.collision.robot_spheres import (
    ConvexSphereEnvelope,
    load_convex_sphere_envelope,
)
from ai_trim.planning.collision.self_collision import SelfCollisionResult
from ai_trim.planning.collision.static_ik_rules import StaticIkPrefilter

from deburring_re.adapters.upstream.self_collision import (
    AnalysisSelfCollisionChecker,
)


class AnalysisCollisionGate(IkCollisionGate):
    """仅在初始化时使用当前基座系的显式环境，所有查询继承上游实现。"""

    def __init__(
        self,
        config: TrimPlanningConfig,
        perception: PerceptionResult,
        calibrated_urdf_text: str,
        *,
        sphere_envelope: ConvexSphereEnvelope | None = None,
        environment_obstacles: EnvironmentObstaclesConfig | None = None,
    ) -> None:
        """从实际处理后点云、刀具和 DH 快照建立唯一 GPU 场景。

        参数
        ----
        config, perception, calibrated_urdf_text
            已校验配置、真实感知与本轮实际校准 URDF。
        返回
        ----
        None
            主线程独占 GPU 场景和缓冲区。
        异常
        ----
        CollisionQueryError
            点云、frame 或进程契约非法。
        """
        self._config = config
        self._owner = current_thread()
        self._capture_id = perception.capture_id
        if perception.visualization_points_mm is None or (
            perception.downsampled_cloud.points_frame_id
            != config.geometry.camera_frame_id
        ):
            raise CollisionQueryError("IK 碰撞环境必须使用同一相机 frame 的处理后点云")
        if perception.support_plane is None or (
            perception.support_plane.frame_id != config.geometry.robot_base_frame_id
        ):
            raise CollisionQueryError(
                "IK 碰撞环境缺少与机器人基座 frame 一致的检测桌面平面"
            )
        t = config.geometry.t_robot_base_mecheye_camera
        conveyor_translation = t[:3, :3] @ config.conveyor.translation_mm
        self._points = (
            perception.visualization_points_mm @ t[:3, :3].T
            + t[:3, 3]
            + conveyor_translation
        )
        self._points.setflags(write=False)
        self._support_plane = perception.support_plane
        collision = config.collision
        if sphere_envelope is not None and not isinstance(
            sphere_envelope, ConvexSphereEnvelope
        ):
            raise CollisionQueryError("碰撞球包络必须是已核验的纯数组契约")
        self._envelope = (
            sphere_envelope
            if sphere_envelope is not None
            else load_convex_sphere_envelope(
                project_path("data/description/jaka_a12.urdf"),
                maximum_radius_mm=collision.maximum_radius_mm,
                outward_margin_mm=collision.outward_margin_mm,
                relative_volume_tolerance=collision.relative_volume_tolerance,
                tool_geometry=config.tool,
                tip_cylinder_detection_length_mm=(
                    collision.tip_cylinder_detection_length_mm
                ),
                calibrated_urdf_text=calibrated_urdf_text,
            )
        )
        for array in (
            *self._envelope.spheres_by_link_m,
            *self._envelope.tool_spheres_robot_ee_m,
            *self._envelope.tool_spheres_without_tip_robot_ee_m,
            *self._envelope.joint_origins_m,
            *self._envelope.joint_axes,
            *self._envelope.tool_joint_origins_m,
            *self._envelope.tool_joint_axes,
        ):
            array.setflags(write=False)
        obstacles = (
            load_environment_obstacles_config()
            if environment_obstacles is None
            else environment_obstacles
        )
        self._prefilter = StaticIkPrefilter(self._envelope, obstacles, collision)
        self._query = CuRoboSceneQuery(
            obstacles,
            self._points,
            configuration=collision,
            sphere_envelope=self._envelope,
            support_plane=self._support_plane,
            runtime_context="pipeline_main_process",
        )
        self._gpu_name = self._query._torch.cuda.get_device_name()
        self._torch_version = str(self._query._torch.__version__)
        self._records: list[dict[str, object]] = []
        self._last_audited_record = 0


class AnalysisCollisionPolicy(IkCollisionPolicy):
    """只增加候选层缓存，fresh重新执行全部FK/GJK及原环境查询。"""

    def __init__(
        self,
        config: TrimPlanningConfig,
        perception: PerceptionResult,
        joint_origins_m: tuple[np.ndarray, ...],
        joint_axes: tuple[np.ndarray, ...],
        joint_lower_limits_rad: np.ndarray,
        joint_upper_limits_rad: np.ndarray,
        calibrated_urdf_text: str,
        *,
        self_collision_query: (
            Callable[
                [np.ndarray, Callable[[np.ndarray], SelfCollisionResult]],
                SelfCollisionResult,
            ]
            | None
        ) = None,
        transform_query: Callable[..., np.ndarray] | None = None,
    ) -> None:
        """原初始化后绑定会话缓存；不改写上游策略或几何单例。"""
        super().__init__(
            config,
            perception,
            joint_origins_m,
            joint_axes,
            joint_lower_limits_rad,
            joint_upper_limits_rad,
            calibrated_urdf_text,
        )
        self._shared_self_query = self_collision_query
        self._transform_query = transform_query
        self._self_collision = AnalysisSelfCollisionChecker(self._self_collision)

    def check_self_states(
        self, joints_rad: np.ndarray, *, fresh: bool = False
    ) -> np.ndarray:
        """所有工艺阶段均检查自碰撞，最终稠密复核不读候选缓存。

        参数
        ----
        joints_rad, fresh
            真实关节数组；fresh 要求重新检测全部状态。
        返回
        ----
        numpy.ndarray
            只读通过掩码；拒绝部件对独立记录，不被 report_only 覆盖。
        异常
        ----
        CollisionPhaseError, SelfCollisionError
            状态或真实几何非法。
        """
        self._check_owner()
        q = self._joints(joints_rad)

        def query(values: np.ndarray) -> np.ndarray:
            """本次查询工作区独占，冻结诊断所需的全部拒绝记录。"""

            def compute(pending: np.ndarray) -> SelfCollisionResult:
                return self._self_collision.check(
                    pending, transform_query=None if fresh else self._transform_query
                )

            result = (
                compute(values)
                if fresh or self._shared_self_query is None
                else self._shared_self_query(values, compute)
            )
            self._records.append(
                {
                    "policy": "self_collision",
                    "stage": "final_dense" if fresh else "candidate_or_search_edge",
                    "state_count": len(values),
                    "rejected_count": int((~result.passed).sum()),
                    "unresolved_pair_count": result.unresolved_count,
                    "rejected_state_indices": np.flatnonzero(~result.passed).tolist(),
                    "rejected_joints_rad": values[~result.passed].tolist(),
                    "collision_pairs": [
                        result.pairs[i] for i in np.flatnonzero(~result.passed)
                    ],
                }
            )
            return result.passed

        return (
            query(q)
            if fresh
            else _cached_rows(q, self._self_collision_cache, query, bool)[0]
        )


__all__ = ["AnalysisCollisionGate", "AnalysisCollisionPolicy"]
