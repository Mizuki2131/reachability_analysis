"""在固定现场系执行原笛卡尔几何链，再显式交接候选机械臂基座系。

原算法把 +Z 用作工艺竖直方向和刀具姿态参考。改变安装方向不能改变现场
重力方向或切削任务；仅在几何/关节规划边界换系，不修改原项目或全局对象。
"""

from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np

from ai_trim.planning import TrimPlanner, TrimPlannerDiagnostics


class WorldGeometryPlanner:
    """保留原恢复缓存、工艺方向及自由段边界索引的实例级换系适配。"""

    def __init__(self, config, translation_world_mm, rotation_world_base):
        self.inner = TrimPlanner(config, load_perception=False)
        self.b = np.asarray(translation_world_mm)
        self.r = np.asarray(rotation_world_base)
        self.world_from_base = np.eye(4)
        self.world_from_base[:3, :3] = self.r
        self.world_from_base[:3, 3] = self.b
        self.base_from_world = np.linalg.inv(self.world_from_base)
        self.last_world_plan = None

    def perception_to_world(self, perception):
        plane = perception.support_plane
        normal = self.r @ plane.normal_robot_base
        return replace(
            perception,
            support_plane=replace(
                plane,
                normal_robot_base=normal,
                offset_robot_base=plane.offset_robot_base - float(normal @ self.b),
            ),
        )

    def perception_to_base(self, perception):
        from deburring_re.validation.scene import translated_perception

        return translated_perception(perception, self.b, self.r)

    def failure_to_base(self, failure):
        """异常 traceback 来自世界系原算法，恢复输入和端点仍须返回 B 系。"""
        endpoint = failure.endpoint_mm
        return replace(
            failure,
            perception=self.perception_to_base(failure.perception),
            endpoint_mm=(
                None
                if endpoint is None
                else ((np.asarray(endpoint) - self.b) @ self.r).tolist()
            ),
        )

    def payload_to_base(self, payload):
        result = dict(payload)
        if "translation_robot_base_mm" in result:
            result["translation_robot_base_mm"] = self.r.T @ np.asarray(
                result["translation_robot_base_mm"]
            )
        return result

    def plan_from_perception(self, frame, perception, **kwargs):
        diagnostics = kwargs.pop("diagnostics", None)
        inner_diagnostics = TrimPlannerDiagnostics()
        callback = kwargs.pop("after_conveyor", None)
        for key in (
            "t_robot_base_controller_tcp_current",
            "t_robot_base_controller_tcp_global_safe",
        ):
            if kwargs.get(key) is not None:
                kwargs[key] = self.world_from_base @ kwargs[key]
        try:
            result = self.inner.plan_from_perception(
                frame,
                self.perception_to_world(perception),
                diagnostics=inner_diagnostics,
                after_conveyor=(
                    None
                    if callback is None
                    else lambda p: callback(self.payload_to_base(p))
                ),
                **kwargs,
            )
        finally:
            if diagnostics is not None:
                for key in ("initial_perception", "final_perception"):
                    value = getattr(inner_diagnostics, key)
                    if value is not None:
                        setattr(diagnostics, key, self.perception_to_base(value))
                if inner_diagnostics.conveyor_payload is not None:
                    diagnostics.conveyor_payload = self.payload_to_base(
                        inner_diagnostics.conveyor_payload
                    )
        self.last_world_plan = result.plan
        if result.plan.joint_trajectory_rad is not None:
            raise ValueError("几何换系边界不能接收已有的关节轨迹")
        plan = replace(
            result.plan,
            segments=[
                replace(
                    segment,
                    t_robot_base_tool=self.base_from_world @ segment.t_robot_base_tool,
                )
                for segment in result.plan.segments
            ],
        )
        return replace(
            result,
            plan=plan,
            perception=self.perception_to_base(result.perception),
            conveyor_payload=self.payload_to_base(result.conveyor_payload),
        )

    def collision_core_ranges(self, plan):
        """旋转保持真实融合索引；哈希必须使用交接后的 B 系矩阵。"""
        result = dict(self.inner.collision_core_ranges(self.last_world_plan))
        segments = {segment.segment_id: segment for segment in plan.segments}
        result["segment_pose_sha256"] = {
            key: hashlib.sha256(segments[key].t_robot_base_tool.tobytes()).hexdigest()
            for key in result["segment_pose_sha256"]
        }
        return result

    def retry_cut_merge(self, source_region_ids):
        return self.inner.retry_cut_merge(source_region_ids)

    def retry_contact_retreat(self, source_region_ids):
        return self.inner.retry_contact_retreat(source_region_ids)

    def close(self):
        self.inner.close()
        self.last_world_plan = None
