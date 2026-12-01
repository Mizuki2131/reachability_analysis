"""模块间运行数据与端口。坐标使用 mm，关节使用 rad；不加载配置或后端。"""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable, Mapping
from typing import Any, Protocol
import numpy as np


class IKServiceError(RuntimeError):
    """求解服务错误，不能用作物理不可达证据。"""


def readonly(value: np.ndarray, dtype: Any = float) -> np.ndarray:
    """独立、只读数组，避免调用方修改共享参考。"""
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PreparedTask:
    """一次真实感知与原切削生成链产生的共享参考。"""

    frame: Any
    perception: Any
    cut_paths: Mapping[str, np.ndarray]
    required_regions: tuple[str, ...]
    lengths_mm: dict[str, float]
    surface_voxels: Any
    manifest: dict[str, Any]
    t_eef_tool_mm: np.ndarray

    @property
    def ee_targets_mm(self) -> np.ndarray:
        """返回原切削（含延长/过切）的机器人末端目标。"""
        return np.concatenate(list(self.cut_paths.values())) @ np.linalg.inv(
            self.t_eef_tool_mm
        )


# 旧脚本可继续使用原类型名，运行数据的定义不再属于配置或上游类。
PreparedScene = PreparedTask


@dataclass(frozen=True)
class EefTarget:
    """一个完整 B 系 EEF 目标，可直接交给 IKPort。"""

    position_mm: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    frame_id: str

    def exact_key(self) -> bytes:
        quat = np.array(self.orientation_xyzw, dtype=np.float64)
        if quat[np.argmax(np.abs(quat))] < 0:
            quat = -quat
        values = np.r_[np.asarray(self.position_mm, dtype=np.float64), quat]
        if not np.isfinite(values).all() or np.linalg.norm(quat) < 1e-12:
            raise ValueError("EEF 位姿必须有限，且四元数非零")
        values[values == 0] = 0.0  # 正负零相等；不对近邻位姿取整。
        return self.frame_id.encode() + b"\0" + values.astype("<f8").tobytes()


class IKPort(Protocol):
    model: Any
    context: dict[str, Any]

    def roots(self, target: EefTarget) -> tuple[np.ndarray, ...]: ...
    def describe_target(self, target: EefTarget) -> dict[str, Any] | None: ...


class SelfCollisionPort(Protocol):
    def __call__(self, joints_rad: np.ndarray) -> Any: ...


@dataclass(frozen=True)
class PoseCheckResult:
    """稀疏六维证据；通过不代表连续轨迹或环境碰撞已验证。"""

    target: EefTarget
    pose_query_id: str
    check_identity: str
    status: str
    reason: str | None
    joints_rad: np.ndarray
    self_passed: np.ndarray
    root_metadata: dict[str, Any] | None
    root_count: int
    legal_periodic_node_count: int
    collision_pairs: Any
    unresolved_pair_count: int | None
    evaluation_scope: str = "kinematic_limits_self_only"
    continuous_path_status: str = "not_evaluated"
    environment_status: str = "not_evaluated"
    reuse_source: str = "computed"
    root_records: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class PlacementCase:
    point: tuple[int, ...]
    offset_camera_x_mm: int = 0
    scope: str = "baseline_scene"


@dataclass(frozen=True)
class SearchServices:
    """搜索只依赖这些调用，不创建 Phi 进程、碰撞器或 GPU worker。"""

    relative: Callable[[tuple[int, ...]], dict[str, Any]]
    validate: Callable[[PlacementCase], dict[str, Any]]
    cache_snapshot: Callable[[], dict[str, Any]]


@dataclass(frozen=True)
class ReportProjection:
    """只读事实投影和来源；导出阶段才产生文件。"""

    source_root: str
    data: dict[str, Any]
    projection_version: int = 1
