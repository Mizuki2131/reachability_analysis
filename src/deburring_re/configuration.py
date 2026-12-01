"""严格加载分析配置，所有路径独立于当前工作目录。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent.parent


class AnalysisError(Exception):
    """离线分析的输入、模型或阶段契约错误。"""


@dataclass(frozen=True)
class SearchSpec:
    """搜索策略的输入快照，不包含机器人、场景或运行结果。"""

    initial_limits_ach_mm: tuple[tuple[int, int], ...]
    step_ach_mm: tuple[int, int, int]
    refinement_steps_ach_mm: tuple[tuple[int, int, int], ...]
    refinement_center_limit: int
    guard_limits_ach_mm: tuple[tuple[int, int], ...]
    max_query_positions: int
    relative_validation_limit: int | None
    baseline_candidate_policy: str
    seven_base_limit: int
    inverse_seed_count: int
    full_plan_timeout_s: float
    required_region_scope: str

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SearchSpec:
        values = dict(raw)
        for key in (
            "initial_limits_ach_mm",
            "guard_limits_ach_mm",
            "refinement_steps_ach_mm",
        ):
            values[key] = tuple(tuple(row) for row in values[key])
        values["step_ach_mm"] = tuple(values["step_ach_mm"])
        return cls(**values)


@dataclass(frozen=True)
class MapSpec:
    path: str
    sample_count: int
    batch_size: int
    resolution_mm: int
    angle_resolution_deg: int
    xy_limits_mm: tuple[int, int]
    z_limits_mm: tuple[int, int]
    random_seed: int

    def parameters(self) -> dict[str, Any]:
        # 保持地图清单既有 JSON list 表示。
        values = asdict(self)
        for key in ("xy_limits_mm", "z_limits_mm"):
            values[key] = list(values[key])
        return values


@dataclass(frozen=True)
class PoseCacheSpec:
    enabled: bool = True
    path: str = ".cache/pose_checks.sqlite3"


def exact(raw: dict[str, Any], keys: set[str], label: str) -> None:
    """拒绝未知字段和缺失字段。"""
    if not isinstance(raw, dict) or set(raw) != keys:
        raise AnalysisError(f"{label}字段应为{sorted(keys)}")


@dataclass(frozen=True)
class Settings:
    """本次分析已验证的输入与搜索资源约束。"""

    path: Path
    raw: dict[str, Any]
    scene: dict[str, Any]
    project: Path
    capture: Path
    wheel: Path
    phi_python: Path

    @property
    def pose_search(self):
        if "pose_search" not in self.raw:
            return None
        from deburring_re.search.pose_configuration import load_pose_spec

        return load_pose_spec(
            self.raw["pose_search"], self.search["max_query_positions"]
        )

    @property
    def search_spec(self) -> SearchSpec:
        return SearchSpec.from_dict(self.search)

    @property
    def map_spec(self) -> MapSpec:
        return MapSpec(
            **{
                **self.raw["rm4d"],
                "xy_limits_mm": tuple(self.raw["rm4d"]["xy_limits_mm"]),
                "z_limits_mm": tuple(self.raw["rm4d"]["z_limits_mm"]),
            }
        )

    @property
    def pose_cache_spec(self) -> PoseCacheSpec:
        return PoseCacheSpec(**self.raw.get("pose_check_cache", {}))

    @property
    def search(self) -> dict[str, Any]:
        """返回搜索配置。"""
        return self.raw["search"]

    @property
    def map_path(self) -> Path:
        """返回当前模型地图路径。"""
        return (ROOT / self.raw["rm4d"]["path"]).resolve()


def load_settings(path: Path | None = None) -> Settings:
    """加载schema 2并核验平移轴、网格与资源约束。"""
    path = ROOT / "config/analysis.yaml" if path is None else path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    exact(
        {
            key: value
            for key, value in raw.items()
            if key not in ("pose_check_cache", "pose_search")
        },
        {
            "schema_version",
            "scene_config",
            "tool_config",
            "planning_config",
            "mode_config",
            "robot_model",
            "output_root",
            "phi_python_workspace",
            "phi_request_timeout_s",
            "cache_max_bytes",
            "search",
            "rm4d",
            "candidate_audit",
        },
        "analysis",
    )
    if "pose_check_cache" in raw:
        exact(raw["pose_check_cache"], {"enabled", "path"}, "pose_check_cache")
        if (
            type(raw["pose_check_cache"]["enabled"]) is not bool
            or not isinstance(raw["pose_check_cache"]["path"], str)
            or not raw["pose_check_cache"]["path"]
        ):
            raise AnalysisError("pose_check_cache 需要布尔 enabled 和非空 path")
    if raw["schema_version"] != 2 or raw["robot_model"] != "project_urdf":
        raise AnalysisError(
            "本入口只支持schema 2及latest项目URDF模型；完整规划不再使用前N个上限"
        )
    scene = yaml.safe_load((ROOT / raw["scene_config"]).read_text(encoding="utf-8"))
    base = scene["base_placement"]
    if "pose_search" in raw:
        from deburring_re.search.pose_configuration import load_pose_spec

        load_pose_spec(raw["pose_search"], raw["search"]["max_query_positions"])
        if base["mode"] != "six_axis_mounts":
            raise AnalysisError("六方向搜索须使用 six_axis_mounts 场景声明")
        exact(
            base,
            {"mode", "reference_frame_id", "mount_axis_convention", "mount_axes"},
            "scene.base_placement",
        )
        if (
            base["reference_frame_id"] != "scene_world"
            or base["mount_axis_convention"] != "robot_base_positive_z_in_world"
            or base["mount_axes"] != raw["pose_search"]["mount_axes"]
        ):
            raise AnalysisError(
                "安装方向必须明确声明为 scene_world 中的基座 +Z，且与搜索方向一致"
            )
    elif base["mode"] != "translation_only" or not np.array_equal(
        base["fixed_rotation_delta_matrix"], np.eye(3)
    ):
        raise AnalysisError("旧搜索只允许固定朝向三平移；六方向须显式配置 pose_search")
    if scene["translation_sweep"]["offsets_mm"] != list(range(-150, 151, 50)):
        raise AnalysisError("本工况要求原七档50 mm偏移")
    s = raw["search"]
    audit = raw["candidate_audit"]
    exact(audit, {"policy", "max_duration_s"}, "candidate_audit")
    if audit["policy"] not in (
        "off",
        "first_failed_transition",
        "full_failed_transition",
    ):
        raise AnalysisError("candidate_audit.policy非法")
    if audit["max_duration_s"] is None:
        if audit["policy"] != "full_failed_transition":
            raise AnalysisError("只有显式全邻边审计可取消诊断时间限额")
    elif (
        isinstance(audit["max_duration_s"], bool)
        or not np.isfinite(audit["max_duration_s"])
        or audit["max_duration_s"] <= 0
    ):
        raise AnalysisError("诊断时间必须为有限正秒数")
    exact(
        s,
        {
            "initial_limits_ach_mm",
            "step_ach_mm",
            "refinement_steps_ach_mm",
            "refinement_center_limit",
            "guard_limits_ach_mm",
            "max_query_positions",
            "relative_validation_limit",
            "baseline_candidate_policy",
            "seven_base_limit",
            "inverse_seed_count",
            "full_plan_timeout_s",
            "required_region_scope",
        },
        "search",
    )
    if s["required_region_scope"] != "perception_valid_regions":
        raise AnalysisError("目标集须固定为首次感知有效区域，原始检测拒绝仍单列保存")
    if s["baseline_candidate_policy"] != "all_passed_or_more_regions_than_origin":
        raise AnalysisError(
            "完整规划须评估所有预筛全通过或区域数严格超过原点完整链的位置"
        )
    all_steps = [s["step_ach_mm"], *s["refinement_steps_ach_mm"]]
    for steps in all_steps:
        if len(steps) != 3 or any(type(v) is not int or v <= 0 for v in steps):
            raise AnalysisError("三轴网格步长必须为正整数mm")
        if 50 % math.gcd(*[x[0] for x in all_steps]) != 0:
            raise AnalysisError("七档偏移须精确落在网格上")
    for name in ("initial_limits_ach_mm", "guard_limits_ach_mm"):
        if len(s[name]) != 3 or any(
            len(pair) != 2 or any(type(v) is not int for v in pair) or pair[0] > pair[1]
            for pair in s[name]
        ):
            raise AnalysisError("位置域须为三对有序整数mm")
    for initial, guard, step in zip(
        s["initial_limits_ach_mm"],
        s["guard_limits_ach_mm"],
        s["step_ach_mm"],
        strict=True,
    ):
        if (
            initial[0] < guard[0]
            or initial[1] > guard[1]
            or (initial[1] - initial[0]) % step
        ):
            raise AnalysisError("初始域须在资源护栏内并对齐步长")
    for name in (
        "refinement_center_limit",
        "max_query_positions",
        "seven_base_limit",
        "inverse_seed_count",
    ):
        if type(s[name]) is not int or s[name] < 0:
            raise AnalysisError(f"{name}须为非负整数")
    if s["max_query_positions"] < 1 or (
        s["relative_validation_limit"] is not None
        and (
            type(s["relative_validation_limit"]) is not int
            or s["relative_validation_limit"] < 1
        )
    ):
        raise AnalysisError("位置总数及精确评估限额非法")
    for value in (raw["phi_request_timeout_s"], s["full_plan_timeout_s"]):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise AnalysisError("超时必须为有限正秒数")
    if type(raw["cache_max_bytes"]) is not int or raw["cache_max_bytes"] < 1024:
        raise AnalysisError("缓存容量须为至少1024的整数字节")
    m = raw["rm4d"]
    exact(
        m,
        {
            "path",
            "sample_count",
            "batch_size",
            "resolution_mm",
            "angle_resolution_deg",
            "xy_limits_mm",
            "z_limits_mm",
            "random_seed",
        },
        "rm4d",
    )
    if (
        any(
            type(m[k]) is not int or m[k] <= 0
            for k in (
                "sample_count",
                "batch_size",
                "resolution_mm",
                "angle_resolution_deg",
            )
        )
        or 180 % m["angle_resolution_deg"]
    ):
        raise AnalysisError("地图采样/分辨率须为正整数，倾角步长整除180°")
    for name in ("xy_limits_mm", "z_limits_mm"):
        pair = m[name]
        if (
            len(pair) != 2
            or any(type(v) is not int for v in pair)
            or pair[1] <= pair[0]
            or (pair[1] - pair[0]) % m["resolution_mm"]
        ):
            raise AnalysisError("地图边界必须与空间分辨率对齐")
    project = (WORKSPACE / scene["planning_project_workspace"]).resolve()
    capture = (WORKSPACE / scene["capture_dir_workspace"]).resolve()
    wheel = (WORKSPACE / scene["phi_wheel_workspace"]).resolve()
    phi_python = WORKSPACE / raw["phi_python_workspace"]
    for resource in (
        project / raw["planning_config"],
        project / raw["mode_config"],
        capture / "metadata.json",
        capture / "image.png",
        capture / "points_mm.npy",
        wheel,
        phi_python,
        ROOT / raw["tool_config"],
    ):
        if not resource.is_file():
            raise AnalysisError(f"缺少资源：{resource}")
    if read_capture_id(capture) != scene["capture_id"]:
        raise AnalysisError("真实采集ID与场景配置不同")
    return Settings(path, raw, scene, project, capture, wheel, phi_python)


def read_capture_id(path: Path) -> str:
    """只读采集元数据身份。"""
    import json

    return str(
        json.loads((path / "metadata.json").read_text(encoding="utf-8"))["capture_id"]
    )
