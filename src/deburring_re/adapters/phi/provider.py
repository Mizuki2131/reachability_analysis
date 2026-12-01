"""Phi-only候选及以Phi根为种子的项目URDF数值校正与审计。"""

from __future__ import annotations

from itertools import product
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ai_trim.execution.jaka_a12_runtime.errors import PlanningError
from ai_trim.execution.jaka_a12_runtime.jaka.local_kinematics import JakaLocalKinematics
from ai_trim.execution.jaka_a12_runtime.models import DhParameters, JointPosition, Pose

from deburring_re.infrastructure.cache import SessionCache
from deburring_re.adapters.kinematics import pose_matrix, residual
from deburring_re.adapters.phi.bridge import PhiBridge


class PhiProvider(JakaLocalKinematics):
    """显式本地A12供应方，全部候选与恢复均来自Phi，不调用native IK。"""

    def __init__(
        self,
        bridge: PhiBridge,
        cache: SessionCache,
        model: Any,
        base_frame: str,
        position_tolerance_mm: float,
        orientation_tolerance_rad: float,
        output: Path,
    ) -> None:
        # 上游本地A12契约的两个求解方法均在此覆盖，不创建native DH求解器。
        self._base_frame = base_frame
        self.bridge = bridge
        self.cache = cache
        self.model = model
        self.position_tolerance = position_tolerance_mm
        self.orientation_tolerance = orientation_tolerance_rad
        self.audit_path = output / "phi_candidate_audit.jsonl"
        output.mkdir(parents=True, exist_ok=True)
        self.context: dict[str, Any] = {}

    def roots(self, target: Pose) -> tuple[np.ndarray, ...]:
        """保留所有独立Phi返回根，逐根校正并独立FK复核。"""
        if target.frame_id != self._base_frame:
            raise ValueError("Phi目标frame与项目机器人基座不符")
        xyz = np.asarray(target.position_mm, dtype=np.float64)
        quat = np.asarray(target.orientation_xyzw, dtype=np.float64)
        if quat[np.argmax(np.abs(quat))] < 0:
            quat = -quat
        key = np.r_[xyz, quat].tobytes()
        existing = self.cache.get(
            "phi_calibrated_roots",
            (key, self.position_tolerance, self.orientation_tolerance),
        )
        if existing is not None:
            return existing["roots"]
        started = time.perf_counter()
        response = self.bridge.request(
            "ik_multi", xyz_mm=xyz.tolist(), quat_xyzw=quat.tolist()
        )
        target_m = pose_matrix(target)
        accepted = []
        records = []
        for row in response["roots"]:
            raw = np.asarray(row["q_rad"], dtype=float)
            canonical = (raw + np.pi) % (2 * np.pi) - np.pi
            before = residual(self.model, canonical, target_m)
            q = canonical.copy()
            corrected = False
            if (
                before[0] > self.position_tolerance
                or before[1] > self.orientation_tolerance
            ):

                def errors(values: np.ndarray) -> np.ndarray:
                    matrix = self.model.forward(values)
                    return np.r_[
                        (matrix[:3, 3] - target_m[:3, 3]) * 1000,
                        Rotation.from_matrix(
                            target_m[:3, :3].T @ matrix[:3, :3]
                        ).as_rotvec()
                        * 100,
                    ]

                optimized = least_squares(
                    errors, q, max_nfev=100, ftol=1e-11, xtol=1e-11, gtol=1e-11
                )
                q = np.asarray(optimized.x)
                corrected = True
            after = residual(self.model, q, target_m)
            passed = (
                after[0] <= self.position_tolerance
                and after[1] <= self.orientation_tolerance
            )
            duplicate = next(
                (
                    i
                    for i, old in enumerate(accepted)
                    if np.max(np.abs((q - old + np.pi) % (2 * np.pi) - np.pi)) < 1e-7
                ),
                None,
            )
            if passed and duplicate is None:
                q = (q + np.pi) % (2 * np.pi) - np.pi
                q.setflags(write=False)
                accepted.append(q)
            nominal = np.asarray(row["nominal_fk_mm"], dtype=float)
            records.append(
                {
                    "raw_index": row["raw_index"],
                    "nominal_q_rad": raw.tolist(),
                    "nominal_fk_error_mm": float(np.linalg.norm(nominal[:3, 3] - xyz)),
                    "nominal_orientation_error_rad": float(
                        Rotation.from_matrix(
                            nominal[:3, :3].T @ target_m[:3, :3]
                        ).magnitude()
                    ),
                    "uncorrected_project_fk_error": before,
                    "corrected_q_rad": q.tolist(),
                    "refinement_source": (
                        "phi_seed_with_project_urdf_numerical_refinement"
                        if corrected
                        else "phi_root_project_fk_verified"
                    ),
                    "project_fk_error": after,
                    "passed": passed,
                    "duplicate_root_index": duplicate,
                    "reason": None if passed else "project_fk_tolerance",
                }
            )
        roots = tuple(accepted)
        self.cache._stats("phi_calibrated_roots")["compute_s"] += (
            time.perf_counter() - started
        )
        metadata = {
            "raw_count": response["raw_count"],
            "nominal_independent_root_count": len(response["roots"]),
            "periodic_duplicate_count": len(response.get("periodic_duplicates", [])),
            "project_fk_root_count": len(roots),
            "request_id": response["request_id"],
            "service_s": response["service_s"],
        }
        self.cache.put(
            "phi_calibrated_roots",
            (key, self.position_tolerance, self.orientation_tolerance),
            {"roots": roots, "metadata": metadata, "root_records": records},
        )
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "context": self.context,
                        "target_xyz_mm": xyz.tolist(),
                        "quat_xyzw": quat.tolist(),
                        "request_id": response["request_id"],
                        "raw_count": response["raw_count"],
                        "accepted_root_count": len(roots),
                        "periodic_duplicate_count": metadata[
                            "periodic_duplicate_count"
                        ],
                        "roots": records,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        return roots

    def describe_target(self, target: Pose) -> dict[str, Any] | None:
        """读取实际已请求目标的计数/来源；缓存淘汰后返回未知，不重新求解。"""
        quat = np.asarray(target.orientation_xyzw, dtype=np.float64)
        if quat[np.argmax(np.abs(quat))] < 0:
            quat = -quat
        key = np.r_[np.asarray(target.position_mm, dtype=np.float64), quat].tobytes()
        value = self.cache.peek(
            "phi_calibrated_roots",
            (key, self.position_tolerance, self.orientation_tolerance),
        )
        return None if value is None else dict(value["metadata"])

    def describe_root_evidence(self, target: Pose) -> tuple[dict[str, Any], ...]:
        """返回已计算逐根 FK 校正证据，不产生新请求。"""
        quat = np.asarray(target.orientation_xyzw, dtype=np.float64)
        if quat[np.argmax(np.abs(quat))] < 0:
            quat = -quat
        key = np.r_[np.asarray(target.position_mm, dtype=np.float64), quat].tobytes()
        value = self.cache.peek(
            "phi_calibrated_roots",
            (key, self.position_tolerance, self.orientation_tolerance),
        )
        return () if value is None else tuple(value.get("root_records", ()))

    def lift(
        self, roots: tuple[np.ndarray, ...], reference: np.ndarray | None = None
    ) -> tuple[np.ndarray, ...]:
        """枚举实际限位内整数周期，不将不同圈状态取整合并。"""
        result = []
        for root in roots:
            periods = [
                range(
                    math.ceil((low - q - 1e-9) / (2 * np.pi)),
                    math.floor((high - q + 1e-9) / (2 * np.pi)) + 1,
                )
                for q, low, high in zip(
                    root, self.model.lower_limits, self.model.upper_limits, strict=True
                )
            ]
            for shifts in product(*periods):
                result.append(root + 2 * np.pi * np.asarray(shifts))
        if reference is not None:
            result.sort(key=lambda q: float(np.linalg.norm(q - reference)))
        return tuple(result)

    def inverse_kinematics_all(
        self, target: Pose, reference: JointPosition
    ) -> tuple[JointPosition, ...]:
        """返回Phi独立根，周期扩展由原规划器按真实限位处理。"""
        if reference.dof != 6:
            raise ValueError("Phi参考关节必须为六轴")
        return tuple(
            JointPosition(tuple(float(x) for x in row)) for row in self.roots(target)
        )

    def inverse_kinematics(
        self, target: Pose, reference: JointPosition, *, max_iterations: int = 50
    ) -> JointPosition:
        """单解延拓从同一Phi候选及合法周期中选取最近状态。"""
        if reference.dof != 6:
            raise ValueError("Phi参考关节必须为六轴")
        values = self.lift(self.roots(target), np.asarray(reference.values_rad))
        if not values:
            raise PlanningError("Phi返回候选经项目FK/关节限位校验后没有合法解")
        return JointPosition(tuple(float(x) for x in values[0]))

    def factory(self, parameters: DhParameters | None, base_frame: str) -> PhiProvider:
        """显式注入且在原worker重建后保持供应方身份。"""
        if parameters is not None or base_frame != self._base_frame:
            raise ValueError("项目URDF供应方不能静默切换控制器DH或frame")
        return self
