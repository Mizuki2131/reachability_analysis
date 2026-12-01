"""独立完整位姿精查；与 RM4D 格子、工件区域及固定环境无关。"""

from __future__ import annotations

from hashlib import sha256
from typing import Any
import numpy as np

from deburring_re.contracts import (
    EefTarget,
    IKPort,
    SelfCollisionPort,
    PoseCheckResult,
    readonly,
)


class PoseRefiner:
    """Phi/FK 根由 IKPort 提供；只选每根最近安全点的合法周期做自碰撞。"""

    def __init__(
        self,
        ik: IKPort,
        self_collision: SelfCollisionPort,
        safe_q_rad: np.ndarray,
        *,
        identity: str,
        store: Any = None,
    ) -> None:
        self.ik = ik
        self.self_collision = self_collision
        self.safe = readonly(safe_q_rad)
        self.identity = identity
        self.store = store

    def check(self, target: EefTarget) -> PoseCheckResult:
        pose_id = sha256(target.exact_key()).hexdigest()
        if self.store is not None:
            cached = self.store.get(self.identity, pose_id, target)
            if cached is not None:
                return cached
        roots = self.ik.roots(target)
        root_metadata = self.ik.describe_target(target)
        lower, upper = self.ik.model.lower_limits, self.ik.model.upper_limits
        candidates = []
        legal_count = 0
        for root in roots:
            lo = np.ceil((lower - root - 1e-9) / (2 * np.pi)).astype(int)
            hi = np.floor((upper - root + 1e-9) / (2 * np.pi)).astype(int)
            if np.any(lo > hi):
                continue
            legal_count += int(np.prod(hi - lo + 1))
            periods = np.clip(
                np.rint((self.safe - root) / (2 * np.pi)).astype(int), lo, hi
            )
            candidates.append(root + 2 * np.pi * periods)
        q = np.asarray(candidates, dtype=float).reshape((-1, 6))
        collision = self.self_collision(q) if len(q) else None
        passed = bool(collision is not None and collision.passed.any())
        reason = (
            None
            if passed
            else (
                "phi_no_returned_solution"
                if not roots
                else "joint_limit_rejected" if not len(q) else "self_collision_rejected"
            )
        )
        result = PoseCheckResult(
            target,
            pose_id,
            self.identity,
            "passed" if passed else "unresolved",
            reason,
            readonly(q),
            readonly(collision.passed if collision is not None else [], bool),
            root_metadata,
            len(roots),
            legal_count,
            collision.pairs if collision is not None else [],
            collision.unresolved_count if collision is not None else None,
            root_records=(
                self.ik.describe_root_evidence(target)
                if hasattr(self.ik, "describe_root_evidence")
                else ()
            ),
        )
        # 后端未收敛不是稳定的碰撞结论，下次仍执行真实检查。
        if self.store is not None and not result.unresolved_pair_count:
            self.store.put(result)
        return result
