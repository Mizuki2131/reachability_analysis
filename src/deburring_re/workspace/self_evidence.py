"""保存完整 Sobol 样本证据，灰色碰撞视图无需旧项目的中间文件。"""

from __future__ import annotations
from typing import Any
import numpy as np


def pair_bits(records: Any, checked_pairs: list[tuple[str, str]]) -> np.ndarray:
    if len(checked_pairs) > 64:
        raise ValueError("自碰撞部件对超过 uint64 证据容量")
    lookup = {tuple(sorted(pair)): i for i, pair in enumerate(checked_pairs)}
    bits = np.zeros(len(records), dtype=np.uint64)
    for i, pairs in enumerate(records):
        for pair in pairs:
            bits[i] |= np.uint64(1) << np.uint64(lookup[tuple(sorted(pair))])
    return bits


def complete_samples(
    model: Any,
    q: np.ndarray,
    tool_m: np.ndarray,
    configuration: dict[str, Any],
    free: dict[str, np.ndarray],
    passed: np.ndarray,
    collision_pair_bits: np.ndarray,
) -> dict[str, np.ndarray]:
    """已通过样本逐值复用；仅补算自碰撞拒绝姿态的 FK/Jacobian。"""
    from deburring_re.workspace.jacobian import tool_jacobian_batch

    free_indices = np.flatnonzero(passed)
    if not np.array_equal(q[free_indices], free["joints_rad"]):
        raise ValueError("可行样本与完整 Sobol 顺序不一致")
    tips = np.empty((len(q), 3))
    ratios = np.empty(len(q))
    tips[free_indices] = free["tool_tip_mm"]
    ratios[free_indices] = free["ratio"]
    rejected = np.flatnonzero(~passed)
    for start in range(0, len(rejected), configuration["batch_size"]):
        indices = rejected[start : start + configuration["batch_size"]]
        pose, linear, angular = tool_jacobian_batch(model, q[indices], tool_m)
        singular = np.linalg.svd(
            np.concatenate(
                (linear / (configuration["characteristic_length_mm"] * 0.001), angular),
                axis=1,
            ),
            compute_uv=False,
        )
        tips[indices] = pose[:, :3, 3] * 1000
        ratios[indices] = np.divide(
            singular[:, -1],
            singular[:, 0],
            out=np.zeros(len(indices)),
            where=singular[:, 0] > 0,
        )
    return {
        "joints_rad": q,
        "tool_tip_mm": tips,
        "dexterity_ratio": ratios,
        "collision_mask": ~passed,
        "collision_pair_bits": collision_pair_bits,
    }
