"""分析会话内的有界精确状态/FK缓存，不加载历史通过结论。"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import hashlib
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def object_bytes(value: Any) -> int:
    """统计存储对象与其子对象字节，容量包含Python对象开销。"""
    seen = set()

    def size(item: Any) -> int:
        if id(item) in seen:
            return 0
        seen.add(id(item))
        total = sys.getsizeof(item)
        if isinstance(item, (tuple, list)):
            total += sum(size(v) for v in item)
        elif isinstance(item, dict):
            total += sum(size(k) + size(v) for k, v in item.items())
        return total

    return size(value)


class SessionCache:
    """精确有限float64键，LRU容量跨层共用，按实际使用者统计命中。"""

    def __init__(self, max_bytes: int, identity: str) -> None:
        self.max_bytes = max_bytes
        self.identity = identity
        self.owner = "initialization"
        self.data: OrderedDict[tuple[Any, ...], tuple[Any, int, str]] = OrderedDict()
        self.bytes = 0
        self.peak_bytes = 0
        self.metrics: dict[str, dict[str, int | float]] = {}

    def _stats(self, layer: str) -> dict[str, int | float]:
        return self.metrics.setdefault(
            layer,
            dict(
                requests=0,
                hits=0,
                cross_position_hits=0,
                misses=0,
                evictions=0,
                lookup_s=0.0,
                compute_s=0.0,
            ),
        )

    def get(self, layer: str, key: tuple[Any, ...]) -> Any | None:
        """读取已验证的完全相同状态，记录跨位置命中。"""
        start = time.perf_counter()
        stats = self._stats(layer)
        stats["requests"] += 1
        full = (self.identity, layer, *key)
        item = self.data.get(full)
        if item is None:
            stats["misses"] += 1
            value = None
        else:
            value, _, owner = item
            self.data.move_to_end(full)
            stats["hits"] += 1
            if owner != self.owner:
                stats["cross_position_hits"] += 1
        stats["lookup_s"] += time.perf_counter() - start
        return value

    def put(self, layer: str, key: tuple[Any, ...], value: Any) -> None:
        """按字节淘汰最久未使用结果，过大对象不驻留。"""
        full = (self.identity, layer, *key)
        amount = object_bytes((full, value, self.owner))
        old = self.data.pop(full, None)
        if old is not None:
            self.bytes -= old[1]
        if amount > self.max_bytes:
            return
        while self.data and self.bytes + amount > self.max_bytes:
            evicted, (_, count, _) = self.data.popitem(last=False)
            self.bytes -= count
            self._stats(evicted[1])["evictions"] += 1
        self.data[full] = (value, amount, self.owner)
        self.bytes += amount
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def peek(self, layer: str, key: tuple[Any, ...]) -> Any | None:
        """只读诊断已缓存元数据，不计为新的计算请求或命中。"""
        item = self.data.get((self.identity, layer, *key))
        return None if item is None else item[0]

    def self_states(self, q: np.ndarray, compute: Callable[..., Any]) -> Any:
        """复用自碰撞掩码及部件对；含数值未决的批次不放入共享结果缓存。"""
        from ai_trim.planning.collision.self_collision import SelfCollisionResult

        values = np.asarray(q, dtype=np.float64)
        found = [self.get("self_collision", (row.tobytes(),)) for row in values]
        missing = {
            row.tobytes(): row
            for row, value in zip(values, found, strict=True)
            if value is None
        }
        unresolved = 0
        computed = {}
        if missing:
            keys = list(missing)
            batch = np.stack(list(missing.values()))
            start = time.perf_counter()
            result = compute(batch)
            self._stats("self_collision")["compute_s"] += time.perf_counter() - start
            unresolved = result.unresolved_count
            for i, key in enumerate(keys):
                value = (bool(result.passed[i]), result.pairs[i])
                computed[key] = value
                if not unresolved:
                    self.put("self_collision", (key,), value)
        rows = [
            found[i] if found[i] is not None else computed[row.tobytes()]
            for i, row in enumerate(values)
        ]
        mask = np.asarray([r[0] for r in rows], dtype=bool)
        mask.setflags(write=False)
        return SelfCollisionResult(mask, tuple(r[1] for r in rows), unresolved)

    def transforms(
        self,
        origins: tuple[np.ndarray, ...],
        axes: tuple[np.ndarray, ...],
        q: np.ndarray,
        *,
        last_link_index: int = 6,
    ) -> np.ndarray:
        """按链内容和精确关节前缀共享B系FK，CAD链与工具链自动分区。"""
        q = np.asarray(q, dtype=np.float64)
        if (
            q.ndim != 2
            or q.shape[1] != 6
            or not np.isfinite(q).all()
            or not 1 <= last_link_index <= 6
        ):
            raise ValueError("FK缓存需要有限(n,6)状态和合法link索引")
        h = hashlib.sha256()
        for array in (*origins, *axes):
            h.update(np.asarray(array, dtype=np.float64).tobytes())
        chain = h.digest()
        output = np.broadcast_to(np.eye(4), (len(q), last_link_index + 1, 4, 4)).copy()
        for link in range(1, last_link_index + 1):
            unique: dict[bytes, list[int]] = {}
            for i, row in enumerate(q):
                unique.setdefault(row[:link].tobytes(), []).append(i)
            missing = []
            for key, indices in unique.items():
                matrix = self.get("prefix_fk", (chain, link, key))
                if matrix is None:
                    missing.append((key, indices))
                else:
                    output[indices, link] = matrix
            if missing:
                indices = [ids[0] for _, ids in missing]
                start = time.perf_counter()
                rotation = np.broadcast_to(np.eye(4), (len(indices), 4, 4)).copy()
                rotation[:, :3, :3] = Rotation.from_rotvec(
                    q[indices, link - 1, None] * axes[link - 1]
                ).as_matrix()
                matrices = output[indices, link - 1] @ origins[link - 1] @ rotation
                self._stats("prefix_fk")["compute_s"] += time.perf_counter() - start
                for (key, ids), matrix in zip(missing, matrices, strict=True):
                    value = matrix.copy()
                    value.setflags(write=False)
                    self.put("prefix_fk", (chain, link, key), value)
                    output[ids, link] = matrix
        return output

    def snapshot(self) -> dict[str, Any]:
        """报告维护开销与命中数，不据此预设总体加速比例。"""
        return dict(
            identity=self.identity,
            limit_bytes=self.max_bytes,
            resident_bytes=self.bytes,
            peak_bytes=self.peak_bytes,
            entries=len(self.data),
            layers=self.metrics,
        )
