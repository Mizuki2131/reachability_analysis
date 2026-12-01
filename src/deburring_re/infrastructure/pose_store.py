"""按完整计算身份持久保存稀疏六维检查；不存任何环境碰撞通过掩码。"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from deburring_re.contracts import EefTarget, PoseCheckResult, readonly
from deburring_re.infrastructure.io import digest, plain


class PoseCheckStore:
    """每条证据在一个事务中提交；中断后未提交数据自动回滚。"""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS namespaces (identity TEXT PRIMARY KEY, metadata TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS poses (identity TEXT NOT NULL, pose_id TEXT NOT NULL, target BLOB NOT NULL, metadata TEXT NOT NULL, arrays BLOB NOT NULL, checksum TEXT NOT NULL, PRIMARY KEY(identity, pose_id))"
        )
        self.connection.commit()
        self.statistics = dict(
            requests=0, hits=0, misses=0, writes=0, corrupt_entries=0
        )

    def register(self, identity: dict[str, Any]) -> str:
        key = digest(identity)
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO namespaces VALUES (?, ?)",
                (key, json.dumps(plain(identity), sort_keys=True, allow_nan=False)),
            )
        return key

    def get(
        self, identity: str, pose_id: str, target: EefTarget
    ) -> PoseCheckResult | None:
        self.statistics["requests"] += 1
        row = self.connection.execute(
            "SELECT target, metadata, arrays, checksum FROM poses WHERE identity=? AND pose_id=?",
            (identity, pose_id),
        ).fetchone()
        if row is not None:
            try:
                key, text, blob, checksum = row
                if (
                    key != target.exact_key()
                    or sha256(text.encode() + blob).hexdigest() != checksum
                ):
                    raise ValueError("位姿缓存内容摘要不符")
                metadata = json.loads(text)
                if metadata.pop("schema_version") != 1:
                    raise ValueError("位姿证据版本不符")
                metadata["root_records"] = tuple(metadata.get("root_records", ()))
                with np.load(BytesIO(blob), allow_pickle=False) as archive:
                    q, passed = archive["q"], archive["passed"]
                if (
                    q.shape != (len(passed), 6)
                    or passed.dtype != bool
                    or not np.isfinite(q).all()
                ):
                    raise ValueError("位姿候选数组格式不符")
                result = PoseCheckResult(
                    target=target,
                    joints_rad=readonly(q),
                    self_passed=readonly(passed, bool),
                    **metadata,
                )
                if result.check_identity != identity or result.pose_query_id != pose_id:
                    raise ValueError("位姿证据身份不符")
                self.statistics["hits"] += 1
                return replace(result, reuse_source="persistent_pose_store")
            except (KeyError, ValueError, TypeError, OSError):
                self.statistics["corrupt_entries"] += 1
                with self.connection:
                    self.connection.execute(
                        "DELETE FROM poses WHERE identity=? AND pose_id=?",
                        (identity, pose_id),
                    )
        self.statistics["misses"] += 1
        return None

    def put(self, result: PoseCheckResult) -> None:
        if result.unresolved_pair_count:
            return
        # 明确列出落盘字段，避免把区域/基座或可变后端对象带入证据库。
        metadata = {
            name: getattr(result, name)
            for name in (
                "pose_query_id",
                "check_identity",
                "status",
                "reason",
                "root_metadata",
                "root_count",
                "legal_periodic_node_count",
                "collision_pairs",
                "unresolved_pair_count",
                "evaluation_scope",
                "continuous_path_status",
                "environment_status",
                "root_records",
            )
        }
        text = json.dumps(
            plain({"schema_version": 1, **metadata}), sort_keys=True, allow_nan=False
        )
        buffer = BytesIO()
        np.savez_compressed(buffer, q=result.joints_rad, passed=result.self_passed)
        blob = buffer.getvalue()
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO poses VALUES (?, ?, ?, ?, ?, ?)",
                (
                    result.check_identity,
                    result.pose_query_id,
                    result.target.exact_key(),
                    text,
                    blob,
                    sha256(text.encode() + blob).hexdigest(),
                ),
            )
        self.statistics["writes"] += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "scope": "kinematic_limits_self_only",
            **self.statistics,
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> PoseCheckStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
