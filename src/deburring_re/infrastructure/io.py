"""原子结果保存、内容身份和严格JSON转换。"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def plain(value: Any) -> Any:
    """将真实数据转换为严格可序列化值，保留缺失值。"""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def digest(value: Any) -> str:
    """计算数据契约的稳定SHA256。"""
    return hashlib.sha256(
        json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    """流式计算实际文件SHA256。"""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """同目录写完再原子替换，避免中断留下半份结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_json(path: Path) -> Any:
    """读取UTF-8 JSON记录。"""
    return json.loads(path.read_text(encoding="utf-8"))


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    """原子保存无pickle数组。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
