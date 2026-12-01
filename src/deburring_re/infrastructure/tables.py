"""infrastructure.tables：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any
import numpy as np
from deburring_re.infrastructure.io import plain


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """保存实际已评估点；复杂字段使用单元格JSON。"""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        json.dumps(plain(v), ensure_ascii=False, allow_nan=False)
                        if isinstance(v, (list, dict, tuple, np.ndarray))
                        else v
                    )
                    for k, v in row.items()
                }
            )
    tmp.replace(path)
