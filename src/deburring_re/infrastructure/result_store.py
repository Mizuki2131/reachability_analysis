"""逐位置与逐尝试增量结果台账，失败不覆盖成功证据或历史尝试。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from deburring_re.search.grid import Point, PositionGrid, point_id
from deburring_re.infrastructure.io import plain, read_json, write_json


def utc_now() -> str:
    """返回有明确时区的UTC时间。"""
    return datetime.now(timezone.utc).isoformat()


class ResultStore:
    """所有调度位置有独立记录，大文件通过相对路径共享。"""

    def __init__(self, root: Path, grid: PositionGrid) -> None:
        self.root = root
        self.grid = grid
        self.records: dict[Point, dict[str, Any]] = {}
        self._progress: dict[str, Any] = {}
        root.mkdir(parents=True, exist_ok=True)
        for path in sorted(root.glob("normal_reachability/queries/*/result.json")):
            row = read_json(path)
            point = tuple(row.get("position_key", row["position_ach_mm"]))
            if row.get("baseline_result") is None:
                for attempt in reversed(row["attempts"]):
                    candidate = root / attempt["path"] / "result.json"
                    if attempt["scope"] != "baseline_scene" or not candidate.is_file():
                        continue
                    result = read_json(candidate)
                    if not result.get("interrupted"):
                        row.update(
                            baseline_result=result,
                            baseline_status=result["planning_status"],
                            planning_status=result["planning_status"],
                        )
                        row["levels"].update(result["levels"])
                        row["timing_s"]["baseline_scene"] = result["wall_s"]
                        write_json(path, row)
                        break
            if row["run_state"] == "running":
                if (
                    row["evaluation_scope"] == "baseline_scene"
                    and row.get("baseline_result") is not None
                ):
                    row.update(run_state="completed")
                else:
                    row.update(
                        run_state="interrupted",
                        planning_status="unresolved",
                        primary_reason="planning_interrupted",
                    )
                write_json(path, row)
            self.records[point] = row

    def event(self, kind: str, **data: Any) -> None:
        """每次追加一条完整JSON行，已完成位置不会因后续失败丢失。"""
        with (self.root / "search_events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    plain({"time_utc": utc_now(), "event": kind, **data}),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    def register(self, point: Point, source: str) -> bool:
        """登记位置；重合网格只增加来源，不重复计算。"""
        if point in self.records:
            row = self.records[point]
            if source not in row["grid_sources"]:
                row["grid_sources"].append(source)
                self.save(point)
            return False
        self.records[point] = {
            "schema_version": 1,
            "analysis_id": self.root.name,
            "query_id": point_id(point),
            "position_ach_mm": list(point[:3]),
            "position_key": list(point),
            "base_translation_world_mm": self.grid.world(point).tolist(),
            "base_rotation_delta_matrix": self.grid.rotation(point).tolist(),
            "grid_sources": [source],
            "run_state": "queued",
            "evaluation_scope": "rm4d",
            "planning_status": "not_evaluated",
            "relative_status": "not_evaluated",
            "baseline_status": "not_evaluated",
            "levels": {f"L{i}": "not_evaluated" for i in range(6)},
            "rm4d": None,
            "region_status": {},
            "primary_reason": None,
            "failure": None,
            "attempts": [],
            "evidence": {},
            "timing_s": {},
            "created_utc": utc_now(),
        }
        if len(point) == 4:
            from deburring_re.search.mounts import MOUNT_AXES

            self.records[point]["mount_axis"] = MOUNT_AXES[point[3]]
        self.save(point)
        self.event("position_registered", query_id=point_id(point), source=source)
        return True

    def save(self, point: Point, **updates: Any) -> None:
        """原子保存完整位置摘要。"""
        row = self.records[point]
        row.update(updates, updated_utc=utc_now())
        write_json(
            self.root / "normal_reachability/queries" / point_id(point) / "result.json",
            row,
        )

    def stage(self, point: Point, scope: str, stage: str, **updates: Any) -> None:
        """保存当前阶段并追加事件。"""
        self.save(point, evaluation_scope=scope, current_stage=stage, **updates)
        self.event(
            "stage", query_id=point_id(point), scope=scope, stage=stage, **updates
        )
        self.progress(
            current_query_id=point_id(point), current_scope=scope, current_stage=stage
        )

    def attempt_dir(self, point: Point, scope: str, case_id: str | None = None) -> Path:
        """为真实评估创建新的尝试目录，保留所有旧尝试。"""
        row = self.records[point]
        number = len(row["attempts"]) + 1
        if case_id is None:
            parent = (
                self.root
                / "normal_reachability/exact_results"
                / point_id(point)
                / "attempts"
            )
        else:
            parent = (
                self.root / "bases" / point_id(point) / "cases" / case_id / "attempts"
            )
        while (parent / f"{scope}_{number:04d}").exists():
            number += 1
        attempt_id = f"{scope}_{number:04d}"
        path = parent / attempt_id
        path.mkdir(parents=True, exist_ok=False)
        row["attempts"].append(
            {
                "attempt_id": attempt_id,
                "scope": scope,
                "case_id": case_id,
                "path": str(path.relative_to(self.root)),
            }
        )
        self.save(point)
        return path

    def progress(self, **updates: Any) -> None:
        """输出可以在规划尚未结束时读取的进度。"""
        counts: dict[str, int] = {}
        for row in self.records.values():
            state = row["run_state"]
            counts[state] = counts.get(state, 0) + 1
        self._progress.update(updates)
        if self._progress.get("stage") in ("completed", "interrupted", "error"):
            self._progress.update(
                current_query_id=None, current_scope=None, current_stage=None
            )
        write_json(
            self.root / "progress.json",
            {
                "updated_utc": utc_now(),
                "position_count": len(self.records),
                "run_states": counts,
                "relative_completed": sum(
                    self.relative_completed(row) for row in self.records.values()
                ),
                "baseline_completed": sum(
                    row.get("baseline_result") is not None
                    for row in self.records.values()
                ),
                **self._progress,
            },
        )

    @staticmethod
    def relative_completed(row: dict[str, Any]) -> bool:
        """完整场景中断不撤销已经完成的相对位置证据。"""
        return row["relative_status"] != "not_evaluated" and not (
            row["run_state"] == "interrupted"
            and row["evaluation_scope"] == "relative_exact"
        )
