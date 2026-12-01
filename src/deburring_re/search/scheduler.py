"""先生成完整常规位置台账，再派生七档窗口与入围真实场景复核。"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path
import time
from typing import Any

import numpy as np
from loguru import logger
from scipy.ndimage import distance_transform_edt

from deburring_re.search.policies import (
    ORIGIN,
    candidate_decision,
    origin_reference,
)
from deburring_re.configuration import AnalysisError, SearchSpec
from deburring_re.infrastructure.tables import write_rows
from deburring_re.search.grid import Point, point_id, window
from deburring_re.infrastructure.io import read_json, write_json
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.rm4d.queries import ReachabilityMap
from deburring_re.contracts import (
    PreparedScene,
    SearchServices,
    PlacementCase,
    IKServiceError as PhiServiceError,
)


from deburring_re.search.windows import seven_windows


def _rank(row: dict[str, Any]) -> tuple[float, ...]:
    score = row.get("rm4d") or {}
    return (
        -float(row.get("relative_coverage") or 0),
        -float(score.get("coverage") or 0),
        -float(score.get("map_interior_margin_mm") or 0),
        float(np.linalg.norm(row["base_translation_world_mm"])),
    )


def save_baseline_result(
    store: ResultStore, point: Point, result: dict[str, Any]
) -> None:
    """保存全部完整链状态及部分轨迹索引，不以筛选或成功与否丢弃结果。"""
    row = store.records[point]
    row["timing_s"]["baseline_scene"] = result["wall_s"]
    row["levels"].update(result["levels"])
    store.save(
        point,
        baseline_status=result["planning_status"],
        planning_status=result["planning_status"],
        baseline_result=result,
        primary_reason=(result.get("failure") or {}).get("primary_reason"),
        baseline_verified_region_count=len(set(result.get("passed_regions", []))),
    )


def run_search(
    search: SearchSpec,
    store: ResultStore,
    prepared: PreparedScene,
    services: SearchServices,
    rmap: ReachabilityMap,
) -> dict[str, Any]:
    """串行位置搜索、增量外扩、局部细化、正常全链及七档真实场景复核。"""
    start = time.perf_counter()
    s = search
    target = prepared.ee_targets_mm
    if not len(target):
        raise AnalysisError("没有实际原链切削目标，不能生成位置地图")
    initial = store.grid.initial(s["initial_limits_ach_mm"])
    if len(set(initial) | {ORIGIN}) > s["max_query_positions"]:
        raise AnalysisError(
            "max_query_positions小于初始域加原点参考；请扩大资源限额或调粗初始网格"
        )
    store.register(ORIGIN, "origin_full_plan_reference")
    store.progress(stage="origin_full_plan_reference", baseline_total=1)
    reference_result = store.records[ORIGIN].get("baseline_result")
    if reference_result is None:
        logger.info("原始基座参考完整规划 [1/1]，用于确定区域保留门槛")
        reference_result = services.validate(PlacementCase(ORIGIN, 0, "baseline_scene"))
    save_baseline_result(store, ORIGIN, reference_result)
    reference = origin_reference(reference_result, prepared.required_regions)
    write_json(store.root / "origin_reference.json", reference)
    logger.info(
        "原始基座完整链已验证保留 {}/{} 区域：预筛全通过，或通过区域数严格大于{}，均进入完整规划",
        reference["retained_region_count"],
        len(prepared.required_regions),
        reference["retained_region_count"],
    )
    frontier_truncated = []
    unknown_frontiers = []
    guard_frontiers = []
    refinement_reserve = min(
        max(0, s["max_query_positions"] - len(set(initial) | {ORIGIN})),
        27 * s["refinement_center_limit"] * len(s["refinement_steps_ach_mm"]),
    )

    def add(points: list[Point], source: str) -> None:
        for point in points:
            if not store.grid.allowed(point):
                continue
            if point not in store.records and len(store.records) >= s[
                "max_query_positions"
            ] - (refinement_reserve if source == "adaptive_relative_frontier" else 0):
                frontier_truncated.append({"position_ach_mm": point, "source": source})
                continue
            is_new = store.register(point, source)
            if is_new or store.records[point]["rm4d"] is None:
                store.save(point, rm4d=rmap.score(target, store.grid.world(point)))

    add(initial, "initial_query_grid")
    add([ORIGIN], "origin_full_plan_reference")
    shape = tuple(
        len(range(low, high + 1, step))
        for (low, high), step in zip(
            s["initial_limits_ach_mm"], store.grid.steps, strict=True
        )
    )
    observed = np.asarray(
        [store.records[p]["rm4d"]["all_observed"] for p in initial]
    ).reshape(shape)
    margin = distance_transform_edt(np.pad(observed, 1), sampling=store.grid.steps)[
        1:-1, 1:-1, 1:-1
    ].ravel()
    for p, d in zip(initial, margin, strict=True):
        row = store.records[p]
        row["rm4d"]["map_interior_margin_mm"] = float(d)
        store.save(p)
    proposed = rmap.inverse_seeds(
        target[len(target) // 2], store.grid, s["inverse_seed_count"]
    )
    proposed.sort(
        key=lambda p: -float(rmap.score(target, store.grid.world(p))["coverage"] or 0)
    )
    # 将不同连通区域作为独立提议，原安装位置不作为唯一搜索种子。
    selected_seeds = []
    for point in proposed:
        if point in store.records:
            continue
        if all(
            np.linalg.norm(np.asarray(point) - np.asarray(previous))
            >= max(store.grid.steps) * 2
            for previous in selected_seeds
        ):
            selected_seeds.append(point)
        if len(selected_seeds) >= s["inverse_seed_count"]:
            break
    add(selected_seeds, "inverse_rm4d_seed")
    # 恢复运行时，补登记上次可能在“保存见证”和“追加邻格”之间中断的前沿。
    previous_witnesses = [
        p for p, row in store.records.items() if row.get("relative_coverage", 0) > 0
    ]
    for point in previous_witnesses:
        add(store.grid.neighbors(point), "adaptive_relative_frontier")
    restored = sum(store.relative_completed(row) for row in store.records.values())
    logger.info(
        "相对位置搜索：初始{}点，已登记{}点，已保存完成{}点，上限{}点；扩域后总数会增加",
        len(initial),
        len(store.records),
        restored,
        s["max_query_positions"],
    )
    store.progress(
        stage="relative_search",
        initial_position_count=len(initial),
        max_query_positions=s["max_query_positions"],
    )

    def evaluate_pending(expand: bool) -> None:
        while True:
            pending = [
                p
                for p, row in store.records.items()
                if not store.relative_completed(row)
            ]
            if not pending:
                return
            done = sum(store.relative_completed(row) for row in store.records.values())
            if (
                s["relative_validation_limit"] is not None
                and done >= s["relative_validation_limit"]
            ):
                for p in pending:
                    store.save(p, selection_reason="relative_validation_resource_limit")
                return
            # 先完成同c/h的a条带，让七档得到相邻源位置，避免全是散点。
            bands: dict[tuple[int, int], list[Point]] = defaultdict(list)
            for p in pending:
                bands[p[1:]].append(p)
            selected = min(
                bands.values(),
                key=lambda group: min(_rank(store.records[p]) for p in group),
            )
            selected.sort(key=lambda p: _rank(store.records[p]))
            for point in selected:
                done = sum(
                    store.relative_completed(row) for row in store.records.values()
                )
                if (
                    s["relative_validation_limit"] is not None
                    and done >= s["relative_validation_limit"]
                ):
                    return
                logger.info(
                    "相对位置 [{}/{}] 基座{}，RM4D覆盖{:.1%}",
                    done + 1,
                    len(store.records),
                    point,
                    store.records[point]["rm4d"]["coverage"] or 0,
                )
                outcome = services.relative(point)
                if expand and outcome["passed_regions"]:
                    # L1子层已见证可行的区域用于保守扩域，完整轨迹通过仍由L4/L5判断。
                    neighbors = store.grid.neighbors(point)
                    add(neighbors, "adaptive_relative_frontier")
                    for axis, (lo, hi) in enumerate(store.grid.guards):
                        if point[axis] in (lo, hi):
                            guard_frontiers.append(
                                {
                                    "query_id": point_id(point),
                                    "axis": axis,
                                    "reason": "resource_guard_limit",
                                }
                            )
                elif expand:
                    unknown_frontiers.append(
                        {
                            "query_id": point_id(point),
                            "reason": "returned_phi_set_or_self_check_unresolved",
                            "physical_infeasibility_proven": False,
                        }
                    )
                store.progress(stage="relative_search", cache=services.cache_snapshot())

    evaluate_pending(True)
    for level, steps in enumerate(s["refinement_steps_ach_mm"]):
        seeds = sorted(
            (
                p
                for p, row in store.records.items()
                if row.get("relative_coverage", 0) > 0
            ),
            key=lambda p: _rank(store.records[p]),
        )[: s["refinement_center_limit"]]
        points = []
        for seed in seeds:
            for delta in product((-1, 0, 1), repeat=3):
                points.append(
                    tuple(int(seed[i] + delta[i] * steps[i]) for i in range(3))
                )
        add(points, f"local_refinement_{level}")
        evaluate_pending(False)

    # 原始地图全部保留，合格候选全部进入完整链；排序只决定先后顺序。
    for point, row in store.records.items():
        store.save(
            point,
            **candidate_decision(
                row, reference["retained_region_count"], prepared.required_regions
            ),
        )
    baseline_candidates = sorted(
        (p for p, row in store.records.items() if row["baseline_candidate_selected"]),
        key=lambda p: _rank(store.records[p]),
    )
    for rank, point in enumerate(baseline_candidates, 1):
        store.save(point, baseline_candidate_rank=rank)
    baseline_order = [ORIGIN, *(p for p in baseline_candidates if p != ORIGIN)]
    write_rows(
        store.root / "normal_reachability/candidate_status.csv",
        list(store.records.values()),
    )
    windows = seven_windows(store, prepared.required_regions)
    write_json(store.root / "seven_offset_selection/windows.json", windows)
    write_rows(
        store.root / "normal_reachability/full_plan_queue.csv",
        [store.records[p] for p in baseline_order],
    )
    logger.info(
        "正常基准完整规划：共{}点，已保存{}点",
        len(baseline_order),
        sum(
            store.records[p].get("baseline_result") is not None for p in baseline_order
        ),
    )
    store.progress(
        stage="baseline_full_plans",
        baseline_total=len(baseline_order),
        baseline_candidate_total=len(baseline_candidates),
        origin_reference_region_count=reference["retained_region_count"],
    )
    for baseline_index, point in enumerate(baseline_order, 1):
        row = store.records[point]
        if row.get("baseline_result") is not None:
            save_baseline_result(store, point, row["baseline_result"])
            continue
        logger.info(
            "正常基准完整规划 [{}/{}] 基座{}",
            baseline_index,
            len(baseline_order),
            point,
        )
        store.progress(baseline_index=baseline_index)
        result = services.validate(PlacementCase(point, 0, "baseline_scene"))
        save_baseline_result(store, point, result)
        if result.get("fatal_service_error"):
            raise PhiServiceError("完整链中的Phi服务失败，已保存位置诊断")
        logger.info(
            "正常基准完整规划 [{}/{}] {}，耗时{:.1f}s",
            baseline_index,
            len(baseline_order),
            result["planning_status"],
            result["wall_s"],
        )
        store.progress(stage="baseline_full_plans", cache=services.cache_snapshot())
    write_rows(
        store.root / "normal_reachability/candidate_status.csv",
        list(store.records.values()),
    )

    eligible = [
        row
        for row in windows
        if row["window_status"] != "outside_window_domain"
        and row["known_query_count"] == 7
        and row["common_region_coverage"] > 0
    ]
    eligible.sort(
        key=lambda row: (
            -float(row["common_region_coverage"]),
            store.records[tuple(row["position_ach_mm"])]["baseline_status"] != "passed",
            _rank(store.records[tuple(row["position_ach_mm"])]),
        )
    )
    selected = eligible[: s["seven_base_limit"]]
    offset_rows = []
    logger.info(
        "七档真实场景复核：{}个基座，最多{}个工况", len(selected), len(selected) * 7
    )
    store.progress(
        stage="seven_real_scenes",
        seven_base_total=len(selected),
        seven_case_total=len(selected) * 7,
    )
    for base_index, item in enumerate(selected, 1):
        point = tuple(item["position_ach_mm"])
        base = store.root / "bases" / point_id(point)
        previous = (
            read_json(base / "result.json") if (base / "result.json").exists() else {}
        )
        cases = {
            key: value
            for key, value in previous.get("cases", {}).items()
            if not value.get("interrupted")
        }
        # 工况文件先于基座汇总提交；崩溃在两次写入之间时仍能复用完成的工况。
        for case_path in sorted(base.glob("cases/*/result.json")):
            saved = read_json(case_path)
            if not saved.get("interrupted"):
                cases[case_path.parent.name] = saved
            else:
                cases.pop(case_path.parent.name, None)

        def save_base() -> dict[str, Any]:
            states = [value["planning_status"] for value in cases.values()]
            status = (
                "passed"
                if len(cases) == 7 and all(value == "passed" for value in states)
                else (
                    "partial"
                    if any(value in ("passed", "partial") for value in states)
                    else (
                        "unresolved"
                        if len(cases) < 7
                        or any(value in ("unresolved", "error") for value in states)
                        else "failed"
                    )
                )
            )
            result = {
                **item,
                "real_scene_status": status,
                "cases": cases,
                "verified_offset_count": len(cases),
                "all_seven_trajp_and_boundary_endpoints_passed": len(cases) == 7
                and status == "passed",
                "full_cycle_status": "unknown_movej_path",
            }
            write_json(base / "result.json", result)
            return result

        base_result = save_base()
        logger.info(
            "七档复核 基座[{}/{}] {}，已保存{}/7工况",
            base_index,
            len(selected),
            point,
            len(cases),
        )
        for case_index, offset in enumerate(range(-150, 151, 50), 1):
            case_id = f'camera_x_{"m" if offset<0 else "p"}{abs(offset):03d}'
            if case_id in cases:
                continue
            logger.info(
                "七档复核 [{}/{}] 基座[{}/{}] {}，工况[{}/7] X偏移{}mm",
                (base_index - 1) * 7 + case_index,
                len(selected) * 7,
                base_index,
                len(selected),
                point,
                case_index,
                offset,
            )
            store.progress(
                seven_base_index=base_index,
                seven_case_index=case_index,
                seven_current_offset_mm=offset,
            )
            baseline = store.records[point].get("baseline_result")
            if offset == 0 and baseline is not None:
                result = {
                    **baseline,
                    "case_id": case_id,
                    "evaluation_scope": "real_scene",
                    "reused_from_identical_baseline_scene": True,
                }
                write_json(base / "cases" / case_id / "result.json", result)
                store.event(
                    "identical_scene_result_reused",
                    base_candidate_id=point_id(point),
                    case_id=case_id,
                    evidence_path=result["evidence_path"],
                )
            else:
                result = services.validate(PlacementCase(point, offset, "real_scene"))
            cases[case_id] = result
            if offset == 0 and store.records[point].get("baseline_result") is None:
                save_baseline_result(
                    store,
                    point,
                    {
                        **result,
                        "evaluation_scope": "baseline_scene",
                        "reused_from_identical_real_scene": True,
                    },
                )
            base_result = save_base()
            if result.get("fatal_service_error"):
                raise PhiServiceError("七档复核中的Phi服务失败，已保存位置诊断")
            store.progress(
                stage="seven_real_scenes",
                seven_cases_completed_current_base=len(cases),
                cache=services.cache_snapshot(),
            )
        item["real_scene_status"] = base_result["real_scene_status"]
        offset_rows.extend(
            {"base_candidate_id": point_id(point), **value} for value in cases.values()
        )

    for item in windows:
        matching = next(
            (
                row
                for row in selected
                if row["base_candidate_id"] == item["base_candidate_id"]
            ),
            None,
        )
        if matching:
            item["real_scene_status"] = matching["real_scene_status"]
    write_json(store.root / "seven_offset_selection/windows.json", windows)
    write_rows(store.root / "seven_offset_selection/selected_centers.csv", selected)
    write_rows(store.root / "offset_summary.csv", offset_rows)
    write_json(
        store.root / "frontier_status.json",
        {
            "trigger": "any_required_region_all_cut_points_phi_project_fk_limits_self_passed",
            "trigger_is_complete_path": False,
            "unknown_frontiers": unknown_frontiers,
            "resource_guard_frontiers": guard_frontiers,
            "resource_truncated_proposals": frontier_truncated,
            "further_disconnected_regions_not_exhaustively_proven_absent": True,
        },
    )
    summary = {
        "schema_version": 1,
        "analysis_id": store.root.name,
        "wall_s": time.perf_counter() - start,
        "initial_query_count": len(initial),
        "final_query_count": len(store.records),
        "relative_evaluated_position_count": sum(
            row["relative_status"] != "not_evaluated" for row in store.records.values()
        ),
        "normal_full_plan_position_count": sum(
            row.get("baseline_result") is not None for row in store.records.values()
        ),
        "origin_reference": reference,
        "retained_relative_candidate_count": len(baseline_candidates),
        "all_retained_candidates_evaluated": all(
            store.records[p].get("baseline_result") is not None
            for p in baseline_candidates
        ),
        "baseline_partial_position_count": sum(
            row["baseline_status"] == "partial" for row in store.records.values()
        ),
        "baseline_passed_position_count": sum(
            row["baseline_status"] == "passed" for row in store.records.values()
        ),
        "seven_window_count": len(windows),
        "seven_selected_base_count": len(selected),
        "seven_verified_passed_bases": [
            row["base_candidate_id"]
            for row in selected
            if row["real_scene_status"] == "passed"
        ],
        "resource_truncated": bool(
            frontier_truncated
            or guard_frontiers
            or any(
                row["relative_status"] == "not_evaluated"
                for row in store.records.values()
            )
        ),
        "unknown_frontier_count": len(unknown_frontiers),
        "complete_full_grid_validation": all(
            row.get("baseline_result") is not None for row in store.records.values()
        ),
        "full_cycle_status": "unknown_movej_path",
        "cache": services.cache_snapshot(),
        "robot_model": "latest_project_urdf",
        "required_region_scope": s["required_region_scope"],
        "controller_connections": 0,
        "motion_commands_sent": 0,
        "normal_map_preserved": True,
    }
    write_json(store.root / "summary.json", summary)
    store.progress(stage="completed", summary=summary)
    return summary
