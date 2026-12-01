"""六安装方向共用总预算：全域粗扫、分方向细化、全部入选完整验证。"""

from __future__ import annotations
from collections import Counter
from itertools import product
import time
import numpy as np
from loguru import logger
from deburring_re.contracts import PlacementCase, IKServiceError
from deburring_re.infrastructure.io import read_json, write_json
from deburring_re.infrastructure.tables import write_rows
from deburring_re.search.grid import point_id
from deburring_re.search.mounts import MOUNT_AXES
from deburring_re.search.policies import candidate_decision, origin_reference
from deburring_re.search.scheduler import _rank, save_baseline_result
from deburring_re.search.windows import seven_windows
from deburring_re.search.window_validation import validate_windows

ORIGIN_POSE = (0, 0, 0, 0)


def run_pose_search(settings, store, prepared, services, rmap, domain):
    started = time.perf_counter()
    spec = settings.pose_search
    budget = settings.search["max_query_positions"]
    target = prepared.ee_targets_mm

    def add(point, source):
        if point not in store.records and (
            len(store.records) >= budget or not store.grid.allowed(point)
        ):
            return False
        store.register(point, source)
        if store.records[point]["rm4d"] is None:
            store.save(
                point,
                rm4d=rmap.score(
                    target, store.grid.world(point), store.grid.rotation(point)
                ),
            )
        return True

    logger.info(
        "RM4D 全位姿排序：{} 个候选；仅用于先后顺序，不直接剔除", len(store.records)
    )
    for index, (point, row) in enumerate(list(store.records.items()), 1):
        if row["rm4d"] is None:
            store.save(
                point,
                rm4d=rmap.score(
                    target, store.grid.world(point), store.grid.rotation(point)
                ),
            )
        if index % 500 == 0 or index == len(store.records):
            logger.info("RM4D 排序 [{}/{}]", index, len(store.records))
            store.progress(
                stage="rm4d_ranking",
                ranking_index=index,
                ranking_total=len(store.records),
            )
    original = store.records[ORIGIN_POSE].get("baseline_result")
    if original is None:
        logger.info("去墙工况：原始 +Z 安装完整规划参考 [1/1]")
        store.progress(stage="origin_full_plan_reference", baseline_total=1)
        original = services.validate(PlacementCase(ORIGIN_POSE))
        save_baseline_result(store, ORIGIN_POSE, original)
    reference = origin_reference(original, prepared.required_regions)
    write_json(store.root / "origin_reference.json", reference)

    def screen_pending():
        groups = []
        for mount in range(6):
            groups.append(
                sorted(
                    (
                        p
                        for p, r in store.records.items()
                        if p[3] == mount and not store.relative_completed(r)
                    ),
                    key=lambda p: _rank(store.records[p]),
                )
            )
        done = sum(store.relative_completed(r) for r in store.records.values())
        # 各方向轮询，避免运行中断时只得到第一种安装方式的结果。
        for i in range(max(map(len, groups), default=0)):
            for group in groups:
                if i >= len(group):
                    continue
                point = group[i]
                limit = settings.search["relative_validation_limit"]
                if limit is not None and done >= limit:
                    return
                logger.info(
                    "全域位姿 [{}/{}]（总上限{}）安装{}，a/c/h={}",
                    done + 1,
                    len(store.records),
                    budget,
                    MOUNT_AXES[point[3]],
                    point[:3],
                )
                store.progress(
                    stage="relative_search",
                    current_query_id=point_id(point),
                    mount_axis=MOUNT_AXES[point[3]],
                    relative_index=done + 1,
                    relative_total=len(store.records),
                    max_query_positions=budget,
                )
                services.relative(point)
                done += 1

    screen_pending()
    refinement_truncated = False
    for level, step in enumerate(spec.refinement_steps_mm):
        plan_path = store.root / "search_levels" / f"{step}mm.json"
        if plan_path.exists():
            plan = read_json(plan_path)
        else:
            centers = []
            for mount in range(6):
                chosen = []
                for point in sorted(
                    (
                        p
                        for p, r in store.records.items()
                        if p[3] == mount and r.get("relative_coverage", 0) > 0
                    ),
                    key=lambda p: _rank(store.records[p]),
                ):
                    if all(
                        np.linalg.norm(
                            store.grid.world(point) - store.grid.world(other)
                        )
                        >= 2 * step
                        for other in chosen
                    ):
                        chosen.append(point)
                    if len(chosen) >= spec.refinement_centers_per_mount:
                        break
                centers.append(chosen if spec.refinement_centers_per_mount else [])
            proposals = []
            for i in range(max(map(len, centers), default=0)):
                for group in centers:
                    if i >= len(group):
                        continue
                    center = group[i]
                    for delta in product((-1, 0, 1), repeat=3):
                        point = tuple(center[j] + delta[j] * step for j in range(3)) + (
                            center[3],
                        )
                        if store.grid.allowed(point):
                            proposals.append(point)
            cap = len(store.records) + (budget - len(store.records)) // (
                len(spec.refinement_steps_mm) - level
            )
            plan = {
                "step_mm": step,
                "position_cap": cap,
                "centers": centers,
                "proposals": list(dict.fromkeys(proposals)),
            }
            write_json(plan_path, plan)
        for point in map(tuple, plan["proposals"]):
            if (
                point not in store.records
                and len(store.records) >= plan["position_cap"]
            ):
                refinement_truncated = True
                continue
            if not add(point, f"global_refinement_{step}mm"):
                refinement_truncated = True
        screen_pending()
    candidates = []
    for point, row in store.records.items():
        decision = candidate_decision(
            row, reference["retained_region_count"], prepared.required_regions
        )
        store.save(point, **decision)
        if decision["baseline_candidate_selected"]:
            candidates.append(point)
    candidates.sort(key=lambda p: _rank(store.records[p]))
    for rank, point in enumerate(candidates, 1):
        store.save(point, baseline_candidate_rank=rank)
    order = [ORIGIN_POSE, *[p for p in candidates if p != ORIGIN_POSE]]
    write_rows(
        store.root / "normal_reachability/full_plan_queue.csv",
        [store.records[p] for p in order],
    )
    store.progress(
        stage="baseline_full_plans",
        baseline_total=len(order),
        origin_reference_region_count=reference["retained_region_count"],
    )
    for index, point in enumerate(order, 1):
        if store.records[point].get("baseline_result") is not None:
            continue
        logger.info(
            "全域完整规划 [{}/{}] 安装{}，基座{}",
            index,
            len(order),
            MOUNT_AXES[point[3]],
            point[:3],
        )
        store.progress(
            baseline_index=index,
            current_query_id=point_id(point),
            mount_axis=MOUNT_AXES[point[3]],
        )
        result = services.validate(PlacementCase(point))
        save_baseline_result(store, point, result)
        if result.get("fatal_service_error"):
            raise IKServiceError("Phi 服务异常，工况证据已保存")
    windows, selected, _ = validate_windows(
        settings.search,
        store,
        seven_windows(store, prepared.required_regions),
        services,
    )
    missing = sum(not store.relative_completed(r) for r in store.records.values())
    summary = {
        "schema_version": 2,
        "analysis_id": store.root.name,
        "wall_s": time.perf_counter() - started,
        "search_mode": "global_six_axis_mounts",
        "excluded_obstacles": list(spec.excluded_obstacles),
        "initial_query_count": domain["coarse_pose_count"],
        "final_query_count": len(store.records),
        "max_query_positions": budget,
        "unique_translation_count": len({p[:3] for p in store.records}),
        "mount_pose_counts": dict(Counter(MOUNT_AXES[p[3]] for p in store.records)),
        "relative_evaluated_position_count": len(store.records) - missing,
        "normal_full_plan_position_count": sum(
            r.get("baseline_result") is not None for r in store.records.values()
        ),
        "origin_reference": reference,
        "retained_relative_candidate_count": len(candidates),
        "all_retained_candidates_evaluated": all(
            store.records[p].get("baseline_result") is not None for p in candidates
        ),
        "baseline_partial_position_count": sum(
            r["baseline_status"] == "partial" for r in store.records.values()
        ),
        "baseline_passed_position_count": sum(
            r["baseline_status"] == "passed" for r in store.records.values()
        ),
        "seven_window_count": len(windows),
        "seven_selected_base_count": len(selected),
        "seven_verified_passed_bases": [
            r["base_candidate_id"]
            for r in selected
            if r["real_scene_status"] == "passed"
        ],
        "resource_truncated": refinement_truncated or bool(missing),
        "refinement_budget_exhausted": refinement_truncated,
        "complete_coarse_domain_screened": all(
            store.relative_completed(r)
            for r in store.records.values()
            if "global_coarse_grid" in r["grid_sources"]
        ),
        "unknown_frontier_count": sum(
            r["relative_status"] == "unresolved" for r in store.records.values()
        ),
        "complete_full_grid_validation": all(
            r.get("baseline_result") is not None for r in store.records.values()
        ),
        "continuous_domain_exhaustively_proven": False,
        "full_cycle_status": "unknown_movej_path",
        "cache": services.cache_snapshot(),
        "robot_model": "latest_project_urdf",
        "controller_connections": 0,
        "motion_commands_sent": 0,
        "normal_map_preserved": True,
    }
    write_rows(
        store.root / "normal_reachability/candidate_status.csv",
        list(store.records.values()),
    )
    write_json(
        store.root / "frontier_status.json",
        {
            "mode": "global_urdf_bound",
            "refinement_budget_exhausted": refinement_truncated,
            "unknown_frontiers_are_not_infeasibility_proof": True,
            "domain_file": "pose_search_domain.json",
        },
    )
    write_json(store.root / "summary.json", summary)
    store.progress(stage="completed", summary=summary)
    return summary
