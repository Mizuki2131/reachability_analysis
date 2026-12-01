"""在同一离散安装方向内派生七档窗口，非零偏移始终实际场景复核。"""

from pathlib import Path
from typing import Any
from loguru import logger
from deburring_re.contracts import PlacementCase, IKServiceError as PhiServiceError
from deburring_re.infrastructure.io import read_json, write_json
from deburring_re.infrastructure.tables import write_rows
from deburring_re.search.grid import point_id
from deburring_re.search.scheduler import _rank, save_baseline_result


def validate_windows(s, store, windows, services):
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
            store.records[tuple(row.get("position_key", row["position_ach_mm"]))][
                "baseline_status"
            ]
            != "passed",
            _rank(
                store.records[tuple(row.get("position_key", row["position_ach_mm"]))]
            ),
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
        point = tuple(item.get("position_key", item["position_ach_mm"]))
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
    return windows, selected, offset_rows
