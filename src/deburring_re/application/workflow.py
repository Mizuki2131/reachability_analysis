"""离线分析生命周期：输入冻结、常驻Phi、位置搜索和最终报告。"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import importlib.metadata
import importlib.util
from itertools import product
from pathlib import Path
import shlex
import sys
import traceback
from typing import Any

import numpy as np
from loguru import logger

from deburring_re.search.scheduler import run_search
from deburring_re.infrastructure.cache import SessionCache
from deburring_re.search.policies import ORIGIN
from deburring_re.configuration import AnalysisError, ROOT, Settings
from deburring_re.validation.outcomes import exception_details
from deburring_re.search.grid import PositionGrid
from deburring_re.infrastructure.io import (
    digest,
    file_digest,
    read_json,
    write_json,
)
from deburring_re.adapters.kinematics import project_model
from deburring_re.adapters.phi.bridge import PhiBridge
from deburring_re.adapters.phi.provider import PhiProvider
from deburring_re.infrastructure.result_store import ResultStore, utc_now
from deburring_re.rm4d.queries import ReachabilityMap
from deburring_re.rm4d.builder import build_map
from deburring_re.adapters.upstream.configuration import load_runtime_config
from deburring_re.preprocess.task import prepare_scene
from deburring_re.infrastructure.identity import source_identity
from deburring_re.adapters.upstream import verify_upstream_baseline
from deburring_re.reporting.export import build_report
from deburring_re.adapters.upstream.visual_assets import save_visual_assets


def remove_log_sink(sink: int) -> None:
    """兼容PointDINO重建全局Loguru配置后已移除的本轮sink。"""
    try:
        logger.remove(sink)
    except ValueError:
        pass


def new_output(settings: Settings, prefix: str) -> Path:
    """每轮新建独立目录，默认不读取历史计算结果。"""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return (ROOT / settings.raw["output_root"] / f"{prefix}_{stamp}").resolve()


def runtime_environment() -> dict[str, Any]:
    """记录实际包版本，不将原项目锁文件等同于当前环境已同步。"""
    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[name] = distribution.version
    import torch

    return {
        "python": sys.version,
        "packages": packages,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }


def preflight(
    settings: Settings,
    *,
    require_gpu: bool,
    run_phi: bool = True,
    output: Path | None = None,
) -> tuple[dict[str, Any], Any, Any, Any, str, dict[str, Any]]:
    """使用真实配置、真实模型和已授权Phi检查，不连接现场设备。"""
    adapter_baseline = verify_upstream_baseline(settings.project)
    directory = new_output(settings, "preflight") if output is None else output
    config, execution = load_runtime_config(settings, directory)
    model, urdf, identity = project_model(
        settings.project, config.motion_planning.jaka_a12_limits_path
    )
    environment = runtime_environment()
    issues = []
    if not environment["cuda_available"]:
        issues.append("当前进程无可用CUDA；完整cuRobo场景规划需要可用NVIDIA驱动/GPU")
    from ai_trim.configuration.environment_obstacles import (
        load_environment_obstacles_config,
    )
    from ai_trim.planning.collision.self_collision import (
        load_cached_self_collision_checker,
    )

    checker = load_cached_self_collision_checker(
        settings.project / "data/description/jaka_a12.urdf",
        config.tool,
        urdf,
        clearance_mm=config.collision.self_collision_clearance_mm,
        numerical_margin_mm=config.collision.outward_margin_mm,
        backend=config.collision.self_collision_backend,
    )
    safe = np.deg2rad(
        config.motion_planning.global_safe_joint_target.target_joint_position_deg
    )
    self_result = checker.check(safe[None])
    if not self_result.passed.all():
        issues.append(
            "当前配置安全关节与新工具未通过项目模型自碰撞，完整周期起点不可直接使用"
        )
    report = {
        "schema_version": 1,
        "time_utc": utc_now(),
        "configuration": "latest_current_configuration_with_local_tool_override",
        "upstream_adapter_baseline": adapter_baseline,
        "baseline_translation_camera_mm": config.conveyor.translation_mm.tolist(),
        "tool": {
            "base_length_mm": float(np.linalg.norm(config.tool.base_to_bend_vector_mm)),
            "tip_length_mm": float(np.linalg.norm(config.tool.bend_to_tip_vector_mm)),
            "base_diameter_mm": config.tool.base_cylinder_diameter_mm,
            "tip_diameter_mm": config.tool.tip_cylinder_diameter_mm,
        },
        "robot_identity": identity,
        "environment": environment,
        "safe_q_rad": safe.tolist(),
        "safe_fk_matrix_m": model.forward(safe).tolist(),
        "safe_self_collision": {
            "passed": bool(self_result.passed[0]),
            "pairs": self_result.pairs[0],
            "unresolved_count": self_result.unresolved_count,
        },
        "issues": issues,
        "controller_connections": 0,
        "motion_commands_sent": 0,
    }
    # 现有地图与运行入口使用同一个加载器校验，不能只核验 URDF 后就报告就绪。
    map_path = settings.map_path
    if not map_path.exists() and not map_path.with_suffix(".json").exists():
        report["rm4d"] = {
            "status": "missing_will_build_on_run",
            "path": str(map_path),
        }
    else:
        rebuild_command = (
            f"bash {shlex.quote(str(ROOT / 'run.sh'))} --config "
            f"{shlex.quote(str(settings.path))} build-map"
        )
        try:
            checked_map = ReachabilityMap(
                map_path, identity, settings.map_spec.parameters()
            )
        except (AnalysisError, OSError, ValueError, KeyError) as exc:
            report["rm4d"] = {
                "status": "incompatible",
                "path": str(map_path),
                "reason": str(exc),
                "rebuild_command": rebuild_command,
            }
            issues.append(f"RM4D地图不可用：{exc}。重建命令：{rebuild_command}")
        else:
            report["rm4d"] = {
                "status": "compatible",
                "path": str(map_path),
                "model_sha256": checked_map.meta["model_sha256"],
                "array_sha256": checked_map.meta["array_sha256"],
            }
    if run_phi:
        bridge = PhiBridge(settings, directory / "phi")
        try:
            report["phi_service"] = bridge.identity
            cache = SessionCache(settings.raw["cache_max_bytes"], identity["sha256"])
            provider = PhiProvider(
                bridge,
                cache,
                model,
                config.geometry.robot_base_frame_id,
                config.motion_planning.max_position_error_mm,
                config.motion_planning.max_orientation_error_rad,
                directory / "phi",
            )
            from deburring_re.adapters.upstream.poses import (
                pose_from_matrix_mm,
            )

            matrix = model.forward(safe)
            matrix[:3, 3] *= 1000
            roots = provider.roots(
                pose_from_matrix_mm(matrix, config.geometry.robot_base_frame_id)
            )
            report["configured_safe_target_phi_project_fk_root_count"] = len(roots)
            report["phi_nominal_safe_fk"] = bridge.request("fk", q_rad=safe.tolist())[
                "matrix_mm"
            ]
            if not roots:
                issues.append("指定Phi返回根未能匹配项目URDF安全点；查看逐根校正诊断")
        finally:
            bridge.close()
    report["run_requirements_satisfied"] = bool(not issues)
    report["preflight_output"] = str(directory)
    write_json(directory / "preflight.json", report)
    if require_gpu and issues:
        raise AnalysisError("；".join(issues) + f'。详见{directory / "preflight.json"}')
    return report, config, execution, model, urdf, identity


def build_project_map(settings: Settings) -> dict[str, Any]:
    """地图只需项目FK与CPU，构建过程不要求控制器或GPU。"""
    model, _, identity = project_model(settings.project)
    metadata = build_map(
        model, identity, settings.map_spec.parameters(), settings.map_path
    )
    logger.info("A12地图已保存：{}", settings.map_path)
    return metadata


def analyze(
    settings: Settings, resume: Path | None = None, *, plan_only: bool = False
) -> Path:
    """从零或显式恢复同身份结果，失败和中断仍生成可浏览报告。"""
    if plan_only and settings.pose_search is None:
        raise AnalysisError("--plan-only 当前用于六方向全域候选预览")
    output = new_output(settings, "analysis") if resume is None else resume.resolve()
    if resume is not None and not (output / "manifest.json").is_file():
        raise AnalysisError("恢复目录没有有效分析manifest")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".analysis.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AnalysisError("该结果目录已有分析进程运行，不能同时恢复") from exc
        return _analyze(settings, resume, output, plan_only=plan_only)


def _analyze(
    settings: Settings, resume: Path | None, output: Path, *, plan_only: bool = False
) -> Path:
    """在结果目录独占锁保护下执行分析。"""
    # 拒绝恢复必须先于修改原结果目录，旧配置和失败证据保持原身份。
    if resume is not None:
        path = output / "manifest.json"
        if not path.is_file():
            raise AnalysisError("恢复目录没有有效分析manifest")
        previous = read_json(path)
        current = source_identity(settings)
        if (
            previous.get("source_identity", {}).get("sha256") != current["sha256"]
            or previous.get("analysis_configuration") != settings.raw
        ):
            raise AnalysisError(
                "恢复输入/源码/配置身份不一致，原结果未修改；请新建分析"
            )
        if (
            not settings.map_path.is_file()
            or file_digest(settings.map_path) != previous["rm4d"]["array_sha256"]
        ):
            raise AnalysisError("恢复所需RM4D身份不一致，原结果未修改")
    output.mkdir(parents=True, exist_ok=True)
    sink = logger.add(str(output / "analysis.log"), encoding="utf-8", level="INFO")
    bridge = None
    store = None
    cache = None
    pose_store = None
    error = None
    stage = "preflight"
    try:
        # 完整查询前先校验GPU/新工具/原配置；Phi由后续本次常驻服务统一初始化。
        report, config, execution, model, urdf, identity = preflight(
            settings, require_gpu=True, run_phi=False, output=output
        )
        stage = "input_identity"
        inputs = source_identity(settings)
        if not settings.map_path.exists():
            build_map(
                model, identity, settings.map_spec.parameters(), settings.map_path
            )
        rmap = ReachabilityMap(
            settings.map_path, identity, settings.map_spec.parameters()
        )
        map_sha = rmap.meta["array_sha256"]
        combined = digest(
            {
                "sources": inputs["sha256"],
                "model": identity["sha256"],
                "rm4d": map_sha,
                "analysis": settings.raw,
            }
        )
        manifest_path = output / "manifest.json"
        if resume is not None:
            if (
                not manifest_path.exists()
                or read_json(manifest_path)["identity_sha256"] != combined
            ):
                raise AnalysisError(
                    "恢复输入/源码/模型/地图身份不一致；请新建分析，不能混用旧结果"
                )
        else:
            write_json(
                manifest_path,
                {
                    "schema_version": 1,
                    "analysis_id": output.name,
                    "created_utc": utc_now(),
                    "identity_sha256": combined,
                    "source_identity": inputs,
                    "upstream_adapter_baseline": report["upstream_adapter_baseline"],
                    "robot_identity": identity,
                    "rm4d": rmap.meta,
                    "analysis_configuration": settings.raw,
                    "baseline_translation_camera_mm": config.conveyor.translation_mm.tolist(),
                    "base_rotation_delta_matrix": np.eye(3),
                    "required_region_scope": settings.search["required_region_scope"],
                    "whole_grid_full_planning_policy": "all_retained_candidates_including_partial_above_origin_reference",
                    "controller_connections": 0,
                    "motion_commands_sent": 0,
                },
            )
        write_json(output / "environment_versions.json", report["environment"])
        from ai_trim.configuration.environment_obstacles import (
            load_environment_obstacles_config,
        )

        obstacles = load_environment_obstacles_config(
            settings.project / "config/environment_obstacles.yaml"
        )
        domain = None
        if settings.pose_search is not None:
            from deburring_re.application.pose_context import prepare_pose_context

            prepared, grid, store, obstacles, domain = prepare_pose_context(
                settings, config, model, obstacles, output
            )
        else:
            grid = PositionGrid.create(
                config.geometry.t_robot_base_mecheye_camera,
                settings.search["step_ach_mm"],
                settings.search["guard_limits_ach_mm"],
            )
            store = ResultStore(output, grid)
            initial = grid.initial(settings.search["initial_limits_ach_mm"])
            if len(set(initial) | {ORIGIN}) > settings.search["max_query_positions"]:
                raise AnalysisError(
                    "max_query_positions小于初始域加原点参考；请扩大资源限额或调粗初始网格"
                )
            store.register(ORIGIN, "origin_full_plan_reference")
            for point in initial:
                store.register(point, "initial_query_grid")
            store.progress(
                stage="shared_perception",
                initial_position_count=len(initial),
                max_query_positions=settings.search["max_query_positions"],
            )
            logger.info(
                "分析目录：{}；初始{}点，已保存完成{}点，当前阶段：共享感知准备",
                output,
                len(initial),
                sum(store.relative_completed(row) for row in store.records.values()),
            )
            corners = np.asarray(
                [
                    grid.world(tuple(point))
                    for point in product(*settings.search["initial_limits_ach_mm"])
                ]
            )
            manifest = read_json(manifest_path)
            manifest["initial_world_aabb_mm"] = {
                "min": corners.min(axis=0).tolist(),
                "max": corners.max(axis=0).tolist(),
            }
            write_json(manifest_path, manifest)
            stage = "shared_perception"
            prepared = prepare_scene(config, settings, output)
        remove_log_sink(sink)
        sink = logger.add(str(output / "analysis.log"), encoding="utf-8", level="INFO")
        visual_obstacles = obstacles
        if domain is not None:
            from deburring_re.application.pose_context import display_obstacles

            visual_obstacles = display_obstacles(obstacles, grid)
        save_visual_assets(settings, config, visual_obstacles, output)
        if plan_only:
            store.progress(stage="pose_domain_ready")
        else:
            cache = SessionCache(settings.raw["cache_max_bytes"], combined)
            bridge = PhiBridge(settings, output / "phi")
            write_json(output / "phi/service_identity.json", bridge.identity)
            provider = PhiProvider(
                bridge,
                cache,
                model,
                config.geometry.robot_base_frame_id,
                config.motion_planning.max_position_error_mm,
                config.motion_planning.max_orientation_error_rad,
                output / "phi",
            )
            from deburring_re.infrastructure.pose_store import PoseCheckStore
            from deburring_re.application.refinement import create_pose_refiner

            pose_spec = settings.pose_cache_spec
            if pose_spec.enabled:
                pose_store = PoseCheckStore((ROOT / pose_spec.path).resolve())
            pose_refiner = create_pose_refiner(
                config,
                urdf,
                provider,
                cache,
                store=pose_store,
                settings=settings,
                model_identity=identity,
            )
            write_json(
                output / "pose_check_identity.json",
                {
                    "identity": pose_refiner.identity,
                    "cache_enabled": pose_spec.enabled,
                    "scope": "kinematic_limits_self_only",
                },
            )
            stage = "position_search"
            from deburring_re.application.services import search_services

            services = search_services(
                settings,
                store,
                prepared,
                config,
                execution,
                obstacles,
                urdf,
                provider,
                cache,
                pose_refiner=pose_refiner,
            )
            if domain is None:
                run_search(settings.search_spec, store, prepared, services, rmap)
            else:
                from deburring_re.search.pose_scheduler import run_pose_search

                run_pose_search(settings, store, prepared, services, rmap, domain)
        if source_identity(settings)["sha256"] != inputs["sha256"]:
            raise AnalysisError(
                "分析过程中模型/源码/配置改变；已保存结果保留，但本轮身份不可合并"
            )
    except BaseException as exc:
        error = exc
        write_json(output / "failure.json", exception_details(exc, stage))
        (output / "exception.log").write_text(
            "".join(traceback.format_exception(exc)), encoding="utf-8"
        )
        if store is not None:
            for point, row in store.records.items():
                if row["run_state"] == "running":
                    failure = exception_details(exc, stage)
                    store.save(
                        point,
                        run_state=(
                            "interrupted"
                            if isinstance(exc, KeyboardInterrupt)
                            else "completed"
                        ),
                        failure=failure,
                        primary_reason=failure["primary_reason"],
                        planning_status=failure["planning_status"],
                    )
                    if row["attempts"]:
                        path = output / row["attempts"][-1]["path"]
                        if not (path / "failure.json").exists():
                            write_json(path / "failure.json", failure)
            store.progress(
                stage="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                error=str(exc),
            )
    finally:
        if bridge is not None:
            bridge.close()
        if cache is not None:
            write_json(output / "cache_statistics.json", cache.snapshot())
        if pose_store is not None:
            write_json(
                output / "pose_check_cache_statistics.json", pose_store.snapshot()
            )
            pose_store.close()
        # 汇总失败不删除任何正常位置结果，也不能覆盖原规划异常。
        if (output / "normal_reachability").exists():
            try:
                stage = "visualization"
                index = build_report(output)
                logger.info("离线结果可视化：{}", index)
            except Exception as exc:
                write_json(
                    output / "visualization_failure.json",
                    exception_details(exc, "visualization"),
                )
                if error is None:
                    error = exc
        remove_log_sink(sink)
    if error is not None:
        raise error
    return output
