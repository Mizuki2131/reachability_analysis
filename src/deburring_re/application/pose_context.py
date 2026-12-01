"""全域安装方向分析的共享准备，不重复运行六次感知。"""

from dataclasses import replace
import numpy as np
from loguru import logger
from deburring_re.preprocess.task import prepare_scene
from deburring_re.search.pose_domain import create_domain
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.infrastructure.io import read_json, write_json, digest
from deburring_re.validation.scene import pose_search_obstacles


def prepare_pose_context(settings, config, model, obstacles, output):
    spec = settings.pose_search
    prepared = prepare_scene(config, settings, output)
    obstacles = pose_search_obstacles(obstacles, spec)
    grid, points, domain = create_domain(
        prepared, model, config, obstacles, spec, settings.search["max_query_positions"]
    )
    path = output / "pose_search_domain.json"
    if path.exists() and digest(read_json(path)) != digest(domain):
        raise ValueError("恢复时实际全域搜索边界改变，拒绝混用")
    write_json(path, domain)
    store = ResultStore(output, grid)
    for point in points:
        store.register(point, "global_coarse_grid")
    store.register((0, 0, 0, 0), "origin_full_plan_reference")
    store.progress(
        stage="pose_domain_ready",
        initial_position_count=len(points),
        max_query_positions=settings.search["max_query_positions"],
        coarse_step_mm=domain["coarse_step_mm"],
        mount_count=6,
    )
    manifest = read_json(output / "manifest.json")
    manifest.update(
        search_mode="global_six_axis_mounts",
        mount_orientations=domain["mounts"],
        initial_world_aabb_mm={
            "min": domain["world_bounds_mm"][0],
            "max": domain["world_bounds_mm"][1],
        },
        excluded_obstacles=list(spec.excluded_obstacles),
        floor_z_world_mm=spec.floor_z_world_mm,
        cartesian_geometry_reference="fixed_scene_world_then_transform_to_candidate_base",
    )
    write_json(output / "manifest.json", manifest)
    logger.info(
        "六方向全域：{} 个粗扫位姿，{}mm 步长；细化后上限{}，世界范围{}",
        len(points),
        domain["coarse_step_mm"],
        settings.search["max_query_positions"],
        domain["world_bounds_mm"],
    )
    return prepared, grid, store, obstacles, domain


def display_obstacles(obstacles, grid):
    # 地面物理体覆盖整个可能运动空间；展示时截取搜索域，避免10m地面撑大坐标轴。
    items = []
    for item in obstacles.obstacles:
        if item.name == "ground":
            low, high = np.asarray(grid.world_bounds)
            item = replace(
                item,
                corner_a_mm=(
                    float(low[0] - 100),
                    float(low[1] - 100),
                    grid.spec.floor_z_world_mm - 25,
                ),
                corner_b_mm=(
                    float(high[0] + 100),
                    float(high[1] + 100),
                    grid.spec.floor_z_world_mm,
                ),
            )
        items.append(item)
    return replace(obstacles, obstacles=tuple(items))
