"""预估初始位置地图与七档窗口数量，自适应外扩规模需由实际可达性决定。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from deburring_re.configuration import ROOT


def axis_count(low: int, high: int, step: int) -> int:
    """统计包含端点的规则网格数量，拒绝不对齐的边界。"""
    if step <= 0 or low > high or (high - low) % step:
        raise ValueError("范围或步长无效，边界须与步长对齐")
    return (high - low) // step + 1


def main() -> int:
    """生成候选计数、查询网格计数及位置参数基，保持原场景姿态约束。"""
    config_path = ROOT / "config/base_search_estimate.yaml"
    scene_path = ROOT / "config/scene.yaml"
    model_path = ROOT / "model/scene_model.json"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scene = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
    model = json.loads(model_path.read_text(encoding="utf-8"))
    if (
        config["schema_version"] != 3
        or config["parameterization"] != "camera_x_horizontal_cross_world_z"
        or config["boundary_policy"] != "adaptive_verified_frontier"
        or scene["base_placement"]["mode"] != "translation_only"
        or not np.array_equal(
            scene["base_placement"]["fixed_rotation_delta_matrix"], np.eye(3)
        )
    ):
        raise ValueError("仅接受固定朝向的三平移参数网格")
    matrix = np.asarray(model["T_robot_base_mecheye_camera_matrix_mm"])
    u = matrix[:3, 0]
    v = np.array([-u[1], u[0], 0.0])
    v /= np.linalg.norm(v)
    basis = np.column_stack((u, v, [0.0, 0.0, 1.0]))
    offsets = scene["translation_sweep"]["offsets_mm"]
    if offsets != list(range(-150, 151, 50)):
        raise ValueError("本次预估要求原七档工件偏移")
    limits = [config["parameter_limits_mm"][axis] for axis in ("a", "c", "h")]
    if not all(isinstance(value, int) for pair in limits for value in pair):
        raise ValueError("本计数器的范围必须用整数mm")
    rows = []
    for grid in config["grids"]:
        steps = grid["step_ach_mm"]
        if len(steps) != 3 or not all(isinstance(step, int) for step in steps):
            raise ValueError("三个步长必须用整数mm")
        counts = [axis_count(*pair, step) for pair, step in zip(limits, steps)]
        # 工件偏移50mm须精确落在查询网格上。100mm的a轴需补入50mm中间层。
        query_step_a = math.gcd(steps[0], 50)
        query_counts = [axis_count(*limits[0], query_step_a), *counts[1:]]
        # 仅统计初始域完整窗口；实际可达边界的增量外扩由分析器实施。
        first_index = max(0, math.ceil(max(offsets) / steps[0]))
        last_index = min(
            counts[0] - 1,
            math.floor((limits[0][1] - limits[0][0] + min(offsets)) / steps[0]),
        )
        center_count_a = max(0, last_index - first_index + 1)
        center_counts = [center_count_a, *counts[1:]]
        center_limits_a = (
            [
                limits[0][0] + first_index * steps[0],
                limits[0][0] + last_index * steps[0],
            ]
            if center_count_a
            else None
        )
        rows.append(
            {
                "name": grid["name"],
                "step_ach_mm": steps,
                "base_center_counts_ach": counts,
                "base_center_count": math.prod(counts),
                "query_step_ach_mm": [query_step_a, *steps[1:]],
                "normal_map_point_count": math.prod(query_counts),
                "query_limits_a_mm": limits[0],
                "window_eligible_counts_ach": center_counts,
                "window_eligible_center_count": math.prod(center_counts),
                "window_center_a_limits_mm": center_limits_a,
                "naive_seven_combination_count": len(offsets) * math.prod(counts),
            }
        )
    domain_corners = (
        np.array([[a, c, h] for a in limits[0] for c in limits[1] for h in limits[2]])
        @ basis.T
    )
    result = {
        "schema_version": 3,
        "scope": config["scope"],
        "evaluation": "arithmetic_estimate_only",
        "count_scope": "initial_domain_before_adaptive_expansion",
        "parameterization": config["parameterization"],
        "boundary_policy": config["boundary_policy"],
        "position_basis_columns_ach_in_scene_world": basis.tolist(),
        "base_rotation_delta_matrix": np.eye(3).tolist(),
        "parameter_limits_mm": config["parameter_limits_mm"],
        "world_domain_aabb_mm": {
            "min": domain_corners.min(axis=0).tolist(),
            "max": domain_corners.max(axis=0).tolist(),
        },
        "offsets_camera_x_mm": offsets,
        "grids": rows,
        "rm4d_filtered_candidate_count": None,
        "phi_validated_candidate_count": None,
        "final_query_count_after_adaptive_expansion": None,
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                config_path,
                scene_path,
                model_path,
                Path(__file__),
            )
        },
    }
    output = ROOT / "model/base_search_estimate.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (ROOT / "model/base_search_estimate.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "grid",
                "base_center_count",
                "normal_map_point_count",
                "window_eligible_center_count",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["name"],
                    row["base_center_count"],
                    row["normal_map_point_count"],
                    row["window_eligible_center_count"],
                ]
            )
    for row in rows:
        print(
            f"{row['name']}: 基座中心{row['base_center_count']}，"
            f"初始域常规查询点{row['normal_map_point_count']}，"
            f"可容纳七档完整窗口的中心{row['window_eligible_center_count']}（尚未判定可达性）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
