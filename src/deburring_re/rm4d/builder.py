"""rm4d.builder：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
import math
from pathlib import Path
import time
from typing import Any
import numpy as np
from loguru import logger
from deburring_re.configuration import AnalysisError
from deburring_re.infrastructure.io import file_digest, save_npz, write_json
from deburring_re.rm4d.coordinates import coordinates
from deburring_re.rm4d.artifacts import map_identity
from deburring_re.preprocess.symmetry import check_symmetry


def build_map(
    model: Any, identity: dict[str, Any], configuration: dict[str, Any], path: Path
) -> dict[str, Any]:
    """用实际项目FK构建独立地图，流式合批，不包含任何环境通过结论。"""
    meta = map_identity(configuration, identity)
    rng = np.random.default_rng(configuration["random_seed"])
    probes = rng.uniform(model.lower_limits, model.upper_limits, size=(32, 6))
    map_base = np.asarray(identity["t_robot_base_rm4d_base_m"])
    map_inverse = np.linalg.inv(map_base)
    symmetry = check_symmetry(model, map_inverse, probes)
    resolution = configuration["resolution_mm"]
    angle = math.radians(configuration["angle_resolution_deg"])
    shape = (
        (configuration["z_limits_mm"][1] - configuration["z_limits_mm"][0])
        // resolution,
        180 // configuration["angle_resolution_deg"],
        (configuration["xy_limits_mm"][1] - configuration["xy_limits_mm"][0])
        // resolution,
        (configuration["xy_limits_mm"][1] - configuration["xy_limits_mm"][0])
        // resolution,
    )
    observed = np.zeros(shape, dtype=bool)
    start = time.perf_counter()
    inside_count = 0
    low = np.array(
        [
            configuration["z_limits_mm"][0],
            0,
            configuration["xy_limits_mm"][0],
            configuration["xy_limits_mm"][0],
        ]
    )
    steps = np.array([resolution, angle, resolution, resolution])
    for offset in range(0, configuration["sample_count"], configuration["batch_size"]):
        count = min(configuration["batch_size"], configuration["sample_count"] - offset)
        q = rng.uniform(model.lower_limits, model.upper_limits, size=(count, 6))
        index = np.floor(
            (coordinates(map_inverse @ model.forward_batch(q)) - low) / steps
        ).astype(int)
        index[:, 1] = np.minimum(index[:, 1], shape[1] - 1)
        valid = np.all((index >= 0) & (index < np.asarray(shape)), axis=1)
        observed[tuple(index[valid].T)] = True
        inside_count += int(valid.sum())
        if offset % (configuration["batch_size"] * 20) == 0:
            logger.info(
                "A12 RM4D采样 {}/{}，命中格数{}",
                offset + count,
                configuration["sample_count"],
                int(observed.sum()),
            )
    meta.update(
        sample_count=configuration["sample_count"],
        samples_inside_map=inside_count,
        observed_cell_count=int(observed.sum()),
        build_wall_s=time.perf_counter() - start,
        rotational_symmetry_check="passed_on_project_fk",
        symmetry_evidence=symmetry,
        unobserved_semantics="unknown_not_infeasible",
    )
    save_npz(path, observed=observed)
    from deburring_re.infrastructure.io import file_digest

    meta["array_sha256"] = file_digest(path)
    write_json(path.with_suffix(".json"), meta)
    return meta
