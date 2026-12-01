"""有限 GPU 集成：一次感知，六方向真实几何换系与真实场景碰撞查询。

从 Work 根运行上游环境的 python -B CODE/deburring_re/tests/integration_six_mount.py。
几何起点使用同一 W 系夹具，验证刚体换系；不声称该夹具是各方向的安全关节 FK。
实际安全关节完整链另由 mounts_smoke.yaml 验证。
"""

from dataclasses import replace
import gc
import hashlib

import numpy as np

from deburring_re.configuration import ROOT, load_settings
from deburring_re.application.workflow import new_output, preflight
from deburring_re.preprocess.task import prepare_scene
from deburring_re.search.pose_domain import create_domain
from deburring_re.search.mounts import MOUNT_AXES, mount_rotation
from deburring_re.validation.scene import (
    translated_config,
    translated_perception,
    translated_obstacles,
    pose_search_obstacles,
    placement_contacts,
)
from deburring_re.adapters.upstream.world_geometry import WorldGeometryPlanner
from deburring_re.adapters.upstream.geometry_recovery import GeometryRecoveryRunner
from deburring_re.adapters.upstream.collision import AnalysisCollisionGate
from deburring_re.infrastructure.io import write_json


def main():
    from ai_trim.configuration.environment_obstacles import (
        load_environment_obstacles_config,
    )
    from ai_trim.planning import TrimPlannerDiagnostics
    import torch

    settings = load_settings(ROOT / "config/analysis_mounts_no_wall.yaml")
    output = new_output(settings, "six_mount_frame_validation")
    report, config, _, model, urdf, _ = preflight(
        settings, require_gpu=True, run_phi=False, output=output
    )
    prepared = prepare_scene(config, settings, output)
    obstacles = pose_search_obstacles(
        load_environment_obstacles_config(
            settings.project / "config/environment_obstacles.yaml"
        ),
        settings.pose_search,
    )
    grid, points, domain = create_domain(
        prepared, model, config, obstacles, settings.pose_search, 20000
    )
    write_json(output / "pose_search_domain.json", domain)
    b = np.array([200.0, 0.0, 400.0])
    world_config = translated_config(
        config, np.zeros(3), 0, np.eye(3), grid.planning_workspace_world_bounds
    )
    world_safe = np.asarray(report["safe_fk_matrix_m"]).copy()
    world_safe[:3, 3] *= 1000
    reference = None
    records = []
    for mount, axis in enumerate(MOUNT_AXES):
        r = mount_rotation(mount)
        local_config = translated_config(
            config, b, 0, r, grid.planning_workspace_world_bounds
        )
        local_config, current_obstacles = placement_contacts(
            local_config, obstacles, b, r, settings.pose_search.floor_z_world_mm
        )
        local_obstacles = translated_obstacles(current_obstacles, b, r)
        local_perception = translated_perception(prepared.perception, b, r)
        adapter = WorldGeometryPlanner(world_config, b, r)
        folder = output / f"mount_{mount}"
        recovery = GeometryRecoveryRunner(
            adapter.plan_from_perception,
            folder / "geometry_recovery",
            failure_transform=adapter.failure_to_base,
        )
        local_safe = adapter.base_from_world @ world_safe
        result = recovery.plan_geometry(
            prepared.frame,
            local_perception,
            t_robot_base_controller_tcp_current=local_safe,
            t_robot_base_controller_tcp_global_safe=local_safe,
            ik_path_rejections=(),
            diagnostics=TrimPlannerDiagnostics(),
            after_conveyor=None,
        )
        paths = {
            s.segment_id: adapter.world_from_base @ s.t_robot_base_tool
            for s in result.plan.segments
        }
        if reference is None:
            reference = paths
        assert paths.keys() == reference.keys()
        for key in paths:
            np.testing.assert_allclose(paths[key], reference[key], rtol=0.0, atol=1e-8)
        core = adapter.collision_core_ranges(result.plan)
        segments = {s.segment_id: s for s in result.plan.segments}
        for key, value in core["segment_pose_sha256"].items():
            assert (
                value
                == hashlib.sha256(segments[key].t_robot_base_tool.tobytes()).hexdigest()
            )
        gate = AnalysisCollisionGate(
            local_config, result.perception, urdf, environment_obstacles=local_obstacles
        )
        passed = gate.check_candidates(
            np.asarray(report["safe_q_rad"])[None], clearance_mm=0.0
        )
        assert passed.shape == (1,)
        records.append(
            {
                "mount_axis": axis,
                "base_rotation_world": r.tolist(),
                "geometry_world_invariance": "passed",
                "segment_count": len(paths),
                "collision_query_status": "completed",
                "configured_safe_state_environment_passed": bool(passed[0]),
                "plane_normal_base": result.perception.support_plane.normal_robot_base.tolist(),
            }
        )
        write_json(
            output / "validation.json",
            {
                "scope": "six_mount_real_geometry_and_environment_queries",
                "full_planning_proof": False,
                "coarse_pose_count": len(points),
                "records": records,
            },
        )
        adapter.close()
        del gate, adapter
        gc.collect()
        torch.cuda.empty_cache()
    print(output)


if __name__ == "__main__":
    main()
