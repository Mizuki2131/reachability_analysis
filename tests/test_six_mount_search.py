"""六方向搜索的几何、场景、预算、恢复和世界坐标报告验证。"""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from deburring_re.configuration import ROOT, load_settings
from deburring_re.contracts import SearchServices
from deburring_re.infrastructure.io import save_npz, write_json
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.preprocess.targets import tcp_to_eef
from deburring_re.search.mounts import mount_rotation, MOUNT_AXES
from deburring_re.search.grid import point_id, window
from deburring_re.search.pose_domain import create_domain
from deburring_re.search.pose_scheduler import run_pose_search
from deburring_re.search.windows import seven_windows
from deburring_re.validation.scene import (
    translated_config,
    translated_obstacles,
    translated_perception,
    pose_search_obstacles,
    placement_contacts,
)
from deburring_re.reporting.projection import _case_details


class MountGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deburring_re.adapters.upstream.configuration import load_runtime_config
        from deburring_re.adapters.kinematics import project_model
        from ai_trim.configuration.environment_obstacles import (
            load_environment_obstacles_config,
        )

        cls.temporary = TemporaryDirectory()
        cls.settings = load_settings(ROOT / "config/mounts_smoke.yaml")
        cls.config, _ = load_runtime_config(cls.settings, Path(cls.temporary.name))
        cls.model, _, _ = project_model(
            cls.settings.project, cls.config.motion_planning.jaka_a12_limits_path
        )
        cls.obstacles = load_environment_obstacles_config(
            cls.settings.project / "config/environment_obstacles.yaml"
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def task(self):
        targets = np.repeat(np.eye(4)[None], 2, axis=0)
        targets[:, :3, 3] = [[0, -500, 100], [200, -400, 100]]
        return SimpleNamespace(ee_targets_mm=targets, required_regions=("a", "b", "c"))

    def domain(self):
        return create_domain(
            self.task(),
            self.model,
            self.config,
            self.obstacles,
            self.settings.pose_search,
            6,
        )

    def test_six_rotations_are_proper_and_match_the_declared_axis(self):
        axes = [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        for i, axis in enumerate(axes):
            r = mount_rotation(i)
            np.testing.assert_array_equal(r.T @ r, np.eye(3))
            np.testing.assert_array_equal(r[:, 2], axis)
            self.assertEqual(np.linalg.det(r), 1.0)

    def test_complete_tcp_transform_round_trip_for_every_mount(self):
        tool = self.config.tool.t_robot_ee_tool
        tcp = np.repeat(np.eye(4)[None], 2, axis=0)
        tcp[:, :3, 3] = [[400, 200, 500], [300, -500, 100]]
        b = np.array([100, -200, 300])
        for i in range(6):
            r = mount_rotation(i)
            eef = tcp_to_eef(tcp, tool, b, r)
            world = np.eye(4)
            world[:3, :3] = r
            world[:3, 3] = b
            np.testing.assert_allclose(world @ eef @ tool, tcp, atol=1e-10)

    def test_plane_normal_keeps_physical_direction_for_side_and_ceiling_mount(self):
        from ai_trim.contracts_perception import SupportPlane

        @dataclass
        class Perception:
            support_plane: object
            regions: list
            rejected: list

        normal = np.array([0.01, 0.02, 1.0])
        normal /= np.linalg.norm(normal)
        source = Perception(SupportPlane("robot_base", normal, 199.0, 50), [], [])
        b = np.array([100, 20, 300])
        for i in range(6):
            r = mount_rotation(i)
            result = translated_perception(source, b, r)
            self.assertIsInstance(result.support_plane, SupportPlane)
            np.testing.assert_allclose(
                result.support_plane.normal_robot_base, r.T @ normal
            )
            local = np.array([100, 200, 300])
            lhs = (
                result.support_plane.normal_robot_base @ local
                + result.support_plane.offset_robot_base
            )
            rhs = normal @ (r @ local + b) + 199.0
            self.assertAlmostEqual(lhs, rhs)
        self.assertLess(
            translated_perception(
                source, b, mount_rotation(1)
            ).support_plane.normal_robot_base[2],
            0,
        )

    def test_camera_and_workspace_transform_with_the_scene(self):
        from itertools import product

        bounds = np.array([[-2000, -2000, -800], [2000, 2000, 3000]])
        corners = np.asarray(list(product(*bounds.T)))
        b = np.array([200, -100, 300])
        for i in range(6):
            r = mount_rotation(i)
            c = translated_config(self.config, b, 50, r, bounds)
            world = np.eye(4)
            world[:3, :3] = r
            world[:3, 3] = b
            np.testing.assert_allclose(
                world @ c.geometry.t_robot_base_mecheye_camera,
                self.config.geometry.t_robot_base_mecheye_camera,
            )
            transformed = (corners - b) @ r
            np.testing.assert_allclose(
                c.planning.parameters.workspace_min_mm, transformed.min(axis=0)
            )
            np.testing.assert_allclose(
                c.planning.parameters.workspace_max_mm, transformed.max(axis=0)
            )

    def test_only_wall_removed_and_all_fixed_obstacles_rotated_exactly(self):
        env = pose_search_obstacles(self.obstacles, self.settings.pose_search)
        names = {o.name for o in env.obstacles}
        self.assertEqual(names, {"base", "conveyor", "column_a", "column_b", "ground"})
        b = np.array([200, -100, 300])
        for i in range(6):
            r = mount_rotation(i)
            transformed = translated_obstacles(env, b, r)
            for original, local in zip(env.obstacles, transformed.obstacles):
                if hasattr(original, "corner_a_mm"):
                    np.testing.assert_allclose(
                        np.asarray(local.corner_a_mm) @ r.T + b, original.corner_a_mm
                    )
                    np.testing.assert_allclose(
                        np.asarray(local.corner_b_mm) @ r.T + b, original.corner_b_mm
                    )
                else:
                    np.testing.assert_allclose(
                        np.asarray(local.center_a_mm) @ r.T + b, original.center_a_mm
                    )

    def test_installation_contact_does_not_follow_an_unrelated_world_pedestal(self):
        env = pose_search_obstacles(self.obstacles, self.settings.pose_search)
        c, o = placement_contacts(
            self.config, env, np.zeros(3), mount_rotation(0), -800
        )
        self.assertTrue(c.collision.allowed_contacts)
        c, o = placement_contacts(
            self.config, env, np.zeros(3), mount_rotation(2), -800
        )
        self.assertFalse(c.collision.allowed_contacts)
        self.assertIn("original_mount", [x.name for x in o.obstacles])
        c, o = placement_contacts(
            self.config, env, np.array([100, 0, -800]), mount_rotation(0), -800
        )
        self.assertTrue(c.collision.allowed_contacts)
        self.assertNotIn("ground", [x.name for x in o.obstacles])
        self.assertIn("original_mount", [x.name for x in o.obstacles])

    def test_reach_upper_bound_is_in_mm_and_covers_actual_fk(self):
        grid, points, meta = self.domain()
        self.assertGreater(meta["urdf_reach_upper_bound_mm"], 1500)
        q = np.random.default_rng(2).uniform(
            self.model.lower_limits, self.model.upper_limits, (128, 6)
        )
        lengths = np.linalg.norm(self.model.forward_batch(q)[:, :3, 3], axis=1) * 1000
        self.assertLessEqual(lengths.max(), meta["urdf_reach_upper_bound_mm"])
        self.assertEqual(len(points), 6)
        self.assertEqual(len({point_id(p) for p in points}), 6)
        self.assertEqual({p[3] for p in points}, set(range(6)))

    def test_global_domain_covers_all_mounts_above_floor_on_the_representative_side(
        self,
    ):
        settings = load_settings(ROOT / "config/analysis_mounts_no_wall.yaml")
        grid, points, meta = create_domain(
            self.task(),
            self.model,
            self.config,
            self.obstacles,
            settings.pose_search,
            20000,
        )
        self.assertLessEqual(len(points), 13000)
        self.assertTrue(all(grid.allowed(p) for p in points))
        world = np.array([grid.world(p) for p in points])
        self.assertGreaterEqual(world[:, 2].min(), -800.0 - 1e-6)
        self.assertGreaterEqual(world[:, 1].min(), -767.0 - 1e-6)
        self.assertGreater(np.ptp(world[:, 0]), 2500.0)
        self.assertTrue(
            all(sum(p[3] == i for p in points) == len(points) // 6 for i in range(6))
        )

    def test_orientation_is_part_of_result_keys_and_window_indices(self):
        grid, _, _ = self.domain()
        with TemporaryDirectory() as name:
            root = Path(name)
            store = ResultStore(root, grid)
            for mount in range(6):
                for a in range(-150, 151, 50):
                    p = (a, 0, 0, mount)
                    store.register(p, "test")
                    store.save(
                        p,
                        relative_status="partial",
                        region_status={f"r{mount}": {"status": "passed"}},
                    )
            loaded = ResultStore(root, grid)
            self.assertEqual(len(loaded.records), 42)
            windows = seven_windows(loaded, tuple(f"r{i}" for i in range(6)))
            for mount in range(6):
                center = next(
                    r for r in windows if r["position_key"] == [0, 0, 0, mount]
                )
                self.assertEqual(center["common_relative_regions"], [f"r{mount}"])
                self.assertTrue(all(p[3] == mount for p in window((0, 0, 0, mount))))

    def test_scheduler_evaluates_all_selected_mounts_and_resumes_without_duplicates(
        self,
    ):
        grid, points, domain = self.domain()
        with TemporaryDirectory() as name:
            store = ResultStore(Path(name), grid)
            for point in points:
                store.register(point, "global_coarse_grid")
            calls = []
            screens = []

            def validate(case):
                calls.append(case.point)
                return {
                    "planning_status": "partial",
                    "passed_regions": ["a", "b"],
                    "wall_s": 0.0,
                    "levels": {},
                    "planned_subset_trajp_status": "passed",
                    "evidence_path": "dummy",
                    "failure": None,
                }

            def screen(point):
                screens.append(point)
                store.save(
                    point,
                    relative_status="passed",
                    relative_coverage=1.0,
                    region_status={r: {"status": "passed"} for r in ("a", "b", "c")},
                )
                return {"passed_regions": ["a", "b", "c"]}

            class Map:
                def score(self, *args):
                    return {"coverage": 1.0}

            services = SearchServices(screen, validate, lambda: {})
            result = run_pose_search(
                self.settings, store, self.task(), services, Map(), domain
            )
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(screens), 6)
            self.assertEqual(
                result["mount_pose_counts"], {axis: 1 for axis in MOUNT_AXES}
            )
            result = run_pose_search(
                self.settings,
                ResultStore(Path(name), grid),
                self.task(),
                services,
                Map(),
                domain,
            )
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(screens), 6)

    def test_report_path_is_rotated_back_to_world(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "attempt"
            path = np.repeat(np.eye(4)[None], 2, axis=0)
            path[:, :3, 3] = [[1, 2, 3], [4, 5, 6]]
            save_npz(folder / "plan_poses.npz", segment_000=path)
            write_json(
                folder / "geometry_plan.json",
                {
                    "segments": [
                        {
                            "array_key": "segment_000",
                            "kind": "cut",
                            "execution_mode": "traj_p",
                        }
                    ]
                },
            )
            r = mount_rotation(2)
            b = np.array([100, 200, 300])
            data = _case_details(root, folder, b, r)
            np.testing.assert_allclose(
                data["paths"][0]["xyz_world_mm"], path[:, :3, 3] @ r.T + b
            )

    def test_world_geometry_preserves_task_directions_and_base_safe_targets(self):
        from unittest.mock import patch
        from ai_trim.contracts import PosePathSegment
        from ai_trim.contracts_perception import SupportPlane
        from ai_trim.planning import TrimPlannerDiagnostics, TrimPlannerResult
        from deburring_re.adapters.upstream.world_geometry import WorldGeometryPlanner
        from deburring_re.adapters.upstream.geometry_recovery import GeometryFailure
        import hashlib

        @dataclass
        class Perception:
            support_plane: object
            regions: list
            rejected: list

        @dataclass
        class Plan:
            segments: list
            joint_trajectory_rad: object = None

        source = Perception(
            SupportPlane("robot_base", np.array([0.0, 0.0, 1.0]), 199.0, 50), [], []
        )
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, :3, 3] = [[10, -400, 100], [20, -400, 100]]
        world_plan = Plan([PosePathSegment("travel", "travel", None, poses)])
        b = np.array([200.0, -100.0, 300.0])
        for mount in range(6):
            r = mount_rotation(mount)
            with patch(
                "deburring_re.adapters.upstream.world_geometry.TrimPlanner"
            ) as constructor:
                adapter = WorldGeometryPlanner(self.config, b, r)
                inner = constructor.return_value

                def generate(frame, perception, **kwargs):
                    np.testing.assert_allclose(
                        perception.support_plane.normal_robot_base, [0, 0, 1]
                    )
                    self.assertAlmostEqual(
                        perception.support_plane.offset_robot_base, 199.0
                    )
                    np.testing.assert_allclose(
                        kwargs["t_robot_base_controller_tcp_global_safe"],
                        adapter.world_from_base,
                    )
                    kwargs["diagnostics"].final_perception = perception
                    payload = {
                        "translation_robot_base_mm": np.array([100.0, 20.0, 30.0])
                    }
                    kwargs["after_conveyor"](payload)
                    return TrimPlannerResult(perception, payload, world_plan)

                inner.plan_from_perception.side_effect = generate
                inner.collision_core_ranges.return_value = {
                    "core_pose_ranges": {"travel": [0, 1]},
                    "segment_pose_sha256": {"travel": "world_hash"},
                }
                diagnostics = TrimPlannerDiagnostics()
                payloads = []
                result = adapter.plan_from_perception(
                    None,
                    translated_perception(source, b, r),
                    t_robot_base_controller_tcp_global_safe=np.eye(4),
                    diagnostics=diagnostics,
                    after_conveyor=payloads.append,
                )
                np.testing.assert_allclose(
                    adapter.world_from_base @ result.plan.segments[0].t_robot_base_tool,
                    poses,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    result.perception.support_plane.normal_robot_base,
                    r.T @ np.array([0, 0, 1]),
                )
                np.testing.assert_allclose(
                    payloads[0]["translation_robot_base_mm"],
                    r.T @ np.array([100, 20, 30]),
                )
                evidence = adapter.collision_core_ranges(result.plan)
                self.assertEqual(evidence["core_pose_ranges"], {"travel": [0, 1]})
                self.assertEqual(
                    evidence["segment_pose_sha256"]["travel"],
                    hashlib.sha256(
                        result.plan.segments[0].t_robot_base_tool.tobytes()
                    ).hexdigest(),
                )
                failure = GeometryFailure(
                    source,
                    "a",
                    "test",
                    "entry",
                    "source",
                    ("a",),
                    [10, -400, 100],
                    "test",
                )
                restored = adapter.failure_to_base(failure)
                np.testing.assert_allclose(
                    r @ restored.endpoint_mm + b, [10, -400, 100]
                )
                self.assertIsNotNone(diagnostics.final_perception)
                adapter.close()

    def test_refinement_uses_shared_pose_budget_and_frozen_resume_order(self):
        from copy import deepcopy
        from deburring_re.search.pose_configuration import load_pose_spec

        raw = deepcopy(self.settings.raw)
        raw["search"]["max_query_positions"] = 48
        raw["pose_search"].update(
            refinement_steps_mm=[100, 50],
            refinement_centers_per_mount=2,
            domain_world_limits_mm=[[-150, 150]] * 3,
        )
        spec = load_pose_spec(raw["pose_search"], 48)
        settings = SimpleNamespace(raw=raw, search=raw["search"], pose_search=spec)
        grid, points, domain = create_domain(
            self.task(), self.model, self.config, self.obstacles, spec, 48
        )
        with TemporaryDirectory() as name:
            store = ResultStore(Path(name), grid)
            for point in points:
                store.register(point, "global_coarse_grid")
            screens = []
            full = []

            def screen(point):
                screens.append(point)
                store.save(
                    point,
                    relative_status="passed",
                    relative_coverage=1.0,
                    region_status={r: {"status": "passed"} for r in ("a", "b", "c")},
                )
                return {"passed_regions": ["a", "b", "c"]}

            def validate(case):
                full.append(case.point)
                return {
                    "planning_status": "partial",
                    "passed_regions": ["a", "b"],
                    "wall_s": 0.0,
                    "levels": {},
                    "planned_subset_trajp_status": "passed",
                    "evidence_path": "dummy",
                    "failure": None,
                }

            class Map:
                def score(self, *args):
                    return {"coverage": 1.0}

            services = SearchServices(screen, validate, lambda: {})
            result = run_pose_search(
                settings, store, self.task(), services, Map(), domain
            )
            self.assertEqual(result["final_query_count"], 48)
            self.assertEqual(len(screens), 48)
            self.assertEqual(len(full), 48)
            self.assertTrue(result["refinement_budget_exhausted"])
            plans = {
                p.name: p.read_bytes()
                for p in (Path(name) / "search_levels").glob("*.json")
            }
            loaded = ResultStore(Path(name), grid)
            result = run_pose_search(
                settings, loaded, self.task(), services, Map(), domain
            )
            self.assertEqual(len(screens), 48)
            self.assertEqual(len(full), 48)
            self.assertEqual(result["final_query_count"], 48)
            self.assertEqual(
                plans,
                {
                    p.name: p.read_bytes()
                    for p in (Path(name) / "search_levels").glob("*.json")
                },
            )


if __name__ == "__main__":
    unittest.main()
