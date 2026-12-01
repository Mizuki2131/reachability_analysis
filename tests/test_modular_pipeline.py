"""分层边界与计算行为回归；不需要 Phi 授权或 GPU。"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import importlib.abc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from deburring_re.configuration import SearchSpec
from deburring_re.contracts import (
    EefTarget,
    PreparedTask,
    SearchServices,
    readonly,
)
from deburring_re.infrastructure.cache import SessionCache
from deburring_re.infrastructure.io import read_json, write_json
from deburring_re.infrastructure.pose_store import PoseCheckStore
from deburring_re.infrastructure.result_store import ResultStore
from deburring_re.preprocess.targets import tcp_to_eef
from deburring_re.refinement.poses import PoseRefiner
from deburring_re.refinement.relative import relative_evaluate
from deburring_re.reporting.projection import project_report
from deburring_re.search.grid import PositionGrid
from deburring_re.search.scheduler import run_search
from deburring_re.search.windows import seven_windows


class FakeIK:
    def __init__(self):
        self.model = SimpleNamespace(
            lower_limits=np.full(6, -2 * np.pi), upper_limits=np.full(6, 2 * np.pi)
        )
        self.context = {}
        self.calls = 0

    def roots(self, target):
        self.calls += 1
        x = target.position_mm[0]
        return () if x > 30 else (np.array([x / 100, 0, 0, 0, 0, 0]),)

    def describe_target(self, target):
        return {"raw_count": 1, "nominal_independent_root_count": 1}


def collision(q):
    return SimpleNamespace(
        passed=q[:, 0] >= 0,
        pairs=tuple(() if v[0] >= 0 else (("J2", "tool"),) for v in q),
        unresolved_count=0,
    )


def grid():
    return PositionGrid(np.eye(3), (50, 100, 100), ((-1500, 1500),) * 3)


def path(xs):
    result = np.repeat(np.eye(4)[None], len(xs), axis=0)
    result[:, 0, 3] = xs
    return result


class PoseEvidenceTests(unittest.TestCase):
    def test_tcp_conversion_respects_rotation_and_translation(self):
        mount = np.eye(4)
        mount[:3, 3] = [20, 30, 100]
        tcp = path([400, 500])
        tcp[1, :3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        before = tcp.copy()
        base = np.array([100, 0, 50])
        eef = tcp_to_eef(tcp, mount, base)
        np.testing.assert_allclose((eef @ mount)[:, :3, 3], before[:, :3, 3] - base)
        np.testing.assert_array_equal(tcp, before)
        self.assertFalse(
            np.allclose(eef[0, :3, 3] - tcp[0, :3, 3], eef[1, :3, 3] - tcp[1, :3, 3])
        )

    def test_persistence_reopen_identity_roll_and_exact_pose(self):
        target = EefTarget((10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), "base")
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "poses.sqlite3"
            ik = FakeIK()
            with PoseCheckStore(file) as store:
                identity = store.register({"tool": "a", "limits": "a"})
                refiner = PoseRefiner(
                    ik, collision, np.zeros(6), identity=identity, store=store
                )
                first = refiner.check(target)
                self.assertEqual(first.status, "passed")
                self.assertGreater(
                    first.legal_periodic_node_count, len(first.joints_rad)
                )
                self.assertFalse(first.joints_rad.flags.writeable)
                self.assertEqual(first.environment_status, "not_evaluated")
            with PoseCheckStore(file) as store:
                refiner = PoseRefiner(
                    ik, collision, np.zeros(6), identity=identity, store=store
                )
                cached = refiner.check(target)
                self.assertEqual(cached.reuse_source, "persistent_pose_store")
                refiner.check(replace(target, orientation_xyzw=(0.0, 0.0, 0.0, -1.0)))
                self.assertEqual(ik.calls, 1)
                refiner.check(replace(target, position_mm=(10.0 + 1e-12, 0.0, 0.0)))
                refiner.check(replace(target, orientation_xyzw=(0.0, 0.0, 1.0, 0.0)))
                other = store.register({"tool": "b", "limits": "a"})
                PoseRefiner(
                    ik, collision, np.zeros(6), identity=other, store=store
                ).check(target)
                self.assertEqual(ik.calls, 4)

    def test_unresolved_collision_backend_is_never_persisted(self):
        def uncertain(q):
            return SimpleNamespace(
                passed=np.zeros(len(q), dtype=bool),
                pairs=((),) * len(q),
                unresolved_count=1,
            )

        with tempfile.TemporaryDirectory() as name, PoseCheckStore(
            Path(name) / "p.sqlite3"
        ) as store:
            ik = FakeIK()
            identity = store.register({"robot": "test"})
            r = PoseRefiner(ik, uncertain, np.zeros(6), identity=identity, store=store)
            target = EefTarget((10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), "base")
            r.check(target)
            r.check(target)
            self.assertEqual(ik.calls, 2)
            self.assertEqual(store.snapshot()["writes"], 0)

    def test_corrupt_evidence_is_recomputed(self):
        with tempfile.TemporaryDirectory() as name, PoseCheckStore(
            Path(name) / "p.sqlite3"
        ) as store:
            ik = FakeIK()
            identity = store.register({"robot": "test"})
            r = PoseRefiner(ik, collision, np.zeros(6), identity=identity, store=store)
            target = EefTarget((10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), "base")
            r.check(target)
            with store.connection:
                store.connection.execute("UPDATE poses SET checksum='corrupt'")
            r.check(target)
            self.assertEqual(ik.calls, 2)
            self.assertEqual(store.snapshot()["corrupt_entries"], 1)

    def test_region_early_stop_preserves_required_set_and_nodes(self):
        with tempfile.TemporaryDirectory() as name:
            store = ResultStore(Path(name), grid())
            point = (0, 0, 0)
            store.register(point, "test")
            task = PreparedTask(
                None,
                None,
                {"a": path([10, 40, 20]), "b": path([20])},
                ("a", "b", "missing"),
                {"a": 2.0, "b": 1.0, "missing": 1.0},
                None,
                {},
                readonly(np.eye(4)),
            )
            ik = FakeIK()
            refiner = PoseRefiner(ik, collision, np.zeros(6), identity="test")
            result = relative_evaluate(
                point,
                store,
                task,
                SimpleNamespace(geometry=SimpleNamespace(robot_base_frame_id="base")),
                "",
                ik,
                SessionCache(10000, "test"),
                refiner=refiner,
            )
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["passed_regions"], ["b"])
            self.assertEqual(ik.calls, 3)
            self.assertEqual(result["region_coverage"], 1 / 3)
            evidence = Path(name) / store.records[point]["evidence"]["relative_exact"]
            self.assertIn("not_evaluated", (evidence / "point_status.csv").read_text())
            self.assertEqual(result["environment_status"], "not_evaluated")
            self.assertTrue((evidence / "failure.json").exists())


class SearchTests(unittest.TestCase):
    def test_crash_recovers_committed_attempt_before_starting_new_work(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            store = ResultStore(root, grid())
            point = (0, 0, 0)
            store.register(point, "test")
            attempt = store.attempt_dir(point, "baseline_scene")
            store.stage(point, "baseline_scene", "continuous_ik", run_state="running")
            # 模拟 result 已提交、位置汇总尚未提交时进程被强制终止。
            committed = dict(
                planning_status="partial", levels={}, wall_s=1.0, passed_regions=["r1"]
            )
            write_json(attempt / "result.json", committed)
            restored = ResultStore(root, grid())
            self.assertEqual(restored.records[point]["baseline_result"], committed)
            self.assertEqual(restored.records[point]["run_state"], "completed")
            self.assertEqual(len(restored.records[point]["attempts"]), 1)

    def test_crash_keeps_uncommitted_attempt_and_restarts_in_new_directory(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            store = ResultStore(root, grid())
            point = (0, 0, 0)
            store.register(point, "test")
            first = store.attempt_dir(point, "relative_exact")
            store.stage(
                point, "relative_exact", "phi_point_screen", run_state="running"
            )
            (first / "diagnostic.txt").write_text("partial evidence")
            restored = ResultStore(root, grid())
            self.assertEqual(restored.records[point]["run_state"], "interrupted")
            self.assertFalse(restored.relative_completed(restored.records[point]))
            second = restored.attempt_dir(point, "relative_exact")
            self.assertNotEqual(first, second)
            self.assertTrue((first / "diagnostic.txt").exists())

    def test_all_selected_candidates_are_validated_and_resume_skips_completed(self):
        required = tuple(f"r{i}" for i in range(17))
        spec = SearchSpec(
            ((-50, 50), (0, 0), (0, 0)),
            (50, 100, 100),
            (),
            0,
            ((-1500, 1500),) * 3,
            3,
            None,
            "all_passed_or_more_regions_than_origin",
            0,
            0,
            10.0,
            "perception_valid_regions",
        )

        class Map:
            def score(self, *args):
                return {"all_observed": True, "coverage": 1.0}

            def inverse_seeds(self, *args):
                return []

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            store = ResultStore(root, grid())
            calls = []
            screens = []

            def full(case):
                calls.append(case)
                n = 13 if case.point == (0, 0, 0) else 14
                return dict(
                    wall_s=0.0,
                    levels={},
                    planning_status="partial",
                    passed_regions=list(required[:n]),
                    planned_subset_trajp_status="passed",
                    evidence_path="dummy",
                    failure={"primary_reason": "required_regions_rejected"},
                )

            def relative(point):
                screens.append(point)
                n = {-50: 14, 0: 13, 50: 17}[point[0]]
                regions = {
                    r: {"status": "passed" if i < n else "unresolved"}
                    for i, r in enumerate(required)
                }
                store.records[point]["region_status"] = regions
                store.save(
                    point,
                    relative_status="partial" if n < 17 else "passed",
                    relative_coverage=n / 17,
                )
                return {"passed_regions": list(required[:n])}

            task = SimpleNamespace(required_regions=required, ee_targets_mm=path([0]))
            services = SearchServices(relative, full, lambda: {})
            result = run_search(spec, store, task, services, Map())
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(screens), 3)
            self.assertTrue(result["all_retained_candidates_evaluated"])
            self.assertEqual(result["baseline_partial_position_count"], 3)
            self.assertEqual(result["origin_reference"]["retained_region_count"], 13)
            reloaded = ResultStore(root, grid())
            run_search(spec, reloaded, task, services, Map())
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(screens), 3)

    def test_windows_reuse_relative_indices_and_keep_unknown_unknown(self):
        with tempfile.TemporaryDirectory() as name:
            store = ResultStore(Path(name), grid())
            for a in range(-150, 151, 50):
                point = (a, 0, 0)
                store.register(point, "test")
                store.save(
                    point,
                    relative_status="partial",
                    region_status={"r1": {"status": "passed"}},
                )
            windows = seven_windows(store, ("r1", "r2"))
            center = next(x for x in windows if x["position_ach_mm"] == [0, 0, 0])
            self.assertEqual(center["known_query_count"], 7)
            self.assertEqual(center["common_relative_regions"], ["r1"])
            self.assertEqual(windows[0]["window_status"], "outside_window_domain")


class ReportingTests(unittest.TestCase):
    def test_reporting_imports_without_robot_or_gpu_backend(self):
        code = """import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, name, *args):
  if name.split('.')[0] in ('ai_trim','torch','phi_ik'):
   raise RuntimeError('report imported solver: '+name)
sys.meta_path.insert(0,Block())
import deburring_re.reporting.export
import deburring_re.application.cli
import deburring_re.search.scheduler
import deburring_re.refinement.poses
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_projection_is_read_only(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_json(root / "summary.json", {"test": "immutable"})
            before = {
                str(p): sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*")
                if p.is_file()
            }
            projection = project_report(root)
            self.assertEqual(projection.data["summary"], {"test": "immutable"})
            after = {
                str(p): sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*")
                if p.is_file()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
