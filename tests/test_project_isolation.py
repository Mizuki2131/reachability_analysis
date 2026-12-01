"""新工程布局、独立默认值及辅助用例验证。"""

from pathlib import Path
import importlib.abc
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from deburring_re.configuration import ROOT, load_settings
from deburring_re.infrastructure.discovery import latest_output
from deburring_re.infrastructure.io import write_json
from deburring_re.workspace.self_evidence import complete_samples, pair_bits


class IsolationTests(unittest.TestCase):
    def test_planning_source_is_a_separate_pinned_project(self):
        from ai_trim.paths import project_path
        from deburring_re.adapters.upstream.baseline import (
            BASELINE_COMMIT,
            verify_upstream_baseline,
        )

        settings = load_settings()
        expected = ROOT / ".cache/upstream/ai_trim_4359c37"
        self.assertEqual(settings.project, expected.resolve())
        self.assertEqual(project_path("."), expected.resolve())
        evidence = verify_upstream_baseline(settings.project)
        self.assertEqual(evidence["commit"], BASELINE_COMMIT)
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=settings.project, text=True
        ).strip()
        self.assertEqual(commit, BASELINE_COMMIT)

    def test_project_parameters_and_cache_have_new_roots(self):
        settings = load_settings()
        self.assertEqual(ROOT.name, "deburring_re")
        for path in (
            settings.path,
            settings.map_path,
            ROOT / settings.pose_cache_spec.path,
            ROOT / settings.raw["output_root"],
        ):
            self.assertTrue(path.resolve().is_relative_to(ROOT))
        self.assertFalse(any(p.is_symlink() for p in (ROOT / "src").rglob("*")))

    def test_every_module_imports_with_legacy_package_blocked(self):
        code = """import sys,importlib.abc,pkgutil,importlib
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,*args):
  if name.split('.')[0]=='deburring_reachability':raise RuntimeError('legacy dependency: '+name)
sys.meta_path.insert(0,Block())
import deburring_re
for m in pkgutil.walk_packages(deburring_re.__path__,deburring_re.__name__+'.'):
 if not m.name.endswith('.__main__'):importlib.import_module(m.name)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_latest_lookup_rejects_pointer_outside_project_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "Output"
            output.mkdir()
            other = root / "legacy"
            other.mkdir()
            write_json(
                output / "jacobian_workspace_latest.json", {"output": str(other)}
            )
            current = output / "jacobian_workspace_20261113"
            current.mkdir()
            with patch("deburring_re.infrastructure.discovery.ROOT", root):
                self.assertEqual(latest_output("jacobian_workspace"), current)

    def test_full_sample_evidence_keeps_original_feasible_rows(self):
        q = np.arange(18, dtype=float).reshape(3, 6)
        passed = np.array([True, False, True])
        free = {
            "joints_rad": q[passed],
            "tool_tip_mm": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            "ratio": np.array([0.1, 0.2]),
        }

        def jacobian(model, values, tool):
            n = len(values)
            pose = np.repeat(np.eye(4)[None], n, axis=0)
            pose[:, :3, 3] = [0.01, 0.02, 0.03]
            return (
                pose,
                np.tile(np.c_[np.eye(3), np.zeros((3, 3))], (n, 1, 1)),
                np.tile(np.c_[np.zeros((3, 3)), np.eye(3)], (n, 1, 1)),
            )

        with patch("deburring_re.workspace.jacobian.tool_jacobian_batch", jacobian):
            arrays = complete_samples(
                None,
                q,
                np.eye(4),
                {"batch_size": 2, "characteristic_length_mm": 1000.0},
                free,
                passed,
                np.array([0, 1, 0], dtype=np.uint64),
            )
        np.testing.assert_array_equal(arrays["joints_rad"], q)
        np.testing.assert_array_equal(
            arrays["tool_tip_mm"][passed], free["tool_tip_mm"]
        )
        np.testing.assert_array_equal(arrays["dexterity_ratio"][passed], free["ratio"])
        np.testing.assert_array_equal(arrays["collision_mask"], ~passed)
        np.testing.assert_allclose(arrays["tool_tip_mm"][1], [10, 20, 30])
        self.assertEqual(arrays["dexterity_ratio"][1], 1.0)
        np.testing.assert_array_equal(
            pair_bits([(), (("tool", "J2"),)], [("J2", "tool")]), [0, 1]
        )


if __name__ == "__main__":
    unittest.main()
