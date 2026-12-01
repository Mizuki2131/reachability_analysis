"""地图参考点的首末轴假设核验；不包含现场障碍或 TCP 偏心假设。"""

from __future__ import annotations
import math
import numpy as np
from deburring_re.configuration import AnalysisError


def check_symmetry(model, map_inverse, probes):
    errors = {}
    original = map_inverse @ model.forward_batch(probes)
    for axis in (0, 5):
        changed = probes.copy()
        changed[:, axis] += 0.2
        actual = map_inverse @ model.forward_batch(changed)
        if axis == 0:
            expected = np.einsum(
                "ij,njk->nik",
                np.array(
                    [
                        [math.cos(0.2), -math.sin(0.2), 0, 0],
                        [math.sin(0.2), math.cos(0.2), 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ]
                ),
                original,
            )
            error = float(np.max(np.abs(expected - actual)))
        else:
            error = max(
                float(np.max(np.abs(actual[:, :3, 3] - original[:, :3, 3]))),
                float(np.max(np.abs(actual[:, :3, 2] - original[:, :3, 2]))),
            )
        errors[str(axis + 1)] = error
        if error > 1e-8:
            raise AnalysisError(
                f"项目模型不符合RM4D首/末轴假设：axis={axis},error={error}"
            )
    return {
        "status": "passed_on_project_fk",
        "axis_max_error": errors,
        "probe_count": len(probes),
        "delta_rad": 0.2,
        "tolerance": 1e-8,
        "scope": "eef_origin_z_axis_only_not_environment_symmetry",
    }
