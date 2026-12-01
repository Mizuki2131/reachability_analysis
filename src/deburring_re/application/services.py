"""在应用边界装配后端；调度器通过 SearchServices 运行。"""

from __future__ import annotations

from typing import Any
from deburring_re.contracts import SearchServices
from deburring_re.refinement.relative import relative_evaluate
from deburring_re.validation.service import full_evaluate


def search_services(
    settings: Any,
    store: Any,
    prepared: Any,
    config: Any,
    execution: Any,
    obstacles: Any,
    urdf_text: str,
    provider: Any,
    cache: Any,
    *,
    pose_refiner: Any = None,
) -> SearchServices:
    return SearchServices(
        relative=lambda point: relative_evaluate(
            point,
            store,
            prepared,
            config,
            urdf_text,
            provider,
            cache,
            refiner=pose_refiner,
        ),
        validate=lambda case: full_evaluate(
            case.point,
            case.offset_camera_x_mm,
            case.scope,
            store,
            prepared,
            config,
            execution,
            obstacles,
            provider,
            cache,
            settings,
        ),
        cache_snapshot=cache.snapshot,
    )
