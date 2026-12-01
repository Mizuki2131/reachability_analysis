"""adapters.upstream.visual_assets：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from itertools import product
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from deburring_re.configuration import Settings
from deburring_re.infrastructure.io import write_json


def save_visual_assets(
    settings: Settings, config: Any, obstacles: Any, output: Path
) -> None:
    """固化实际网格/关节链和新工具，结果目录可独立于源码查看。"""
    import trimesh
    from ai_trim.configuration.jaka_a12_limits import load_jaka_a12_hardware_limits
    from ai_trim.planning.collision.robot_spheres import (
        _read_joint_chain,
        _circumscribed_cylinder_vertices,
    )

    root = ET.parse(settings.project / "data/description/jaka_a12.urdf").getroot()
    links = ("base_link", *(f"J{i}" for i in range(1, 7)))
    origins, axes = _read_joint_chain(root, links)
    limits = load_jaka_a12_hardware_limits(config.motion_planning.jaka_a12_limits_path)
    meshes = []
    for index, name in enumerate(links):
        collision = root.find(f"link[@name='{name}']/collision")
        node = collision.find("geometry/mesh")
        mesh = trimesh.load_mesh(
            settings.project / node.attrib["filename"], process=True
        )
        vertices = np.asarray(mesh.vertices) * np.fromstring(
            node.get("scale", "1 1 1"), sep=" "
        )
        origin = collision.find("origin")
        if origin is not None:
            vertices = vertices @ Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix().T + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        meshes.append(
            {
                "name": name,
                "link_index": index,
                "vertices_m": vertices.tolist(),
                "faces": np.asarray(mesh.faces).tolist(),
            }
        )
    for name, start, vector, diameter in (
        (
            "tool_base",
            np.zeros(3),
            config.tool.base_to_bend_vector_mm,
            config.tool.base_cylinder_diameter_mm,
        ),
        (
            "tool_tip",
            config.tool.base_to_bend_vector_mm,
            config.tool.bend_to_tip_vector_mm,
            config.tool.tip_cylinder_diameter_mm,
        ),
    ):
        vertices = _circumscribed_cylinder_vertices(
            start * 0.001, vector * 0.001, diameter * 0.0005
        )
        meshes.append(
            {
                "name": name,
                "link_index": 6,
                "vertices_m": vertices.tolist(),
                "faces": ConvexHull(vertices).simplices.tolist(),
            }
        )
    environment = []
    from ai_trim.configuration.environment_obstacles import (
        BoxObstacle,
        CylinderObstacle,
        SphereObstacle,
    )

    for obstacle in obstacles.obstacles:
        if isinstance(obstacle, BoxObstacle):
            a = np.asarray(obstacle.corner_a_mm)
            b = np.asarray(obstacle.corner_b_mm)
            points = np.array(list(product(*zip(a, b, strict=True))))
        elif isinstance(obstacle, CylinderObstacle):
            a = np.asarray(obstacle.center_a_mm)
            b = np.asarray(obstacle.center_b_mm)
            points = _circumscribed_cylinder_vertices(
                a, b - a, obstacle.diameter_mm / 2
            )
        elif isinstance(obstacle, SphereObstacle):
            sphere = trimesh.creation.icosphere(
                subdivisions=1, radius=obstacle.diameter_mm / 2
            )
            points = np.asarray(sphere.vertices) + np.asarray(obstacle.center_mm)
        else:
            continue
        environment.append(
            {
                "name": obstacle.name,
                "vertices_mm": points.tolist(),
                "faces": ConvexHull(points).simplices.tolist(),
            }
        )
    write_json(
        output / "visual_assets.json",
        {
            "robot_meshes": meshes,
            "joint_origins_m": origins,
            "joint_axes": axes,
            "tool_transform_mm": config.tool.t_robot_ee_tool,
            "environment_meshes": environment,
            "rotation_delta": np.eye(3),
            "joint_lower_limits_rad": np.deg2rad(limits.joint_limit_lower_deg),
            "joint_upper_limits_rad": np.deg2rad(limits.joint_limit_upper_deg),
            "robot_model": "latest_project_urdf",
            "rendering_is_collision_proof": False,
        },
    )
