"""How a native map sits in a Scene: registration matrices, planar projection of points, current ego pose."""

import numpy as np
import torch
from t4scene import T4Frame, T4Scene
from t4scene.data.map import MapData, MapReference, map_to_scene

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import is_planar, matrix_points, yaw_matrix


def origin_matrix(value: T4Frame | T4Scene | MapData | MapReference) -> np.ndarray:
    if value.global_origin_3d is not None:
        return np.asarray(value.global_origin_3d, dtype=np.float64)
    # A frame has no planar origin.
    planar = None if isinstance(value, T4Frame) else value.global_origin
    if planar is None:
        raise ValueError("map evaluation requires registered map and Scene coordinates")
    return yaw_matrix(float64(planar)).numpy()


def map_to_frame(frame: T4Frame | T4Scene) -> np.ndarray:
    return np.asarray(map_to_scene(frame), dtype=np.float64)


def require_planar(transform: np.ndarray | torch.Tensor, has_elevation: bool) -> None:
    """Raise for a tilted registration of a map without observed elevation, whose heights would have to be invented."""
    if not has_elevation and not bool(is_planar(float64(transform))):
        raise ValueError("a tilted map registration requires observed elevation")


def project_points(
    values: np.ndarray | torch.Tensor,
    transform: np.ndarray | torch.Tensor,
    *,
    has_elevation: bool = True,
) -> np.ndarray:
    """Project native XYZ to Frame XY without inventing height under tilt."""
    require_planar(transform, has_elevation)

    xyz = float64(values).reshape(-1, 3)
    return matrix_points(xyz, float64(transform)).numpy()[:, :2]


def ego_transform(frame: T4Frame) -> np.ndarray:
    # `ego_pose` is derived on every access: read it once.
    pose = None if frame.ego_status is None else frame.ego_status.ego_pose
    if pose is None:
        raise ValueError("map evaluation requires the current ego pose")
    value = np.ma.asarray(pose)
    if np.ma.getmaskarray(value).any() or not np.isfinite(value).all():
        raise ValueError("current ego pose must be fully known")

    # The Scene ego pose is [x, y, yaw].
    return yaw_matrix(float64(value)).numpy()


def attach_projected_map(scene: T4Scene, geometry: MapData) -> T4Scene:
    """Register an SDK Scene and a map already in the same projected ROS map frame."""
    from dataclasses import replace

    origin = scene.global_origin_3d
    if geometry.global_origin_3d is None and geometry.global_origin is None:
        if origin is None:
            raise ValueError("projected map registration requires an origin on the Scene or map")
        geometry = replace(geometry, global_origin_3d=origin)
    elif origin is None:
        origin = origin_matrix(geometry)
    return replace(scene, map=geometry, global_origin_3d=origin)
