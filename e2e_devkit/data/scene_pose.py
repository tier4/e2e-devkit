"""Project Scene transforms to the planar pose layout used by the devkit."""

from collections.abc import Sequence

import numpy as np
from t4scene import Array, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.ego import planar_pose

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import unit_poses


def planar_heading_pose(transform: Array) -> np.ndarray | None:
    """Return a transform as [x, y, cos(yaw), sin(yaw)], retaining any mask."""
    pose = planar_pose(to_numpy(transform, copy_arrays=False))
    if pose is None:
        return None
    x, y, yaw = np.moveaxis(pose, -1, 0)
    stack = np.ma.stack if np.ma.isMaskedArray(pose) else np.stack
    return stack((x, y, np.cos(yaw), np.sin(yaw)), axis=-1)


def scene_center_pose(scene: T4Scene) -> np.ndarray:
    """The window's global centre pose as ``[x, y, cos, sin]`` (``[4]``, unit heading).

    :raises ValueError: when the window carries no usable global registration.
    """
    return scene_center_poses([scene])[0]


def scene_center_poses(scenes: Sequence[T4Scene]) -> np.ndarray:
    """Each window's global centre pose as ``[x, y, cos, sin]`` (``[N, 4]``, unit headings).

    All windows are read in one call.

    :raises ValueError: when a window carries no usable global registration.
    """
    for scene in scenes:
        if scene.global_origin_3d is None:
            raise ValueError(
                f"scene {scene.scene_metadata.scene_id} has no global_origin_3d; "
                "a global frame is needed to place this window in the world"
            )
    values = planar_heading_pose(
        np.stack([to_numpy(scene.global_origin_3d, copy_arrays=False) for scene in scenes])
    )
    return unit_poses(float64(np.asarray(values))).numpy()
