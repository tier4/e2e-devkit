"""What a single-frame renderer borrows from a Scene.

It holds the Scene as CPU arrays, the recorded ego poses with gaps as NaN, and the check that
the current ego is at the origin.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from t4scene import T4Scene
from t4scene.data.array_ops import contains_tensor, to_numpy

from e2e_devkit.data.plans import anchor_ego_pose

if TYPE_CHECKING:
    import torch


def numpy_render_scene(scene: T4Scene) -> T4Scene:
    """Borrow CPU geometry and current sensors for a single-frame renderer.

    History/future geometry remains available for overlays. Other sensor frames
    are not displayed, so they must not trigger device-to-host transfers.
    """
    if not contains_tensor(scene):
        return scene
    current = scene.current_index
    view = replace(
        scene,
        cameras=None
        if scene.cameras is None
        else [cameras if i == current else None for i, cameras in enumerate(scene.cameras)],
        lidar=None
        if scene.lidar is None
        else [cloud if i == current else None for i, cloud in enumerate(scene.lidar)],
    )
    return to_numpy(view, detach=True, copy_arrays=False)


def recorded_poses(scene: T4Scene, selection: slice) -> np.ndarray | None:
    """Slice Scene poses for drawing; missing samples break lines with NaN."""
    ego = scene.ego
    if ego is None or ego.poses is None:
        return None
    poses = np.ma.asarray(ego.poses[selection], dtype=float).filled(np.nan).copy()
    if ego.available is not None:
        poses[~ego.available[selection]] = np.nan
    return poses if np.isfinite(poses[:, :2]).all(axis=1).any() else None


def require_current_ego_centered(scene: T4Scene) -> None:
    r"""Raise ValueError unless the Scene is ``reanchor``\ ed on its current ego.

    Sensor overlays draw the current ego at the origin, heading along +x. The pose keeps its
    height and tilt, so only its x, y and yaw are checked, not the whole 3-D pose.
    """

    def centered(pose: np.ndarray | torch.Tensor) -> bool:
        from e2e_devkit.geometry.angles import wrap_angle
        from e2e_devkit.geometry.arrays import float64

        # Interpolation unwraps headings; full turns still describe the identity.
        yaw = float(wrap_angle(float64(pose[2])))
        return bool(np.allclose(pose[:2], 0) and np.isclose(yaw, 0, atol=1e-6))

    status = scene.current_frame.ego_status
    if (
        not centered(anchor_ego_pose(scene))
        or status is None
        or status.ego_pose is None
        or np.ma.getmaskarray(status.ego_pose).any()  # type: ignore[arg-type]  # a numpy Scene
        or not centered(status.ego_pose)
    ):
        raise ValueError("sensor overlays require a current-ego-centered Scene")
