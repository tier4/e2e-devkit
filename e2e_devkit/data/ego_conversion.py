"""Ego poses in the window's own frame.

The recorded trajectory is global; a model reads the window's centre frame.
`global_to_ego` is that conversion and nothing else, so it sits apart from the
readers that produce the arrays.
"""

from __future__ import annotations

import numpy as np
import torch

from e2e_devkit.geometry.angles import cos_sin_to_yaw, wrap_angle, yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import to_local


def global_to_ego(poses: np.ndarray, center_pose: np.ndarray, *, wrap: bool = True) -> np.ndarray:
    """Convert global T4 poses ``[x, y, cos, sin]`` ``(..., N, 4)`` to local ``[x, y, yaw]``.

    ``center_pose`` ``(..., 4)`` is the current ego pose of each leading index.  The
    calculation is float64 until the caller casts to float32, matching the source sample
    construction and avoiding precision loss from large global coordinates.
    """

    poses_t, center = float64(poses), float64(center_pose)
    heading = cos_sin_to_yaw(center[..., 2:4])
    xy = to_local(poses_t[..., :2], center[..., None, :2], yaw_to_cos_sin(heading)[..., None, :])
    relative = cos_sin_to_yaw(poses_t[..., 2:4]) - heading[..., None]
    yaw = wrap_angle(relative) if wrap else relative
    return torch.cat((xy, yaw[..., None]), dim=-1).numpy()
