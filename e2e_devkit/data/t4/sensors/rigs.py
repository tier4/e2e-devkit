"""The cameras a scene stores readably."""

from __future__ import annotations

from pathlib import Path
from typing import List

from e2e_devkit.data.t4.recording import read_recording


def read_scene_camera_names(scene_dir: str | Path) -> List[str]:
    """The ordered camera register a scene *calibrates* (``t4scene/manifest.json``).

    It indexes the Scene's camera calibration; it is **not** the set of cameras whose
    frames exist -- see :func:`readable_camera_names`.

    :raises FileNotFoundError: when the scene stores no recording.
    """
    return read_recording(scene_dir).camera_names


def readable_camera_names(scene_dir: str | Path) -> List[str]:
    """The cameras a scene calibrates and stores readably (a JPEG directory, or an mp4
    its compression manifest maps), in calibration-register order. A camera stored but
    absent from the register has no intrinsics or extrinsics and cannot be used."""
    from e2e_devkit.data.t4.sensors.camera_source import available_cameras

    stored = {name.upper() for name in available_cameras(scene_dir)}
    return [name for name in read_scene_camera_names(scene_dir) if name.upper() in stored]
