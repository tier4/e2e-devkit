"""The display camera of a window: which channel looks down the road, and the resolution it is stored at.

The camera is chosen by **geometry**, not by name: there is no single T4 rig, and on some rigs
the wide channel ``CAM_FRONT_WIDE`` is pitched steeply down at the road surface, so a name
preference shows asphalt where the scene has a street. :func:`front_camera_for_scene` reads each
readable camera's optical axis from the scene's own calibration and picks the one that looks
down the road.

The display camera is read through the Scene source like any sensor, at the resolution the scene
stores (:func:`native_camera_size`), so the pixels are the export's.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from e2e_devkit.data.t4.sensors.camera_source import open_camera_source
from e2e_devkit.data.t4.stored import camera_calibration

# --------------------------------------------------------------------------- #
# Camera selection and the display camera reader
# --------------------------------------------------------------------------- #


def front_camera_name(camera_names: Sequence[str]) -> str:
    """The most forward-facing camera of a register, judged by **name**.

    This is the fallback for scenes whose calibration cannot be read; prefer
    :func:`front_camera_for_scene`, which measures instead of guessing --
    ``CAM_FRONT_WIDE`` points at the road surface on some rigs.

    :param camera_names: the register to choose from.
    :return: one camera name.
    :raises ValueError: when the register is empty.
    """
    if not camera_names:
        raise ValueError("cannot pick a front camera from an empty register")
    by_upper = {name.upper(): name for name in camera_names}
    for candidate in ("CAM_FRONT", "CAM_FRONT_WIDE"):
        if candidate in by_upper:
            return by_upper[candidate]
    for name in camera_names:
        if "FRONT" in name.upper():
            return name
    return camera_names[0]


def front_camera_for_scene(scene_dir: str | Path) -> str:
    """The stored camera that actually looks down the road, by geometry.

    Candidates are the scene's readable channels -- calibrated and stored readably
    (:func:`~e2e_devkit.data.t4.sensors.rigs.readable_camera_names`) -- without roof and
    signal-head channels.  Among those, the optical axis from the recording's calibration
    picks the one pointing most along ego-forward.  Signal-head and roof channels
    are never picked automatically even though some point forward: they frame
    traffic lights, not the road.  Falls back to :func:`front_camera_name` when
    the calibration is unreadable.

    Naming a channel explicitly still renders it, roof views included; this is
    only what happens when nobody names one.

    :param scene_dir: the T4 scene directory.
    :return: one camera name.
    :raises ValueError: when the scene has no readable road-facing camera.
    """
    from e2e_devkit.data.t4.sensors.camera_source import available_cameras
    from e2e_devkit.data.t4.sensors.rigs import readable_camera_names

    scene_dir = Path(scene_dir)
    if not available_cameras(scene_dir):
        raise ValueError(f"{scene_dir}: no camera to render (mp4 needs e2e-devkit[video])")
    # Roof and signal-head views are excluded before both the geometric pick and the name
    # fallback, so the fallback never returns one when it is all a scene stores.
    road_facing = [
        name
        for name in readable_camera_names(scene_dir)
        if not name.upper().startswith(("CAM_TOP", "CAM_TRAFFIC_LIGHT"))
    ]
    if not road_facing:
        raise ValueError(
            f"{scene_dir}: stores no readable road-facing camera "
            f"({sorted(available_cameras(scene_dir))}); name one explicitly to "
            "render through it"
        )
    try:
        register, _, extrinsics = camera_calibration(scene_dir)
        extrinsics = np.asarray(extrinsics, dtype=np.float64)
        if extrinsics.shape != (len(register), 4, 4):
            raise ValueError("extrinsics/register mismatch")
    except (OSError, KeyError, ValueError):
        return front_camera_name(road_facing)

    best_name, best_forward = None, 0.2  # a side camera must not win by default
    for index, name in enumerate(register):
        if name not in road_facing:
            continue
        # Column 2 of camera2ego is the optical axis in ego coordinates; its x
        # component is 1.0 for a camera looking straight down the road and
        # cos(pitch) for one tilted at the asphalt.
        forward = float(extrinsics[index, 0, 2])
        if forward > best_forward:
            best_name, best_forward = name, forward
    if best_name is None:
        return front_camera_name(road_facing)
    # A level narrow view can beat its wide twin by ~1e-5; near ties go to the wide view.
    wide = f"{best_name}_WIDE"
    if wide in road_facing and extrinsics[register.index(wide), 0, 2] > best_forward - 0.01:
        return wide
    return best_name


def native_camera_size(scene_dir: str | Path, name: str) -> tuple[int, int]:
    """The ``(width, height)`` a channel's frames are stored at, the size to read them at.

    :raises FileNotFoundError: when the scene stores no readable frames for the channel.
    """
    with open_camera_source(scene_dir, name, (1, 1)) as probe:
        native = probe.native_size()
    if native is None:
        raise FileNotFoundError(f"{scene_dir}: no stored frames for {name}")
    return native
