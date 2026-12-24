"""Extract recorded evidence for trajectory scoring and visualization."""

from typing import NamedTuple

import numpy as np
import torch
from t4scene import T4Frame, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene.data.objects import BoxObjects
from t4scene.data.timestamps import validate_timestamp

from e2e_devkit.common.timestamps import GRID_TOLERANCE_NS, s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.annotations import window_boxes
from e2e_devkit.data.scene_boxes import row_values
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    DEFAULT_OBSERVATION_MAX_AGE_S,
)
from e2e_devkit.geometry.boxes import ego_box_params
from e2e_devkit.sim.kinematics import speed_mps


def _require_previous_times(
    scene: T4Scene,
    times: np.ndarray | torch.Tensor | None,
    *,
    start: int,
    stop: int | None,
    max_age_s: float,
    name: str,
    timestamp_tolerance_ns: int = 0,
) -> None:
    """Validate selected observations without retiming or resampling their values."""
    max_age_ns = s_to_ns(require_float(max_age_s, "observation_max_age_s", minimum=0.0))
    tolerance_ns = min(timestamp_tolerance_ns, max_age_ns)
    if times is None:
        return
    validate_timestamp(times, (len(scene.timestamps_ns),), f"{name} timestamps_ns")
    values = np.ma.asarray(times[start:stop])
    known = ~np.ma.getmaskarray(values)
    for observed, target in zip(
        values.data[known], scene.timestamps_ns[start:stop][known], strict=True
    ):
        age = int(target) - int(observed)
        if age < -tolerance_ns:
            raise ValueError(f"{name} contains a future observation")
        if age > max_age_ns:
            raise ValueError(f"{name} observation exceeds observation_max_age_s={max_age_s}")


class BoxWindow(NamedTuple):
    """The boxes and cylinders of a window's rows (`data.annotations.window_boxes`), the row of each counted from the window's first `(K,)`, and the number of rows (`row_count`)."""

    boxes: BoxObjects
    rows: np.ndarray
    row_count: int


def annotation_rows(
    scene: T4Scene, count: int | None = None, *, max_age_s: float = DEFAULT_OBSERVATION_MAX_AGE_S
) -> range | None:
    """The `count` rows from the current one whose annotations a score reads, after checking their observation times: None without annotations or when one of those rows has none, a window the scorer treats as unobserved."""
    if scene.annotations is None:
        return None
    start = scene.current_index
    stop = (
        len(scene.timestamps_ns) if count is None else min(start + count, len(scene.timestamps_ns))
    )
    _require_previous_times(
        scene,
        scene.annotations.timestamps_ns,
        start=start,
        stop=stop,
        max_age_s=max_age_s,
        name="annotations",
        # The generator's previous rule can select stamps up to the grid tolerance after the row.
        timestamp_tolerance_ns=GRID_TOLERANCE_NS,
    )
    if not scene.annotations.available[start:stop].all():
        return None
    return range(start, stop)


def boxes_with_current(
    scene: T4Scene, count: int | None = None, *, max_age_s: float = DEFAULT_OBSERVATION_MAX_AGE_S
) -> BoxWindow | None:
    """The `BoxWindow` of `annotation_rows`, None where it is. Those rows are all available, so `window_boxes`'s own check (a missing row is an error there) never fires here."""
    rows = annotation_rows(scene, count, max_age_s=max_age_s)
    # annotation_rows is None without annotations; the second test is for the type checker.
    if rows is None or scene.annotations is None:
        return None
    boxes, row = window_boxes(scene.annotations, rows.start, rows.stop)
    return BoxWindow(boxes, row - rows.start, len(rows))


def indicators_with_current(
    scene: T4Scene, count: int | None = None, *, max_age_s: float = DEFAULT_OBSERVATION_MAX_AGE_S
) -> np.ndarray | None:
    selection = slice(scene.current_index, None if count is None else scene.current_index + count)
    if scene.ego is None or scene.ego.turn_indicators is None:
        return None
    _require_previous_times(
        scene,
        scene.ego.turn_indicator_timestamps_ns,
        start=selection.start,
        stop=selection.stop,
        max_age_s=max_age_s,
        name="turn indicators",
    )
    values = np.ma.asarray(scene.ego.turn_indicators[selection])
    mask = np.ma.getmaskarray(values).copy()
    if scene.ego.available is not None:
        mask |= ~scene.ego.available[selection]
    values = np.ma.array(values, mask=mask)
    if not np.isin(
        values.compressed(),
        [TurnIndicator.UNKNOWN, TurnIndicator.DISABLED, TurnIndicator.LEFT, TurnIndicator.RIGHT],
    ).all():
        raise ValueError("the proposal scorer cannot encode this turn indicator")
    return values.astype(np.int64)


def ego_speed(scene: T4Scene) -> float:
    """The ego's speed (m/s) over the row interval that ends at the anchor, from its poses.

    A plan starts from the anchor's pose, and a Scene's recorded velocity can lag the poses.
    """
    anchor = scene.current_index
    if anchor < 1:
        raise ValueError("the ego's speed at the anchor needs the ego pose of the row before it")
    if scene.ego is None or scene.ego.poses_3d is None:
        raise ValueError("ego poses are required for speed-based evaluation")
    rows = slice(anchor - 1, anchor + 1)
    require_grid_times(
        scene,
        scene.ego.odometry_timestamps_ns,
        start=rows.start,
        stop=rows.stop,
        name="the ego's speed at the anchor",
    )
    xy, missing = row_values(scene.ego.poses_3d[rows, :2, 3])
    if missing.any() or (
        scene.ego.available is not None and not bool(scene.ego.available[rows].all())
    ):
        raise ValueError("the ego's speed at the anchor needs a known pose on both of its rows")
    return float(speed_mps(torch.from_numpy(xy), interval_s=scene_step_s(scene))[-1])


def ego_wheel_base(scene: T4Scene) -> float:
    status = scene.current_frame.ego_status
    if status is None or status.ego_shape is None or status.ego_shape.wheel_base is None:
        raise ValueError("vehicle simulation requires ego wheel base")
    return status.ego_shape.wheel_base


def ego_footprint(frame: T4Frame) -> tuple[float, float, float]:
    """The ego box `(length, width, centre offset ahead of the pose)` of a Scene's frame (`geometry.boxes.ego_box_params`)."""
    status = frame.ego_status
    if status is None or status.ego_shape is None:
        raise ValueError("footprint evaluation requires ego vehicle dimensions")
    offset, length, width = ego_box_params(status.ego_shape)
    return length, width, offset


def local_histories(poses: np.ndarray) -> np.ndarray:
    """Recorded histories `(..., H, 3)` `[x, y, yaw]`, each in the axes of its last (current) pose."""
    from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw, xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.arrays import float64
    from e2e_devkit.geometry.transforms import pose_to_local

    values = xy_yaw_to_xy_cos_sin(float64(poses))
    return xy_cos_sin_to_xy_yaw(pose_to_local(values, values[..., -1:, :])).numpy()
