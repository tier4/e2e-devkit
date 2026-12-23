"""A Scene's row grid: its step, and whether observations sit on its rows.

The unit conversions and the grid arithmetic they use are in `common.timestamps`.
"""

import numpy as np
from t4scene import Array, T4Scene
from t4scene.data.array_ops import array_mask, to_numpy

from e2e_devkit.common.timestamps import ns_to_s


def scene_step_ns(scene: T4Scene) -> int:
    """The Scene's row interval in nanoseconds.

    The rows must be one equally spaced grid of known, strictly increasing integers, also for
    GPU-backed timestamps. A Scene needs at least two rows to have an interval.

    :raises ValueError: when the rows are not such a grid.
    """
    timestamps = to_numpy(scene.timestamps_ns, copy_arrays=False)
    values = np.asarray(timestamps)
    if (
        values.ndim != 1
        or values.dtype.kind != "i"
        or not len(values)
        or array_mask(timestamps).any()
        or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError("scene timestamps must be known integers and increase strictly")
    if len(values) == 1:
        raise ValueError("at least two Scene timestamps are required to determine its interval")
    step = int(values[1]) - int(values[0])
    if step > np.iinfo(np.int64).max:
        raise ValueError("scene interval exceeds int64")
    # Unsigned differences of strictly increasing signed values cannot overflow.
    if np.any(np.diff(values.astype(np.int64, copy=False).view(np.uint64)) != np.uint64(step)):
        raise ValueError("scene timestamps must be equally spaced")
    return step


def scene_step_s(scene: T4Scene) -> float:
    """`scene_step_ns` in seconds."""
    return ns_to_s(scene_step_ns(scene))


def require_grid_times(
    scene: T4Scene,
    times: Array | None,
    *,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
    name: str,
) -> None:
    """Reject known off-grid observations at a row-indexed metric boundary.

    An unknown timestamp is taken to sit on its own row. This is a consumer requirement, not a
    restriction on the public Scene component timestamps.
    """
    if times is None:
        return
    values = np.ma.asarray(to_numpy(times, copy_arrays=False)[start:stop:step])
    rows = to_numpy(scene.timestamps_ns, copy_arrays=False)[start:stop:step]
    known = ~array_mask(values)
    if np.any(values.data[known] != rows[known]):
        raise ValueError(
            f"{name} requires component timestamps aligned to Scene rows; align them in the Source"
        )
