"""The time grid: integer-nanosecond helpers, the nominal step, and the one grid check.

Every time in the devkit is an integer number of nanoseconds on the Scene's clock; seconds appear
only at the edge (a configured horizon, a speed, a report). The conversions between the units are
the functions here and nowhere else.

The tolerances and ages the package applies to times, and where each is defined:

* :data:`FRAME_MATCH_TOLERANCE_NS` (20 ms): two observations this close are the same planning
  instant, and a keyframe interval this far from the Scene's is a hole.
* :data:`GRID_TOLERANCE_NS` (1 us): the one slack of the grid check (`whole_steps`).
* ``maps.signals.LIGHT_MAX_AGE_NS`` (500 ms): a traffic-light group's latest recognised colour
  counts as its state this long.
* ``data.t4.sensors.sync.MAX_CORRECTION_S`` (0.25 s): a camera offset beyond this marks the channel
  unusable.
"""

from typing import TypeVar, overload

import numpy as np

_Real = TypeVar("_Real", float, np.ndarray)
_Whole = TypeVar("_Whole", int, np.ndarray)

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
NS_PER_US = 1_000

#: The step of a recording where no Scene says otherwise (a hand-built rollout, a test, a default
#: setting). Wherever a Scene exists its own interval (`data.scene_times.scene_step_ns`) is read
#: instead.
NOMINAL_INTERVAL_NS = 100_000_000
NOMINAL_INTERVAL_S = NOMINAL_INTERVAL_NS / NS_PER_S
NOMINAL_RATE_HZ = NS_PER_S // NOMINAL_INTERVAL_NS

#: Two observations this close (20 ms) are the same planning instant.
FRAME_MATCH_TOLERANCE_NS = 20 * NS_PER_MS

#: A duration this close (1 us) to a whole number of steps is that number of steps: the slack of a
#: step or horizon written in float seconds, and of a frame interval stored rounded.
GRID_TOLERANCE_NS = NS_PER_US
GRID_TOLERANCE_S = GRID_TOLERANCE_NS / NS_PER_S


def ns_to_s(ns: _Real) -> _Real:
    """Integer nanoseconds (a scalar or an array) as float seconds."""
    return ns / NS_PER_S


@overload
def s_to_ns(seconds: float) -> int: ...
@overload
def s_to_ns(seconds: np.ndarray) -> np.ndarray: ...
def s_to_ns(seconds: float | np.ndarray) -> int | np.ndarray:
    """Float seconds (a scalar or an array) as the nearest integer nanoseconds, an `int` for a scalar.

    :raises ValueError: for seconds that are not finite or whose nanoseconds an int64 cannot hold.
    """
    scaled = np.rint(np.asarray(seconds, dtype=np.float64) * NS_PER_S)
    # NaN compares False; casting it or an out-of-range value would give an arbitrary int64.
    if not ((scaled >= -(2.0**63)) & (scaled < 2.0**63)).all():
        raise ValueError(f"{seconds!r} s is not a finite time within int64 nanoseconds")
    whole = scaled.astype(np.int64)
    return int(whole) if whole.ndim == 0 else whole


def ns_to_us(ns: _Whole) -> _Whole:
    """Integer nanoseconds as whole microseconds, rounded down."""
    return ns // NS_PER_US


def s_to_ms(seconds: _Real) -> _Real:
    """Float seconds as float milliseconds, for reports."""
    return seconds * 1e3


def interval_to_ns(seconds: float) -> int:
    """`seconds` as a positive whole number of nanoseconds, an `int`.

    :raises ValueError: for an interval that is not a whole number of nanoseconds; it is not rounded.
    """
    interval_ns = s_to_ns(seconds)
    if interval_ns <= 0 or abs(interval_ns - seconds * NS_PER_S) > 1e-3:
        raise ValueError(f"interval {seconds!r} s is not a whole number of nanoseconds")
    return interval_ns


def whole_steps(duration_ns: int, step_ns: int) -> int | None:
    """The number of `step_ns` steps in `duration_ns`, at least one: the one grid check.

    None when `duration_ns` is not within `GRID_TOLERANCE_NS` of a multiple of `step_ns`.
    """
    steps = round(duration_ns / step_ns)
    return steps if steps >= 1 and abs(duration_ns - steps * step_ns) <= GRID_TOLERANCE_NS else None


def covering_steps(duration_ns: int, step_ns: int) -> int:
    """The fewest `step_ns` steps that last at least `duration_ns`, at least one."""
    return max(-(-duration_ns // step_ns), 1)


def grid_steps(duration_ns: int, step_ns: int, name: str = "duration") -> int:
    """`whole_steps`, raising ValueError for a duration that is not a whole number of steps."""
    steps = whole_steps(duration_ns, step_ns)
    if steps is None:
        raise ValueError(
            f"{name} {ns_to_s(duration_ns):g} s is not a whole number of {ns_to_s(step_ns):g} s steps"
        )
    return steps
