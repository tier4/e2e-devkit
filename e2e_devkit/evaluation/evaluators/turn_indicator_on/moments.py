"""Where a move is on a run: its reference row (the timing is measured to it) and its done row.

Every function here is pure: it reads per-row arrays of one run, rows from the first, and
returns a ``Moments``. The evaluator measures the arrays on the map (``evaluator``):

- share: the share of the ego's box in a lane, 0 to 1; the box is wholly in the lane at
  ``WHOLLY`` or more;
- across: the box centre's signed distance from a lane's centreline, positive left (m);
- speed (m/s), the box centre (m) and the heading (rad).

Each move, its side ``LEFT`` (+1) or ``RIGHT`` (-1):

- Lane change: done on the first row the box is wholly in the target lane; the reference
  is the last row before it that the box stopped being wholly in the start lane (a wobble
  over the line earlier is not the lane change). Not done by the last row: the first such
  row is the reference.
- Avoidance (its move out): its furthest point out is the row the box centre is furthest
  toward the side from where it started, at least ``min_shift_m`` (less is no move); the
  move out is done on the first row it reaches ``settle_fraction`` of that (the excursion
  is a plateau, and drivers signal their way back before its far end). The reference is
  the last row up to done that the box stopped being wholly in the start lane; one that
  never was wholly in it, or never left it, is timed to the move's start: the last row
  before done within ``move_start_m`` of where it started.
- Pull-out (toward the road, away from the kerb): the reference is moving off, the first
  row at ``standstill_mps`` or more after a stopped one; done on the first row from there
  that the box centre is ``moved_m`` toward the road across the heading it stood at.

A move not on the run has no reference row (``undecided``). A move not done by the last
row has no done row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from e2e_devkit.data.standstill import STANDSTILL_MPS

LEFT, RIGHT = 1, -1
#: The kerb is on the left: traffic keeps left.
KERB_SIDE = LEFT
#: The box is wholly in a lane from this share of it on.
WHOLLY = 1.0 - 1e-6
#: The least shift out that is an avoidance (m): Autoware signals none below it.
MIN_SHIFT_M = 0.3
#: An avoidance with no lane exit starts on its last row within this of where it started (m).
MOVE_START_M = 0.1
#: A pull-out is back in its travel lane this far toward the road from where it stood (m).
MOVED_M = 0.8
#: An avoidance's move out is done at this share of its furthest shift.
SETTLE_FRACTION = 0.9


@dataclass(frozen=True)
class Moments:
    """A move's reference and done rows on a run, or why it has none (``undecided``)."""

    ref_row: int | None = None
    done_row: int | None = None
    undecided: str | None = None


def _exits(inside: np.ndarray) -> np.ndarray:
    """The rows on which the box stopped being wholly in a lane it was wholly in on the row before."""
    return np.flatnonzero(inside[:-1] & ~inside[1:]) + 1


def lane_change_rows(start_share: npt.ArrayLike, target_share: npt.ArrayLike) -> Moments:
    """A lane change's rows from the box's share in its start and target lanes `(T,)`."""
    inside = np.asarray(start_share) >= WHOLLY
    exits = _exits(inside)
    if not len(exits):
        return Moments(undecided="no_move" if inside.any() else "starts_out_of_lane")
    into = exits[0] + np.flatnonzero(np.asarray(target_share)[exits[0] :] >= WHOLLY)
    if not len(into):
        return Moments(ref_row=int(exits[0]))
    done = int(into[0])
    return Moments(ref_row=int(exits[exits <= done][-1]), done_row=done)


def avoidance_rows(
    start_share: npt.ArrayLike,
    across: npt.ArrayLike,
    side: int,
    *,
    min_shift_m: float = MIN_SHIFT_M,
    move_start_m: float = MOVE_START_M,
    settle_fraction: float = SETTLE_FRACTION,
) -> Moments:
    """An avoidance's move out from the box's share in its start lane and its centre across it `(T,)`."""
    across = np.asarray(across, dtype=np.float64)
    out = side * (across - across[0])
    furthest = float(out.max())
    if furthest < min_shift_m:
        return Moments(undecided="no_move")
    done = int(np.argmax(out >= settle_fraction * furthest))
    inside = np.asarray(start_share)[: done + 1] >= WHOLLY
    exits = _exits(inside)
    if len(exits):
        return Moments(ref_row=int(exits[-1]), done_row=done)
    start = np.flatnonzero(out[:done] <= move_start_m)[-1]
    return Moments(ref_row=int(start), done_row=done)


def pull_out_rows(
    speed: npt.ArrayLike,
    centre: npt.ArrayLike,
    heading: npt.ArrayLike,
    *,
    standstill_mps: float = STANDSTILL_MPS,
    moved_m: float = MOVED_M,
) -> Moments:
    """A pull-out's rows from the speed `(T,)`, the box centre `(T, 2)` and the heading `(T,)`."""
    stopped = np.asarray(speed) < standstill_mps
    off = np.flatnonzero(stopped[:-1] & ~stopped[1:]) + 1
    if not len(off):
        return Moments(undecided="no_move" if stopped.all() else "starts_moving")
    ref = int(off[0])
    centre = np.asarray(centre, dtype=np.float64)
    yaw = float(np.asarray(heading)[ref - 1])
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    across = (centre[ref:] - centre[ref - 1]) @ left
    done = np.flatnonzero(-KERB_SIDE * across >= moved_m)
    return Moments(ref_row=ref, done_row=None if not len(done) else ref + int(done[0]))
