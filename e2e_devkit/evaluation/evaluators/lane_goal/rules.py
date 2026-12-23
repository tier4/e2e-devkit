"""The lane goal's rules, on per-row shares: does a run get into its goal lane, and when?

Every function here is pure: it reads, per row, the share of the run's box in its goal
lane (0 to 1) and, for a lane change, the row on which it reached the route's switch or,
for an avoidance or a pull-out, how far along the goal lane its rear bumper is (m), and
returns a ``GoalVerdict`` or `[first, end)` pairs of rows. The evaluator (``evaluator``)
measures them on the map. Rows are the Scene's from the first; the window is rows
`[0, window)`.

- Lane change: the run reaches its goal on the first row with at least ``complete_share``
  of its box in the target lane, at most ``deadline_rows`` after the run itself reached the
  route's switch to that lane (``switch_tick``) and inside the window. Drifting out again
  later does not undo it. Too late, or never by the deadline, is ``not_complete_in_time``;
  a window that ends before the deadline (or before the run reached the switch) without it
  is ``not_in_target_lane``.

For the other two, a run is in a lane on a row when at least ``lane_share`` of its box is.

- Avoidance: the run reaches its goal on the first row at or after it got past the
  blocking vehicle (its rear bumper beyond the vehicle's far end, ``past_m``) on which it
  is back in its start lane. Drifting out again later, for a turn ahead, does not undo
  it; a run that never left its lane reaches it once past.
- Pull-out: the run is judged on its last row inside the window: it passes when it has
  left its stop there (its rear bumper past where its front bumper was on the first row,
  ``past_m``: the whole box clear of where it stood) and is in its target lane. A stop
  area beside or in the lane can hold much of the box in the target lane from the
  start, so the share alone does not pass. ``goal_tick`` is the row from which both hold
  to that last row.

A lane change that starts complete has no verdict (``starts_in_target``): there is no lane
change left to judge. A run shorter than its window that has not reached its goal by its
own last row has no verdict either (``run_ended``): it might still have reached it. A lane
change that missed its deadline could not, so it fails. Each verdict code is in
``FAILURES`` or ``UNDECIDED``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from .route_lanes import (
    DOUBLE_LANE_CHANGE,
    NO_LANE_CHANGE,
    NOT_A_LANE_CHANGE,
    STARTS_OFF_PREFERRED,
    STARTS_OFF_ROUTE,
)

# The run did not reach its goal (the verdict False).
FAILURES: tuple[str, ...] = (
    "not_in_target_lane",
    "not_complete_in_time",
    "not_past_vehicle",
    "not_in_start_lane",
    "not_left_stop",
)
#: A run that ended before its window and could still have reached its goal: the run, not the scene, has no verdict.
RUN_ENDED = "run_ended"
# No verdict (None): no lane to judge (the route's), no blocking vehicle, or a short run.
UNDECIDED: tuple[str, ...] = (
    STARTS_OFF_PREFERRED,
    STARTS_OFF_ROUTE,
    NO_LANE_CHANGE,
    DOUBLE_LANE_CHANGE,
    NOT_A_LANE_CHANGE,
    "starts_in_target",
    "no_blocking_vehicle",
    RUN_ENDED,
)


@dataclass(frozen=True, kw_only=True)
class GoalVerdict:
    """One episode's goal: reached (goal_tick), failed (failure) or without a verdict (undecided).

    goal_tick: None unless reached; a lane change's is its first row with the change
    complete, an avoidance's its first row back in its
    start lane after the blocking vehicle, a pull-out's the row from which it has left its
    stop and is in its target lane to its last judged row. end_share: the share of its box
    in the goal lane on its last judged row (None without a goal lane). Lane change only
    (None otherwise): switch_tick, the row on which the run reached the route's switch to
    the target lane; complete_tick, its first row from there on with the change complete,
    in time or not (None when either never happens inside the window). Avoidance and
    pull-out only (None otherwise): past_m, the blocking vehicle's far end along the start
    lane, or where the pull-out's front bumper was on its first row along the target lane;
    progress_tick, the run's first row past it (its rear bumper beyond past_m);
    max_progress_m, how far along that lane the rear bumper got inside the window.
    """

    goal_tick: int | None = None
    failure: str | None = None
    undecided: str | None = None
    end_share: float | None = None
    switch_tick: int | None = None
    complete_tick: int | None = None
    past_m: float | None = None
    progress_tick: int | None = None
    max_progress_m: float | None = None

    def __post_init__(self) -> None:
        if self.failure is not None and self.undecided is not None:
            raise ValueError("a goal verdict holds one of failure and undecided, not both")
        if self.failure is not None and self.failure not in FAILURES:
            raise ValueError(f"failure must be one of {list(FAILURES)}, got {self.failure!r}")
        if self.undecided is not None and self.undecided not in UNDECIDED:
            raise ValueError(f"undecided must be one of {list(UNDECIDED)}, got {self.undecided!r}")
        if self.goal_tick is not None and (self.failure or self.undecided):
            raise ValueError("a goal_tick is a reached goal: it takes no failure or undecided")

    @property
    def passed(self) -> bool | None:
        """None without a verdict, False on a failure, else True."""
        if self.undecided is not None:
            return None
        return self.failure is None


def lane_runs(inside: npt.NDArray[np.bool_]) -> list[list[int]]:
    """The maximal runs of True rows, as `[first, end)` pairs of rows."""
    steps = np.diff(np.concatenate([[0], np.asarray(inside, dtype=np.int8), [0]]))
    starts, ends = np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)
    return [[int(first), int(end)] for first, end in zip(starts, ends, strict=True)]


def _judged(share: npt.ArrayLike, window: int) -> npt.NDArray[np.float64]:
    """The shares of the judged rows: the window's, or the run's when it is shorter."""
    values = np.asarray(share, dtype=np.float64)
    if window < 1:
        raise ValueError("window must be at least 1 row")
    if not len(values):
        raise ValueError("the run needs at least one row")
    return values[:window]


def _stays_from(inside: npt.NDArray[np.bool_]) -> int | None:
    """The first row from which every row to the last is True, or None when the last is False."""
    if not inside[-1]:
        return None
    out = np.flatnonzero(~inside)
    return int(out[-1] + 1) if len(out) else 0


def lane_change_goal(
    share: npt.ArrayLike,
    *,
    window: int,
    switch_tick: int | None,
    complete_share: float,
    deadline_rows: int,
) -> GoalVerdict:
    """Whether the run `(T,)` completes its lane change in time, inside the window.

    share: its box's share in the target lane per row; switch_tick: the row on which it
    reached the route's switch to that lane (None: never); deadline_rows: the rows it has
    from there to get complete_share of its box in.
    """
    judged = _judged(share, window)
    if switch_tick is not None and switch_tick >= len(judged):
        switch_tick = None
    complete = None
    late = False
    if switch_tick is not None:
        done = np.flatnonzero(judged[switch_tick:] >= complete_share)
        complete = switch_tick + int(done[0]) if len(done) else None
        deadline = switch_tick + deadline_rows
        late = len(judged) > deadline if complete is None else complete > deadline
    found = GoalVerdict(
        end_share=float(judged[-1]), switch_tick=switch_tick, complete_tick=complete
    )
    if judged[0] >= complete_share:
        return replace(found, undecided="starts_in_target")
    if late:
        return replace(found, failure="not_complete_in_time")
    if complete is not None:
        return replace(found, goal_tick=complete)
    if len(judged) == window:
        return replace(found, failure="not_in_target_lane")
    return replace(found, undecided=RUN_ENDED)


def avoidance_goal(
    share: npt.ArrayLike,
    progress: npt.ArrayLike,
    *,
    past_m: float,
    window: int,
    lane_share: float,
) -> GoalVerdict:
    """Whether the run `(T,)` gets past the blocking vehicle and is back in its start lane after it, inside the window.

    share: its box's share in the start lane per row; progress: how far along the start
    lane its rear bumper is per row (m); past_m: the blocking vehicle's far end there.
    """
    judged = _judged(share, window)
    along = np.asarray(progress, dtype=np.float64)[: len(judged)]
    if len(along) != len(judged):
        raise ValueError("progress must have the rows of share")
    past = np.flatnonzero(along >= past_m)
    reached = int(past[0]) if len(past) else None
    found = GoalVerdict(
        end_share=float(judged[-1]),
        past_m=float(past_m),
        progress_tick=reached,
        max_progress_m=float(along.max()),
    )
    if reached is not None:
        back = np.flatnonzero(judged[reached:] >= lane_share)
        if len(back):
            return replace(found, goal_tick=reached + int(back[0]))
    if len(judged) < window:
        return replace(found, undecided=RUN_ENDED)
    failure = "not_past_vehicle" if reached is None else "not_in_start_lane"
    return replace(found, failure=failure)


def pull_out_goal(
    share: npt.ArrayLike,
    progress: npt.ArrayLike,
    *,
    stop_front_m: float,
    window: int,
    lane_share: float,
) -> GoalVerdict:
    """Whether the run `(T,)` has left its stop and is in its target lane on its last row inside the window.

    share: its box's share in the target lane per row; progress: how far along the target
    lane its rear bumper is per row (m); stop_front_m: where its front bumper was on the
    first row, along the same lane.
    """
    judged = _judged(share, window)
    along = np.asarray(progress, dtype=np.float64)[: len(judged)]
    if len(along) != len(judged):
        raise ValueError("progress must have the rows of share")
    left = along >= stop_front_m
    departed = np.flatnonzero(left)
    found = GoalVerdict(
        end_share=float(judged[-1]),
        past_m=float(stop_front_m),
        progress_tick=int(departed[0]) if len(departed) else None,
        max_progress_m=float(along.max()),
    )
    goal = _stays_from(left & (judged >= lane_share))
    if goal is not None:
        return replace(found, goal_tick=goal)
    if len(judged) < window:
        return replace(found, undecided=RUN_ENDED)
    return replace(found, failure="not_in_target_lane" if left[-1] else "not_left_stop")
