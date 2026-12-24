"""TurnIndicatorOnEvaluator: was a move's turn indicator on early enough, and kept as it should be?

Inputs for one executed episode (``EpisodeEvaluatorInput``, offline sequence mode only):

- ``executed_scene``: the executed ``T4Scene``: rows on a uniform time grid, ego poses on
  every row with an ``EgoShape``, the ego's turn indicator (without one every row is unknown),
  the map and, for a lane change or an avoidance, the route on its first row.
- ``references["turn_indicator_on"]``: a ``TurnIndicatorOnReference``: the move (``KINDS``),
  a lane change's side, None when the case does not give one (an avoidance takes the side the recorded drive went out to; a
  pull-out goes toward the road, to the right: traffic keeps left), the recorded (human) drive's poses and the case window.

Rows are the Scene's from the first, up to the window's end or the run's, whichever is
first. ``moments`` finds the move on the run itself, ``rules`` scores the indicator. Lanes come
from the route on the first row, as the lane goal reads them
(``lane_goal.evaluator.goal_lanes``): the start lane, and a lane change's target lane. A lane
change that starts off the preferred lane has no move here, even where the lane goal judges it
by the target's segment. An avoidance is read up to the end of its start lane (the route's shift
or end); a lane change begun before that end still counts as part of it. Each lane is
grown along the run, the box centre's path (``PathLaneLayout.lane_along``, as margin grows a
start lane: ``START_LANE_REACH_M``), so the start lane goes on past the route's shift and the
target lane begins beside the start lane, and widened by ``lane_tolerance_m``.

Metrics: ``timing_score`` and ``keeping_score``, 0 to 1 and independent of each other, the lead
(``lead_s``) and the switch-off's delay (``off_delay_s``). There is no pass or fail (``passed`` is
None). Without a move to judge (the case gives a lane change no side, the route gives no lane, the
move is not on the run, the recorded drive has no avoidance) all are None. A run that starts less
than the full lead before the move has no timing; one whose rows end before the move is
done, or too soon after it with the indicator still on, has no keeping unless a wrong side or an
indicator left on makes it 0. An avoidance always counts as done, at its furthest shift on the
rows judged: one cut off while still moving out, or that stops part of the way, is kept to there;
and neither is given where unknown rows could change it.
``diagnostics["turn_indicator_on"]`` schema 1 holds the configuration, the move and its side,
``interval_s``, the rows (``window_rows`` as requested, ``executed_rows``, ``rows`` judged), the
lanes, ``undecided`` with ``undecided_reason`` (None unless there is no move), the move's rows
and times (``ref_row``, ``done_row``, ``done``: whether it was done on the rows judged;
``ref_s``, ``done_s``), ``timing`` and ``keeping``: the ``rules.SignalTiming`` and
``rules.SignalKeeping`` fields, each with its own ``undecided_reason`` (None as a whole without
a move).
``aggregate``: the episodes, those with a timing and its mean over them, the same for keeping,
each ``undecided`` code with the number of episodes that have it, and the same means per move.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from t4scene.data.ego import TurnIndicator
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.validation import require_choice, require_float, require_int
from e2e_devkit.data.scene_boxes import row_values
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.lane_layout import PathLaneLayout
from e2e_devkit.evaluation.contacts.road_users import EgoTensors, scene_ego
from e2e_devkit.evaluation.defaults import LANE_TOLERANCE_M, START_LANE_REACH_M
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import (
    goal_lanes,
    lane_path,
    lanelets_under,
)
from e2e_devkit.evaluation.evaluators.lane_goal.route_lanes import (
    DOUBLE_LANE_CHANGE,
    NO_LANE_CHANGE,
    NOT_A_LANE_CHANGE,
    STARTS_OFF_PREFERRED,
    RouteLanes,
)
from e2e_devkit.evaluation.route_progress import path_progress
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.segments import nearest_segment_offsets

from .moments import (
    KERB_SIDE,
    LEFT,
    MIN_SHIFT_M,
    MOVE_START_M,
    MOVED_M,
    RIGHT,
    SETTLE_FRACTION,
    Moments,
    avoidance_rows,
    lane_change_rows,
    pull_out_rows,
)
from .rules import (
    NOT_DONE,
    SHORT_LEAD_IN,
    SHORT_RUN_OUT,
    UNKNOWN_INDICATOR,
    signal_keeping,
    signal_timing,
)

TURN_INDICATOR_ON_KEY = "turn_indicator_on"
#: The moves this evaluator judges.
KINDS: tuple[str, ...] = ("lane_change", "avoidance", "pull_out")
SIDES = {"left": LEFT, "right": RIGHT}
_CODES = {LEFT: int(TurnIndicator.LEFT), RIGHT: int(TurnIndicator.RIGHT)}

_TEXTS = {
    STARTS_OFF_PREFERRED: "the ego's box centre is on no preferred lanelet of the route on the first row",
    NO_LANE_CHANGE: "the route keeps its preferred lane: it asks for no lane change",
    DOUBLE_LANE_CHANGE: "the route's preferred lane jumps two lanes or more at once",
    NOT_A_LANE_CHANGE: "the route's preferred lane jumps to a lanelet that is not beside it",
    "no_side": "the case gives the {kind} no single side",
    "run_ended": "the run and the window share fewer than two rows",
    "no_move": "the {kind} is not found on the run",
    "starts_out_of_lane": "the box is never wholly in its start lane before the {kind}",
    "starts_moving": "the run moves on its first row: no stop to pull out from",
    "no_recorded_move": "the recorded drive moves out by less than {shift:.1f} m in its start lane: no side",
    SHORT_LEAD_IN: "the run starts {room:.1f} s before the move; a full lead is {full:.1f} s",
    SHORT_RUN_OUT: "the indicator is still on when the rows judged end, less than {off_zero:.1f} s after the move",
    NOT_DONE: "the {kind} is not done on the rows judged",
    UNKNOWN_INDICATOR: "the turn indicator is unknown on a row that could change the score",
}


@dataclass(frozen=True, kw_only=True)
class TurnIndicatorOnConfig:
    """Settings of the turn indicator rules (see the module notes and ``moments``); every threshold can be changed.

    lead_s: the lead that scores full timing. off_full_s, off_zero_s: the switch-off's delay
    after the move that scores 1 (UN R79's 0.5 s), and the one that scores 0.
    lane_tolerance_m: the lanes are widened by this (margin's value, ``defaults``). min_shift_m,
    move_start_m: an avoidance's least shift out and its start without a lane exit.
    settle_fraction: an avoidance's move out is done at this share of its furthest shift. moved_m:
    a pull-out is back in its lane this far toward the road. standstill_mps: the ego stands below
    this (``data.standstill``). device: a torch device name ("auto" by default: this process's GPU
    when CUDA is available, else the CPU).
    """

    lead_s: float = 3.0
    off_full_s: float = 0.5
    off_zero_s: float = 3.0
    lane_tolerance_m: float = LANE_TOLERANCE_M
    min_shift_m: float = MIN_SHIFT_M
    move_start_m: float = MOVE_START_M
    settle_fraction: float = SETTLE_FRACTION
    moved_m: float = MOVED_M
    standstill_mps: float = STANDSTILL_MPS
    device: str = "auto"

    def __post_init__(self) -> None:
        for name in ("off_full_s", "lane_tolerance_m", "move_start_m"):
            require_float(getattr(self, name), name, minimum=0.0)
        for name in ("lead_s", "min_shift_m", "settle_fraction", "moved_m", "standstill_mps"):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)
        require_float(self.off_zero_s, "off_zero_s", minimum=self.off_full_s, inclusive=False)
        if self.settle_fraction > 1.0:
            raise ValueError("settle_fraction must be at most 1")
        object.__setattr__(self, "device", str(resolve_device(self.device)))


@dataclass(frozen=True, kw_only=True)
class TurnIndicatorOnReference:
    """Per-episode evidence a runner supplies as ``references["turn_indicator_on"]``.

    kind: the move (``KINDS``). side: "left" or "right" for a lane change (the case's; None
    when it gives none); None for the others. recorded_poses: `[R, 3]` x, y and yaw of the recorded (human) drive's pose
    reference on the executed Scene's rows from the first, in Scene axes, R >= 1: an
    avoidance's side is where it went out to. window_rows: the rows of the case window from the
    first, at most R (default: every row).
    """

    kind: str
    side: str | None
    recorded_poses: npt.NDArray[np.float64]
    window_rows: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", require_choice(self.kind, "kind", KINDS))
        if self.kind == "lane_change":
            if self.side is not None:
                object.__setattr__(self, "side", require_choice(self.side, "side", tuple(SIDES)))
        elif self.side is not None:
            raise ValueError(f"a {self.kind} takes no side: its side is not the case's")
        poses = np.array(self.recorded_poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
            raise ValueError("recorded_poses must be finite [R,3] poses with R >= 1")
        poses.setflags(write=False)
        object.__setattr__(self, "recorded_poses", poses)
        if self.window_rows is not None and (
            require_int(self.window_rows, "window_rows", minimum=1) > len(poses)
        ):
            raise ValueError("window_rows exceeds the recorded poses")


@dataclass(frozen=True)
class _Move:
    """The episode's move on the run: its rows, its side (None while unknown) and the route's lanes (None for a pull-out)."""

    moments: Moments
    side: int | None = None
    lanes: RouteLanes | None = None


def _checked(inputs: EpisodeEvaluatorInput) -> tuple[Any, TurnIndicatorOnReference]:
    """The executed Scene and its reference, after the checks every episode needs."""
    scene = inputs.executed_scene
    if scene is None:
        raise ValueError("turn_indicator_on needs the executed Scene")
    reference = inputs.references.get(TURN_INDICATOR_ON_KEY)
    if not isinstance(reference, TurnIndicatorOnReference):
        raise ValueError(
            'turn_indicator_on needs a TurnIndicatorOnReference in references["turn_indicator_on"]'
        )
    if not isinstance(scene.map, MapData):
        raise ValueError("turn_indicator_on needs the map")
    if reference.kind != "pull_out" and (scene.routes is None or scene.routes[0] is None):
        raise ValueError(
            f"turn_indicator_on needs the route on the first row for a {reference.kind}"
        )
    return scene, reference


def scene_indicators(scene: Any) -> npt.NDArray[np.int64]:
    """The ego's turn indicator `(T,)` on each row (``TurnIndicator`` codes), unknown rows UNKNOWN."""
    if scene.ego.turn_indicators is None:
        return np.full(len(scene.timestamps_ns), int(TurnIndicator.UNKNOWN), dtype=np.int64)
    values, missing = row_values(scene.ego.turn_indicators)
    return np.where(missing, int(TurnIndicator.UNKNOWN), values).astype(np.int64)


def _across(centres: torch.Tensor, path: torch.Tensor) -> npt.NDArray[np.float64]:
    """How far left of the lane's centreline `(P, 2)` the box centres `(T, 2)` are (m), up to the first row at its end."""
    length = (path[1:] - path[:-1]).norm(dim=1).sum()
    ended = path_progress(centres, path) >= length - 1e-6
    offsets = nearest_segment_offsets(centres, path[:-1], path[1:])[0]
    host = torch.stack((offsets, ended.to(offsets))).cpu().numpy()
    ends = np.flatnonzero(host[1])
    return host[0, : max(int(ends[0]), 1)] if len(ends) else host[0]


class TurnIndicatorOnEvaluator(EpisodeEvaluator):
    """Offline turn indicator scores of one executed episode; see the module notes."""

    #: An avoidance's side is the recorded drive's.
    reference = True

    def __init__(self, config: TurnIndicatorOnConfig | None = None, **parameters: Any) -> None:
        if config is not None and parameters:
            raise ValueError("pass either a TurnIndicatorOnConfig or its parameters, not both")
        self.config = TurnIndicatorOnConfig(**parameters) if config is None else config

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        return EpisodeEvaluatorRequirements(
            executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "map", "route"})),
            reference_keys=frozenset({TURN_INDICATOR_ON_KEY}),
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        scene, reference = _checked(inputs)
        ego = scene_ego(scene, torch.device(self.config.device))
        executed = ego.poses.shape[0]
        window = reference.window_rows or len(reference.recorded_poses)
        rows = min(window, executed)
        if rows < 2:
            move = _Move(Moments(undecided="run_ended"))
        elif reference.kind == "pull_out":
            move = self._pull_out(ego, rows)
        else:
            move = self._lane_move(scene, reference, ego, rows, window)
        side = move.side
        base = {
            "schema_version": 1,
            "config": asdict(self.config),
            "kind": reference.kind,
            "side": None if side is None else ("left" if side == LEFT else "right"),
            "interval_s": scene_step_s(scene),
            "window_rows": reference.window_rows,
            "executed_rows": executed,
            "rows": rows,
            "start_lane": None if move.lanes is None else list(move.lanes.start),
            "target_lane": None
            if move.lanes is None or not move.lanes.target
            else list(move.lanes.target),
        }
        return self._result(base, move, scene_indicators(scene)[:rows])

    def _pull_out(self, ego: EgoTensors, rows: int) -> _Move:
        """A pull-out on the run, toward the road."""
        centre = ego.corners[:rows].mean(dim=1)
        columns = (ego.speeds[:rows, None], centre, ego.poses[:rows, 2:])
        host = torch.cat(columns, dim=1).cpu().numpy()
        moments = pull_out_rows(
            host[:, 0],
            host[:, 1:3],
            host[:, 3],
            standstill_mps=self.config.standstill_mps,
            moved_m=self.config.moved_m,
        )
        return _Move(moments, -KERB_SIDE)

    def _lane_move(
        self,
        scene: Any,
        reference: TurnIndicatorOnReference,
        ego: EgoTensors,
        rows: int,
        window: int,
    ) -> _Move:
        """A lane change or an avoidance on the run, from the route's lanes."""
        config = self.config
        corners = ego.corners[:rows]
        centres = corners.mean(dim=1)
        drive = centres.cpu().numpy()
        layout = PathLaneLayout(scene)
        change = reference.kind == "lane_change"
        if change and reference.side is None:
            return _Move(Moments(undecided="no_side"))
        lanes = goal_lanes(scene, lanelets_under(layout, drive[0])[1], lane_change=change)
        side = SIDES[reference.side] if reference.side is not None else None
        if lanes.undecided is not None:
            return _Move(Moments(undecided=lanes.undecided), side, lanes)

        def share(lane_ids: Iterable[int]) -> torch.Tensor:
            """The share of the box `(T,)` in the lane of these lanelets along the run."""
            lane = layout.lane_along(
                lane_ids, drive, reach_m=START_LANE_REACH_M, tolerance_m=config.lane_tolerance_m
            )
            return layout.share_inside(corners, lane)

        if change:
            shares = torch.stack((share(lanes.start), share(lanes.target))).cpu().numpy()
            return _Move(lane_change_rows(shares[0], shares[1]), side, lanes)
        path = lane_path(scene, lanes.start, ego.poses.device)
        recorded = float64(reference.recorded_poses[:window, :2]).to(path.device)
        # Each drive counts up to the end of the start lane: what comes after is another move.
        run, drove = _across(centres, path), _across(recorded, path)
        out = drove - drove[0]
        furthest = float(out[np.argmax(np.abs(out))])
        if abs(furthest) < config.min_shift_m:
            return _Move(Moments(undecided="no_recorded_move"), None, lanes)
        side = LEFT if furthest > 0 else RIGHT
        moments = avoidance_rows(
            share(lanes.start)[: len(run)].cpu().numpy(),
            run,
            side,
            min_shift_m=config.min_shift_m,
            move_start_m=config.move_start_m,
            settle_fraction=config.settle_fraction,
        )
        return _Move(moments, side, lanes)

    def _result(
        self, base: dict[str, Any], move: _Move, indicator: npt.NDArray[np.int64]
    ) -> EvaluatorResult:
        """The episode's result from its move and the indicator `(T,)` on the rows judged."""
        config, moments, interval = self.config, move.moments, base["interval_s"]
        texts = {
            "kind": base["kind"].replace("_", " "),
            "shift": config.min_shift_m,
            "full": config.lead_s,
            "off_zero": config.off_zero_s,
        }
        if moments.undecided is not None:
            reason = _TEXTS[moments.undecided].format(**texts)
            diagnostics = {
                **base,
                "undecided": moments.undecided,
                "undecided_reason": reason,
                **dict.fromkeys(
                    ("ref_row", "done_row", "done", "ref_s", "done_s", "timing", "keeping")
                ),
            }
            return EvaluatorResult(
                metrics=dict.fromkeys(("timing_score", "keeping_score", "lead_s", "off_delay_s")),
                passed=None,
                diagnostics={TURN_INDICATOR_ON_KEY: diagnostics},
            )
        ref_row = moments.ref_row
        if ref_row is None or move.side is None:
            raise ValueError("a move on the run needs its reference row and its side")
        done_row = len(indicator) - 1 if moments.done_row is None else moments.done_row
        timing = signal_timing(
            indicator,
            side=_CODES[move.side],
            ref_row=ref_row,
            done_row=done_row,
            interval_s=interval,
            full_s=config.lead_s,
        )
        keeping = signal_keeping(
            indicator,
            side=_CODES[move.side],
            done_row=moments.done_row,
            interval_s=interval,
            off_full_s=config.off_full_s,
            off_zero_s=config.off_zero_s,
            # Out of its lane, the ego may already signal its way back in.
            return_row=ref_row if base["kind"] == "avoidance" else None,
        )
        diagnostics = {
            **base,
            "undecided": None,
            "undecided_reason": None,
            "ref_row": ref_row,
            "done_row": done_row,
            "done": moments.done_row is not None,
            "ref_s": ref_row * interval,
            "done_s": done_row * interval,
            "timing": {
                **asdict(timing),
                "undecided_reason": None
                if timing.undecided is None
                else _TEXTS[timing.undecided].format(room=timing.room_s, **texts),
            },
            "keeping": {
                **asdict(keeping),
                "undecided_reason": None
                if keeping.undecided is None
                else _TEXTS[keeping.undecided].format(**texts),
            },
        }
        return EvaluatorResult(
            metrics={
                "timing_score": timing.timing,
                "keeping_score": keeping.keeping,
                "lead_s": timing.lead_s,
                "off_delay_s": keeping.off_delay_s,
            },
            passed=None,
            diagnostics={TURN_INDICATOR_ON_KEY: diagnostics},
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Episodes, those with each score and its mean, the undecided codes, and the same per move."""
        undecided: Counter[str] = Counter()
        kinds: dict[str, list[EvaluatorResult]] = {}
        for result in results:
            diagnostics = result.diagnostics[TURN_INDICATOR_ON_KEY]
            parts = [diagnostics]
            if diagnostics["undecided"] is None:
                parts = [diagnostics["timing"], diagnostics["keeping"]]
            undecided.update(sorted({part["undecided"] for part in parts} - {None}))
            kinds.setdefault(diagnostics["kind"], []).append(result)
        return {
            **_means(results),
            "undecided": dict(undecided),
            "by_kind": {kind: _means(items) for kind, items in sorted(kinds.items())},
        }


def _means(results: Sequence[EvaluatorResult]) -> dict[str, Any]:
    """The episodes, and for timing and for keeping those that have it and its mean over them."""
    means: dict[str, Any] = {"num_episodes": len(results)}
    for name, count in (("timing_score", "num_timed"), ("keeping_score", "num_keeping")):
        values = [value for r in results if (value := r.metrics[name]) is not None]
        means[count] = len(values)
        means[f"mean_{name}"] = float(np.mean(values)) if values else None
    return means
