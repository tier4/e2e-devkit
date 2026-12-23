"""Prepare recorded evidence once, then score margin executions with the same public IDs.

This is an explicit offline caller, outside the evaluators. It does not change
Source output or EPDMS association. Scenes are borrowed read-only and must use
the same sample identity, clock, coordinate frame and ego shape. An execution
may end early, but must start at the recording's first row.

The checks of the recording, the alignment checks and the join of an execution
(``join``) are not margin-specific: they live in ``closed_loop.recorded``, which
``closed_loop.yielding`` and ``closed_loop.lead_departure`` share. The margin
reference and its context key stay here; ``MarginEvaluator`` scores ``join(run).inputs``.

A case with a lane goal (``lane_goal`` in the scenario manifest: a lane change, an
avoidance or a pull-out) is judged on two verdicts: margin's and the lane goal's
(``evaluators.lane_goal``, on the same inputs). ``scene_verdict`` combines them; a
normal scene's lane goal without a verdict leaves margin's unless its run ended before the
window (``run_ended``; ``easy``: the case's level).
An easy lane change or avoidance (``every_road_user``: no road user interacts with the
ego) runs margin in its easy-scene mode (``MarginReference.every_road_user``: every road
user counts), and the lane goal gives an easy lane change less time.
"""

from __future__ import annotations

from t4scene import T4Scene

from e2e_devkit.common.validation import require_bool
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.track_pieces import (
    StitchRules,
    find_track_aliases,
    merge_scene_tracks,
)
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import LANE_GOAL_KEY
from e2e_devkit.evaluation.evaluators.lane_goal.rules import RUN_ENDED
from e2e_devkit.evaluation.evaluators.margin.evaluator import (
    MARGIN_REFERENCE_KEY,
    MarginReference,
)

from .recorded import RecordedEpisode, recorded_ego


class RecordedMarginEpisode(RecordedEpisode):
    """One recorded Scene and explicit scenario metadata, shared by model runs.

    The recorded ego supplies the reference poses. ``kind``, ``window_rows``,
    ignored IDs, the trailing-vehicle flag, ``lane_goal`` and ``every_road_user`` come from
    the scenario manifest, never from the model trajectory. Matching runs only on the recording.
    ``join`` applies its aliases to an execution and builds its margin input;
    other evaluators can consume that very same ``executed_scene``.

    ``lane_goal`` marks a case also judged on its lane goal (``evaluators.lane_goal``, on
    the same inputs as margin), which reads the route: a recording without a route on its
    first row is refused. ``every_road_user`` marks an easy lane change or avoidance: margin
    then counts every road user (``MarginReference.every_road_user``, which refuses a
    trailing vehicle), and the lane goal gives a lane change less time.
    """

    reference_key = MARGIN_REFERENCE_KEY
    what = "margin"

    def __init__(
        self,
        recorded_scene: T4Scene,
        *,
        kind: str,
        window_rows: int | None = None,
        ignored_track_ids: tuple[str, ...] = (),
        trailing_vehicle: bool = False,
        lane_goal: bool = False,
        every_road_user: bool = False,
        stitch_rules: StitchRules | None = None,
    ) -> None:
        lane_goal = require_bool(lane_goal, "lane_goal")
        poses, self._ego_shape = recorded_ego(recorded_scene, what=self.what)
        reference = MarginReference(
            kind=kind,
            recorded_poses=poses,
            window_rows=window_rows,
            ignored_track_ids=ignored_track_ids,
            trailing_vehicle=trailing_vehicle,
            every_road_user=every_road_user,
        )
        if lane_goal and (recorded_scene.routes is None or recorded_scene.routes[0] is None):
            raise ValueError("lane_goal needs the recording's route on its first row")
        self._aliases = find_track_aliases(
            recorded_scene, rules=stitch_rules, ignored_track_ids=reference.ignored_track_ids
        )
        self.recorded_scene = merge_scene_tracks(recorded_scene, self._aliases)
        self.reference = reference
        self.lane_goal = lane_goal


def scene_verdict(
    margin: EvaluatorResult, goal: EvaluatorResult | None, *, easy: bool
) -> bool | None:
    """A scene's verdict: margin's, ANDed with the lane goal's for a case with one.

    Any False gives False; else any None (no verdict) gives None; else True. A lane goal
    without a verdict because its run ended before the window (``run_ended``) counts at
    every level: the run, not the scene, has none. Any other lane goal without a verdict
    (the scene gives it nothing to judge, ``no_blocking_vehicle`` say) counts only in an
    easy scene, which is judged on its manoeuvre; in a normal one it leaves margin's
    verdict, so the lane goal adds failures only.
    """
    verdicts = [margin.passed]
    if goal is not None and (
        easy or goal.passed is not None or goal.diagnostics[LANE_GOAL_KEY]["undecided"] == RUN_ENDED
    ):
        verdicts.append(goal.passed)
    if any(verdict is False for verdict in verdicts):
        return False
    return None if any(verdict is None for verdict in verdicts) else True
