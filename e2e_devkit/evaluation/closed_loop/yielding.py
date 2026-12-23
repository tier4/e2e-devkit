"""Prepare a yielding scene's recording once, then score its executions with the same public IDs.

The explicit offline caller of ``yield_crossing``, beside ``closed_loop.margin``.
It does not change Source output or EPDMS association. On the recording, and
only there: the data layer joins short track gaps (``find_track_aliases``), the
picker chooses the scene's targets from the human drive
(``evaluators.yield_crossing.targets.pick_targets``) and joins the longer gaps
of their pieces (``find_kept_track_joins``). Every execution gets those same
aliases and the same reference, so no per-scene IDs are written by hand: the
scene's kind (its label), its window and the recording decide. Known tracking
errors may be named as ignored IDs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy.typing as npt
from t4scene import T4Scene

from e2e_devkit.common.validation import require_string_tuple
from e2e_devkit.evaluation.contacts.road_users import scene_window_rows
from e2e_devkit.evaluation.contacts.track_pieces import (
    StitchRules,
    find_track_aliases,
    merge_scene_tracks,
)
from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import (
    YIELD_CROSSING_REFERENCE_KEY,
)
from e2e_devkit.evaluation.evaluators.yield_crossing.targets import (
    TargetPick,
    TargetRules,
    pick_targets,
)

from .recorded import RecordedEpisode, recorded_ego


class RecordedYieldEpisode(RecordedEpisode):
    """One recorded yielding scene, its picked targets and its reference, shared by model runs.

    kind: ``pedestrian_yield`` or ``vehicle_yield``
    (``evaluators.yield_crossing.targets.SCENE_KINDS``). window_rows: the scene window's rows from
    the first (default: every row); later rows are the recording's tail, which some target rules
    read (``scene_window_rows``: at least two rows). The reference's recorded path is the human
    drive inside the window. crosswalks: rings `(V, 2)` in the map's coordinates (default: the Scene
    map's crosswalk lanelets, ``map_crosswalks``). target_rules: the picker's thresholds, including
    the longer-gap joins of the targets' pieces. stitch_rules: the same-road-user tests of the
    short-gap joins and of those target joins alike, given here or as ``target_rules.stitch`` (two
    different ones are refused). device: the picker's torch device ("auto" by default: this
    process's GPU when CUDA is available, else the CPU).
    """

    reference_key = YIELD_CROSSING_REFERENCE_KEY
    what = "yield"

    def __init__(
        self,
        recorded_scene: T4Scene,
        *,
        kind: str,
        window_rows: int | None = None,
        ignored_track_ids: Sequence[str] = (),
        crosswalks: Sequence[npt.ArrayLike] | None = None,
        stitch_rules: StitchRules | None = None,
        target_rules: TargetRules | None = None,
        device: str = "auto",
    ) -> None:
        poses, self._ego_shape = recorded_ego(recorded_scene, what=self.what)
        window = scene_window_rows(window_rows, len(poses))
        ignored = require_string_tuple(tuple(ignored_track_ids), "ignored_track_ids")
        rules = TargetRules() if target_rules is None else target_rules
        if not isinstance(rules, TargetRules):
            raise ValueError("target_rules must be TargetRules")
        if stitch_rules is not None:
            if not isinstance(stitch_rules, StitchRules):
                raise ValueError("stitch_rules must be StitchRules")
            if target_rules is not None and target_rules.stitch != stitch_rules:
                raise ValueError("stitch_rules and target_rules.stitch must be the same rules")
            rules = replace(rules, stitch=stitch_rules)
        # One set of same-road-user tests for the short gaps and the targets' longer ones.
        short = find_track_aliases(recorded_scene, rules=rules.stitch, ignored_track_ids=ignored)
        pick = pick_targets(
            merge_scene_tracks(recorded_scene, short),
            kind=kind,
            window_rows=window,
            crosswalks=crosswalks,
            ignored_track_ids=ignored,
            rules=rules,
            device=device,
        )
        joins = dict(pick.track_aliases)
        # One alias map: every short-gap piece points at its target when its owner was joined.
        self._aliases = {piece: joins.get(owner, owner) for piece, owner in short.items()} | joins
        self.recorded_scene = merge_scene_tracks(recorded_scene, self._aliases)
        self.pick: TargetPick = pick
        self.reference = pick.reference(poses[:window, :2], ignored)
