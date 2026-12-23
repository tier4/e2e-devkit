"""Checks and joins shared by every evaluator of recorded/executed pairs.

A closed-loop evaluator that compares an execution with its recording (margin, yield_crossing)
prepares the recording once. It checks that the recording holds the human drive on every row and
finds the recording's track aliases. Each execution is then checked against the recording (same
sample, clock prefix, coordinate frame and ego shape: ``check_execution``) and joined with the
same aliases, so every model run of a scene sees the same public IDs. An evaluator that reads only
the ego (lead_departure) checks the execution and joins no tracks.

A run may keep a tracker's switch frame that its recording lost. There the earlier ID's observation
is dropped, or the later ID's lone first one when the frame landed a row or two before the earlier
ID's last row (``evaluation.contacts.track_pieces.drop_switch_rows``).

An execution joined by ``aligned_execution`` carries the recording's route on its rows. A simulator
replays the route and records none; a run that does carry a route must carry the recording's where
it has one.

``what`` names the evaluator in the messages. ``RecordedEpisode`` joins the runs; each evaluator's
preparation (``closed_loop.margin``, ``closed_loop.yielding``, ``closed_loop.lead_departure``)
builds its reference and names its context key.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
from t4scene import T4Scene
from t4scene.data.array_ops import is_tensor, to_numpy
from t4scene.data.ego import EgoShape
from t4scene.data.route import RouteSequence

from e2e_devkit.data.scene_times import require_grid_times
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.contacts.track_pieces import (
    drop_switch_rows,
    merge_scene_tracks,
)
from e2e_devkit.maps.route import route_segments


def recorded_ego(
    recorded_scene: T4Scene, *, what: str
) -> tuple[npt.NDArray[np.float64], EgoShape | None]:
    """The recorded (human) ego poses `(R, 3)` and its shape.

    The poses are checked known on every row of the recording."""
    recorded_scene.validate()
    ego = recorded_scene.ego
    if ego is None or ego.poses is None or is_tensor(ego.poses):
        raise ValueError(f"{what} preparation needs recorded NumPy ego poses")
    poses = np.ma.asarray(ego.poses)
    # np.asarray below drops the mask; validate() and each reference refuse non-finite poses.
    if np.ma.getmaskarray(poses).any():
        raise ValueError(f"{what} preparation needs known recorded poses on every row")
    if ego.available is not None and not np.ma.asarray(ego.available).filled(False).all():
        raise ValueError(f"{what} preparation needs recorded ego on every row")
    require_grid_times(recorded_scene, ego.odometry_timestamps_ns, name="recorded ego poses")
    return np.asarray(poses), ego.shape


@dataclass(frozen=True)
class JoinedRun:
    """One run joined to its recording: the evaluator's input and what the join dropped.

    dropped_switch_rows: the run's observations dropped on tracker switch rows, as
    (track ID, row) pairs by row (``evaluation.contacts.track_pieces.drop_switch_rows``).
    """

    inputs: EpisodeEvaluatorInput
    dropped_switch_rows: tuple[tuple[str, int], ...]


def check_execution(recorded: T4Scene, executed_scene: T4Scene, ego_shape: EgoShape | None) -> None:
    """Refuse an execution that does not belong to the recording.

    It must have the recording's sample identity, a prefix of its timestamps (at
    least two rows: an execution may end early), its coordinate frame and its ego
    shape, executed ego poses on its own rows and, on each row where it carries a route,
    the recording's route there.
    """
    executed_scene.validate()
    if executed_scene.scene_metadata.scene_id != recorded.scene_metadata.scene_id or (
        executed_scene.scene_metadata.recording_id != recorded.scene_metadata.recording_id
    ):
        raise ValueError("execution must belong to the same recorded Scene")
    rows = len(executed_scene.timestamps_ns)
    if (
        rows < 2
        or rows > len(recorded.timestamps_ns)
        or not np.array_equal(executed_scene.timestamps_ns, recorded.timestamps_ns[:rows])
    ):
        raise ValueError("execution timestamps must be a prefix of the recorded Scene")
    expected, actual = recorded.global_origin_3d, executed_scene.global_origin_3d
    if expected is None or actual is None:
        same_frame = expected is actual
    else:
        same_frame = np.allclose(
            to_numpy(expected, detach=True, copy_arrays=False),
            to_numpy(actual, detach=True, copy_arrays=False),
            rtol=0,
            atol=1e-9,
        )
    if not same_frame:
        raise ValueError("execution must use the recorded Scene coordinate frame")
    if executed_scene.ego is None or executed_scene.ego.shape != ego_shape:
        raise ValueError("execution must use the recorded ego shape")
    require_grid_times(
        executed_scene, executed_scene.ego.odometry_timestamps_ns, name="executed ego poses"
    )
    if executed_scene.routes is not None and not _same_route(
        recorded.routes, executed_scene.routes, rows
    ):
        raise ValueError("execution route must be the recorded Scene's route on its rows")


def _same_route(recorded: RouteSequence | None, executed: RouteSequence, rows: int) -> bool:
    """Whether the executed route is the recorded one on the first ``rows`` rows where it has one.

    It is compared once per distinct pair of routes.
    """
    if recorded is None:
        return not bool((to_numpy(executed.indices)[:rows] >= 0).any())
    pairs = np.unique(
        np.stack((to_numpy(executed.indices)[:rows], to_numpy(recorded.indices)[:rows]), axis=1),
        axis=0,
    )
    return all(
        ran < 0
        or (kept >= 0 and route_segments(executed.rows[ran]) == route_segments(recorded.rows[kept]))
        for ran, kept in pairs.tolist()
    )


def aligned_execution(
    recorded: T4Scene,
    executed_scene: T4Scene,
    aliases: Mapping[str, str],
    ego_shape: EgoShape | None,
    *,
    what: str,
) -> tuple[T4Scene, tuple[tuple[str, int], ...]]:
    """The execution with the recording's aliases applied, once it is checked against the recording.

    It must pass ``check_execution`` and have executed annotations on its own rows.
    On a row where a tracker switched IDs (the earlier piece's last row, the later
    one's first) the later piece's observation is kept; on the later piece's lone
    first row a row or two before the earlier piece's last, the earlier piece's
    observation is kept (``evaluation.contacts.track_pieces.drop_switch_rows``).
    The joined execution carries the recording's route on its rows. Returns the
    joined execution and the observations dropped there, as (track ID, row) pairs.
    """
    check_execution(recorded, executed_scene, ego_shape)
    if executed_scene.annotations is None:
        raise ValueError(f"{what} preparation needs executed annotations")
    require_grid_times(
        executed_scene, executed_scene.annotations.timestamps_ns, name="executed annotations"
    )
    trimmed, dropped = drop_switch_rows(executed_scene, aliases)
    joined = merge_scene_tracks(trimmed, aliases)
    if recorded.routes is not None:
        joined = replace(joined, routes=recorded.routes.slice_time(0, len(joined.timestamps_ns)))
    return joined, dropped


def with_reference(
    references: Mapping[str, Any] | None, key: str, reference: Any, *, what: str
) -> dict[str, Any]:
    """A new references mapping with the reference under ``key``; an existing one is refused."""
    references = {} if references is None else references
    if key in references:
        raise ValueError(f"references already contain a {what} reference")
    return {**references, key: reference}


class RecordedEpisode:
    """One recording prepared once for one evaluator, shared by its model runs.

    A preparation sets ``recorded_scene`` (the recording with its tracks joined by
    ``_aliases``), ``reference`` and ``_ego_shape``, and names the reference's context key
    (``reference_key``) and itself in messages (``what``). ``join(run).inputs`` is the
    evaluator's input for a run.
    """

    reference_key: ClassVar[str]
    what: ClassVar[str]
    recorded_scene: T4Scene
    reference: Any
    _aliases: dict[str, str]
    _ego_shape: EgoShape | None

    @property
    def aliases(self) -> dict[str, str]:
        """A copy of the recording's piece-to-public-ID map, for result provenance."""
        return dict(self._aliases)

    def join(
        self, executed_scene: T4Scene, *, references: Mapping[str, Any] | None = None
    ) -> JoinedRun:
        """Join an aligned execution, attach the recorded reference and report what was dropped."""
        executed, dropped = aligned_execution(
            self.recorded_scene, executed_scene, self._aliases, self._ego_shape, what=self.what
        )
        # The whole recorded reference: the evaluator judges a shortened run on its own rows.
        return JoinedRun(self._inputs(executed, references), dropped)

    def _inputs(
        self, executed: T4Scene, references: Mapping[str, Any] | None
    ) -> EpisodeEvaluatorInput:
        return EpisodeEvaluatorInput(
            executed_scene=executed,
            references=with_reference(
                references, self.reference_key, self.reference, what=self.what
            ),
        )
