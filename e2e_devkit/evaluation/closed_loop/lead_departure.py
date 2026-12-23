"""Prepare a recorded set-off behind a lead vehicle once, then join each execution to it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from t4scene import T4Scene

from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.evaluation.contacts.road_users import scene_window_rows
from e2e_devkit.evaluation.evaluators.lead_departure.evaluator import (
    LEAD_DEPARTURE_REFERENCE_KEY,
    ROOM_AFTER_S,
    ROOM_BEFORE_S,
    LeadDepartureReference,
    set_off_speeds,
)

from .recorded import JoinedRun, RecordedEpisode, check_execution, recorded_ego


class RecordedLeadDepartureEpisode(RecordedEpisode):
    """One recorded set-off behind a lead vehicle, shared by model runs, as
    ``closed_loop.margin`` and ``closed_loop.yielding`` prepare theirs.

    recorded_scene starts at the episode's first row. window_rows: the rows of the
    episode, from the first (``contacts.road_users.scene_window_rows``).
    lead_departure_ns: when the lead set off in the recording, on its clock (the case's
    ``lead_departure_ns`` tag). standstill_mps: the evaluator's. A recording the evaluator cannot
    judge (see docs/lead-departure-scene-evaluation.md) is refused with a ValueError naming why.
    No track is joined.
    """

    reference_key = LEAD_DEPARTURE_REFERENCE_KEY
    what = "lead_departure"

    def __init__(
        self,
        recorded_scene: T4Scene,
        *,
        window_rows: int,
        lead_departure_ns: int,
        standstill_mps: float,
    ) -> None:
        poses, self._ego_shape = recorded_ego(recorded_scene, what=self.what)
        times = recorded_scene.timestamps_ns
        window = scene_window_rows(window_rows, len(times))
        self.reference = LeadDepartureReference(
            lead_departure_ns=lead_departure_ns, window_rows=window
        )
        lead = self.reference.lead_departure_ns
        before_ns = lead - int(times[0])
        after_ns = int(times[window - 1]) - lead
        if before_ns < s_to_ns(ROOM_BEFORE_S) or after_ns < s_to_ns(ROOM_AFTER_S):
            raise ValueError(
                f"the episode runs from {ns_to_s(before_ns):.2f} s before the lead's set-off to"
                f" {ns_to_s(after_ns):.2f} s after it; judging needs {ROOM_BEFORE_S:.1f} s before"
                f" and {ROOM_AFTER_S:.1f} s after"
            )
        speed = float(set_off_speeds(poses[:window], scene_step_s(recorded_scene))[0])
        if abs(speed) >= standstill_mps:
            raise ValueError(
                f"the recorded ego moves at the episode start ({speed:.2f} m/s,"
                f" not below {standstill_mps} m/s)"
            )
        self.recorded_scene = recorded_scene
        self._aliases = {}  # no track is joined

    def join(
        self, executed_scene: T4Scene, *, references: Mapping[str, Any] | None = None
    ) -> JoinedRun:
        """Check an execution against the recording and attach the reference; drop nothing."""
        check_execution(self.recorded_scene, executed_scene, self._ego_shape)
        return JoinedRun(self._inputs(executed_scene, references), ())
