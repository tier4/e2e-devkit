"""Sudden acceleration and sudden braking of the ego over a complete execution."""

import math

import numpy as np
import torch

from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.road_users import scene_ego

from ..aggregation import macro_average

# Flagged rows parted by less than this are one event.
_CLEAR_S = 0.3


class _SuddenSpeedChangeEvaluator(EpisodeEvaluator):
    """Find the rows of one drive where the ego's speed changed faster than a threshold.

    A row's acceleration is the speed change over the ``window_s`` that starts on it (rounded
    up to whole rows), divided by that time; the last rows, with no full window ahead, have
    none. A row is flagged when that acceleration, in the direction the evaluator watches, is
    ``threshold_mps2`` or more. Flagged rows parted by less than 0.3 s are one event.

    - ``events``: how many events the drive had.
    - ``exceeded_s``: the flagged rows' time.
    - ``score``: 1 without an event, else 0, so its mean is the share of drives without one.

    No map or road users are read. Diagnostics under the evaluator's type name: ``tick``, the
    first row of the strongest window, ``threshold_mps2``, and one list per row of the drive:
    ``time_s`` from the first row, ``speed_mps``, ``acceleration_mps2`` (signed, None without
    a full window), ``events_so_far`` and ``score_so_far``. The last two count a window on
    the row it ends, as they would stand had the drive ended there. Aggregate as
    sum/count/mean over drives (``macro_average``).
    """

    # One subtraction per row and a few scans over the drive.
    takes_device = False
    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego"}))
    )

    kind: str
    peak_name: str
    direction: float

    def __init__(self, *, threshold_mps2: float = 2.5, window_s: float = 0.5) -> None:
        """Set the speed change per second (m/s2) that is sudden and the time (s) it is averaged over."""
        self.threshold_mps2 = require_float(
            threshold_mps2, "threshold_mps2", minimum=0.0, inclusive=False
        )
        self.window_s = require_float(window_s, "window_s", minimum=0.0, inclusive=False)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Average the acceleration over every window and count the events past the threshold."""
        scene = inputs.executed_scene
        if scene is None or scene.ego is None:
            raise ValueError(f"{self.kind} needs an executed Scene with ego")
        if len(scene.timestamps_ns) < 2:
            raise ValueError(f"{self.kind} needs an execution of at least two rows")
        require_grid_times(scene, scene.ego.odometry_timestamps_ns, name="executed ego poses")
        interval_s = scene_step_s(scene)
        span = math.ceil(s_to_ns(self.window_s) / s_to_ns(interval_s))
        speeds = scene_ego(scene, torch.device("cpu")).speeds
        rows = len(speeds)
        if rows <= span:
            raise ValueError(f"{self.kind} needs an execution longer than {self.window_s} s")
        acceleration = (speeds[span:] - speeds[:-span]) / (span * interval_s)  # (T - span,)
        watched = self.direction * acceleration
        # The tolerance keeps a change of exactly the threshold from falling short by rounding.
        flagged = watched >= self.threshold_mps2 - 1e-9
        marked = torch.nonzero(flagged).flatten()
        onsets = marked
        if len(marked) > 1:
            clear = math.ceil(s_to_ns(_CLEAR_S) / s_to_ns(interval_s))
            onsets = marked[torch.cat((marked.new_ones(1).bool(), marked.diff() > clear))]
        started = torch.zeros(rows, dtype=torch.long)
        started[onsets + span] = 1
        events_so_far = started.cumsum(0)
        worst = int(watched.argmax())
        events = len(onsets)
        times_ns = np.asarray(scene.timestamps_ns, dtype=np.int64)
        return EvaluatorResult(
            metrics={
                "events": float(events),
                "exceeded_s": len(marked) * interval_s,
                self.peak_name: max(0.0, float(watched[worst])),
                "score": 0.0 if events else 1.0,
            },
            passed=not events,
            diagnostics={
                self.kind: {
                    "tick": worst,
                    "threshold_mps2": self.threshold_mps2,
                    "time_s": ns_to_s(times_ns - times_ns[0]).tolist(),
                    "speed_mps": speeds.tolist(),
                    "acceleration_mps2": [*acceleration.tolist(), *[None] * span],
                    "events_so_far": events_so_far.tolist(),
                    "score_so_far": (events_so_far == 0).double().tolist(),
                }
            },
        )


class SuddenAccelerationEvaluator(_SuddenSpeedChangeEvaluator):
    """Fail a drive whose ego sped up by ``threshold_mps2`` or more (``max_acceleration_mps2``)."""

    kind = "sudden_acceleration"
    peak_name = "max_acceleration_mps2"
    direction = 1.0


class SuddenBrakingEvaluator(_SuddenSpeedChangeEvaluator):
    """Fail a drive whose ego slowed down by ``threshold_mps2`` or more (``max_deceleration_mps2``)."""

    kind = "sudden_braking"
    peak_name = "max_deceleration_mps2"
    direction = -1.0
