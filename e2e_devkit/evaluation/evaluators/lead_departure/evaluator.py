"""LeadDepartureEvaluator: did the ego set off in step with its lead vehicle, in one executed closed-loop episode?

The rules, inputs and outputs are in docs/lead-departure-scene-evaluation.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from e2e_devkit.common.errors import from_settings
from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.common.validation import require_float, require_int
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
    judged,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.road_users import scene_ego_poses
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.sim.kinematics import fitted_velocities

LEAD_DEPARTURE_REFERENCE_KEY = "lead_departure"
#: Half window (s) of the ego's speed fit, the same as for the lead's set-off in the tag.
SET_OFF_HALF_WINDOW_S = 0.2
#: Earliest set-off that passes, seconds after the lead's (negative: before it).
EARLY_LINE_S = -0.5
#: Latest set-off that passes, seconds after the lead's.
LATE_LINE_S = 3.2
#: How long before the lead's set-off the episode must start: an ego that sets off at
#: the early line has its speed fitted from rows this far before the lead's set-off.
ROOM_BEFORE_S = SET_OFF_HALF_WINDOW_S - EARLY_LINE_S
#: How long after the lead's set-off a run decides whether it is late: up to the late
#: line, and its speed there is fitted from rows up to this far after.
ROOM_AFTER_S = LATE_LINE_S + SET_OFF_HALF_WINDOW_S
_OUTCOMES = ("early", "late")


def set_off_speeds(poses: npt.NDArray[np.float64], interval_s: float) -> npt.NDArray[np.float64]:
    """The ego's speed (m/s) along its heading on every row of its poses `(T, 3)`, fitted on the
    CPU over ``SET_OFF_HALF_WINDOW_S`` either side (0 without a fit); rows too far apart are refused."""
    half = round(SET_OFF_HALF_WINDOW_S / interval_s)
    if half < 1:
        raise ValueError(
            f"rows {interval_s} s apart are too far apart to fit the set-off speed over"
            f" {SET_OFF_HALF_WINDOW_S} s either side"
        )
    rows = torch.as_tensor(poses, dtype=torch.float64, device="cpu")[:, None, :]
    velocities, _ = fitted_velocities(
        rows[..., :2],
        torch.ones(len(poses), 1, dtype=torch.bool, device="cpu"),
        half_window_rows=half,
        interval_s=interval_s,
    )
    return (velocities * yaw_to_cos_sin(rows[..., 2])).sum(dim=-1)[:, 0].numpy()


def set_off_ns(
    speeds: npt.NDArray[np.float64], times_ns: npt.NDArray[np.int64], standstill_mps: float
) -> int | None:
    """When the speeds `(T,)` first rise through standstill_mps on the clock of `times_ns` `(T,)`,
    interpolated between two rows (the first row's time when at or above it there); None if never."""
    moving = speeds >= standstill_mps
    if not moving.any():
        return None
    row = int(np.argmax(moving))
    if row == 0:
        return int(times_ns[0])
    low, high = float(speeds[row - 1]), float(speeds[row])
    share = (standstill_mps - low) / (high - low)
    return int(times_ns[row - 1]) + round(share * int(times_ns[row] - times_ns[row - 1]))


@dataclass(frozen=True, kw_only=True)
class LeadDepartureConfig:
    """Settings of the set-off verdict.

    standstill_mps: the ego sets off when its speed rises through this
    (``data.standstill``). The lead's time in the reference was read at the same
    speed, so another value compares two different moments.
    """

    standstill_mps: float = STANDSTILL_MPS

    def __post_init__(self) -> None:
        require_float(self.standstill_mps, "standstill_mps", minimum=0.0, inclusive=False)


@dataclass(frozen=True, kw_only=True)
class LeadDepartureReference:
    """Per-episode evidence a runner supplies as ``references["lead_departure"]``.

    lead_departure_ns: when the lead vehicle set off in the recording, on the executed
    Scene's clock (``closed_loop.lead_departure`` reads it from the case tags).
    window_rows: the episode's rows from the executed Scene's first, at least two.
    """

    lead_departure_ns: int
    window_rows: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "lead_departure_ns", require_int(self.lead_departure_ns, "lead_departure_ns")
        )
        object.__setattr__(
            self, "window_rows", require_int(self.window_rows, "window_rows", minimum=2)
        )


class LeadDepartureEvaluator(EpisodeEvaluator):
    """Offline set-off verdict of one executed closed-loop episode (docs/lead-departure-scene-evaluation.md)."""

    #: The lead vehicle's recorded set-off is read, not the recorded ego's drive.
    reference = False
    #: Judges on the CPU, with no device setting: a case is judged on its own, and one
    #: case's speed fit is faster there than as kernel launches on a GPU.
    takes_device = False

    def __init__(self, config: LeadDepartureConfig | None = None, **parameters: Any) -> None:
        if config is not None and parameters:
            raise ValueError("pass either a LeadDepartureConfig or its parameters, not both")
        self.config = (
            from_settings(LeadDepartureConfig, parameters, "lead_departure")
            if config is None
            else config
        )

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        return EpisodeEvaluatorRequirements(
            executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego"})),
            reference_keys=frozenset({LEAD_DEPARTURE_REFERENCE_KEY}),
        )

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        scene = inputs.executed_scene
        if scene is None:
            raise ValueError("lead_departure needs the executed Scene")
        reference = inputs.references.get(LEAD_DEPARTURE_REFERENCE_KEY)
        if not isinstance(reference, LeadDepartureReference):
            raise ValueError(
                'lead_departure needs a LeadDepartureReference in references["lead_departure"]'
            )
        interval = scene_step_s(scene)
        poses, _ = scene_ego_poses(scene)
        executed_rows = len(poses)
        poses = poses[: reference.window_rows]
        times = np.asarray(scene.timestamps_ns, dtype=np.int64)[: reference.window_rows]
        lead = reference.lead_departure_ns
        speeds = set_off_speeds(poses, interval)
        ego = set_off_ns(speeds, times, self.config.standstill_mps)

        delay = None if ego is None else ns_to_s(ego - lead)
        if delay is not None and delay < EARLY_LINE_S:
            outcome, passed = "early", False
            reasons = [f"set off {-delay:.2f} s before the lead (line {-EARLY_LINE_S} s before)"]
        elif delay is not None and delay > LATE_LINE_S:
            outcome, passed = "late", False
            reasons = [f"set off {delay:.2f} s after the lead (line {LATE_LINE_S} s after)"]
        elif delay is not None:
            outcome, passed, reasons = "in_time", True, []
        elif int(times[-1]) - lead >= s_to_ns(ROOM_AFTER_S):
            outcome, passed = "late", False
            after = ns_to_s(int(times[-1]) - lead)
            reasons = [f"did not set off up to {after:.1f} s after the lead"]
        else:
            outcome, passed, reasons = "run_ended", None, []
        metrics: dict[str, float | int | None] = {
            "success_rate_percent": None if passed is None else (100.0 if passed else 0.0),
            "delay_s": delay,
        }
        events = (
            {}
            if passed is None
            else {"early_departure": outcome == "early", "late_departure": outcome == "late"}
        )
        diagnostics = {
            "schema_version": 1,
            "config": asdict(self.config),
            "lines": {
                "early_s": EARLY_LINE_S,
                "late_s": LATE_LINE_S,
                "set_off_half_window_s": SET_OFF_HALF_WINDOW_S,
            },
            "interval_s": interval,
            "window_rows": reference.window_rows,
            "executed_rows": executed_rows,
            "lead_departure_ns": lead,
            "ego_departure_ns": ego,
            "delay_s": delay,
            "outcome": outcome,
            "fail_reasons": reasons,
        }
        return EvaluatorResult(
            metrics=metrics,
            events=events,
            passed=passed,
            diagnostics={LEAD_DEPARTURE_REFERENCE_KEY: diagnostics},
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Episodes with a verdict, passes, the pass rate (None without episodes) and failures by outcome."""
        episodes, summary = judged(results)
        failures = {
            outcome: sum(bool(result.events.get(f"{outcome}_departure")) for result in episodes)
            for outcome in _OUTCOMES
        }
        return {
            **summary,
            "failures": failures,
        }
