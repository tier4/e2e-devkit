"""Position and heading errors between planned and recorded ego trajectories.

These trajectory-agreement metrics measure displacement, wrapped heading error,
and whether final displacement exceeds a miss threshold. They do not cover
other open-loop metrics such as collision risk, drivable-area compliance, or comfort.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np
from t4scene import PlanningOutput, T4Scene

from e2e_devkit.common.timestamps import interval_to_ns, ns_to_s, s_to_ns, whole_steps
from e2e_devkit.common.validation import require_float, require_int, require_text
from e2e_devkit.data.plans import (
    future_plan,
    past_record,
    plan_horizon_ns,
    recorded_future_horizon,
    resample_plan,
    validate_scene_sampling,
)


@dataclass(frozen=True)
class TrajectoryErrorMetricConfig:
    """The final-displacement miss threshold and an optional explicit comparison grid.

    `target` is `(number of poses, interval in nanoseconds)`. Without it the grid is derived from
    the prediction and the recorded future.
    """

    miss_threshold_m: float = 2.0
    target: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "miss_threshold_m",
            require_float(self.miss_threshold_m, "miss_threshold_m", minimum=0.0, inclusive=False),
        )


#: The horizons, in seconds, at which the final displacement error is also reported.
FDE_HORIZONS_S = (2.0, 4.0, 6.0, 8.0)


@dataclass(frozen=True)
class TrajectoryErrorMetrics:
    """Per-window displacement and heading errors against a reference trajectory.

    Includes mean/final displacement (ADE/FDE), mean/final absolute wrapped
    heading error, and a final-displacement miss indicator. ``horizon_s`` and
    ``num_poses`` describe the comparison grid.

    ``fde_at_horizons_m`` maps ``fde_<h>s_m`` to the displacement at each of
    ``FDE_HORIZONS_S`` that the comparison grid reaches, ``fde_m`` being the one
    at its end.

    ``miss_rate`` is a per-window indicator.  Averaging it over windows gives
    the dataset miss rate, while retaining the indicator keeps per-window CSV
    output useful.
    """

    ade_m: float
    fde_m: float
    heading_mae_rad: float
    final_heading_error_rad: float
    miss_rate: float
    horizon_s: float
    num_poses: int
    token: Optional[str] = None
    fde_at_horizons_m: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "ade_m",
            "fde_m",
            "heading_mae_rad",
            "final_heading_error_rad",
            "horizon_s",
        ):
            object.__setattr__(
                self,
                name,
                require_float(getattr(self, name), f"open-loop metric {name}", minimum=0.0),
            )
        miss_rate = require_float(self.miss_rate, "open-loop metric miss_rate")
        if not 0.0 <= miss_rate <= 1.0:
            raise ValueError("open-loop metric miss_rate must be in [0, 1]")
        object.__setattr__(self, "miss_rate", miss_rate)
        object.__setattr__(
            self,
            "num_poses",
            require_int(self.num_poses, "open-loop metric num_poses", minimum=1),
        )
        if self.token is not None:
            object.__setattr__(self, "token", require_text(self.token, "token"))

    @property
    def values(self) -> Mapping[str, float]:
        """Return scalar metrics without the optional window token."""

        return {
            "ade_m": self.ade_m,
            "fde_m": self.fde_m,
            "heading_mae_rad": self.heading_mae_rad,
            "final_heading_error_rad": self.final_heading_error_rad,
            **self.fde_at_horizons_m,
            "miss_rate": self.miss_rate,
            "horizon_s": self.horizon_s,
            "num_poses": float(self.num_poses),
        }


def compute_open_loop_metrics(
    prediction: PlanningOutput,
    ground_truth: PlanningOutput | T4Scene,
    *,
    config: Optional[TrajectoryErrorMetricConfig] = None,
    token: Optional[str] = None,
) -> TrajectoryErrorMetrics:
    """Compare a prediction with recorded future poses.

    For a Scene, prediction time zero is its current reference timestamp. Ego
    observations are interpolated on their own timestamps to the prediction's
    grid, which must match the Scene's uniform interval. By default, comparison uses the
    prefix supported by both the prediction and recorded ego motion; an explicit
    comparison grid must be fully supported. Two standalone plans use
    common-horizon resampling. The selected candidate (candidate 0) is compared.

    :param prediction: planned ego plan in the current ego frame.
    :param ground_truth: recorded plan or a scene carrying one.
    :param config: miss threshold and optional explicit comparison grid.
    :param token: optional window identifier for reports.
    :return: one independent open-loop result.
    """

    config = config if config is not None else TrajectoryErrorMetricConfig()
    if token is not None:
        token = require_text(token, "token")
    scene_token = None
    if isinstance(ground_truth, T4Scene):
        validate_scene_sampling(ground_truth, int(prediction.interval_ns))
        scene_token = ground_truth.scene_metadata.scene_id
        count, interval_ns = config.target or (None, int(prediction.interval_ns))
        if count is None:
            count = int(prediction.poses.shape[1])
            target_times = np.arange(1, count + 1, dtype=np.float64) * ns_to_s(interval_ns)
            unsupported = past_record(target_times, recorded_future_horizon(ground_truth))
            supported = int(np.count_nonzero(~unsupported))
            if supported < 1:
                raise ValueError("recorded future is shorter than one prediction interval")
            count = min(count, supported)
        ground_truth = future_plan(ground_truth, count, interval_ns, current_ego_local=True)

    target_count, target_ns = (
        config.target if config.target is not None else _overlap(prediction, ground_truth)
    )
    target_horizon = target_count * target_ns
    if target_horizon > plan_horizon_ns(prediction):
        raise ValueError(
            "comparison horizon exceeds prediction horizon: "
            f"target={ns_to_s(target_horizon):g}s, prediction={ns_to_s(plan_horizon_ns(prediction)):g}s"
        )
    if target_horizon > plan_horizon_ns(ground_truth):
        raise ValueError(
            "comparison horizon exceeds ground-truth horizon: "
            f"target={ns_to_s(target_horizon):g}s, ground_truth={ns_to_s(plan_horizon_ns(ground_truth)):g}s"
        )

    predicted = np.asarray(resample_plan(prediction, target_count, target_ns).poses[0])
    recorded = np.asarray(resample_plan(ground_truth, target_count, target_ns).poses[0])
    position_error = np.linalg.norm(predicted[:, :2] - recorded[:, :2], axis=-1)
    from e2e_devkit.geometry.angles import turn, yaw_to_cos_sin
    from e2e_devkit.geometry.arrays import float64

    headings = yaw_to_cos_sin(float64(np.stack((recorded[:, 2], predicted[:, 2]))))
    heading_delta = turn(headings[0], headings[1]).numpy()
    at_horizons = {
        f"fde_{seconds:g}s_m": float(position_error[steps - 1])
        for seconds in FDE_HORIZONS_S
        if (steps := whole_steps(s_to_ns(seconds), target_ns)) is not None and steps <= target_count
    }
    return TrajectoryErrorMetrics(
        ade_m=float(np.mean(position_error)),
        fde_m=float(position_error[-1]),
        heading_mae_rad=float(np.mean(np.abs(heading_delta))),
        final_heading_error_rad=float(abs(heading_delta[-1])),
        miss_rate=float(position_error[-1] > config.miss_threshold_m),
        horizon_s=ns_to_s(target_horizon),
        num_poses=target_count,
        token=token if token is not None else scene_token,
        fde_at_horizons_m=at_horizons,
    )


def _overlap(prediction: PlanningOutput, ground_truth: PlanningOutput) -> tuple[int, int]:
    """The GT interval over the largest horizon both plans cover: the number of poses and the interval in ns."""

    interval_ns = int(ground_truth.interval_ns)
    count = min(plan_horizon_ns(prediction), plan_horizon_ns(ground_truth)) // interval_ns
    if count < 1:
        raise ValueError("prediction and ground truth have no common positive-time sample")
    return count, interval_ns


#: Where a plan's single displacement error is read by default: four seconds, the proposal
#: scorer's horizon rather than the plan's, so the number is comparable across plan lengths.
FDE_HORIZON_S: float = 4.0


def final_displacement_error(
    scene: T4Scene,
    prediction: PlanningOutput,
    horizon_s: float = FDE_HORIZON_S,
) -> float | None:
    """The displacement between a plan and the recorded future at one horizon.

    This is the ``prediction_error`` metric (``fde_m``) on a one-pose grid at the requested time,
    clipped to the plan's horizon. A recorded future that ends before that time returns ``None``.

    :param scene: the window supplying the recorded future.
    :param prediction: the plan to measure.
    :param horizon_s: where to measure, clipped to the plan's horizon.
    :return: the error in metres, or ``None``.
    :raises ValueError: when the recorded ego motion or the plan is invalid.
    """
    validate_scene_sampling(scene, int(prediction.interval_ns))
    target = (1, min(interval_to_ns(horizon_s), plan_horizon_ns(prediction)))
    if past_record(ns_to_s(target[1]), recorded_future_horizon(scene)):
        return None
    return compute_open_loop_metrics(
        prediction, scene, config=TrajectoryErrorMetricConfig(target=target)
    ).fde_m


__all__ = [
    "FDE_HORIZONS_S",
    "FDE_HORIZON_S",
    "TrajectoryErrorMetricConfig",
    "TrajectoryErrorMetrics",
    "compute_open_loop_metrics",
    "final_displacement_error",
]
