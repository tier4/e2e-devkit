"""Whether a plan stays inside a speed-scaled tolerance region around the recorded future."""

from collections.abc import Sequence

import numpy as np
import torch
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import NOMINAL_INTERVAL_S, grid_steps, interval_to_ns, s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.plans import future_poses, resample_plans
from e2e_devkit.evaluation.base.evaluator import (
    Evaluator,
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    PlannerOutputRequirements,
)
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import to_local

from ..aggregation import macro_average


def tolerance_scale(
    speed_mps: float, low_speed_mps: float, high_speed_mps: float, low_speed_scale: float
) -> float:
    """The factor on both tolerances at an anchor speed: ``low_speed_scale`` at or below
    ``low_speed_mps``, 1 at or above ``high_speed_mps``, linear between."""
    fraction = (speed_mps - low_speed_mps) / (high_speed_mps - low_speed_mps)
    return float(np.clip(low_speed_scale + (1.0 - low_speed_scale) * fraction, low_speed_scale, 1))


def lateral_longitudinal_offsets(
    predicted: np.ndarray | torch.Tensor, recorded: np.ndarray | torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """``(lateral, longitudinal)`` of predicted ``[..., N, 2+]`` positions from recorded
    ``[..., N, 3]`` poses, in metres, along each recorded pose's own heading: longitudinal
    is positive ahead of the recorded pose, lateral positive to its left."""
    recorded = float64(recorded)
    local = to_local(
        float64(predicted[..., :2]), recorded[..., :2], yaw_to_cos_sin(recorded[..., 2])
    ).numpy()
    return local[..., 1], local[..., 0]


class TrajectoryHitEvaluator(Evaluator):
    """Judge a plan at a few horizons by its lateral and longitudinal offsets from the
    recorded future, each against its own tolerance.

    A displacement error treats a plan that brakes a little earlier like one that
    leaves the lane. Here the offset at each horizon is split along the recorded
    pose's heading. The horizon is a hit when ``|lateral| <= lateral tolerance`` and
    ``|longitudinal| <= longitudinal_ratio * lateral tolerance``. Both tolerances are
    scaled by the ego speed at the anchor (:func:`tolerance_scale`), so a slow scene
    is judged more tightly.

    The defaults are the trust region of the Waymo Open Dataset end-to-end metric
    (1.0 m at 3 s and 1.8 m at 5 s laterally, 4 times that longitudinally, scaled
    from 0.5 at 1.4 m/s to 1 at 11 m/s), here around the one recorded trajectory.

    Metrics, per horizon ``H`` (seconds, ``g`` format): ``hit_Hs`` (0 or 1),
    ``lateral_error_Hs_m`` and ``longitudinal_error_Hs_m`` (absolute, metres); and
    ``hit`` (1 when every horizon hits), ``lateral_miss`` and ``longitudinal_miss``
    (1 when any horizon misses on that axis), ``tolerance_scale`` and
    ``anchor_speed_mps``. Aggregation gives per-metric macro means, so the mean of
    ``hit`` is the hit rate. No verdict or events are produced.
    """

    aggregate = staticmethod(macro_average)
    #: The offsets are measured from the recorded future.
    reference = True

    def __init__(
        self,
        *,
        horizons_seconds: Sequence[float] = (3.0, 5.0),
        lateral_tolerances_m: Sequence[float] = (1.0, 1.8),
        longitudinal_ratio: float = 4.0,
        low_speed_mps: float = 1.4,
        high_speed_mps: float = 11.0,
        low_speed_scale: float = 0.5,
        interval_s: float = NOMINAL_INTERVAL_S,
    ) -> None:
        horizons = tuple(float(h) for h in horizons_seconds)
        tolerances = tuple(float(t) for t in lateral_tolerances_m)
        if not horizons or len(horizons) != len(tolerances):
            raise ValueError("each horizon needs one lateral tolerance")
        if any(b <= a for a, b in zip(horizons, horizons[1:], strict=False)) or horizons[0] <= 0:
            raise ValueError("horizons must be positive and increase")
        for tolerance in tolerances:
            require_float(tolerance, "lateral tolerance", minimum=0.0, inclusive=False)
        require_float(longitudinal_ratio, "longitudinal_ratio", minimum=0.0, inclusive=False)
        if not 0 <= low_speed_mps < high_speed_mps or not 0 < low_speed_scale <= 1:
            raise ValueError("speed scaling needs 0 <= low < high speed and a scale in (0, 1]")
        self.interval_ns = interval_to_ns(interval_s)
        steps = [grid_steps(s_to_ns(h), self.interval_ns, "horizon") for h in horizons]
        self.horizons, self.tolerances, self.steps = horizons, tolerances, steps
        self.longitudinal_ratio = float(longitudinal_ratio)
        self.speed_scaling = (float(low_speed_mps), float(high_speed_mps), float(low_speed_scale))
        self.count = steps[-1]

    @property
    def requirements(self) -> EvaluatorRequirements:
        return EvaluatorRequirements(
            planning_scene=SceneRequirements(fields=frozenset({"ego"}), future_frames=self.count),
            planner_output=PlannerOutputRequirements(),
        )

    def evaluate(self, inputs: EvaluatorInput) -> EvaluatorResult:
        return self.evaluate_batch([inputs])[0]

    def evaluate_batch(self, inputs: Sequence[EvaluatorInput]) -> list[EvaluatorResult]:
        """The recorded futures of the whole batch are read together (`future_poses`)."""
        checked = []
        for item in inputs:
            scene, output = item.planning_scene, item.planner_output
            if scene is None or output is None:
                raise ValueError("trajectory hit requires Scene and a PlanningOutput")
            speed = scene.current_frame.ego_status.longitudinal_speed  # type: ignore[union-attr]
            if speed is None or not np.isfinite(speed):
                raise ValueError("trajectory hit requires the ego speed at the anchor")
            checked.append((scene, output, abs(float(speed))))
        recorded = future_poses(
            [scene for scene, _, _ in checked], self.count, self.interval_ns, current_ego_local=True
        )
        predicted = np.array(
            [
                np.asarray(plan.poses[0], dtype=np.float64)[:, :2]
                for plan in resample_plans(
                    [output for _, output, _ in checked], self.count, self.interval_ns
                )
            ]
        ).reshape(len(checked), self.count, 2)
        lateral, longitudinal = lateral_longitudinal_offsets(predicted, recorded)
        at = np.asarray(self.steps) - 1
        tolerances = np.asarray(self.tolerances)
        scales = np.array([tolerance_scale(speed, *self.speed_scaling) for *_, speed in checked])
        # (case, horizon) arrays: the errors and whether each axis is within its tolerance.
        lat, lon = np.abs(lateral[:, at]), np.abs(longitudinal[:, at])
        lateral_ok = lat <= scales[:, None] * tolerances
        longitudinal_ok = lon <= scales[:, None] * tolerances * self.longitudinal_ratio
        hits = lateral_ok & longitudinal_ok
        results = []
        for case, (*_, speed) in enumerate(checked):
            metrics: dict[str, float | int | None] = {
                "tolerance_scale": float(scales[case]),
                "anchor_speed_mps": speed,
            }
            for column, horizon in enumerate(self.horizons):
                metrics[f"lateral_error_{horizon:g}s_m"] = float(lat[case, column])
                metrics[f"longitudinal_error_{horizon:g}s_m"] = float(lon[case, column])
                metrics[f"hit_{horizon:g}s"] = float(hits[case, column])
            metrics["hit"] = float(hits[case].all())
            metrics["lateral_miss"] = float(not lateral_ok[case].all())
            metrics["longitudinal_miss"] = float(not longitudinal_ok[case].all())
            results.append(
                EvaluatorResult(
                    metrics=metrics,
                    diagnostics={
                        "trajectory_hit": {
                            "schema_version": 1,
                            "horizons_s": np.asarray(self.horizons),
                            "lateral_m": lateral[case, at],
                            "longitudinal_m": longitudinal[case, at],
                            "lateral_tolerances_m": scales[case] * tolerances,
                            "longitudinal_tolerances_m": scales[case]
                            * self.longitudinal_ratio
                            * tolerances,
                        }
                    },
                )
            )
        return results
