"""Recorded trajectory agreement. No events or verdict; macro means across cases."""

from collections.abc import Sequence

import numpy as np
from t4scene import PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import (
    NOMINAL_INTERVAL_S,
    grid_steps,
    interval_to_ns,
    ns_to_s,
    s_to_ns,
)
from e2e_devkit.data.plans import (
    future_plans,
    plan_horizon_ns,
    resample_plans,
    validate_scene_sampling,
)
from e2e_devkit.evaluation.base.evaluator import (
    Evaluator,
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    PlannerOutputRequirements,
)
from e2e_devkit.evaluation.defaults import DEFAULT_HORIZON_S
from e2e_devkit.evaluation.evaluators.trajectory.error import (
    TrajectoryErrorMetricConfig,
    compute_open_loop_metrics,
)

from ..aggregation import macro_average


class PredictionErrorEvaluator(Evaluator):
    """Compare predicted and recorded trajectories in the anchor ego frame.

    Metrics are ADE and FDE in metres (``fde_m`` at the end of the horizon, ``fde_2s_m``,
    ``fde_4s_m``, ``fde_6s_m`` and ``fde_8s_m`` where the horizon reaches them), mean/final
    absolute wrapped heading error in radians, a 0/1 final-displacement miss indicator,
    horizon_s and num_poses.
    Aggregation reports per-metric sum/count/mean over independent cases;
    missing values are excluded. No verdict or events are produced.
    Diagnostics contain reference/predicted [N, 3] poses, times after the
    anchor in seconds and per-pose displacement errors in metres.
    """

    aggregate = staticmethod(macro_average)
    #: The errors are distances to the recorded future.
    reference = True

    def __init__(
        self,
        *,
        horizon_s: float = DEFAULT_HORIZON_S,
        interval_s: float = NOMINAL_INTERVAL_S,
        miss_threshold_m: float = 2.0,
    ) -> None:
        self.interval_ns = interval_to_ns(interval_s)
        self.count = count = grid_steps(s_to_ns(horizon_s), self.interval_ns, "horizon")
        self.config = TrajectoryErrorMetricConfig(
            miss_threshold_m=miss_threshold_m, target=(count, self.interval_ns)
        )

    @property
    def requirements(self) -> EvaluatorRequirements:
        return EvaluatorRequirements(
            planning_scene=SceneRequirements(fields=frozenset({"ego"}), future_frames=self.count),
            planner_output=PlannerOutputRequirements(),
        )

    def evaluate(self, inputs: EvaluatorInput) -> EvaluatorResult:
        return self.evaluate_batch([inputs])[0]

    def evaluate_batch(self, inputs: Sequence[EvaluatorInput]) -> list[EvaluatorResult]:
        """The recorded futures of the whole batch are read together (`future_plans`)."""
        pairs = []
        for item in inputs:
            scene, output = item.planning_scene, item.planner_output
            if scene is None or output is None:
                raise ValueError("prediction error requires Scene and a PlanningOutput")
            validate_scene_sampling(scene, int(output.interval_ns))
            pairs.append((scene, output))
        recorded = future_plans(
            [scene for scene, _ in pairs], self.count, self.interval_ns, current_ego_local=True
        )
        # A plan shorter than the grid reaches `compute_open_loop_metrics` as it is, which refuses it.
        fits = [self.count * self.interval_ns <= plan_horizon_ns(output) for _, output in pairs]
        resampled = iter(
            resample_plans(
                [output for (_, output), fit in zip(pairs, fits, strict=True) if fit],
                self.count,
                self.interval_ns,
            )
        )
        return [
            self._result(scene, next(resampled) if fit else output, plan)
            for (scene, output), fit, plan in zip(pairs, fits, recorded, strict=True)
        ]

    def _result(
        self, scene: T4Scene, output: PlanningOutput, recorded: PlanningOutput
    ) -> EvaluatorResult:
        result = compute_open_loop_metrics(
            output, recorded, config=self.config, token=scene.scene_metadata.scene_id
        )
        reference = np.asarray(recorded.poses[0])
        predicted = np.asarray(output.poses[0])
        return EvaluatorResult(
            metrics=dict(result.values),
            diagnostics={
                "trajectory_error": {
                    "schema_version": 1,
                    "reference": reference,
                    "predicted": predicted,
                    "times_s": np.arange(1, self.count + 1) * ns_to_s(self.interval_ns),
                    "errors_m": np.linalg.norm(predicted[:, :2] - reference[:, :2], axis=1),
                }
            },
        )
