"""Scene wrapper for established devkit behavior formulas.

Numerical kernels live in the `*_rules` modules of this package, and in
`metrics.py` (arrival, departure, yield progress, object avoidance) and `road_border.py`. Concrete
evaluators live in their own modules. All score metrics are case macro means;
success_rate_percent is a 0/100 per-case indicator. No events are emitted.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from t4scene import T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.timestamps import NOMINAL_INTERVAL_NS, grid_steps, s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.plans import (
    plan_horizon_ns,
    resample_poses,
)
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.evaluation.base.evaluator import (
    Evaluator,
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    PlannerOutputRequirements,
)
from e2e_devkit.evaluation.defaults import DEFAULT_HORIZON_S
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    span_steps,
    step_seconds,
)
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polylines import poses_at_times

from ..aggregation import macro_average
from .evidence import (
    POLYLINES,
    ZERO_FILLED,
    evidence,
    evidence_bases,
    needs_route,
    shared_map_evidence,
)


def behavior_parameters(
    name: str, defaults: dict[str, float], overrides: dict[str, Any]
) -> dict[str, float]:
    """`defaults` updated by `overrides`, validated.

    An unknown key raises (`horizon_s` is always known), as does a value that is not a
    non-negative finite number. `horizon_s` is 8 s when neither gives it; it must be positive and
    a whole number of nominal steps (the Scene's own interval decides at evaluation). The result
    always holds `horizon_s`, so a default written out and one left out are the same parameters.
    """
    unknown = set(overrides) - (set(defaults) | {"horizon_s"})
    if unknown:
        raise ValueError(f"unknown {name} parameters: {sorted(unknown)}")
    parameters = {"horizon_s": DEFAULT_HORIZON_S, **defaults, **overrides}
    horizon = parameters["horizon_s"]
    if isinstance(horizon, bool) or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon_s must be positive and finite")
    grid_steps(s_to_ns(horizon), NOMINAL_INTERVAL_NS, "behavior horizon")
    for key, value in parameters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"invalid behavior parameter: {key}")
    return parameters


def stacked_evidence(evidences: list[dict], rows: list[int]) -> dict[str, torch.Tensor]:
    """The evidence of several Scenes, `(1, ...)` each, stacked to one row per prediction.

    `rows` gives, per prediction, the position of its Scene in `evidences`. Every field is padded
    with zeros to the largest shape, except that a line of `POLYLINES` is lengthened as the
    evidence packs it, by repeating its last point.
    """
    stacked = {}
    for key in evidences[0]:
        parts = [scene[key] for scene in evidences]
        shape = [max(part.shape[dim] for part in parts) for dim in range(parts[0].dim())]
        if key in POLYLINES and key not in ZERO_FILLED:
            steps = torch.arange(shape[2])
            parts = [part[:, :, steps.clamp(max=part.shape[2] - 1)] for part in parts]
        padded = [
            F.pad(
                part,
                [
                    pad
                    for dim in reversed(range(1, part.dim()))
                    for pad in (0, shape[dim] - part.shape[dim])
                ],
            )
            for part in parts
        ]
        stacked[key] = torch.cat(padded)[rows]
    return stacked


def scoring_device(torch_kernel: bool, device: torch.device) -> torch.device:
    """`device` when the formula is torch only (`BehaviorEvaluator.torch_kernel`), else the CPU.

    Shapely and NumPy run on the CPU.
    """
    return device if torch_kernel else torch.device("cpu")


def _planning_scene(item: EvaluatorInput) -> T4Scene:
    """The Scene of an input that `BehaviorEvaluator.evaluate_batch` has checked to have one."""
    return cast(T4Scene, item.planning_scene)


class BehaviorEvaluator(Evaluator):
    """Evaluate one case and aggregate independent case metrics.

    Success metrics are 0/100 percent with a corresponding boolean verdict.
    Lateral-error metrics are in metres and have no verdict. Aggregation
    returns per-metric sum/count/mean, excluding missing values. Diagnostics
    record configured parameters and calculation details (metres/seconds).
    """

    defaults: dict[str, float] = {}
    reference = False
    geometry = False
    geometry_keys: tuple[str, ...] | None = None
    shape = False
    objects = False
    torch_kernel = False
    """Whether `function` is torch only, so it can score on `device`.

    Otherwise (shapely or NumPy inside) it scores on the CPU.
    """
    scene_evidence_broadcasts = False
    """Whether `function` reads one Scene's evidence `(1, ...)` for all its predictions.

    Then shared map geometry is built once. Otherwise the evidence is repeated per prediction.
    """
    scenes_batch = False
    """Whether `function` takes each prediction's own Scene evidence `(N, ...)`.

    The evidence is zero-padded to common shapes (zero rows read as absent), so the predictions of
    many Scenes on one grid are scored in one call.
    """
    zero_rows_absent = False
    """Whether `function` reads an all-zero line of its map evidence as absent.

    Then the Scenes of one map read, whose windows may keep different numbers of lines, are scored
    in one call with zero lines added. Otherwise Scenes whose evidence differs in shape get a call
    each.
    """
    function: Callable[..., Any]
    name = "behavior"
    aggregate = staticmethod(macro_average)

    def __init__(self, **parameters: Any) -> None:
        if self.scenes_batch and self.objects:
            raise TypeError(
                f"{type(self).__name__}: scenes_batch evaluators read no objects, whose clocks differ per Scene"
            )
        self.device = resolve_device(parameters.pop("device", "auto"))
        self.map_range_m = parameters.pop("map_range_m", 200.0) if self.geometry else None
        if self.geometry:
            self.map_range_m = require_float(
                self.map_range_m, "map_range_m", minimum=0.0, inclusive=False
            )
        self.parameters = behavior_parameters(self.name, self.defaults, parameters)

    @property
    def requirements(self) -> EvaluatorRequirements:
        return self.case_requirements(None)

    def case_requirements(self, span_s: float | None) -> EvaluatorRequirements:
        """The evidence a case needs: ego, and map, route and annotations as the formula reads them.

        The recorded future is requested only when the formula reads it (`reference` or `objects`),
        over the case's span (`case_steps`) or else the configured horizon. The route is requested
        only for geometry that uses it (`needs_route`).
        """
        fields = {"ego"}
        if self.geometry:
            fields.add("map")
            if needs_route(self.geometry_keys):
                fields.add("route")
        if self.objects:
            fields.add("annotations")
        future = 0
        if self.reference or self.objects:
            future = self.case_steps(span_s, NOMINAL_INTERVAL_NS)
        return EvaluatorRequirements(
            planning_scene=SceneRequirements(fields=frozenset(fields), future_frames=future),
            planner_output=PlannerOutputRequirements(),
        )

    def case_steps(self, span_s: float | None, step_ns: int) -> int:
        """The prediction steps of `step_ns` a case is judged on.

        With a span it is the span rounded to whole steps (`span_steps`), at least one. Without one
        it is the configured horizon, which must be a whole number of steps.
        """
        if span_s is None:
            horizon = self.parameters.get("horizon_s", DEFAULT_HORIZON_S)
            return grid_steps(s_to_ns(horizon), step_ns, "behavior horizon")
        return max(1, span_steps(float(span_s), step_ns))

    def evaluate(self, inputs: EvaluatorInput) -> EvaluatorResult:
        return self.evaluate_batch([inputs])[0]

    def evaluate_batch(self, inputs: Sequence[EvaluatorInput]) -> list[EvaluatorResult]:
        """Score each input as `evaluate` does, in as few kernel calls as possible.

        One call scores the stacked predictions of the inputs that have one span and read one map
        evidence: one Scene, or the copies of it that `evidence_bases` groups (one Scene alone when
        the kernel reads objects). With `scenes_batch`, every Scene of one `_grid_key` goes in one
        call. The call runs on `device` when the kernel is torch only.
        """
        if any(item.planning_scene is None or item.planner_output is None for item in inputs):
            raise ValueError("behavior evaluation needs Scene and a PlanningOutput")
        device = scoring_device(self.torch_kernel, self.device)
        # Each grid's Scenes and predictions are checked, and the predictions resampled together,
        # before any Scene's anchor or map is read.
        grids: dict[tuple, list[int]] = {}
        for index, item in enumerate(inputs):
            grids.setdefault(self._grid_key(item), []).append(index)
        poses: dict[int, torch.Tensor] = {}
        for indices in grids.values():
            span_s = inputs[indices[0]].span_s
            step_ns = scene_step_ns(_planning_scene(inputs[indices[0]]))
            # The case's span (`EvaluatorInput.span_s`, from the caller's case policy) replaces
            # the configured horizon before anything is cut to it: the prediction check, the
            # resampling and the recorded evidence.
            case_steps = [self.case_steps(inputs[i].span_s, step_ns) for i in indices]
            resampled = self._resampled(
                [inputs[i].planner_output for i in indices], case_steps, span_s, device, step_ns
            )
            poses.update(zip(indices, resampled, strict=True))
        scenes = list({id(scene): scene for scene in map(_planning_scene, inputs)}.values())
        bases: dict[int, T4Scene] = {}
        anchors: dict[int, torch.Tensor] = {}
        if self.geometry:
            positions, matrices = evidence_bases(scenes)
            bases = {id(scene): scenes[base] for scene, base in zip(scenes, positions, strict=True)}
            anchors = {id(scene): anchor for scene, anchor in zip(scenes, matrices, strict=True)}
        groups: dict[tuple, list[int]] = {}
        for index, item in enumerate(inputs):
            scene = _planning_scene(item)
            if self.scenes_batch:
                key = self._grid_key(item)
            elif self.geometry and not self.objects:
                key = (id(bases[id(scene)]), item.span_s)
            else:
                key = (id(scene), item.span_s)
            groups.setdefault(key, []).append(index)
        results: dict[int, EvaluatorResult] = {}
        for indices in groups.values():
            scored = self._evaluate_group(
                [inputs[i] for i in indices],
                torch.stack([poses[i] for i in indices]),
                bases,
                anchors,
            )
            results.update(zip(indices, scored, strict=True))
        return [results[index] for index in range(len(inputs))]

    def _grid_key(self, item: EvaluatorInput) -> tuple:
        """The key of the inputs that are resampled together, and with `scenes_batch` scored together.

        The key is the Scene interval and the case grid. With `scenes_batch`, all grids of one
        span kind share a key (each sample is judged over its own span, on the longest grid),
        unless the evidence reads the recorded future on the grid (`reference`).
        """
        step_ns = scene_step_ns(_planning_scene(item))
        steps = (
            None
            if self.scenes_batch and not self.reference
            else self.case_steps(item.span_s, step_ns)
        )
        return (step_ns, steps, item.span_s is None)

    def _map_evidences(
        self,
        scenes: list[T4Scene],
        bases: dict[int, T4Scene],
        anchors: dict[int, torch.Tensor],
    ) -> list[dict]:
        """The map evidence `(1, ...)` of each Scene.

        The map is read once per base Scene, over a square that holds the windows of the Scenes
        that read it. Each Scene's evidence is taken from it by its own window and route section
        (`shared_map_evidence`), all Scenes of a base in one call.
        """
        readers: dict[int, list[int]] = {}
        for row, scene in enumerate(scenes):
            readers.setdefault(id(bases[id(scene)]), []).append(row)
        out: list[dict] = [{}] * len(scenes)
        for rows in readers.values():
            base = bases[id(scenes[rows[0]])]
            shared = shared_map_evidence(
                base,
                anchors[id(base)],
                torch.stack([anchors[id(scenes[row])] for row in rows]),
                keys=self.geometry_keys,
                map_range_m=self.map_range_m,
            )
            for row, data in zip(rows, shared, strict=True):
                out[row] = data
        return out

    def _evaluate_group(
        self,
        inputs: list[EvaluatorInput],
        poses: torch.Tensor,
        bases: dict[int, T4Scene],
        anchors: dict[int, torch.Tensor],
    ) -> list[EvaluatorResult]:
        """The results of inputs with their resampled `poses` `(N, T, 3)`, on the longest of their grids.

        The inputs are of one Scene and span, of the Scenes of one map read, or (with
        `scenes_batch`) of many Scenes.
        """
        step_ns = scene_step_ns(_planning_scene(inputs[0]))
        steps = max(self.case_steps(item.span_s, step_ns) for item in inputs)
        scenes = list({id(scene): scene for scene in map(_planning_scene, inputs)}.values())
        maps = (
            self._map_evidences(scenes, bases, anchors) if self.geometry else [None] * len(scenes)
        )
        evidences = [
            evidence(
                scene,
                steps,
                reference=self.reference,
                map_data=map_data,
                shape=self.shape,
                objects=self.objects,
                object_time_tolerance_s=self.parameters.get("timestamp_tolerance_s", 0.0),
            )
            for scene, map_data in zip(scenes, maps, strict=True)
        ]
        position = {id(scene): row for row, scene in enumerate(scenes)}
        rows = [position[id(_planning_scene(item))] for item in inputs]
        calls: dict[tuple, list[int]] = {}
        for index, row in enumerate(rows):
            shape = (
                ()
                if self.scenes_batch or self.zero_rows_absent
                else tuple(tuple(value.shape) for value in evidences[row].values())
            )
            calls.setdefault(shape, []).append(index)
        results: dict[int, EvaluatorResult] = {}
        for indices in calls.values():
            scored = self._scored(
                [inputs[i] for i in indices], poses[indices], evidences, [rows[i] for i in indices]
            )
            results.update(zip(indices, scored, strict=True))
        return [results[index] for index in range(len(inputs))]

    def _scored(
        self,
        inputs: list[EvaluatorInput],
        poses: torch.Tensor,
        evidences: list[dict[str, torch.Tensor]],
        rows: list[int],
    ) -> list[EvaluatorResult]:
        """The results of one kernel call over `inputs` of one grid, with their resampled `poses` `(N, T, 3)`.

        Input `i` reads the evidence `evidences[rows[i]]`.
        """
        span_s = inputs[0].span_s
        device = poses.device
        used = sorted(set(rows))
        if len(used) == 1:
            data = evidences[used[0]]
        else:
            data = stacked_evidence(
                [evidences[row] for row in used], [used.index(row) for row in rows]
            )
        if self.objects:
            # Raw recorded objects retain their measurement clocks. Interpolate the
            # prediction to those clocks; never relabel stale objects as current.
            poses = self._at_object_times(
                poses, data["object_times_s"][0].to(device), step_seconds(data)
            )
        spans = (
            None
            if span_s is None
            else torch.tensor(
                [float(item.span_s) for item in inputs],  # type: ignore[arg-type]
                dtype=torch.float64,
            )
        )
        evaluation = self._score(poses, data, spans, device)
        scores = {key: value.cpu().tolist() for key, value in evaluation.scores.items()}
        details = {
            section: {key: value.cpu().tolist() for key, value in values.items()}
            for section, values in evaluation.details.items()
        }
        return [self._result(scores, details, row) for row in range(len(inputs))]

    @staticmethod
    def _resampled(
        outputs: list,
        case_steps: list[int],
        span_s: float | None,
        device: torch.device,
        step_ns: int,
    ) -> torch.Tensor:
        """The poses `(N, T, 3)` of planner outputs, resampled on `device` to the longest of the cases' grids `case_steps`.

        Resampling is `resample_poses`: the heading is unwrapped from the ego origin and a
        prediction is held at its end past it. The outputs of each source grid are resampled
        together, in input order. Each output must cover its own case's grid and be finite.
        """
        if any(
            plan_horizon_ns(output) < steps * step_ns
            for output, steps in zip(outputs, case_steps, strict=True)
        ):
            raise ValueError(
                "prediction does not cover configured behavior horizon"
                if span_s is None
                else "prediction does not cover the case's span"
            )
        count = max(case_steps)
        rows: dict[tuple, list[int]] = {}
        for index, output in enumerate(outputs):
            rows.setdefault((int(output.poses.shape[1]), int(output.interval_ns)), []).append(index)
        resampled = torch.empty(len(outputs), count, 3, dtype=torch.float64, device=device)
        for (_, interval_ns), indices in rows.items():
            poses = torch.stack(
                [float64(to_numpy(outputs[i].poses[0], detach=True)) for i in indices]
            ).to(device)
            resampled[indices] = resample_poses(poses, interval_ns, count, step_ns)
        if not bool(torch.isfinite(resampled).all()):
            raise ValueError("prediction contains nonfinite poses")
        return resampled

    def _score(
        self, poses: torch.Tensor, data: dict, spans: torch.Tensor | None, device: torch.device
    ) -> MetricEvaluation:
        """One kernel call over the stacked poses `(N, T, 3)` of predictions on `device`, with their spans `(N,)`.

        One Scene's evidence is given once when the kernel broadcasts it, else one row per
        prediction.
        """
        count = len(poses)
        poses = xy_yaw_to_xy_cos_sin(poses)
        if not self.scene_evidence_broadcasts:
            data = {key: value.expand(count, *value.shape[1:]) for key, value in data.items()}
        extra = {} if spans is None else {"spans": spans}
        return self.function(
            poses.to(device),
            {key: value.to(device) for key, value in data.items()},
            self.parameters,
            **{key: value.to(device) for key, value in extra.items()},
        )

    @staticmethod
    def _at_object_times(poses: torch.Tensor, times: torch.Tensor, step_s: float) -> torch.Tensor:
        """The predicted poses `(N, T, 3)`, one every `step_s` after the ego origin, at the object clocks `times` `(K,)`.

        `times` are in seconds. The result is `(N, K, 3)`, all predictions at once; a prediction is
        held at its ends (`poses_at_times`).
        """
        return poses_at_times(poses, step_s, times)

    def _result(self, scores: dict, details: dict, row: int) -> EvaluatorResult:
        """The `EvaluatorResult` of one `row` of a kernel evaluation's scores and details.

        `scores` and `details` are lists, already copied to the host once for the whole call.
        """
        values = {key: float(column[row]) for key, column in scores.items()}
        if any(not np.isfinite(value) for value in values.values()):
            raise ValueError("behavior scorer produced nonfinite metric")
        metrics: dict[str, float | int | None] = dict(values)
        details = {
            section: {key: values[row] for key, values in fields.items()}
            for section, fields in details.items()
        }
        diagnostics = {
            "schema_version": 2,
            "parameters": {
                **self.parameters,
                **({"map_range_m": self.map_range_m} if self.geometry else {}),
            },
            "details": details,
        }
        passed = (
            None
            if "success_rate_percent" not in metrics
            else metrics["success_rate_percent"] == 100
        )
        return EvaluatorResult(metrics=metrics, passed=passed, diagnostics={self.name: diagnostics})
