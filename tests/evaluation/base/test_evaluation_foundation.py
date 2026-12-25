"""Independent tools share outputs without sharing requests or orchestration; configured factories can name a class method; a failing batch is split down to the single failing items."""

import gc
import weakref
from fractions import Fraction

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import ModelDriver, PlannerDataAdapter
from e2e_devkit.drivers.contract import Planner as BasePlanner
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluator
from e2e_devkit.evaluation.base.evaluator import (
    Evaluator,
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    PlannerOutputRequirements,
)
from e2e_devkit.evaluation.base.result import (
    EvaluationResult,
)
from e2e_devkit.evaluation.runtime.bisect import split_on_failure
from e2e_devkit.evaluation.runtime.construction import factory
from tests.fixtures.plans import anchored, ego_plan, plan_of


def scene():
    return T4Scene(SceneMetadata("sample"), np.array([0, 100_000_000]), 0)


class Adapter(PlannerDataAdapter):
    @property
    def requirements(self):
        return SceneRequirements()

    def _build_input(self, scene):
        return {"scene": scene, "key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {"inputs": inputs}

    def convert_output(self, output, batch):
        return [
            anchored(plan_of(p), item["key"][1])
            for p, item in zip(output, batch["inputs"], strict=True)
        ]


class Planner(BasePlanner):
    def plan_batch(self, batch):
        return np.zeros((len(batch["inputs"]), 2, 3))


class PlanEvaluator(Evaluator):
    """Input: selected planner trajectory. planned_distance_m is its final x in metres.

    No events, diagnostics or verdict. Aggregation returns count and total_distance_m,
    both zero for empty input; missing planned_distance_m is rejected."""

    def aggregate(self, results):
        return {
            "count": len(results),
            "total_distance_m": sum(r.metrics["planned_distance_m"] for r in results),
        }

    @property
    def requirements(self):
        return EvaluatorRequirements(planner_output=PlannerOutputRequirements())

    def evaluate(self, inputs):
        if inputs.planner_output is None:
            raise ValueError("planner output unavailable")
        plan = inputs.planner_output
        return EvaluatorResult(metrics={"planned_distance_m": float(plan.poses[0][-1, 0])})


class ModelOpenLoop:
    def __init__(self, planner):
        self.planner = planner

    def run(self, request):
        prediction = self.planner.drive(request)
        return EvaluationResult(
            case_id=request.scene_metadata.scene_id,
            evaluators={
                "plan": PlanEvaluator().evaluate(
                    EvaluatorInput(planning_scene=request, planner_output=prediction)
                )
            },
            logs={"planning_scene": request},
        )


def test_an_open_loop_run_produces_a_reportable_product():
    recorded = scene()
    result = ModelOpenLoop(ModelDriver(Planner(), Adapter())).run(recorded)
    assert result.logs["planning_scene"] is recorded
    assert result.passed is None
    assert "planned_distance_m" in result.evaluators["plan"].metrics


@pytest.mark.parametrize(
    "verdict, errors, expected",
    [
        (True, {}, True),
        (False, {"runtime": "failed"}, False),
        (True, {"native": "unavailable"}, None),
        (None, {}, None),
    ],
)
def test_common_verdict_semantics(verdict, errors, expected):
    result = EvaluationResult(
        case_id="case",
        evaluators={"judge": EvaluatorResult(passed=verdict)},
        errors=errors,
    )
    assert result.passed is expected
    assert result.errors == errors


def test_events_are_facts_and_counts_are_metrics():
    result = EvaluatorResult(
        events={"collision": False}, metrics={"collision_count": 2}, passed=False
    )
    assert result.events["collision"] is False
    assert "off_road" not in result.events
    assert result.metrics["collision_count"] == 2
    with pytest.raises(ValueError, match="event values"):
        EvaluatorResult(events={"collision": 1})


def test_contracts_remain_abstract():
    for cls in (Evaluator, EpisodeEvaluator):
        with pytest.raises(TypeError):
            cls()


def test_diagnostics_belong_to_evaluator_and_do_not_change_verdict():
    evidence = np.array([[1.0, 2.0], [3.0, 4.0]])
    evaluated = EvaluatorResult(
        metrics={"clearance_m": 0.5},
        passed=True,
        diagnostics={"clearance": {"schema_version": 1, "points_xy_m": evidence}},
    )
    result = EvaluationResult(case_id="sample", evaluators={"clearance": evaluated})
    assert result.passed is True
    assert evaluated.diagnostics["clearance"]["points_xy_m"] is evidence
    assert result.logs == {}
    assert EvaluatorResult().diagnostics == {}


def test_scene_payload_remains_model_owned_through_runner_and_log():
    recorded = scene()
    values = np.ma.array([1.0, 2.0], mask=[False, True])
    recorded.model_data = {"format": "example-model-v1", "features": values}
    recorded.validate()
    result = ModelOpenLoop(ModelDriver(Planner(), Adapter())).run(recorded)
    logged = result.logs["planning_scene"]
    assert logged is recorded
    assert logged.model_data["features"] is values
    np.testing.assert_array_equal(logged.model_data["features"].mask, [False, True])


def test_default_batch_preserves_order_empty_input_and_failure():
    evaluator = PlanEvaluator()
    inputs = [
        EvaluatorInput(planner_output=ego_plan(plan_of(np.array([[x, 0.0, 0.0]]))))
        for x in (1.0, 2.0)
    ]
    results = evaluator.evaluate_batch(inputs)
    assert [r.metrics["planned_distance_m"] for r in results] == [1.0, 2.0]
    assert evaluator.evaluate_batch([]) == []
    with pytest.raises(ValueError, match="unavailable"):
        evaluator.evaluate_batch([inputs[0], EvaluatorInput()])


def test_aggregation_is_required_and_evaluator_owned():
    class MissingAggregation(PlanEvaluator):
        aggregate = Evaluator.aggregate

    with pytest.raises(TypeError, match="aggregate"):
        MissingAggregation()
    assert PlanEvaluator().aggregate([]) == {"count": 0, "total_distance_m": 0}
    assert PlanEvaluator().aggregate(
        [
            EvaluatorResult(metrics={"planned_distance_m": 2}),
            EvaluatorResult(metrics={"planned_distance_m": 3}),
        ]
    ) == {"count": 2, "total_distance_m": 5}


def test_requirements_snapshot_collection_inputs():

    from e2e_devkit.evaluation.base.episode_evaluator import (
        EpisodeEvaluatorRequirements,
        EpisodeSceneRequirements,
    )

    for cls in (SceneRequirements, EpisodeSceneRequirements):
        fields = {"ego"}
        requirement = cls(fields=fields)
        fields.add("map")
        assert requirement.fields == frozenset({"ego"})
        assert isinstance(hash(requirement), int)
    cls, name = EpisodeEvaluatorRequirements, "reference_keys"
    with pytest.raises(TypeError):
        cls(**{name: "prior_trajectory"})
    with pytest.raises(TypeError):
        cls(**{name: [1]})
    values = ["prior_trajectory"]
    requirement = cls(**{name: iter(values)})
    assert getattr(requirement, name) == frozenset(values)
    assert isinstance(hash(requirement), int)


def test_only_the_failing_items_fail_and_the_others_run_in_smaller_batches():
    calls: list[list[int]] = []
    failed: list[tuple[int, str]] = []

    def run(items):
        calls.append(list(items))
        if 3 in items or 6 in items:
            raise RuntimeError("bad")

    split_on_failure(list(range(8)), run, lambda item, error: failed.append((item, str(error))))

    assert failed == [(3, "bad"), (6, "bad")]
    done = [item for call in calls if not {3, 6} & set(call) for item in call]
    assert sorted(done) == [0, 1, 2, 4, 5, 7]
    assert calls[0] == list(range(8))


def test_a_failed_batch_is_freed_before_its_halves_run():
    """A batch that filled the GPU must leave its memory to the smaller ones."""
    attempts: list[weakref.ref] = []
    held: list[int] = []

    def run(items):
        held.append(sum(attempt() is not None for attempt in attempts))
        activations = np.empty(1)
        attempts.append(weakref.ref(activations))
        raise RuntimeError("out of memory")

    # Running out of GPU memory does not start the garbage collector either.
    gc.disable()
    try:
        split_on_failure(list(range(4)), run, lambda item, error: None)
    finally:
        gc.enable()

    assert held == [0] * 7


def test_classmethod_factory():
    spec = {"factory": "fractions:Fraction.from_float", "kwargs": {"f": 0.5}}
    assert factory(spec) == Fraction(1, 2)
