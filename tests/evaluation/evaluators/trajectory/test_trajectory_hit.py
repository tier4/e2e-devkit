"""A plan is judged by lateral and longitudinal offsets from the recorded future."""

import numpy as np
import pytest
from t4scene import PlanningOutput, SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

from e2e_devkit.common.timestamps import interval_to_ns, ns_to_s
from e2e_devkit.data.plans import future_plans, plan_horizon_ns, validate_scene_sampling
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput, EvaluatorResult
from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.evaluators.trajectory.error import compute_open_loop_metrics
from e2e_devkit.evaluation.evaluators.trajectory.prediction_error import (
    PredictionErrorEvaluator,
)
from e2e_devkit.evaluation.evaluators.trajectory.trajectory_hit import (
    TrajectoryHitEvaluator,
    lateral_longitudinal_offsets,
    tolerance_scale,
)
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import to_local
from tests.fixtures.plans import ego_plan, one_by_one, plan_of

STEP_NS = 100_000_000


def scene(speed_mps, yaw=0.0, history=2, future=50):
    """The ego drives at ``speed_mps`` along heading ``yaw``, 0.1 s apart; row ``history`` is the anchor."""
    steps = np.arange(-history, future + 1)
    distance = speed_mps * steps * 0.1
    poses = np.column_stack(
        (distance * np.cos(yaw) + 100.0, distance * np.sin(yaw) - 40.0, np.full(len(steps), yaw))
    )
    velocity = np.tile([speed_mps * np.cos(yaw), speed_mps * np.sin(yaw)], (len(steps), 1))
    return T4Scene(
        SceneMetadata("hit"),
        (steps + history).astype(np.int64) * STEP_NS,
        history,
        ego=EgoSequence.from_planar(poses=poses, velocities=velocity),
    )


def plan(recorded, speed_mps, *, lateral=0.0, longitudinal=0.0, count=50):
    """A plan along the recorded straight path, shifted in the anchor ego's axes."""
    forward = speed_mps * np.arange(1, count + 1) * 0.1 + longitudinal
    poses = np.column_stack((forward, np.full(count, lateral), np.zeros(count)))
    return ego_plan(plan_of(poses), recorded)


def metrics(recorded, output, **settings):
    result = TrajectoryHitEvaluator(**settings).evaluate(
        EvaluatorInput(planning_scene=recorded, planner_output=output)
    )
    return result.metrics


@pytest.mark.parametrize(
    ("speed", "scale"), [(0.0, 0.5), (1.4, 0.5), (6.2, 0.75), (11.0, 1.0), (20.0, 1.0)]
)
def test_the_tolerance_scales_with_the_anchor_speed(speed, scale):
    assert tolerance_scale(speed, 1.4, 11.0, 0.5) == pytest.approx(scale)


def test_offsets_are_split_along_the_recorded_heading():
    recorded = np.array([[0.0, 0.0, np.pi / 2]])  # heading +y
    lateral, longitudinal = lateral_longitudinal_offsets(np.array([[-1.0, 3.0]]), recorded)
    assert lateral == pytest.approx([1.0])  # -x is to the left of +y
    assert longitudinal == pytest.approx([3.0])


@pytest.mark.parametrize("yaw", [0.0, 1.2, -2.5])
def test_the_same_shift_is_a_longitudinal_hit_and_a_lateral_miss(yaw):
    """At 11 m/s the tolerances are 1.0 / 4.0 m at 3 s and 1.8 / 7.2 m at 5 s. A plan 2.5 m
    behind the recording hits; the same 2.5 m to the side misses. The heading of the
    Scene does not matter: a plan is in the anchor ego's axes."""
    recorded = scene(11.0, yaw)
    exact = metrics(recorded, plan(recorded, 11.0))
    assert exact["hit"] == exact["hit_3s"] == exact["hit_5s"] == 1
    assert exact["tolerance_scale"] == pytest.approx(1) and exact[
        "anchor_speed_mps"
    ] == pytest.approx(11.0)

    behind = metrics(recorded, plan(recorded, 11.0, longitudinal=-2.5))
    assert behind["hit"] == 1
    assert behind["longitudinal_error_3s_m"] == pytest.approx(2.5, abs=1e-5)
    assert behind["lateral_error_5s_m"] == pytest.approx(0.0, abs=1e-5)

    beside = metrics(recorded, plan(recorded, 11.0, lateral=2.5))
    assert (beside["hit"], beside["lateral_miss"], beside["longitudinal_miss"]) == (0, 1, 0)
    assert beside["lateral_error_3s_m"] == pytest.approx(2.5, abs=1e-5)

    far_behind = metrics(recorded, plan(recorded, 11.0, longitudinal=-5.0))
    # 5 m is past the 4 m tolerance at 3 s, and inside the 7.2 m one at 5 s.
    assert (far_behind["hit_3s"], far_behind["hit_5s"], far_behind["hit"]) == (0, 1, 0)
    assert (far_behind["lateral_miss"], far_behind["longitudinal_miss"]) == (0, 1)


def test_a_slow_scene_is_judged_more_tightly():
    """0.8 m to the side is inside the 1.0 m tolerance at speed, and outside the 0.5 m one
    of a scene that starts at 1 m/s."""
    fast, slow = scene(11.0), scene(1.0)
    assert metrics(fast, plan(fast, 11.0, lateral=0.8))["hit"] == 1
    crawling = metrics(slow, plan(slow, 1.0, lateral=0.8))
    assert crawling["hit"] == 0 and crawling["tolerance_scale"] == 0.5


def test_configuration_and_evidence_are_checked():
    recorded = scene(5.0)
    built = build_evaluators(
        {
            "hit": {
                "type": "trajectory_hit",
                "horizons_seconds": [2.0],
                "lateral_tolerances_m": [0.5],
                "longitudinal_ratio": 2.0,
            }
        }
    )["hit"]
    result = built.evaluate(
        EvaluatorInput(planning_scene=recorded, planner_output=plan(recorded, 5.0, lateral=0.3))
    )
    assert set(result.metrics) == {
        "tolerance_scale",
        "anchor_speed_mps",
        "lateral_error_2s_m",
        "longitudinal_error_2s_m",
        "hit_2s",
        "hit",
        "lateral_miss",
        "longitudinal_miss",
    }
    assert built.requirements.planning_scene.future_frames == 20
    assert built.aggregate([result, result])["hit"]["count"] == 2
    for bad in (
        {"horizons_seconds": [3.0], "lateral_tolerances_m": [1.0, 2.0]},
        {"horizons_seconds": [5.0, 3.0]},
        {"horizons_seconds": [0.25], "lateral_tolerances_m": [1.0]},
        {"longitudinal_ratio": 0},
        {"low_speed_mps": 11.0},
    ):
        with pytest.raises(ValueError):
            TrajectoryHitEvaluator(**bad)
    short = scene(5.0, future=30)
    with pytest.raises(ValueError):
        metrics(short, plan(short, 5.0))
    with pytest.raises(ValueError, match="requires Scene and a PlanningOutput"):
        TrajectoryHitEvaluator().evaluate(EvaluatorInput(planning_scene=recorded))


@pytest.mark.parametrize(
    "evaluator", [TrajectoryHitEvaluator(), PredictionErrorEvaluator(horizon_s=5.0)]
)
def test_a_batch_scores_each_case_as_it_would_alone(evaluator):
    """The batch reads every case's recorded future at once; each result is the one alone."""
    cases = []
    for speed, yaw, lateral, longitudinal in [
        (1.4, 0.0, 0.3, -0.2),
        (6.2, 0.7, -1.1, 0.4),
        (11.0, -2.0, 0.0, 2.5),
    ]:
        recorded = scene(speed, yaw)
        output = plan(recorded, speed, lateral=lateral, longitudinal=longitudinal)
        cases.append(EvaluatorInput(planning_scene=recorded, planner_output=output))
    batch = evaluator.evaluate_batch(cases)
    for case, together in zip(cases, batch, strict=True):
        alone = evaluator.evaluate(case)
        assert together.metrics == alone.metrics
        for name, values in alone.diagnostics.items():
            for key, value in values.items():
                np.testing.assert_array_equal(together.diagnostics[name][key], value)


# The per-case evaluators the batched ones replaced, to prove the batch identical.


def _old_offsets(predicted, recorded):
    recorded = float64(recorded)
    local = to_local(
        float64(predicted[:, :2]), recorded[:, :2], yaw_to_cos_sin(recorded[:, 2])
    ).numpy()
    return local[:, 1], local[:, 0]


def _old_hit_batch(evaluator, inputs):
    checked = []
    for item in inputs:
        scene, output = item.planning_scene, item.planner_output
        if scene is None or output is None:
            raise ValueError("trajectory hit requires Scene and a PlanningOutput")
        speed = scene.current_frame.ego_status.longitudinal_speed
        if speed is None or not np.isfinite(speed):
            raise ValueError("trajectory hit requires the ego speed at the anchor")
        checked.append((scene, output, abs(float(speed))))
    recorded = future_plans(
        [scene for scene, _, _ in checked],
        evaluator.count,
        evaluator.interval_ns,
        current_ego_local=True,
    )
    results = []
    for (_, output, speed), future in zip(checked, recorded, strict=True):
        predicted = np.asarray(
            one_by_one(output, evaluator.count, evaluator.interval_ns).poses[0], dtype=np.float64
        )
        lateral, longitudinal = _old_offsets(
            predicted, np.asarray(future.poses[0], dtype=np.float64)
        )
        scale = tolerance_scale(speed, *evaluator.speed_scaling)
        metrics = {"tolerance_scale": scale, "anchor_speed_mps": speed}
        lateral_ok, longitudinal_ok = [], []
        for horizon, tolerance, step in zip(
            evaluator.horizons, evaluator.tolerances, evaluator.steps, strict=True
        ):
            lat, lon = abs(float(lateral[step - 1])), abs(float(longitudinal[step - 1]))
            lateral_ok.append(lat <= scale * tolerance)
            longitudinal_ok.append(lon <= scale * tolerance * evaluator.longitudinal_ratio)
            metrics[f"lateral_error_{horizon:g}s_m"] = lat
            metrics[f"longitudinal_error_{horizon:g}s_m"] = lon
            metrics[f"hit_{horizon:g}s"] = float(lateral_ok[-1] and longitudinal_ok[-1])
        metrics["hit"] = float(all(lateral_ok) and all(longitudinal_ok))
        metrics["lateral_miss"] = float(not all(lateral_ok))
        metrics["longitudinal_miss"] = float(not all(longitudinal_ok))
        steps = np.asarray(evaluator.steps)
        results.append(
            EvaluatorResult(
                metrics=metrics,
                diagnostics={
                    "trajectory_hit": {
                        "schema_version": 1,
                        "horizons_s": np.asarray(evaluator.horizons),
                        "lateral_m": lateral[steps - 1],
                        "longitudinal_m": longitudinal[steps - 1],
                        "lateral_tolerances_m": scale * np.asarray(evaluator.tolerances),
                        "longitudinal_tolerances_m": scale
                        * evaluator.longitudinal_ratio
                        * np.asarray(evaluator.tolerances),
                    }
                },
            )
        )
    return results


def _old_prediction_error_batch(evaluator, inputs):
    pairs = []
    for item in inputs:
        scene, output = item.planning_scene, item.planner_output
        if scene is None or output is None:
            raise ValueError("prediction error requires Scene and a PlanningOutput")
        validate_scene_sampling(scene, int(output.interval_ns))
        pairs.append((scene, output))
    recorded = future_plans(
        [scene for scene, _ in pairs],
        evaluator.count,
        evaluator.interval_ns,
        current_ego_local=True,
    )
    results = []
    for (scene, output), future in zip(pairs, recorded, strict=True):
        metrics = compute_open_loop_metrics(
            output, future, config=evaluator.config, token=scene.scene_metadata.scene_id
        )
        reference = np.asarray(future.poses[0])
        predicted = np.asarray(one_by_one(output, evaluator.count, evaluator.interval_ns).poses[0])
        results.append(
            EvaluatorResult(
                metrics=dict(metrics.values),
                diagnostics={
                    "trajectory_error": {
                        "schema_version": 1,
                        "reference": reference,
                        "predicted": predicted,
                        "times_s": np.arange(1, evaluator.count + 1)
                        * ns_to_s(evaluator.interval_ns),
                        "errors_m": np.linalg.norm(predicted[:, :2] - reference[:, :2], axis=1),
                    }
                },
            )
        )
    return results


def _ragged_cases(seed, *, count=14, same_interval=False, unknown=True):
    """Cases of ragged speeds, headings, candidate counts, plan lengths, intervals and dtypes."""
    rng = np.random.default_rng(seed)
    cases = []
    for case in range(count):
        speed = float(rng.uniform(0.0, 14.0))
        recorded = scene(speed, float(rng.uniform(-3.0, 3.0)), history=int(rng.integers(1, 4)))
        interval = 0.1 if same_interval else float(rng.choice([0.05, 0.1, 0.2]))
        steps = round(float(rng.uniform(5.2, 9.0)) / interval)  # 5.2 to 9 s
        along = speed * np.arange(1, steps + 1) * interval
        base = np.column_stack(
            (along, np.zeros(steps), np.cumsum(rng.normal(scale=0.05, size=steps)))
        )
        poses = base[None] + rng.normal(scale=1.0, size=(int(rng.integers(1, 4)), steps, 3))
        if case % 4 == 1:
            poses = poses.astype(np.float32)
        if unknown and case == 5:
            poses[0, 20:25, :2] = np.nan  # a plan with unknown positions
        output = ego_plan(PlanningOutput(0, interval_to_ns(interval), poses), recorded)
        cases.append(EvaluatorInput(planning_scene=recorded, planner_output=output))
    return cases


def _assert_same_results(new, old):
    assert len(new) == len(old)
    for got, want in zip(new, old, strict=True):
        assert list(got.metrics) == list(want.metrics)
        for name, value in want.metrics.items():
            assert got.metrics[name] == value or (
                value != value and got.metrics[name] != got.metrics[name]
            )
            assert type(got.metrics[name]) is type(value)
        assert got.diagnostics.keys() == want.diagnostics.keys()
        for name, values in want.diagnostics.items():
            assert values.keys() == got.diagnostics[name].keys()
            for key, value in values.items():
                actual = got.diagnostics[name][key]
                if isinstance(value, np.ndarray):
                    assert actual.dtype == value.dtype and actual.shape == value.shape
                    assert actual.tobytes() == value.tobytes(), (name, key)
                else:
                    assert actual == value


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "settings",
    [{}, {"horizons_seconds": (2.0, 4.0, 5.0), "lateral_tolerances_m": (0.4, 1.0, 2.0)}],
)
def test_a_hit_batch_matches_the_per_case_evaluator(seed, settings):
    evaluator = TrajectoryHitEvaluator(**settings)
    cases = _ragged_cases(seed)
    # Drop the cases whose plan does not reach the grid; they are the next test's.
    cases = [c for c in cases if plan_horizon_ns(c.planner_output) >= evaluator.count * 100_000_000]
    assert len(cases) > 4
    _assert_same_results(evaluator.evaluate_batch(cases), _old_hit_batch(evaluator, cases))


def test_a_hit_batch_of_nothing_is_nothing_and_errors_are_the_same():
    evaluator = TrajectoryHitEvaluator()
    assert evaluator.evaluate_batch([]) == _old_hit_batch(evaluator, []) == []
    cases = _ragged_cases(2, count=6, same_interval=True)
    recorded = scene(5.0)
    for bad in (
        [*cases, EvaluatorInput(planning_scene=recorded)],
        [
            *cases,
            EvaluatorInput(planning_scene=recorded, planner_output=plan(recorded, 5.0, count=40)),
        ],
        [
            EvaluatorInput(planning_scene=recorded, planner_output=plan(recorded, 5.0, count=40)),
            *cases,
        ],
    ):
        with pytest.raises(ValueError) as old:
            _old_hit_batch(evaluator, bad)
        with pytest.raises(ValueError) as new:
            evaluator.evaluate_batch(bad)
        assert str(new.value) == str(old.value)


@pytest.mark.parametrize("seed", range(5))
def test_a_prediction_error_batch_matches_the_per_case_evaluator(seed):
    evaluator = PredictionErrorEvaluator(horizon_s=5.0)
    cases = _ragged_cases(seed, same_interval=True, unknown=False)
    assert len(cases) > 4
    _assert_same_results(
        evaluator.evaluate_batch(cases), _old_prediction_error_batch(evaluator, cases)
    )


def test_prediction_error_errors_and_empty_batches_are_the_same():
    evaluator = PredictionErrorEvaluator(horizon_s=5.0)
    assert evaluator.evaluate_batch([]) == _old_prediction_error_batch(evaluator, []) == []
    cases = _ragged_cases(4, count=6, same_interval=True, unknown=False)
    unknown = _ragged_cases(4, count=6, same_interval=True)[5:]
    recorded = scene(5.0)
    short = EvaluatorInput(planning_scene=recorded, planner_output=plan(recorded, 5.0, count=40))
    off_grid = EvaluatorInput(
        planning_scene=recorded,
        planner_output=ego_plan(plan_of(np.zeros((100, 3)), 0.05), recorded),
    )
    for bad in (
        [*cases, EvaluatorInput(planning_scene=recorded)],
        [*cases, short],
        [short, *cases],
        [*cases, off_grid],
        [off_grid, short],
        [*unknown, short],
    ):
        with pytest.raises(ValueError) as old:
            _old_prediction_error_batch(evaluator, bad)
        with pytest.raises(ValueError) as new:
            evaluator.evaluate_batch(bad)
        assert str(new.value) == str(old.value)


def test_an_offset_exactly_on_its_tolerance_is_a_hit_in_a_batch_as_alone():
    recorded = scene(11.0)
    evaluator = TrajectoryHitEvaluator()
    cases = [
        EvaluatorInput(planning_scene=recorded, planner_output=plan(recorded, 11.0, lateral=1.0)),
        EvaluatorInput(
            planning_scene=recorded, planner_output=plan(recorded, 11.0, longitudinal=4.0)
        ),
    ]
    results = evaluator.evaluate_batch(cases)
    _assert_same_results(results, _old_hit_batch(evaluator, cases))
    assert results[0].metrics["lateral_error_3s_m"] == 1.0 and results[0].metrics["hit_3s"] == 1.0
    assert results[1].metrics["longitudinal_error_3s_m"] == 4.0
    assert results[1].metrics["hit_3s"] == 1.0
