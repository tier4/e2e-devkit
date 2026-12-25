"""A Driver plans from the observation of a Scene; its plan is measured against the recorded future."""

from dataclasses import replace

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, TurnIndicator, planar_pose_3d
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.constant_velocity import constant_velocity_driver
from e2e_devkit.drivers.contract import ModelDriver, PlannerDataAdapter, SessionDriver
from e2e_devkit.drivers.contract import Planner as BasePlanner
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput
from e2e_devkit.evaluation.evaluators.trajectory.error import (
    TrajectoryErrorMetricConfig,
    compute_open_loop_metrics,
)
from e2e_devkit.evaluation.evaluators.trajectory.prediction_error import (
    PredictionErrorEvaluator,
)
from tests.fixtures.plans import anchored, ego_plan, plan_of, recorded_future


@pytest.fixture
def scene():
    times = np.array([0, 400_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000, 2_500_000_000])
    poses = np.column_stack((np.full(6, 100.0), 50 + times * 1e-9, np.full(6, np.pi / 2)))
    return T4Scene(
        SceneMetadata("recording@500ms"),
        np.arange(6, dtype=np.int64) * 500_000_000,
        1,
        ego=EgoSequence.from_planar(poses=poses, odometry_timestamps_ns=times),
        model_data={"features": np.ma.array([1.0, 2.0], mask=[False, True])},
    )


def prediction(count=2, offset=0.0, headings=None):
    poses = np.column_stack(
        (np.arange(1, count + 1) * 0.5, np.full(count, offset), np.zeros(count))
    )
    if headings is not None:
        poses[:, 2] = headings
    return plan_of(poses, 0.5)


class Adapter(PlannerDataAdapter):
    @property
    def requirements(self):
        return SceneRequirements()

    def _build_input(self, scene):
        return {"scene": scene, "key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {"inputs": inputs}

    def convert_output(self, model_output, batch):
        return model_output


class Model(BasePlanner):
    def __init__(self, trajectory, failure=None):
        self.trajectory = trajectory
        self.output = None
        self.failure = failure
        self.seen = []

    def plan_batch(self, batch):
        self.seen.extend(value["scene"] for value in batch["inputs"])
        if self.failure is not None:
            raise self.failure
        plans = [
            anchored(self.trajectory, value["key"][1], turn_indicator=TurnIndicator.LEFT)
            for value in batch["inputs"]
        ]
        self.output = plans[-1]
        return plans


class Planner(ModelDriver):
    def __init__(self, trajectory, failure=None):
        super().__init__(Model(trajectory, failure), Adapter())

    @property
    def seen(self):
        return self.planner.seen

    @property
    def output(self):
        return self.planner.output


def errors(trajectory, scene, **config):
    """The trajectory-error metrics of `trajectory` against the recorded future of `scene`."""
    config = TrajectoryErrorMetricConfig(**config) if config else None
    return compute_open_loop_metrics(trajectory, scene, config=config).values


def planned(driver, scene):
    return driver.drive(scene)


def test_a_future_plan_selected_by_finish_is_rejected(scene):
    class FuturePlan(SessionDriver):
        def finish(self, plan, scene, session):
            return replace(
                plan, timestamp_ns=int(scene.timestamps_ns[scene.current_index]) + 500_000_000
            )

    with pytest.raises(ValueError, match="final plan timestamp cannot be after"):
        FuturePlan(Model(prediction()), Adapter()).drive(scene)


@pytest.mark.parametrize("offset, threshold, miss", [(0, 2, 0), (3, 2, 1), (3, 4, 0)])
def test_physical_metrics_with_asynchronous_rotated_ego(scene, offset, threshold, miss):
    planner = Planner(prediction(offset=offset, headings=[2 * np.pi + 0.1, -2 * np.pi - 0.3]))
    poses = scene.ego.poses.copy()
    payload = scene.model_data["features"]

    plan = planner.drive(scene)

    assert errors(plan, scene, miss_threshold_m=threshold) == pytest.approx(
        {
            "ade_m": offset,
            "fde_m": offset,
            "heading_mae_rad": 0.2,
            "final_heading_error_rad": 0.3,
            "miss_rate": miss,
            "horizon_s": 1,
            "num_poses": 2,
        },
        abs=1e-6,
    )
    assert len(planner.seen) == 1
    observed = planner.seen[0]
    stop = scene.current_index + 1
    assert observed is not scene and observed.current_index == scene.current_index
    assert observed.future_frames == [] and observed.model_data is None
    np.testing.assert_array_equal(observed.timestamps_ns, scene.timestamps_ns[:stop])
    np.testing.assert_array_equal(observed.ego.poses, scene.ego.poses[:stop])
    np.testing.assert_array_equal(
        observed.ego.odometry_timestamps_ns, scene.ego.odometry_timestamps_ns[:stop]
    )
    assert plan is planner.output
    assert plan.timestamp_ns == int(scene.timestamps_ns[scene.current_index])
    assert plan.turn_indicator is TurnIndicator.LEFT
    assert scene.model_data["features"] is payload
    np.testing.assert_array_equal(scene.model_data["features"].mask, [False, True])
    np.testing.assert_array_equal(scene.ego.poses, poses)


def test_a_slice_failure_stops_before_the_model(scene, monkeypatch):
    planner = Planner(prediction())

    def fail_slice(data, start, stop):
        raise RuntimeError("payload cannot be sliced")

    monkeypatch.setattr(planner.adapter, "slice_model_data", fail_slice)

    with pytest.raises(RuntimeError, match="payload cannot be sliced"):
        planner.drive(scene)
    assert planner.seen == []


@pytest.mark.parametrize("anchor", [(0.0, 0.0, 0.0), (40.0, -7.0, 2.1)])
def test_the_constant_velocity_plan_is_in_the_axes_of_the_anchor_ego(anchor):
    """A straight drive at constant speed is planned exactly wherever the Scene's axes are."""
    x, y, yaw = anchor
    along = np.arange(-2, 4) * 0.5
    poses = np.column_stack((x + along * np.cos(yaw), y + along * np.sin(yaw), np.full(6, yaw)))
    straight = T4Scene(
        SceneMetadata("straight"),
        np.arange(6, dtype=np.int64) * 100_000_000,
        2,
        ego=EgoSequence.from_planar(
            poses=poses, velocities=np.tile([5.0 * np.cos(yaw), 5.0 * np.sin(yaw)], (6, 1))
        ),
    )
    plan = constant_velocity_driver(3).drive(straight)
    future = recorded_future(straight, 3, current_ego_local=True)
    np.testing.assert_allclose(plan.poses[0], future, atol=1e-6)


def test_default_comparison_uses_only_recorded_future_coverage(scene):
    metrics = errors(planned(Planner(prediction(count=5)), scene), scene)

    assert metrics["ade_m"] == pytest.approx(0, abs=1e-12)
    assert metrics["num_poses"] == 4 and metrics["horizon_s"] == 2


def test_explicit_horizon_cannot_exceed_recorded_evidence(scene):
    with pytest.raises(ValueError, match="ego"):
        errors(prediction(count=5), scene, target=(5, 500_000_000))


def test_explicit_shorter_comparison_grid(scene):
    metrics = errors(prediction(offset=3), scene, target=(1, 500_000_000))

    assert metrics["num_poses"] == 1 and metrics["horizon_s"] == 0.5
    assert metrics["ade_m"] == pytest.approx(3)


@pytest.mark.parametrize("masked", [False, True])
def test_unavailable_ego_evidence_is_an_error_not_empty_metrics(scene, masked):
    if masked:
        _planar_poses = np.ma.array(scene.ego.poses, mask=False, copy=True)
        _planar_poses.mask[2:] = True
        scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    else:
        scene.ego = None
    with pytest.raises(ValueError, match="ego"):
        errors(prediction(), scene)


@pytest.mark.parametrize("missing", ["planning_scene", "planner_output"])
def test_required_inputs_are_validated(scene, missing):
    inputs = {"planning_scene": scene, "planner_output": ego_plan(prediction())}
    inputs[missing] = None

    with pytest.raises(ValueError, match="requires Scene and a PlanningOutput"):
        PredictionErrorEvaluator().evaluate(EvaluatorInput(**inputs))
