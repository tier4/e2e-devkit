"""Public trajectory evaluation does not require visualization dependencies."""

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, planar_pose_3d

from e2e_devkit.evaluation.evaluators.trajectory.error import (
    TrajectoryErrorMetricConfig,
    compute_open_loop_metrics,
)
from tests.fixtures.plans import plan_of, recorded_future


def test_open_loop_interpolates_ego_observations_onto_prediction_sampling():
    # Scene references locate model outputs; ego observations keep their own clock.
    scene = T4Scene(
        SceneMetadata("bag"),
        np.array([0, 500_000_000, 1_000_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[10, 5, np.pi / 2], [10, 5.4, np.pi / 2], [10, 6, np.pi / 2]]),
            odometry_timestamps_ns=np.array([0, 400_000_000, 1_000_000_000]),
        ),
    )
    prediction = plan_of(np.array([[0.5, 0, 0], [1, 0, 0]]), 0.5)
    result = compute_open_loop_metrics(prediction, scene)
    assert result.ade_m == pytest.approx(0, abs=1e-6)
    assert result.horizon_s == 1
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    assert final_displacement_error(scene, prediction) == pytest.approx(0, abs=1e-6)
    _planar_poses = np.ma.array(scene.ego.poses, mask=False, copy=True)
    _planar_poses.mask[1, 0] = True
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    # The remaining observed endpoints still support interpolation through the gap.
    assert compute_open_loop_metrics(prediction, scene).ade_m == pytest.approx(0, abs=1e-6)


def test_video_fde_uses_requested_time_with_a_longer_plan():
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    # Recorded motion is 1 m/s; the plan is 2 m/s on a 600 ms grid.
    scene = T4Scene(
        SceneMetadata("short-recording"),
        np.arange(9, dtype=np.int64) * 600_000_000,
        0,
        ego=EgoSequence.from_planar(poses=np.column_stack((np.arange(9) * 0.6, np.zeros((9, 2))))),
    )
    prediction = plan_of(np.column_stack((np.arange(1, 9) * 1.2, np.zeros((8, 2)))), 0.6)
    assert final_displacement_error(scene, prediction, 4.0) == pytest.approx(4.0, abs=1e-6)
    assert final_displacement_error(scene, prediction, 4.2) == pytest.approx(4.2, abs=1e-6)


@pytest.mark.parametrize("origin", [(0.0, 0.0), (500_000.0, 5_000_000.0)])
def test_scores_preserve_small_motion_at_large_scene_origins(origin):
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    poses = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    poses[:, :2] += origin
    scene = T4Scene(
        SceneMetadata("precision"),
        np.array([0, 1_000_000_000]),
        0,
        ego=EgoSequence.from_planar(poses=poses),
    )
    perfect = plan_of(np.array([[0.0, 0.1, 0.0]]), 1.0)
    stopped = plan_of(np.zeros((1, 3)), 1.0)
    assert compute_open_loop_metrics(perfect, scene).fde_m == pytest.approx(0, abs=1e-8)
    assert final_displacement_error(scene, perfect) == pytest.approx(0, abs=1e-8)
    assert final_displacement_error(scene, stopped) == pytest.approx(0.1, abs=1e-8)


@pytest.mark.parametrize("epoch", [0, 1_700_000_000_000_000_007])
def test_scene_anchor_defines_prediction_origin_and_targets(epoch):
    from e2e_devkit.data.plans import anchor_ego_pose
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    scene = T4Scene(
        SceneMetadata("asynchronous"),
        epoch + np.array([250_000_000, 1_250_000_000, 2_250_000_000], dtype=np.int64),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [5, 0, 0], [20, 0, 0]], dtype=float),
            odometry_timestamps_ns=epoch + np.array([0, 500_000_000, 2_000_000_000]),
        ),
    )
    scene.validate()
    prediction = plan_of(np.array([[10, 0, 0]]), 1.0)
    original_poses = scene.ego.poses.copy()
    original_times = scene.ego.odometry_timestamps_ns.copy()
    result = compute_open_loop_metrics(prediction, scene)
    assert result.ade_m == 0 and result.fde_m == 0
    assert final_displacement_error(scene, prediction, 1.0) == 0
    np.testing.assert_allclose(anchor_ego_pose(scene), [2.5, 0, 0])
    np.testing.assert_allclose(recorded_future(scene, 1, 1.0), [[12.5, 0, 0]])
    np.testing.assert_array_equal(scene.ego.poses, original_poses)
    np.testing.assert_array_equal(scene.ego.odometry_timestamps_ns, original_times)


def test_anchor_interpolation_uses_history_and_shortest_heading_turn():
    from e2e_devkit.data.plans import anchor_ego_pose

    scene = T4Scene(
        SceneMetadata("history-bracket"),
        np.array([0, 500_000_000, 1_000_000_000]),
        1,
        ego=EgoSequence.from_planar(
            poses=np.array(
                [[0, 0, np.deg2rad(170)], [7.5, 0, np.deg2rad(-175)], [25, 0, np.deg2rad(-150)]]
            ),
            odometry_timestamps_ns=np.array([0, 750_000_000, 2_000_000_000]),
        ),
    )
    anchor = anchor_ego_pose(scene)
    np.testing.assert_allclose(anchor, [5, 0, np.pi])
    local = recorded_future(scene, 1, 0.5, current_ego_local=True)
    # At 1 s x=11 and yaw=-170 degrees; the anchor is x=5, yaw=180 degrees.
    np.testing.assert_allclose(local, [[-6, 0, np.deg2rad(10)]], atol=1e-6)


@pytest.mark.parametrize("ego_seconds", [[0, 0.5, 1], [0, 1, 2]])
def test_metric_supported_prefix_stays_on_prediction_sampling(ego_seconds):

    scene = T4Scene(
        SceneMetadata("horizon"),
        np.array([0, 1_000_000_000, 2_000_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.column_stack((np.array(ego_seconds) * 10, np.zeros((3, 2)))),
            odometry_timestamps_ns=(np.array(ego_seconds) * 1e9).astype(np.int64),
        ),
    )
    prediction = plan_of(np.array([[10, 0, 0], [20, 0, 0]]), 1.0)
    result = compute_open_loop_metrics(prediction, scene)
    assert result.num_poses == ego_seconds[-1] and result.ade_m == 0
    if ego_seconds[-1] == 1:
        with pytest.raises(ValueError, match="ego observations do not support"):
            recorded_future(scene, 2, 1.0)
        with pytest.raises(ValueError, match="ego observations do not support"):
            compute_open_loop_metrics(
                prediction, scene, config=TrajectoryErrorMetricConfig(target=(2, 1_000_000_000))
            )


@pytest.mark.parametrize("interval", [0.5, 2.0])
def test_prediction_interval_must_match_scene_grid(interval):
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    scene = T4Scene(
        SceneMetadata("grid"),
        np.array([0, 1_000_000_000, 2_000_000_000]),
        0,
        ego=EgoSequence.from_planar(poses=np.zeros((3, 3))),
    )
    prediction = plan_of(np.zeros((2, 3)), interval)
    with pytest.raises(ValueError, match="prediction sampling interval"):
        compute_open_loop_metrics(prediction, scene)
    with pytest.raises(ValueError, match="prediction sampling interval"):
        final_displacement_error(scene, prediction)


def test_prediction_may_extend_beyond_recorded_scene_rows():
    from e2e_devkit.data.plans import validate_scene_sampling

    scene = T4Scene(
        SceneMetadata("inference"),
        np.array([0, 100_000_000]),
        1,
        ego=EgoSequence.from_planar(poses=np.array([[-1, 0, 0], [0, 0, 0]])),
    )
    prediction = plan_of(np.column_stack((np.arange(1, 21), np.zeros((20, 2)))))
    assert validate_scene_sampling(scene, 100_000_000) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="recorded future"):
        compute_open_loop_metrics(prediction, scene)


def test_default_future_sampling_uses_scene_interval():
    from e2e_devkit.data.plans import future_plan

    scene = T4Scene(
        SceneMetadata("sparse"),
        np.array([0, 700_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [6, 0, 0]]),
            odometry_timestamps_ns=np.array([0, 6_000_000_000]),
        ),
    )
    plan = future_plan(scene, 8)
    assert plan.poses.shape[1] == 8
    assert plan.interval_ns == 700_000_000
    np.testing.assert_allclose(plan.poses[0, :, 0], np.arange(1, 9) * 0.7)


@pytest.mark.parametrize(
    "axis",
    [
        np.array([0, 100, 201]),
        np.array([0, 0]),
        np.array([1, 0]),
        np.array([0.0, 1.0]),
        np.array([0]),
        np.ma.array([0, 100], mask=[False, True]),
    ],
)
def test_prediction_sampling_requires_a_uniform_known_scene_axis(axis):
    from e2e_devkit.data.plans import validate_scene_sampling

    scene = T4Scene(SceneMetadata("bad-axis"), axis, 0)
    with pytest.raises(ValueError):
        validate_scene_sampling(scene)


def test_repeated_and_out_of_order_ego_observations_do_not_change_output_grid():

    seconds = np.array([0, 0.5, 1, 1, 0.75, 3])
    scene = T4Scene(
        SceneMetadata("reselected"),
        np.arange(6, dtype=np.int64) * 500_000_000,
        0,
        ego=EgoSequence.from_planar(
            poses=np.column_stack((seconds * 10, np.zeros((6, 2)))),
            odometry_timestamps_ns=(seconds * 1e9).astype(np.int64),
        ),
    )
    np.testing.assert_allclose(recorded_future(scene, 4, 0.5)[:, 0], [5, 10, 15, 20])
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[3, 0] += 1
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    with pytest.raises(ValueError, match="conflicting ego poses"):
        recorded_future(scene, 4, 0.5)


def test_unknown_ego_times_are_not_filled_from_scene_rows():

    scene = T4Scene(
        SceneMetadata("missing-time"),
        np.array([0, 1_000_000_000, 2_000_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [999, 0, 0], [20, 0, 0]], dtype=float),
            odometry_timestamps_ns=np.ma.array(
                [0, 500_000_000, 2_000_000_000], mask=[False, True, False]
            ),
        ),
    )
    np.testing.assert_allclose(
        recorded_future(scene, 2, 1.0)[:, 0],
        [10, 20],
    )
    scene.ego.odometry_timestamps_ns.mask = True
    # No component time at all: retain the explicit prepared-data Scene-axis convention.
    np.testing.assert_allclose(
        recorded_future(scene, 2, 1.0)[:, 0],
        [999, 20],
    )


@pytest.mark.parametrize("times", [[1, 2, 3], [-3, -2, -1]])
def test_anchor_requires_observation_support(times):
    from e2e_devkit.data.plans import anchor_ego_pose

    scene = T4Scene(
        SceneMetadata("no-anchor"),
        np.array([0, 1_000_000_000, 2_000_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.zeros((3, 3)),
            odometry_timestamps_ns=np.array(times, dtype=np.int64) * 1_000_000_000,
        ),
    )
    with pytest.raises(ValueError, match="Scene anchor"):
        anchor_ego_pose(scene)
    with pytest.raises(ValueError, match="Scene anchor"):
        recorded_future(scene, 1, 1.0)


def test_exact_anchor_observation_supports_a_single_frame():
    from e2e_devkit.data.plans import anchor_ego_pose

    scene = T4Scene(
        SceneMetadata("single"),
        np.array([5]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[10, 20, 0]]), odometry_timestamps_ns=np.array([5])
        ),
    )
    np.testing.assert_allclose(anchor_ego_pose(scene), [10, 20, 0])


def test_sensor_overlay_rejects_a_shifted_anchor_in_raw_ego_centered_scene():
    from e2e_devkit.viz.trajectory import require_current_ego_centered

    scene = T4Scene(
        SceneMetadata("camera"),
        np.array([250_000_000, 1_250_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [10, 0, 0]]),
            odometry_timestamps_ns=np.array([0, 1_000_000_000]),
        ),
    )
    with pytest.raises(ValueError, match="current-ego-centered"):
        require_current_ego_centered(scene)


def test_ego_interpolation_preserves_nanosecond_offsets_at_epoch_scale():

    epoch = 1_700_000_000_000_000_007
    scene = T4Scene(
        SceneMetadata("nanosecond"),
        epoch + np.array([3, 4], dtype=np.int64),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [1, 0, 0]], dtype=float),
            odometry_timestamps_ns=epoch + np.array([3, 5], dtype=np.int64),
        ),
    )
    result = recorded_future(scene, 1, 1e-9)
    assert result[0, 0] == 0.5


def test_default_metric_horizon_does_not_round_up_one_missing_nanosecond():
    scene = T4Scene(
        SceneMetadata("boundary"),
        np.array([0, 2_000_000_000, 4_000_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [2, 0, 0], [3.999999999, 0, 0]]),
            odometry_timestamps_ns=np.array([0, 2_000_000_000, 3_999_999_999]),
        ),
    )
    prediction = plan_of(np.array([[2, 0, 0], [4, 0, 0]]), 2.0)
    result = compute_open_loop_metrics(prediction, scene)
    assert result.num_poses == 1 and result.ade_m == 0


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sensor_overlay_accepts_unwrapped_full_turn_heading(direction, dtype):
    from e2e_devkit.data.plans import anchor_ego_pose
    from e2e_devkit.viz.trajectory import require_current_ego_centered

    # The history takes the short turn through pi; unwrap puts the current
    # physically-zero heading at +/- 2pi rather than zero.
    scene = T4Scene(
        SceneMetadata("heading-wrap"),
        np.array([0, 1_000_000_000, 2_000_000_000, 3_000_000_000]),
        2,
        ego=EgoSequence.from_planar(
            poses=np.column_stack(
                (np.zeros((4, 2)), direction * np.deg2rad([170, -170, 0, 10]))
            ).astype(dtype)
        ),
    )
    assert abs(anchor_ego_pose(scene)[2]) == pytest.approx(2 * np.pi)
    require_current_ego_centered(scene)
    # Raw full-turn representations are equivalent too, including float32 roundoff.
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[2, 2] = direction * 2 * np.pi
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    require_current_ego_centered(scene)
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[2, 2] += 0.01
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    with pytest.raises(ValueError, match="current-ego-centered"):
        require_current_ego_centered(scene)
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[2] = [0.1, 0, 0]
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    with pytest.raises(ValueError, match="current-ego-centered"):
        require_current_ego_centered(scene)


@pytest.mark.parametrize("interval,count", [(0.07, 9), (0.1, 3), (0.1, 6), (0.1, 7)])
@pytest.mark.parametrize("missing_ns", [0, 1])
def test_exact_decimal_endpoint_rounding_does_not_hide_a_missing_nanosecond(
    interval, count, missing_ns
):
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    end_ns = round(count * interval * 1e9) - missing_ns
    scene = T4Scene(
        SceneMetadata("endpoint"),
        np.array([0, round(interval * 1e9)]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [end_ns * 1e-9, 0, 0]]),
            odometry_timestamps_ns=np.array([0, end_ns]),
        ),
    )
    prediction = plan_of(
        np.column_stack((np.arange(1, count + 1) * interval, np.zeros((count, 2)))), interval
    )
    result = compute_open_loop_metrics(prediction, scene)
    assert result.num_poses == count - missing_ns
    assert result.ade_m == pytest.approx(0)
    if missing_ns:
        with pytest.raises(ValueError, match="ego observations do not support"):
            recorded_future(scene, count, interval)
        assert final_displacement_error(scene, prediction) is None
    else:
        assert len(recorded_future(scene, count, interval)) == count
        assert final_displacement_error(scene, prediction) == pytest.approx(0)


def test_displacement_is_reported_at_the_canonical_horizons_the_plan_reaches():
    from tests.fixtures.open_loop import prediction, scene

    # A plan at 2 m/s over a recorded 1 m/s: the error at t seconds is t metres.
    plan = prediction(speed=2.0)
    metrics = compute_open_loop_metrics(plan, scene()).values
    assert metrics["fde_2s_m"] == pytest.approx(2.0)
    assert metrics["fde_4s_m"] == pytest.approx(4.0)
    assert metrics["fde_6s_m"] == pytest.approx(6.0)
    assert metrics["fde_8s_m"] == metrics["fde_m"] == pytest.approx(8.0)
    assert metrics["ade_m"] == pytest.approx(4.05)
    config = TrajectoryErrorMetricConfig(target=(40, 100_000_000))
    assert "fde_6s_m" not in compute_open_loop_metrics(plan, scene(), config=config).values


def test_invalid_ego_motion_is_an_error_not_a_missing_displacement():
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    scene = T4Scene(
        SceneMetadata("conflict"),
        np.array([0, 100_000_000, 200_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
            odometry_timestamps_ns=np.array([0, 100_000_000, 100_000_000]),
        ),
    )
    with pytest.raises(ValueError, match="conflicting ego poses"):
        final_displacement_error(scene, plan_of(np.zeros((1, 3)), 0.1))
