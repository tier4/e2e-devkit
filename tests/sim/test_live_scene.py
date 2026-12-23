"""The simulated ego's observation: its history, and the LiDAR sweeps re-expressed where it is."""

import math
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.ego import EgoSequence, TurnIndicator
from t4scene.data.lidar import Lidar
from t4scene.data.objects import Objects, ObjectSequence
from t4scene.data.route import RouteData, RouteSequence
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence

from e2e_devkit.sim.kinematics import body_acceleration
from e2e_devkit.sim.observations import LiveEgo, labelled_scenes, lagged, live_scenes

STEP_NS = 100_000_000


def _scene(rows: int = 3) -> T4Scene:
    """A straight recording along +x at 1 m per row with one point 5 m ahead of the ego in every sweep."""
    times = np.arange(rows, dtype=np.int64) * STEP_NS
    poses = np.stack([np.arange(rows, dtype=np.float64), np.zeros(rows), np.zeros(rows)], -1)
    sweep = np.array([[5.0, 1.0, 0.5, 1.0, 0.0]], dtype=np.float32)
    ego = EgoSequence.from_planar(
        poses=poses,
        velocities=np.stack([np.full(rows, 10.0), np.zeros(rows)], -1),
        odometry_timestamps_ns=times,
    )
    poses_3d = np.ma.array(ego.poses_3d, copy=True)
    poses_3d[:, 2, 3] = 0.0
    return T4Scene(
        SceneMetadata("s"),
        times,
        rows - 1,
        ego=replace(ego, poses_3d=poses_3d),
        lidar=[Lidar(sweep.copy(), int(t)) for t in times],
        global_origin_3d=np.eye(4),
    )


def _live(offset_xy=(0.0, 0.0), rows: int = 3, height=0.0, up=(0.0, 0.0, 1.0)) -> LiveEgo:
    """One simulated ego driving along +x at 10 m/s, `offset_xy` off the recording, every row on the ground of height `height` (one, or one per row) and up axis `up`."""
    pose = np.zeros((1, rows, 4))
    pose[0, :, 0] = np.arange(rows) + offset_xy[0]
    pose[0, :, 1] = offset_xy[1]
    pose[0, :, 2] = 1.0
    return LiveEgo(
        pose,
        np.full((1, rows), 10.0),
        np.zeros((1, rows)),
        np.zeros((1, rows)),
        np.full((1, rows), TurnIndicator.LEFT),
        0.1,
        np.zeros(1),
        np.zeros(1),
        np.zeros(1),
        np.broadcast_to(np.asarray(height, dtype=np.float64), (1, rows)).copy(),
        np.broadcast_to(np.asarray(up, dtype=np.float64), (1, rows, 3)).copy(),
    )


def _one(scene: T4Scene, live: LiveEgo) -> T4Scene:
    """The live observation of one Scene."""
    return live_scenes([scene], live)[0]


def test_a_live_ego_at_an_unknown_position_is_refused_not_nan_observations() -> None:
    live = _live()
    live.pose[0, -1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _one(_scene(), live)


def test_sweeps_of_an_ego_on_its_recording_are_left_as_they_are() -> None:
    live = _one(_scene(), _live())
    for sweep in live.lidar:
        np.testing.assert_allclose(sweep.lidar_pc[0, :3], [5.0, 1.0, 0.5])


@pytest.mark.parametrize("has_stream", [False, True])
def test_startup_keeps_unreceived_batches_distinct_from_absent_streams(has_stream: bool) -> None:
    from t4scene.requirements import SceneRequirements

    # Slicing a recording before its first message retains its packed stream and a False row.
    objects = ObjectSequence.from_frames([None, Objects(source_label_names={1: "car"})])
    signals = TrafficLightSequence.from_frames([None, TrafficLights()])
    scene = replace(
        _scene(2),
        current_index=0,
        annotations=objects if has_stream else None,
        traffic_lights=signals if has_stream else None,
    ).slice_time(0, 1)
    (live,) = live_scenes([scene], _live(rows=3), known_ego_rows=[1])
    requirements = SceneRequirements(fields={"annotations", "traffic_lights"})
    if has_stream:
        requirements.validate(live)
        assert live.annotations.source_label_names == {1: "car"}
        for block in (live.annotations, live.traffic_lights):
            assert block.available.tolist() == [False, False, False]
            assert all(block.at(i) is None for i in range(3))
        assert live.traffic_lights.group_offsets.tolist() == [0, 0, 0, 0]
    else:
        with pytest.raises(ValueError, match="missing Scene fields: annotations, traffic_lights"):
            requirements.validate(live)
    live.validate()


@pytest.mark.parametrize("offset", [-STEP_NS, STEP_NS])
def test_driver_clock_preserves_recorded_measurement_ages(offset: int) -> None:
    scene = _scene()
    times = scene.timestamps_ns
    anchor = int(times[-1])
    lights = TrafficLights(
        group_ids=np.array([7]),
        element_offsets=np.array([0, 1]),
        element_colors=np.array([1]),
        element_timestamps_ns=np.array([anchor - 24]),
        timestamp_ns=anchor - 18,
    )
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    camera = Camera(
        "front", image, timestamp_ns=anchor - 40, annotations=Objects(timestamp_ns=anchor - 41)
    )
    scene = replace(
        scene,
        ego=replace(scene.ego, turn_indicator_timestamps_ns=times - 31),
        annotations=ObjectSequence.from_frames(
            [None, Objects(timestamp_ns=int(times[1]) - 9), Objects(timestamp_ns=anchor - 9)]
        ),
        traffic_lights=TrafficLightSequence.from_frames([None, None, lights]),
        routes=RouteSequence.from_samples([None, None, RouteData([], timestamp_ns=anchor - 35)]),
        cameras=[None, None, Cameras({"front": camera})],
    )
    (live,) = live_scenes([scene], _live(), decision_times_ns=[anchor + offset])
    tick = live.current_frame.timestamp_ns
    assert tick == anchor + offset
    np.testing.assert_array_equal(live.timestamps_ns, times + offset)
    np.testing.assert_array_equal(live.ego.odometry_timestamps_ns, times + offset)
    np.testing.assert_array_equal(live.ego.turn_indicator_timestamps_ns, times + offset - 31)
    assert live.annotations.at(0) is None
    assert live.annotations.at(2).timestamp_ns == tick - 9
    assert live.traffic_lights.at(2).timestamp_ns == tick - 18
    assert live.traffic_lights.at(2).element_timestamps_ns.tolist() == [tick - 24]
    assert live.routes[2].timestamp_ns == tick - 35
    assert live.cameras[0] is None
    assert live.cameras[-1]["front"].timestamp_ns == tick - 40
    assert live.cameras[-1]["front"].annotations.timestamp_ns == tick - 41
    assert live.cameras[-1]["front"].image is image
    assert live.lidar[-1].timestamp_ns == tick
    assert scene.cameras[-1]["front"].timestamp_ns == anchor - 40


def test_sweeps_follow_the_simulated_ego_off_its_recording() -> None:
    """An ego 2 m ahead and 1 m left of the recording sees a point recorded 5 m ahead 3 m behind it, 2 m to its right: the world has not moved."""
    live = _one(_scene(), _live(offset_xy=(2.0, 1.0)))
    for sweep in live.lidar:
        np.testing.assert_allclose(sweep.lidar_pc[0, :3], [3.0, 0.0, 0.5], atol=1e-5)


def test_the_live_ego_is_the_engines_history() -> None:
    """The observation carries the commanded turn indicators, the speed along the heading and the acceleration of the speed history."""
    live = _one(_scene(), replace(_live(), turns=np.array([[1, 2, 2]])))
    assert live.ego.turn_indicators.tolist() == [1, 2, 2]
    np.testing.assert_allclose(live.ego.velocities[:, 0], 10.0, atol=1e-6)
    np.testing.assert_allclose(live.ego.velocities[:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(live.ego.accelerations[:, 0], 0.0, atol=1e-6)


def test_a_labelled_scene_keeps_its_future_rows_around_the_live_ego() -> None:
    """A Scene with future rows around its live ego: the current row is the Scene's, the ego is at the origin on it and follows the live rows before and after it, and a future sweep follows the live ego 1 m left of the recording."""
    labelled = labelled_scenes(
        [replace(_scene(5), current_index=2)], _live(offset_xy=(0.0, 1.0), rows=5)
    )[0]
    assert labelled.current_index == 2 and len(labelled.timestamps_ns) == 5
    np.testing.assert_allclose(labelled.ego.poses[:, 0], [-2.0, -1.0, 0.0, 1.0, 2.0], atol=1e-9)
    np.testing.assert_allclose(labelled.ego.poses[:, 1:], 0.0, atol=1e-9)
    np.testing.assert_allclose(labelled.lidar[4].lidar_pc[0, :2], [5.0, 0.0], atol=1e-6)


def test_a_labelled_scene_needs_a_live_row_for_each_of_its_rows() -> None:
    with pytest.raises(ValueError, match="one per live ego row"):
        labelled_scenes([replace(_scene(5), current_index=2)], _live(rows=3))


@pytest.mark.parametrize("unknown", ["height", "up"])
def test_an_ego_with_no_known_ground_under_it_is_refused(unknown: str) -> None:
    """No recorded height or up axis under the simulated ego's current row leaves it no ground to drive at."""
    live = _live()
    getattr(live, unknown)[0, -1] = np.nan
    with pytest.raises(ValueError, match="under the simulated ego"):
        _one(_scene(), live)


def test_an_earlier_row_without_a_known_ground_keeps_its_height_unknown() -> None:
    """A history row with no known ground keeps only its height unknown; its planar pose stays the simulated one."""
    live = _one(_scene(), _live(height=[0.0, np.nan, 0.0]))
    assert np.ma.getmaskarray(live.ego.poses_3d)[:, 2, 3].tolist() == [False, True, False]
    assert live.ego.at(1) is not None
    np.testing.assert_allclose(np.ma.filled(live.ego.poses_3d[1, :2, 3], np.nan), [-1.0, 0.0])


def test_every_row_of_the_live_ego_is_at_the_height_under_it() -> None:
    """A recording on a slope whose served rows are at 36, 36.5 and 37 m: every row of an ego that is elsewhere on it is at the height of its own ground match, where a model reads its history and queries the map around it in 3D, and not at the served rows' heights."""
    scene = _scene()
    poses = np.ma.array(scene.ego.poses_3d, copy=True)
    poses[:, 2, 3] = [36.0, 36.5, 37.0]
    scene = replace(scene, ego=replace(scene.ego, poses_3d=poses))
    live = _one(scene, _live(offset_xy=(2.0, 1.0), height=[36.1, 36.15, 36.2]))
    assert not np.ma.getmaskarray(live.ego.poses_3d).any()
    assert np.asarray(live.ego.poses_3d)[:, 2, 3].tolist() == [36.1, 36.15, 36.2]


def test_the_live_ego_stands_on_the_slope_under_it() -> None:
    """On a 5 degree climb along world +x, an ego facing +y across it is rolled by the slope and not pitched: its up axis is the ground's, its forward axis the simulated heading, and its speed that of the plane."""
    grade = math.radians(5.0)
    live = _live(up=(-math.sin(grade), 0.0, math.cos(grade)))
    live.pose[0, :, 2:] = (0.0, 1.0)
    ego = _one(_scene(), live).ego
    rotation = np.asarray(ego.poses_3d)[-1, :3, :3]
    np.testing.assert_allclose(rotation[:, 2], [0.0, math.sin(grade), math.cos(grade)], atol=1e-6)
    np.testing.assert_allclose(rotation[:, 0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(ego.longitudinal_speeds, 10.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ego.angular_velocities_3d)[-1], 0.0, atol=1e-6)


def test_an_ego_climbing_moves_along_the_slope_at_its_planar_speed_seen_from_above() -> None:
    """On a 5 degree climb along its heading, an ego at 10 m/s in the plane moves at 10 / cos(5 degrees) along its pitched forward axis: its velocity seen from above is the simulated one, as a recorded ego's is."""
    grade = math.radians(5.0)
    ego = _one(_scene(), _live(up=(-math.sin(grade), 0.0, math.cos(grade)))).ego
    np.testing.assert_allclose(np.asarray(ego.velocities_3d)[:, :2], [[10.0, 0.0]] * 3, atol=1e-5)
    np.testing.assert_allclose(ego.longitudinal_speeds, 10.0 / math.cos(grade), atol=1e-5)
    forward = np.asarray(ego.poses_3d)[-1, :3, 0]
    np.testing.assert_allclose(forward, [math.cos(grade), 0.0, math.sin(grade)], atol=1e-6)


def test_scenes_observed_together_equal_scenes_observed_alone() -> None:
    """Four egos observed in one call give each the observation it gets alone: one on its recording, one off it with a speed sensor lag, one with an earlier row of unknown ground, and one whose recording starts one row short of the history."""
    on = _live()
    off = replace(
        _live(offset_xy=(2.0, 1.0)), speed=np.array([[0.0, 1.0, 3.0]]), speed_lag_s=np.array([0.1])
    )
    unknown = _live(height=[0.0, np.nan, 0.0])
    short = _live(offset_xy=(-1.0, 0.5))
    egos = (on, off, unknown, short)
    scenes = [_scene(), _scene(), _scene(), _scene(2)]
    known = [3, 3, 3, 2]
    both = LiveEgo(
        *(
            0.1
            if field.name == "dt"
            else np.concatenate([getattr(ego, field.name) for ego in egos])
            for field in fields(LiveEgo)
        )
    )
    together = live_scenes(scenes, both, known_ego_rows=known)
    for scene, source, live, rows in zip(together, scenes, egos, known, strict=True):
        alone = live_scenes([source], live, known_ego_rows=[rows])[0]
        for name in ("poses_3d", "velocities_3d", "accelerations_3d", "angular_velocities_3d"):
            got, expected = getattr(scene.ego, name), getattr(alone.ego, name)
            assert np.array_equal(np.ma.getmaskarray(got), np.ma.getmaskarray(expected))
            assert np.array_equal(np.ma.filled(got, 0.0), np.ma.filled(expected, 0.0))
        assert np.array_equal(np.asarray(scene.ego.available), np.asarray(alone.ego.available)) or (
            scene.ego.available is None and alone.ego.available is None
        )
        assert np.array_equal(
            np.asarray(scene.global_origin_3d), np.asarray(alone.global_origin_3d)
        )
        for got, expected in zip(scene.lidar, alone.lidar, strict=True):
            assert (got is None) == (expected is None)
            if got is not None:
                assert np.array_equal(np.asarray(got.lidar_pc), np.asarray(expected.lidar_pc))


def test_the_body_acceleration_is_the_speed_change_along_and_the_centripetal_across() -> None:
    speed, rate = torch.tensor([[1.0, 2.0, 4.0]]), torch.tensor([[0.0, 0.5, 0.5]])
    got = body_acceleration(speed, rate, 0.1)[0]
    assert got[:, 0].tolist() == [10.0, 10.0, 20.0]
    assert got[:, 1].tolist() == [0.0, 1.0, 2.0]
    assert math.isfinite(float(got.sum()))


def test_the_observed_speed_acceleration_and_steering_read_through_the_sensor() -> None:
    """The observation reads the speed one row (0.1 s) late, the acceleration of the true speed two rows late and the steering angle 0.02 rad off, the first rows held; the engine's own history is untouched."""
    speed = np.array([[0.0, 1.0, 3.0]])
    live = replace(
        _live(rows=3),
        speed=speed,
        steering=np.full((1, 3), 0.1),
        speed_lag_s=np.array([0.1]),
        accel_lag_s=np.array([0.2]),
        steering_bias_rad=np.array([0.02]),
    )
    ego = _one(_scene(), live).ego
    np.testing.assert_allclose(ego.velocities[:, 0], [0.0, 0.0, 1.0], atol=1e-6)
    # the true accelerations are 10, 10, 20 m/s^2
    np.testing.assert_allclose(ego.accelerations[:, 0], [10.0, 10.0, 10.0], atol=1e-5)
    np.testing.assert_allclose(ego.tire_steering_angles, [0.12, 0.12, 0.12], atol=1e-6)
    assert live.speed.tolist() == speed.tolist()


def test_a_lagged_series_interpolates_between_rows_and_holds_the_first() -> None:
    """Each series reads its own lag; a series without a lag is unchanged."""
    series = torch.tensor([[0.0, 1.0, 3.0, 6.0], [0.0, 1.0, 3.0, 6.0]])
    got = lagged(series, torch.tensor([0.15, 0.0]), 0.1)
    np.testing.assert_allclose(got.numpy(), [[0.0, 0.0, 0.5, 2.0], [0.0, 1.0, 3.0, 6.0]], atol=1e-6)


def test_a_turned_ego_sees_the_sweep_by_the_rigid_transform_and_keeps_its_masked_points() -> None:
    """The sweep's points move by the recorded pose's rotation and translation into the simulated frame, and a point the sweep marks missing stays missing."""
    scene = _scene()
    points = np.ma.array(
        [[5.0, 1.0, 0.5, 1.0, 0.0], [2.0, -3.0, 0.0, 1.0, 0.0]],
        mask=[[False] * 5, [True] * 5],
    )
    scene = replace(scene, lidar=[Lidar(points.copy(), int(t)) for t in scene.timestamps_ns])
    live = _live(offset_xy=(2.0, 1.0))
    live.pose[0, :, 2:] = (0.0, 1.0)  # facing +y
    sweep = _one(scene, live).lidar[2].lidar_pc
    # the recorded ego is at (2, 0) facing +x, the simulated one at (4, 1) facing +y: the point 5 m ahead and 1 m left of
    # the recording is at (7, 1) in the world, level with the simulated ego and 3 m to its right
    np.testing.assert_allclose(sweep[0, :3], [0.0, -3.0, 0.5], atol=1e-5)
    assert np.ma.getmaskarray(sweep).tolist() == [[False] * 5, [True] * 5]


def test_a_sweep_on_a_row_without_a_recorded_ego_pose_is_an_error_not_nan_points() -> None:
    scene = _scene()
    poses = np.ma.array(scene.ego.poses_3d, copy=True)
    poses[1, :2, 3] = np.ma.masked
    scene = replace(scene, ego=replace(scene.ego, poses_3d=poses))
    with pytest.raises(ValueError, match="row 1 has a LiDAR sweep but its recorded ego pose"):
        _one(scene, _live(offset_xy=(2.0, 1.0)))
