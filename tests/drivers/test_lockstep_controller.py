"""Exercise the actual #1594 I/O types with a controlled publication schedule."""

import os
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from t4scene import PlanningOutput, SceneMetadata, T4Frame, T4Scene
from t4scene.data.array_ops import to_torch
from t4scene.data.ego import EgoShape, EgoStatus, planar_pose_3d

from e2e_devkit.drivers.controllers.contract import ControlReference
from e2e_devkit.drivers.controllers.lockstep_controller import LockstepController

planning = pytest.importorskip("autoware_testing.planning")
pytest.importorskip("t4scene_ros")
pytest.importorskip("autoware_adapi_v1_msgs.msg")
control_msgs = pytest.importorskip("autoware_control_msgs.msg")


def _decision(stamp, *, wheel_base=2.85, steering=0.07, ego_x=2.0):
    ego = EgoStatus.from_planar(
        ego_pose=np.array([ego_x, 0.0, 0.0]),
        ego_velocity=np.array([2.0, 0.0]),
        ego_acceleration=np.array([0.25, 0.0]),
        ego_shape=EgoShape(length=4.5, width=1.8, wheel_base=wheel_base, base_link_to_front=3.9),
        angular_velocity_3d=np.array([0.0, 0.0, 0.1]),
        tire_steering_angle=steering,
        tire_steering_timestamp_ns=stamp,
        acceleration_timestamp_ns=stamp,
        odometry_timestamp_ns=stamp,
    )
    frame = T4Frame(
        0,
        stamp,
        ego_status=ego,
        global_origin_3d=planar_pose_3d(np.array([10.0, 20.0, np.pi / 2])).filled(0.0),
    )
    poses = np.zeros((1, 50, 3))
    poses[0, :, 0] = np.arange(1, 51) * 0.2
    scene = T4Scene.from_frames(SceneMetadata("live"), [frame])
    return scene, ControlReference.from_scene(scene, PlanningOutput(stamp, 100_000_000, poses))


@pytest.fixture
def params_dir(tmp_path):
    (tmp_path / "test.yaml").write_text(
        "/**:\n  ros__parameters: {ctrl_period: 0.03, wheel_base: 2.85}\n"
    )
    return tmp_path


@pytest.fixture
def controller(params_dir, monkeypatch):
    class Adapter:
        def __init__(self, config):
            self.config = config
            self.calls = []
            self.stale = False
            self.publish = True

        def start(self):
            self.active = True

        def close(self):
            self.active = False

        def tick(self, inputs):
            assert self.active
            self.calls.append(inputs)
            result = planning.PlanningOutput(stamp=inputs.stamp)
            if inputs.odometry is not None:
                command = control_msgs.Control()
                if not self.stale:
                    command.stamp = inputs.stamp
                command.longitudinal.acceleration = -0.25
                self.last_message = command
                result.extra["command"] = command
                if self.publish:
                    result.updated_fields = frozenset({"command"})
            return result

    monkeypatch.setattr(planning, "PlannerAdapter", Adapter)
    instance = LockstepController(params_dir, ["test.yaml"])
    try:
        yield instance, instance._adapter
    finally:
        instance.close()


def test_partial_start_releases_the_ros_context(params_dir, monkeypatch):
    adapter = Mock()
    adapter.start.side_effect = RuntimeError("executor unavailable")
    monkeypatch.setattr(planning, "PlannerAdapter", lambda _: adapter)
    with pytest.raises(RuntimeError, match="executor unavailable"):
        LockstepController(params_dir, ["test.yaml"])
    adapter.close.assert_called_once_with()


def test_plan_arrival_hold_and_same_tick_replacement(controller):
    driver, adapter = controller
    _, ref = _decision(100_000_000)
    for ms in range(120, 301, 30):
        scene, fresh = _decision(ms * 1_000_000, ego_x=ms * 0.002)
        if ms == 210:
            _, ref = _decision(200_000_000)
        if ms == 300:
            ref = fresh
        output = driver.control(scene, ref)
        assert output.timestamp_ns == ms * 1_000_000
        assert output.acceleration_mps2 == -0.25
    warmup, *ticks = adapter.calls
    assert not adapter.last_message.longitudinal.is_defined_acceleration
    assert warmup.stamp.nanosec == 90_000_000
    assert warmup.odometry is warmup.trajectory is None
    assert not warmup.extra
    assert "mode" in ticks[0].extra
    assert all(set(t.extra) == {"steering"} for t in ticks[1:])
    assert [
        (t.stamp.nanosec, t.trajectory.header.stamp.nanosec) for t in ticks if t.trajectory
    ] == [
        (120_000_000, 100_000_000),
        (210_000_000, 200_000_000),
        (300_000_000, 300_000_000),
    ]
    first = ticks[0]
    assert first.odometry.pose.pose.position.y == pytest.approx(20.24)
    assert first.odometry.twist.twist.linear.x == pytest.approx(2.0)
    assert first.odometry.twist.twist.angular.z == pytest.approx(0.1)
    assert first.extra["steering"].steering_tire_angle == pytest.approx(0.07)
    assert first.acceleration.accel.accel.linear.x == pytest.approx(0.25)
    assert first.trajectory.points[0].pose.position.y == pytest.approx(22.0)
    assert first.trajectory.points[1].pose.position.y == pytest.approx(22.2)
    assert first.trajectory.points[0].time_from_start.nanosec == 0
    assert first.trajectory.points[0].longitudinal_velocity_mps == pytest.approx(2.0)
    driver.close()
    assert not adapter.active
    with pytest.raises(RuntimeError, match="closed"):
        driver.control(scene, ref)


def test_node_receives_optimized_motion_including_explicit_zero(controller):
    driver, adapter = controller
    scene, ref = _decision(30_000_000)
    plan = ref.plan
    plan.longitudinal_velocity_mps = np.linspace(0.0, 1.0, 50)[None]
    plan.acceleration_mps2 = np.linspace(0.5, -0.1, 50)[None]
    plan.front_wheel_angle_rad = np.full((1, 50), -0.2)
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points
    for field in ("longitudinal_velocity_mps", "acceleration_mps2", "front_wheel_angle_rad"):
        samples = getattr(plan, field)[0]
        np.testing.assert_allclose([getattr(p, field) for p in points], np.r_[samples[0], samples])


@pytest.mark.parametrize("publish,error", [(False, "no command"), (True, "stale command")])
def test_missing_or_stale_output_is_an_error(controller, publish, error):
    driver, adapter = controller
    driver.control(*_decision(30_000_000))
    assert len(adapter.calls) == 1
    adapter.publish = publish
    adapter.stale = True
    with pytest.raises(RuntimeError, match=error):
        driver.control(*_decision(60_000_000))


@pytest.mark.parametrize("tensor_scene", [False, True])
def test_plan_at_clock_zero_keeps_the_same_offset_for_feedback_and_new_plans(
    controller, tensor_scene
):
    driver, adapter = controller
    _, first = _decision(0)
    _, later = _decision(100_000_000)
    for ms in (0, 30, 60, 90, 120):
        scene, _ = _decision(ms * 1_000_000)
        output = driver.control(
            to_torch(scene) if tensor_scene else scene, first if ms < 100 else later
        )
        assert output.timestamp_ns == ms * 1_000_000
        tick = adapter.calls[-1]
        assert tick.stamp.nanosec == (ms + 30) * 1_000_000
        assert tick.odometry.header.stamp == tick.acceleration.header.stamp == tick.stamp
        assert tick.odometry.twist.twist.linear.x == pytest.approx(2.0)
        assert tick.extra["steering"].stamp == tick.stamp
    assert adapter.calls[0].extra["mode"].stamp == adapter.calls[0].stamp
    assert [tick.trajectory.header.stamp.nanosec for tick in adapter.calls if tick.trajectory] == [
        30_000_000,
        130_000_000,
    ]


def test_invalid_vehicle_feedback_or_control_period_fails_before_ticking(controller):
    driver, adapter = controller
    with pytest.raises(ValueError, match="wheel base"):
        driver.control(*_decision(0, wheel_base=3.1))
    with pytest.raises(ValueError, match="tire steering angle"):
        driver.control(*_decision(0, steering=None))
    driver.control(*_decision(0))
    with pytest.raises(ValueError, match="expected a 30000000 ns control tick"):
        driver.control(*_decision(100_000_000))
    assert len(adapter.calls) == 1


def test_stopped_optimizer_plan_tolerates_micrometre_position_noise(controller):
    driver, adapter = controller
    scene, ref = _decision(0)
    ref.plan.poses[0, -1, 0] = ref.plan.poses[0, -2, 0] - 1.05e-6
    ref.plan.longitudinal_velocity_mps = np.full((1, 50), 2.0)
    ref.plan.longitudinal_velocity_mps[0, -2:] = [5e-6, 4e-6]
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points
    assert points[-1].longitudinal_velocity_mps == pytest.approx(4e-6)
    assert points[-1].pose.position.y - points[-2].pose.position.y == pytest.approx(-1.05e-6)


@pytest.mark.parametrize("distance,speed", [(0.000126, -2.7e-10), (0.0275, None)])
def test_stop_jitter_keeps_the_plan_and_publishes_nonnegative_speed(controller, distance, speed):
    driver, adapter = controller
    scene, ref = _decision(0)
    ref.plan.poses[0, :, 0] = -distance
    if speed is not None:
        ref.plan.longitudinal_velocity_mps = np.full((1, 50), speed)
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points
    assert points[1].pose.position.y - points[0].pose.position.y == pytest.approx(-distance)
    assert points[0].longitudinal_velocity_mps == points[1].longitudinal_velocity_mps == 0
    assert points[1].acceleration_mps2 == 0
    if speed is not None:
        assert ref.plan.longitudinal_velocity_mps[0, 0] == speed


def test_configured_backtrack_limit_applies_to_the_first_point(params_dir, monkeypatch):
    adapter = Mock()
    monkeypatch.setattr(planning, "PlannerAdapter", lambda _: adapter)
    driver = LockstepController(params_dir, ["test.yaml"], backtrack_tolerance_m=0.0)
    scene, ref = _decision(0)
    ref.plan.poses[0, 0, 0] = -0.001
    with pytest.raises(ValueError, match="only supports forward"):
        driver.control(scene, ref)
    adapter.tick.assert_not_called()
    driver.close()


def test_small_steps_cannot_hide_sustained_reverse_motion(controller):
    driver, adapter = controller
    scene, ref = _decision(0)
    ref.plan.poses[0, :, 0] = -np.arange(1, 51) * 0.001
    with pytest.raises(ValueError, match="only supports forward"):
        driver.control(scene, ref)
    assert not adapter.calls


@pytest.mark.parametrize("reverse_speed", [False, True])
def test_node_rejects_reverse_motion(controller, reverse_speed):
    driver, adapter = controller
    scene, ref = _decision(0)
    if reverse_speed:
        ref.plan.longitudinal_velocity_mps = np.full((1, 50), -0.1)
    else:
        ref.plan.poses[..., 0] *= -1
    with pytest.raises(ValueError, match="only supports forward"):
        driver.control(scene, ref)
    assert not adapter.calls


def test_first_candidate_uses_supplied_speed_to_fill_missing_acceleration(controller):
    driver, adapter = controller
    scene, ref = _decision(0)
    plan = ref.plan
    plan.poses = np.concatenate([plan.poses, -plan.poses])
    plan.longitudinal_velocity_mps = np.stack([np.linspace(0, 1, 50), np.ones(50)])
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points[1:]
    np.testing.assert_allclose(
        [p.longitudinal_velocity_mps for p in points], plan.longitudinal_velocity_mps[0]
    )
    np.testing.assert_allclose([p.acceleration_mps2 for p in points[:-1]], 10 / 49)
    np.testing.assert_array_equal([p.front_wheel_angle_rad for p in points], 0.0)


def test_component_restarts_in_one_process():
    """Run the real plugin in its own rclcpp context, independent of native binding tests."""
    if not os.environ.get("LOCKSTEP_PARAMS_DIR"):
        pytest.skip("Set LOCKSTEP_PARAMS_DIR to exercise the installed Controller plugin")
    subprocess.run([sys.executable, __file__], check=True, timeout=60)


def _run_component():
    files = [
        name + ".param.yaml"
        for name in ("nearest_search", "trajectory_follower_node", "pid", "mpc", "vehicle_info")
    ]
    driver = LockstepController(os.environ["LOCKSTEP_PARAMS_DIR"], files, control_period_s=0.03)
    try:
        outputs = []
        for ms in range(0, 331, 30):
            if ms in (0, 120, 210, 300):
                _, ref = _decision(ms // 100 * 100_000_000, ego_x=ms // 100 * 0.2)
            if ms == 210:
                ref.plan.longitudinal_velocity_mps = np.full((1, 50), 1.75)
                ref.plan.acceleration_mps2 = np.full((1, 50), 0.2)
                ref.plan.front_wheel_angle_rad = np.full((1, 50), 0.01)
            scene, _ = _decision(ms * 1_000_000, wheel_base=driver._wheel_base, ego_x=ms * 0.002)
            outputs.append(driver.control(scene, ref))
            assert outputs[-1].timestamp_ns == ms * 1_000_000
        return outputs
    finally:
        driver.close()


if __name__ == "__main__":
    assert _run_component() == _run_component()
