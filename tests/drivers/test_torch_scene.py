"""Public model boundaries preserve tensor gradients without changing NumPy records."""

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.array_ops import detach, to_numpy, to_torch
from t4scene.data.ego import EgoSequence

from e2e_devkit.data.plans import resample_plan
from tests.fixtures.plans import anchored, ego_plan, plan_of

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _ego_pose_matrices(poses):
    # These synthetic records explicitly assume a known zero height.
    result = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(len(poses), 1, 1)
    result[:, :2, 3] = poses[:, :2]
    c, sn = torch.cos(poses[:, 2]), torch.sin(poses[:, 2])
    result[:, 0, 0], result[:, 1, 1] = c, c
    result[:, 1, 0], result[:, 0, 1] = sn, -sn
    return result


@pytest.mark.parametrize("device", DEVICES)
def test_scene_window_plan_execution_graph(device):
    speed = torch.tensor(2.0, dtype=torch.float64, device=device, requires_grad=True)
    times = torch.arange(5, device=device, dtype=torch.float64)
    positions = torch.stack((speed * times, times * 0, times * 0), dim=1)
    scene = T4Scene(
        SceneMetadata("tensor"),
        torch.arange(5, device=device) * 100_000_000,
        3,
        ego=EgoSequence(poses_3d=_ego_pose_matrices(positions)),
    )
    scene.validate()
    window = scene.slice_time(1, 5)
    assert window.ego.poses.device.type == device
    output = ego_plan(plan_of(window.ego.poses[:3]))
    sampled = resample_plan(output, 6, 50_000_000)
    sampled.poses[0, :, 0].sum().backward()
    assert speed.grad is not None and speed.grad > 0
    assert sampled.poses.dtype == torch.float64
    torch.testing.assert_close(scene.ego.poses, positions)
    with pytest.raises(ValueError, match="detach=True"):
        to_numpy(scene)
    snapshot = to_numpy(scene, detach=True)
    snapshot.ego.poses_3d[0, 0, 3] = 100
    assert positions[0, 0] == 0
    assert not detach(scene).ego.poses.requires_grad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("session_id", [None, "rollout"])
def test_driver_composition_preserves_observation_and_planner_gradients(device, session_id):
    from t4scene.requirements import SceneRequirements

    from e2e_devkit.data.window_id import plan_key
    from e2e_devkit.drivers.contract import ModelDriver, PlannerDataAdapter
    from e2e_devkit.drivers.contract import Planner as BasePlanner

    speed = torch.tensor(2.0, dtype=torch.float64, device=device, requires_grad=True)
    gain = torch.tensor(3.0, dtype=torch.float64, device=device, requires_grad=True)
    times = torch.arange(4, dtype=torch.float64, device=device)
    poses = torch.stack((speed * times, times * 0, times * 0), dim=1)
    scene = T4Scene(
        SceneMetadata("driver"),
        torch.arange(4, device=device) * 100_000_000,
        2,
        ego=EgoSequence(poses_3d=_ego_pose_matrices(poses)),
    )

    class Adapter(PlannerDataAdapter):
        @property
        def requirements(self):
            return SceneRequirements()

        def _build_input(self, observed):
            assert len(observed.timestamps_ns) == 3
            return {"pose": observed.ego.poses[-1], "key": plan_key(observed)}

        def collate_inputs(self, inputs):
            return {
                "poses": torch.stack([item["pose"] for item in inputs]),
                "keys": [item["key"] for item in inputs],
            }

        def convert_output(self, raw, batch):
            return [
                anchored(plan_of(plan), key[1])
                for plan, key in zip(raw, batch["keys"], strict=True)
            ]

    class Planner(BasePlanner):
        def plan_batch(self, batch):
            steps = times.new_tensor([1, 2])
            return batch["poses"][:, None, :] * steps[None, :, None] * gain

    driver = ModelDriver(Planner(), Adapter())
    if session_id:
        driver.start_session(session_id)
    output = driver.drive(scene, session_id).planning
    assert output.timestamp_ns == 200_000_000
    trajectory = output.poses[0]
    assert trajectory.dtype == poses.dtype
    assert trajectory.device == poses.device
    torch.testing.assert_close(trajectory[:, 0], times.new_tensor([12, 24]))
    trajectory[:, 0].sum().backward()
    torch.testing.assert_close(speed.grad, times.new_tensor(18))
    torch.testing.assert_close(gain.grad, times.new_tensor(12))
    torch.testing.assert_close(scene.ego.poses, poses)
    assert len(scene.timestamps_ns) == 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_control_tracks_a_frozen_reference_from_a_tensor_scene(device):
    """A CPU controller can follow a differentiable plan without keeping its graph."""
    from t4scene.data.ego import EgoShape

    from e2e_devkit.drivers.contract import DecisionRequest, SessionDriver
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    class StraightDriver(SessionDriver):
        def plan_batch(self, scenes, sessions, *, model_batch=None):
            """Advance by the measured displacement over the last interval."""
            return [ego_plan(scene.ego.poses.diff(dim=0), scene) for scene in scenes]

    poses = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]], device=device, requires_grad=True)
    scene = T4Scene(
        SceneMetadata("driver"),
        torch.tensor([0, 100_000_000], device=device),
        1,
        ego=EgoSequence(
            poses_3d=_ego_pose_matrices(poses),
            velocities_3d=torch.tensor([[7.0, 0, 0]] * 2, device=device, requires_grad=True),
            shape=EgoShape(wheel_base=2.7, base_link_to_rear_axle=0.0),
        ),
        global_origin_3d=np.eye(4),
    )
    driver = StraightDriver(controller_factory=pure_pursuit_controller)
    session = driver.start_session("rollout")
    result = driver.drive(scene, "rollout", request=DecisionRequest(control=True))
    assert result.control.timestamp_ns == 100_000_000
    assert scene.timestamps_ns.device.type == device
    assert result.control.acceleration_mps2 == pytest.approx(3.0)
    assert not session.reference.world_from_ego.requires_grad
    assert session.reference.world_from_ego.device.type == "cpu"
    result.planning.poses.sum().backward()
    assert poses.grad is not None
    driver.close()


@pytest.mark.parametrize("extrapolate", [False, True])
def test_resampling_matches_numpy_across_heading_wrap(extrapolate):
    values = np.array([[1.0, 0.0, 3.0], [2.0, 1.0, -3.0], [3.0, 1.0, -2.8]], np.float32)
    count = 8 if extrapolate else 6
    expected = resample_plan(plan_of(values), count, 50_000_000, extrapolate=extrapolate)
    actual = resample_plan(
        plan_of(torch.tensor(values, requires_grad=True)),
        count,
        50_000_000,
        extrapolate=extrapolate,
    )
    np.testing.assert_allclose(actual.poses.detach().numpy(), expected.poses, atol=1e-6)
    actual.poses.sum().backward()


def test_resampling_a_half_turn_keeps_its_sign():
    """A float32 pose at yaw +pi one interval ahead is reached through +pi/2.

    That is how ``numpy.unwrap`` keeps a +pi step.
    """
    trajectory = plan_of(torch.tensor([[0.0, 0.0, np.pi]], dtype=torch.float32), 1.0)
    midpoint = resample_plan(trajectory, 2, 500_000_000).poses[0, 0, 2]
    assert midpoint.item() == pytest.approx(np.pi / 2)


@pytest.mark.parametrize("device", DEVICES)
def test_bev_rendering_snapshots_tensor_scene_and_plan(device):
    from t4scene.data.ego import EgoShape

    from e2e_devkit.viz.render.views import bev_image

    poses = torch.zeros((3, 3), device=device, requires_grad=True)
    scene = T4Scene(
        SceneMetadata("render"),
        torch.arange(3, device=device) * 100_000_000,
        1,
        ego=EgoSequence(
            poses_3d=_ego_pose_matrices(poses), shape=EgoShape(4.0, 2.0, 2.5, 3.0, 0.0)
        ),
    )
    plan = plan_of(poses)
    bev_image(scene, {"prediction": plan})
    torch.testing.assert_close(scene.ego.poses, poses)
    plan.poses.sum().backward()
    torch.testing.assert_close(poses.grad, torch.ones_like(poses))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("requires_grad", [False, True])
def test_dataset_writer_snapshots_tensor_map_registration(tmp_path, device, requires_grad):
    from dataclasses import replace

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter
    from tests.fixtures.maps import scene_with_native_map

    recorded = scene_with_native_map()
    recorded = replace(recorded, map=replace(recorded.map, global_origin=np.zeros(3)))
    scene = to_torch(replace(recorded, scene_metadata=SceneMetadata("first")), device=device)
    origin, transform = scene.map.global_origin, scene.map.global_origin_3d
    origin.requires_grad_(requires_grad)
    transform.requires_grad_(requires_grad)
    from t4scene.protobuf import MapResourceStore

    resources = MapResourceStore()
    resources.export_map(scene.map)
    reference = resources.reference(scene.map)
    np.testing.assert_array_equal(resources.resolve(reference).global_origin, [0, 0, 0])
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene)
    writer.write(replace(scene, scene_metadata=SceneMetadata("second")))
    writer.finish()
    assert len(writer.map_paths) == 1
    restored = SceneSource(tmp_path)
    for index in range(2):
        loaded = restored.get_scene(index)
        np.testing.assert_array_equal(loaded.map.global_origin, [0, 0, 0])
        np.testing.assert_array_equal(loaded.map.global_origin_3d, np.eye(4))
        np.testing.assert_array_equal(
            loaded.traffic_lights.values.group_ids, recorded.traffic_lights.values.group_ids
        )
    assert scene.map.global_origin is origin and scene.map.global_origin_3d is transform
    assert origin.device.type == device and origin.requires_grad == requires_grad
    if requires_grad:
        (origin.sum() + transform.sum()).backward()
        torch.testing.assert_close(origin.grad, torch.ones_like(origin))
        torch.testing.assert_close(transform.grad, torch.ones_like(transform))
    with torch.no_grad():
        origin[0] = 42
    assert restored.get_scene(0).map.global_origin[0] == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prediction_count", [1, 2])
@pytest.mark.parametrize("tensor_scene", [False, True])
def test_front_frame_snapshots_all_inputs(device, prediction_count, tensor_scene):
    from e2e_devkit.viz.render.views import front_frame
    from tests.fixtures.scene import video_scene

    scene = video_scene(with_lidar=True)
    if tensor_scene:
        scene.ego.poses_3d = np.ma.filled(scene.ego.poses_3d, 0)
        scene = to_torch(scene, device=device)
        scene.ego.poses_3d.requires_grad_()
    leaves = [
        torch.stack(
            (
                torch.linspace(0.5, 20.0, 40, device=device),
                torch.full((40,), float(i), device=device),
                torch.zeros(40, device=device),
            ),
            dim=1,
        ).requires_grad_()
        for i in range(prediction_count)
    ]
    plans = {str(i): plan_of(points) for i, points in enumerate(leaves)}
    expected = front_frame(
        to_numpy(scene, detach=True),
        to_numpy(plans, detach=True),
        "CAM_FRONT_WIDE",
        height=128,
        view_half_m=40.0,
    )
    before = [points.detach().clone() for points in leaves]
    actual = front_frame(scene, plans, "CAM_FRONT_WIDE", height=128, view_half_m=40.0)
    for points, original in zip(leaves, before, strict=True):
        torch.testing.assert_close(points, original)
    np.testing.assert_array_equal(actual, expected)
    for points in leaves:
        points.sum().backward()
        torch.testing.assert_close(points.grad, torch.ones_like(points))
    if tensor_scene:
        scene.ego.poses_3d.sum().backward()
        torch.testing.assert_close(scene.ego.poses_3d.grad, torch.ones_like(scene.ego.poses_3d))


def test_writer_avoids_snapshot_copies_of_existing_cpu_sensor_buffers(tmp_path):
    from t4scene.data.lidar import Lidar

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    class TrackedBuffer(np.ndarray):
        copies = 0

        def copy(self, *args, **kwargs):
            TrackedBuffer.copies += 1
            return super().copy(*args, **kwargs)

    buffer = np.ones((1000, 5), np.float32).view(TrackedBuffer)
    cloud = Lidar()
    cloud.lidar_pc = buffer
    scene = T4Scene(
        SceneMetadata("mixed"),
        np.array([123]),
        0,
        lidar=[cloud],
        ego=EgoSequence(poses_3d=_ego_pose_matrices(torch.zeros((1, 3), requires_grad=True))),
    )
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene)
    writer.finish()
    assert TrackedBuffer.copies == 0
    assert scene.current_frame.lidar.lidar_pc is buffer
    loaded = SceneSource(tmp_path).get_scene(0)
    buffer[:] = 2
    np.testing.assert_array_equal(loaded.current_frame.lidar.lidar_pc, np.ones((1000, 5)))


@pytest.mark.parametrize("renderer", ["video", "bev"])
@pytest.mark.parametrize("device", DEVICES)
def test_single_frame_rendering_does_not_export_history_sensors(renderer, device):
    from e2e_devkit.viz.render.views import bev_image, front_frame

    def render(scene):
        if renderer == "video":
            return front_frame(scene, {}, "CAM_FRONT_WIDE", height=128, view_half_m=40.0)
        return bev_image(scene, lidar=True)

    class HistorySensor(torch.Tensor):
        def cpu(self, *args, **kwargs):
            raise AssertionError("unused history sensor must not be transferred")

    from tests.fixtures.scene import video_scene

    scene = video_scene(with_lidar=True)
    expected = render(scene)
    history_camera = scene.cameras[0].cameras["CAM_FRONT_WIDE"]
    history_image = torch.as_tensor(history_camera.image, device=device).as_subclass(HistorySensor)
    history_cloud = torch.as_tensor(scene.lidar[0].lidar_pc, device=device).as_subclass(
        HistorySensor
    )
    history_camera.image = history_image
    scene.lidar[0].lidar_pc = history_cloud
    np.testing.assert_array_equal(render(scene), expected)
    assert history_camera.image is history_image
    assert scene.lidar[0].lidar_pc is history_cloud


@pytest.mark.parametrize("device", DEVICES)
def test_resampled_motion_tracks_every_candidate_and_preserves_gradients(device):
    """Motion starts at the first sample and holds at the ends, even on a finer grid."""
    from t4scene import PlanningOutput

    speed = torch.tensor([[2.0, 4.0], [-1.0, -2.0]], device=device, requires_grad=True)
    plan = PlanningOutput(
        42,
        100_000_000,
        torch.zeros(2, 2, 3, device=device),
        longitudinal_velocity_mps=speed,
        front_wheel_angle_rad=speed * 0.1,
    )
    sampled = resample_plan(plan, 5, 50_000_000, extrapolate=True)
    expected = speed.new_tensor([[2.0, 2.0, 3.0, 4.0, 4.0], [-1.0, -1.0, -1.5, -2.0, -2.0]])
    torch.testing.assert_close(sampled.longitudinal_velocity_mps, expected)
    torch.testing.assert_close(sampled.front_wheel_angle_rad, expected * 0.1)
    assert sampled.acceleration_mps2 is None
    sampled.longitudinal_velocity_mps.sum().backward()
    torch.testing.assert_close(speed.grad, torch.full_like(speed, 2.5))
