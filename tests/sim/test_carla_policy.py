"""Exercise the Devkit egodriver policy without starting CARLA."""

from contextlib import contextmanager
from subprocess import TimeoutExpired
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from t4scene import PlanningOutput, SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape, TurnIndicator
from t4scene.protobuf import MapResourceStore, planning_output_pb2
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.t4.stored import SensorRequest
from e2e_devkit.drivers.constant_velocity import constant_velocity_driver
from e2e_devkit.drivers.contract import SessionDriver
from e2e_devkit.sim.carla.backend import ScenarioInfrastructureError, run_case
from e2e_devkit.sim.carla.policy import serving_driver
from tests.fixtures.maps import road


def live_scene(rows=2, *, map_data=None, current=None, shift_ns=0, shift_x=0.0):
    """A CARLA scene moving north in map axes, with a distinct decision clock."""
    return T4Scene(
        SceneMetadata("case-a"),
        7_000_000_000 + shift_ns + np.arange(rows, dtype=np.int64) * 100_000_000,
        rows - 1 if current is None else current,
        ego=EgoSequence.from_planar(
            poses=np.column_stack(
                (
                    np.full(rows, 12.0 + shift_x),
                    8.0 + np.arange(rows) * 0.5,
                    np.full(rows, np.pi / 2),
                )
            ),
            velocities=np.tile([0.0, 5.0], (rows, 1)),
            shape=EgoShape(wheel_base=2.7, base_link_to_rear_axle=0.0),
        ),
        map=map_data,
        global_origin_3d=np.eye(4),
    )


def request(scene, *, map_store=None, path=None, time_now_us=555_000, plan=True, control=True):
    """A policy request with serialized T4Scene and optional OSM resource path."""
    return SimpleNamespace(
        renderer_data=SimpleNamespace(
            HasField=lambda name: name == "decisions",
            decisions=SimpleNamespace(plan=plan, control=control),
            t4_scene=scene.to_proto(map_resources=map_store).SerializeToString(),
        ),
        time_now_us=time_now_us,
        session=SimpleNamespace(uuid="case-session"),
        map=None if path is None else SimpleNamespace(path=path),
    )


def read_plan(payload):
    return PlanningOutput.from_proto(planning_output_pb2.PlanningOutput.FromString(payload))


@pytest.fixture
def policy_server(monkeypatch):
    """Construct the real CDI policy and replace only socket binding."""
    server = pytest.importorskip("carla_driver_interface.server")
    policies = []

    @contextmanager
    def serve(policy, *, host, port):
        assert (host, port) == ("127.0.0.1", 0)
        policies.append(policy)
        yield 45678

    monkeypatch.setattr(server, "serving", serve)
    return policies


def test_constant_velocity_sees_ego_axes_after_history_is_available(policy_server, tmp_path):
    """Northbound velocity yields a forward rig plan, timed relative to the RPC request."""
    driver = constant_velocity_driver(num_poses=2)
    with serving_driver(driver, map_dir=tmp_path) as address:
        assert address == "127.0.0.1:45678"
        policy = policy_server[0]
        first = request(live_scene(rows=1))
        policy.on_session_start(first.session)
        assert not policy.drive(first).planning_output
        second = request(live_scene())
        plan = read_plan(policy.drive(second).planning_output)
        policy.on_session_close(second.session)
    assert plan.timestamp_ns == 7_100_000_000
    np.testing.assert_array_equal(plan.timestamps_ns(), [7_200_000_000, 7_300_000_000])
    np.testing.assert_allclose(plan.poses[0], [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-7)


def test_carla_wire_preserves_the_plan_anchor_and_ego_axes(policy_server, tmp_path):
    """Return an official plan with a different clock and frame from the RPC egomotion."""
    wire = pytest.importorskip("carla_driver_interface.protocol")
    contract = pytest.importorskip("carla_driver_interface.contract")
    geometry = pytest.importorskip("carla_driver_interface.geometry")
    channel_module = pytest.importorskip("carla_driver_interface.inprocess")
    scenario_time_us = 555_000
    session = "wire-case"
    renderer = wire.CarlaRendererData(t4_scene=live_scene().to_proto().SerializeToString())
    driver = constant_velocity_driver(num_poses=2)
    with (
        serving_driver(driver, map_dir=tmp_path),
        channel_module.in_process_channel(policy_server[0]) as channel,
    ):
        stub = wire.EgodriverServiceStub(channel)
        vehicle = wire.CarlaVehicleServiceStub(channel)
        stub.start_session(
            wire.DriveSessionRequest(session_uuid=session),
            metadata=contract.contract_metadata(),
        )
        ego = geometry.Trajectory(
            [scenario_time_us], [geometry.Pose.from_xyz_yaw(12.0, 8.5, 0.0, np.pi / 2)]
        )
        stub.submit_egomotion_observation(
            wire.RolloutEgoTrajectory(session_uuid=session, trajectory=ego.to_proto())
        )
        result = vehicle.drive_carla(
            wire.DriveRequest(
                session_uuid=session,
                time_now_us=scenario_time_us,
                time_query_us=scenario_time_us + 50_000,
                renderer_data=wire.pack_renderer_data(renderer),
            )
        )
        stub.close_session(wire.DriveSessionCloseRequest(session_uuid=session))
    assert not result.control_output
    plan = read_plan(result.planning_output)
    assert plan.timestamp_ns == 7_100_000_000
    assert plan.interval_ns == 100_000_000
    np.testing.assert_allclose(plan.poses[0], [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-7)


@pytest.mark.parametrize("split_schedule", [False, True])
def test_carla_wire_returns_the_plan_control_and_indicator_together(
    policy_server, tmp_path, monkeypatch, split_schedule
):
    """Return a controller's command and the source plan in the same RPC."""
    from t4scene import ControlOutput
    from t4scene.protobuf import control_output_pb2

    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    wire = pytest.importorskip("carla_driver_interface.protocol")
    contract = pytest.importorskip("carla_driver_interface.contract")
    channel_module = pytest.importorskip("carla_driver_interface.inprocess")
    scene = live_scene()
    data = wire.CarlaRendererData(t4_scene=scene.to_proto().SerializeToString())
    if split_schedule:
        data.decisions.plan = True
        data.decisions.control = True
    renderer = wire.pack_renderer_data(data)
    driver = constant_velocity_driver(num_poses=2, controller_factory=pure_pursuit_controller)
    plan_batch = driver.plan_batch

    def plan_with_indicator(scenes, sessions, **kwargs):
        plans = plan_batch(scenes, sessions, **kwargs)
        plans[0].turn_indicator = TurnIndicator.HAZARD
        return plans

    monkeypatch.setattr(driver, "plan_batch", plan_with_indicator)
    session = "controller-case"
    with (
        serving_driver(driver, map_dir=tmp_path),
        channel_module.in_process_channel(policy_server[0]) as channel,
    ):
        policy = wire.EgodriverServiceStub(channel)
        vehicle = wire.CarlaVehicleServiceStub(channel)
        policy.start_session(
            wire.DriveSessionRequest(session_uuid=session), metadata=contract.contract_metadata()
        )
        result = vehicle.drive_carla(
            wire.DriveRequest(session_uuid=session, time_now_us=600_000, renderer_data=renderer)
        )
        policy.close_session(wire.DriveSessionCloseRequest(session_uuid=session))
    plan = read_plan(result.planning_output)
    assert result.turn_indicator == 0  # No independent command overrides the plan.
    assert plan.turn_indicator == TurnIndicator.HAZARD
    output = ControlOutput.from_proto(
        control_output_pb2.ControlOutput.FromString(result.control_output)
    )
    assert output.timestamp_ns == plan.timestamp_ns == int(scene.timestamps_ns[-1])
    assert output.steering_tire_angle_rad == pytest.approx(0, abs=1e-6)
    assert output.velocity_mps == pytest.approx(5)
    assert output.acceleration_mps2 == pytest.approx(0)


def test_carla_controller_cannot_send_a_stale_command(policy_server, tmp_path):
    """A command must have the live Scene's decision time."""
    from t4scene import ControlOutput

    controller = SimpleNamespace(
        name="stale",
        period_ns=None,
        requirements=SceneRequirements(),
        control=lambda scene, reference: ControlOutput(
            timestamp_ns=reference.plan.timestamp_ns - 50_000_000,
            steering_tire_angle_rad=0.2,
            velocity_mps=5.0,
        ),
    )
    driver = constant_velocity_driver(controller_factory=lambda: controller)
    with (
        pytest.raises(RuntimeError, match="control output timestamp"),
        serving_driver(driver, map_dir=tmp_path),
    ):
        req = request(live_scene(), time_now_us=600_000)
        policy = policy_server[0]
        policy.on_session_start(req.session)
        with pytest.raises(ValueError, match="control output timestamp"):
            policy.drive(req)


def test_carla_runs_independent_planning_and_control_deadlines(policy_server, tmp_path):
    """The held plan preserves its anchor and each command uses the live Scene."""
    from t4scene import ControlOutput
    from t4scene.protobuf import control_output_pb2

    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    driver = constant_velocity_driver(num_poses=8, controller_factory=pure_pursuit_controller)
    anchors = []

    def capture(scene):
        anchors.append(int(scene.current_frame.timestamp_ns))

    with serving_driver(driver, map_dir=tmp_path, on_plan=capture):
        policy = policy_server[0]
        for i, ms in enumerate((100, 120, 150, 180, 200, 210, 240, 270, 300)):
            scene = live_scene(shift_ns=ms * 1_000_000, shift_x=0.3 if ms == 120 else 0.0)
            req = request(
                scene, time_now_us=ms * 1_000 + 7, plan=ms % 100 == 0, control=ms % 30 == 0
            )
            if i == 0:
                policy.on_session_start(req.session)
            reply = policy.drive(req)
            assert bool(reply.planning_output) == (ms % 100 == 0)
            assert bool(reply.control_output) == (ms % 30 == 0)
            if reply.planning_output:
                assert read_plan(reply.planning_output).timestamp_ns == scene.timestamps_ns[-1]
                assert anchors[-1] == scene.timestamps_ns[-1]
            assert len(anchors) == ms // 100
            if reply.control_output:
                command = ControlOutput.from_proto(
                    control_output_pb2.ControlOutput.FromString(reply.control_output)
                )
                assert command.timestamp_ns == scene.timestamps_ns[-1]
                assert command.velocity_mps == pytest.approx(5.0)
                if ms == 120:
                    assert command.steering_tire_angle_rad > 0.0
        policy.on_session_close(req.session)


class StatefulProbe(SessionDriver):
    """A Driver that uses only drive_batch, owns a session and looks up original OSM."""

    requirements = SceneRequirements(fields={"ego", "map"})

    def __init__(self, plan_shift_ns=0):
        super().__init__()
        self.sessions = set()
        self.closed = []
        self.plan_shift_ns = plan_shift_ns
        self.osm_resources = []
        self.map_lookups = []

    def bind_map_resources(self, load):
        self.map_lookups.append(load)

    def on_session_start(self, session):
        session_id = session.session_id
        self.sessions.add(session_id)

    def on_session_end(self, session):
        session_id = session.session_id
        self.closed.append(session_id)
        self.sessions.remove(session_id)

    def plan_batch(self, scenes, sessions, *, model_batch=None):
        (scene,) = scenes
        session_id = sessions[0].session_id
        assert session_id in self.sessions
        assert scene.map is not None
        self.osm_resources.append(self.map_lookups[-1](scene.scene_metadata.scene_id))
        np.testing.assert_allclose(scene.ego.poses[-1], [0, 0, 0], atol=1e-10)
        np.testing.assert_allclose(scene.global_origin_3d[:2, 3], [12.0, 8.5])
        np.testing.assert_allclose(scene.map.global_origin_3d, np.eye(4))
        return [
            PlanningOutput(
                int(scene.timestamps_ns[-1]) + self.plan_shift_ns,
                200_000_000,
                np.array([[[1.0, 1.5, 0.4]], [[99.0, 99.0, 0.0]]]),
                turn_indicator=TurnIndicator.LEFT,
            )
        ]


@pytest.fixture
def mapped_request(tmp_path):
    """Build the same SDK OSM resource exchange as a runner map set."""
    map_data, _, _ = road()
    store = MapResourceStore()
    resource = store.export_map(map_data)
    path = tmp_path / "t4_map.pb"
    path.write_bytes(resource.SerializeToString())
    return request(live_scene(map_data=map_data), map_store=store, path=path), resource


def test_carla_policy_uses_shared_osm_and_closes_unreleased_session(
    policy_server, tmp_path, mapped_request
):
    """Pass the exact map to the Driver, preserving its plan candidates and turn indicator."""
    driver = StatefulProbe()
    ctx, osm = mapped_request
    with serving_driver(driver, map_dir=tmp_path):
        policy = policy_server[0]
        policy.on_session_start(ctx.session)
        plan = policy.drive(ctx)
        ctx.map.path.unlink()
        policy.drive(ctx)  # Subsequent ticks use the already registered resource.
    policy.on_session_close(ctx.session)
    assert driver.osm_resources == [osm, osm]
    assert driver.map_lookups[-1]("case-a") is None
    assert driver.closed == [ctx.session.uuid]
    source_plan = read_plan(plan.planning_output)
    np.testing.assert_array_equal(source_plan.timestamps_ns(), [7_300_000_000])
    np.testing.assert_array_equal(source_plan.poses, [[[1.0, 1.5, 0.4]], [[99.0, 99.0, 0.0]]])
    assert source_plan.turn_indicator == TurnIndicator.LEFT
    assert plan.turn_indicator.name == "NO_COMMAND"


def test_stale_plan_is_a_policy_failure_even_when_runner_continues(
    policy_server, tmp_path, mapped_request
):
    """An old plan cannot be relabeled as current to drive the rig."""
    driver = StatefulProbe(plan_shift_ns=-100_000_000)
    ctx, _ = mapped_request
    with pytest.raises(RuntimeError, match="fresh plan"), serving_driver(driver, map_dir=tmp_path):
        policy = policy_server[0]
        policy.on_session_start(ctx.session)
        with pytest.raises(ValueError, match="fresh plan"):
            policy.drive(ctx)
    assert driver.closed == [ctx.session.uuid]


@pytest.mark.parametrize(
    "failure",
    [TimeoutExpired("acs", 3), KeyboardInterrupt(), ScenarioInfrastructureError("server stopped")],
)
def test_runner_failure_survives_a_concurrent_policy_error(policy_server, tmp_path, failure):
    """Preserve the runner's exception and close its session even if a tick also failed."""
    driver = StatefulProbe()
    ctx = request(live_scene())
    ctx.renderer_data = None
    with pytest.raises(type(failure)) as caught, serving_driver(driver, map_dir=tmp_path):
        policy = policy_server[0]
        policy.on_session_start(ctx.session)
        with pytest.raises(ValueError, match="no T4Scene"):
            policy.drive(ctx)
        raise failure
    assert caught.value is failure
    assert driver.closed == [ctx.session.uuid]


def test_carla_case_requires_a_model_plan(policy_server, tmp_path):
    """World/runner completion alone is not a completed model rollout."""
    driver = constant_velocity_driver()
    with (
        pytest.raises(RuntimeError, match="returned no plan"),
        serving_driver(driver, map_dir=tmp_path),
    ):
        policy = policy_server[0]
        ctx = request(live_scene(rows=1))
        policy.on_session_start(ctx.session)
        assert not policy.drive(ctx).planning_output


@pytest.mark.parametrize(
    ("requirements", "sensors", "message"),
    [
        (SceneRequirements(), SensorRequest(lidar=(0,)), "camera or LiDAR"),
        (SceneRequirements(fields={"cameras"}), SensorRequest(), "camera or LiDAR"),
        (SceneRequirements(fields={"model_data"}), SensorRequest(), "live observations"),
        (SceneRequirements(future_frames=1), SensorRequest(), "live observations"),
    ],
)
def test_reject_unavailable_inputs_before_starting_server(tmp_path, requirements, sensors, message):
    """An offline or sensor Driver must not silently run with simulated substitutes."""
    driver = SimpleNamespace(requirements=requirements, sensors=sensors, controller_info=None)
    with pytest.raises(ValueError, match=message), serving_driver(driver, map_dir=tmp_path):
        pytest.fail("the server should not start")


def test_retried_rollout_discards_previous_plan_and_controller_state(policy_server, tmp_path):
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    controllers = []

    def factory():
        controller = pure_pursuit_controller()
        controllers.append(controller)
        return controller

    with serving_driver(constant_velocity_driver(controller_factory=factory), map_dir=tmp_path):
        policy = policy_server[0]
        first = request(live_scene(shift_ns=100_000_000))
        policy.on_session_start(first.session)
        assert policy.drive(first).control_output
        policy.on_session_close(first.session)
        retry = request(live_scene(), plan=False)
        policy.on_session_start(retry.session)
        assert not policy.drive(retry).control_output
        assert policy.drive(request(live_scene())).control_output
        assert len(controllers) == 2 and controllers[0] is not controllers[1]


@pytest.mark.parametrize(
    "failed_tick, message", [(True, "no T4Scene"), (False, "expected one ACS result")]
)
def test_runner_exits_without_a_verdict(tmp_path, monkeypatch, failed_tick, message):
    """A failed tick explains a missing verdict, while a healthy policy leaves it unexplained."""
    server = pytest.importorskip("carla_driver_interface.server")

    @contextmanager
    def serve(policy, *, host, port):
        """Simulate the last request before the scenario aborts."""
        ctx = request(live_scene())
        policy.on_session_start(ctx.session)
        if failed_tick:
            ctx.renderer_data = None
            with pytest.raises(ValueError, match="no T4Scene"):
                policy.drive(ctx)
        else:
            assert policy.drive(ctx).planning_output
        yield 45678

    monkeypatch.setattr(server, "serving", serve)
    with pytest.raises(RuntimeError, match=message):
        run_case(
            ["sh", "-c", "exit 1"], [], constant_velocity_driver(), tmp_path / "case", timeout_s=1
        )


def test_runner_startup_failure_is_not_masked_by_missing_output(policy_server, tmp_path):
    """Retain the runner diagnostic when the policy was never called."""
    with pytest.raises(RuntimeError, match="scenario exited with code 127"):
        run_case(
            ["sh", "-c", "exit 127"],
            ["scenario=test"],
            constant_velocity_driver(),
            tmp_path / "case",
            timeout_s=1,
        )


def test_policy_retry_uses_only_the_latest_attempt(policy_server, tmp_path):
    """A successful retry supersedes an exception from the previous rollout."""
    with serving_driver(constant_velocity_driver(), map_dir=tmp_path):
        policy = policy_server[0]
        first = request(live_scene())
        first.renderer_data = None
        policy.on_session_start(first.session)
        with pytest.raises(ValueError, match="no T4Scene"):
            policy.drive(first)
        policy.on_session_close(first.session)
        retry = request(live_scene())
        policy.on_session_start(retry.session)
        assert policy.drive(retry).planning_output


def test_failed_retry_cannot_borrow_a_previous_plan(policy_server, tmp_path):
    """The final attempt must actually produce a plan."""
    observations = []
    with (
        pytest.raises(RuntimeError, match="returned no plan"),
        serving_driver(
            constant_velocity_driver(),
            map_dir=tmp_path,
            on_attempt_start=observations.clear,
            on_plan=observations.append,
        ),
    ):
        policy = policy_server[0]
        first = request(live_scene())
        policy.on_session_start(first.session)
        assert policy.drive(first).planning_output
        assert len(observations) == 1
        policy.on_session_close(first.session)
        retry = request(live_scene(rows=1))
        policy.on_session_start(retry.session)
        assert not policy.drive(retry).planning_output
    assert not observations


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_pure_pursuit_uses_the_snapshot_after_the_planner_reuses_its_buffer(device):
    """The reference advances 0.3 m per 100 ms while the live ego moves at 5 m/s."""
    from e2e_devkit.drivers.controllers.contract import ControlReference
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    scene = live_scene()
    poses = torch.tensor([[[0.3, 0.0, 0.0], [0.6, 0.0, 0.0]]], device=device, requires_grad=True)
    plan = PlanningOutput(int(scene.timestamps_ns[-1]), 100_000_000, poses)
    reference = ControlReference.from_scene(scene, plan)
    with torch.no_grad():
        poses.zero_()
    command = pure_pursuit_controller(speed_gain=1.5, device=device).control(scene, reference)
    assert command.acceleration_mps2 == pytest.approx(-3.0)


@pytest.mark.parametrize("plan, control", [(True, False), (False, True)])
def test_custom_driver_cannot_omit_a_due_decision(policy_server, tmp_path, plan, control):
    from e2e_devkit.drivers.contract import DriverOutput
    from e2e_devkit.drivers.controllers.pure_pursuit import pure_pursuit_controller

    driver = constant_velocity_driver(controller_factory=pure_pursuit_controller)
    with (
        pytest.raises(RuntimeError, match="requested tick"),
        serving_driver(driver, map_dir=tmp_path),
    ):
        policy = policy_server[0]
        first = request(live_scene())
        policy.on_session_start(first.session)
        assert policy.drive(first).control_output
        driver.drive_batch = lambda *args, **kwargs: [DriverOutput()]
        with pytest.raises(ValueError, match="requested tick"):
            policy.drive(request(live_scene(shift_ns=100_000_000), plan=plan, control=control))
