"""The `autoware_control` executor and the plans it takes, against a fake `autoware_control` module: the real binding is built outside this repository, so these tests pin the devkit's side of its interface (`docs/driver.md`)."""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest
import torch
import yaml

from e2e_devkit.common.extras import MissingExtra
from e2e_devkit.common.parallel import usable_cpus
from e2e_devkit.common.timestamps import NS_PER_S
from e2e_devkit.sim.batched.executors import (
    AUTOWARE_CONTROL_INTERFACE_VERSION,
    AutowareControlExecutor,
    ExecutorSpec,
    control_trajectory,
    executor_build,
)
from e2e_devkit.sim.batched.plans import PLAN_WIDTH, published_plans
from e2e_devkit.sim.batched.simulator import BatchedReplaySimulator, SimulatorConfig
from e2e_devkit.sim.batched.storage import FrameStore
from tests.fixtures.closed_loop import (
    SLOT_GROUPS,
    sim_episodes,
    sim_forward_plans,
    sim_frames,
    sim_route,
)

DT = 0.1
WHEEL_BASE = 2.8
LATENCY_S = 0.05
STEERING, YAW_RATE = 0.03, 0.07
CONTROLLERS, PLANTS = ["a.param.yaml", "vehicle_info.param.yaml"], ["b.param.yaml"]


class FakeFleet:
    """A binding that moves every row 1 m along +x per `advance` and reports a fixed steering angle and yaw rate, recording its calls."""

    instances: list[FakeFleet] = []
    advance_seconds = 0.0
    finished = threading.Event()

    def __init__(self, controller_files, plant_files, n, workers):
        self.args = (controller_files, plant_files, n, workers)
        self.calls: list[tuple] = []
        self.state = np.zeros((n, 7))
        FakeFleet.instances.append(self)

    def reset(self, rows, state, time_ns):
        self.calls.append(("reset", rows.copy(), state.copy(), time_ns))
        self.state[rows, :6] = state

    def receive(self, rows, trajectories, stamps, arrival):
        self.calls.append(
            ("receive", rows.copy(), trajectories.copy(), stamps.copy(), arrival.copy())
        )

    def advance(self, rows, time_ns):
        self.calls.append(("advance", rows.copy(), time_ns))
        time.sleep(self.advance_seconds)
        self.state[rows, 0] += 1.0
        self.state[rows, 4], self.state[rows, 6] = STEERING, YAW_RATE
        self.finished.set()
        return self.state[rows].copy(), None


@pytest.fixture
def binding(monkeypatch):
    """A fake `autoware_control` module in `sys.modules`."""
    FakeFleet.instances, FakeFleet.advance_seconds = [], 0.0
    FakeFleet.finished = threading.Event()
    module = types.ModuleType("autoware_control")
    module.Fleet, module.universe_commit = FakeFleet, "abc123"
    module.pilot_auto_control_commit = "def456"
    module.interface_version = AUTOWARE_CONTROL_INTERFACE_VERSION
    monkeypatch.setitem(sys.modules, "autoware_control", module)
    return module


@pytest.fixture
def params_dir(tmp_path):
    (tmp_path / "vehicle_info.param.yaml").write_text(
        yaml.safe_dump({"/**": {"ros__parameters": {"wheel_base": WHEEL_BASE}}})
    )
    return str(tmp_path)


def _vehicle(*wheel_bases: float) -> torch.Tensor:
    return torch.tensor([[3.8, 4.8, 1.9, base, 0.0] for base in wheel_bases], dtype=torch.float64)


def _params(params_dir: str, **extra) -> dict:
    return {
        "params_dir": params_dir,
        "controller_files": CONTROLLERS,
        "plant_files": PLANTS,
        "planner_latency_s": LATENCY_S,
        **extra,
    }


def _executor(params_dir: str, rows: int = 2) -> AutowareControlExecutor:
    return ExecutorSpec("autoware_control", _params(params_dir))(_vehicle(*[WHEEL_BASE] * rows))


def _tick(executor, plan_step, active, speed=(5.0, 4.0), steering=(0.01, 0.02), at=None):
    """Execute one tick of two egos at the origin with 3-step plans, histories of `speed` and `steering`."""
    rows = len(plan_step)
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * rows, dtype=torch.float64) if at is None else at
    plan = pose[:, None].repeat(1, 3, 1)
    motion = torch.arange(rows * 3 * 3, dtype=torch.float64).reshape(rows, 3, 3)
    history_speed = torch.tensor([[s - 0.5, s] for s in speed], dtype=torch.float64)
    history_steering = torch.tensor([[0.0, s] for s in steering], dtype=torch.float64)
    return executor.execute(
        pose,
        torch.tensor(speed, dtype=torch.float64),
        plan,
        motion,
        torch.tensor(plan_step),
        pose[:, None].repeat(1, 2, 1),
        history_speed,
        history_steering,
        torch.tensor(active),
        DT,
    )


def test_published_plans_on_a_straight_plan_have_speed_and_no_acceleration_or_wheel_angle():
    plans = torch.zeros(1, 6, 4, dtype=torch.float64)
    plans[..., 0] = torch.arange(1, 7) * 0.5
    plans[..., 2] = 1.0
    published = published_plans(plans, DT)
    assert published.shape == (1, 6, PLAN_WIDTH)
    assert torch.equal(published[..., :4], plans)
    torch.testing.assert_close(published[0, :, 4], torch.full((6,), 5.0, dtype=torch.float64))
    assert torch.count_nonzero(published[..., 5]) == 0
    assert torch.count_nonzero(published[..., 6]) == 0


def test_published_plans_accelerate_by_forward_difference_and_end_with_zero_acceleration():
    plans = torch.zeros(1, 3, 4, dtype=torch.float64)
    plans[0, :, 0] = torch.tensor([0.1, 0.3, 0.6])  # steps of 0.1, 0.2, 0.3 m: 1, 2, 3 m/s
    plans[..., 2] = 1.0
    published = published_plans(plans, DT)
    torch.testing.assert_close(
        published[0, :, 4], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        published[0, :, 5], torch.tensor([10.0, 10.0, 0.0], dtype=torch.float64)
    )


def test_control_trajectory_orders_the_columns_and_times_the_points_from_dt():
    plan = torch.tensor([[[1.0, 2.0, 0.0, 1.0], [3.0, 4.0, 0.0, 1.0]]], dtype=torch.float64)
    motion = torch.tensor([[[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]]], dtype=torch.float64)
    trajectory = control_trajectory(plan, motion, DT)
    assert trajectory.shape == (1, 2, 7)
    expected = [
        [1.0, 2.0, np.pi / 2, 5.0, 6.0, 7.0, DT],
        [3.0, 4.0, np.pi / 2, 8.0, 9.0, 10.0, 2 * DT],
    ]
    np.testing.assert_allclose(trajectory[0].numpy(), expected)


def test_the_executor_builds_the_fleet_from_its_params_and_the_usable_cpus(binding, params_dir):
    _executor(params_dir, rows=3)
    (fleet,) = FakeFleet.instances
    controllers, plants, rows, workers = fleet.args
    assert [name.rsplit("/", 1)[1] for name in controllers] == CONTROLLERS
    assert [name.rsplit("/", 1)[1] for name in plants] == PLANTS
    assert (rows, workers) == (3, usable_cpus())


def test_the_controllers_step_on_the_threads_the_params_name(binding, params_dir):
    threads = usable_cpus() + 3
    ExecutorSpec("autoware_control", _params(params_dir, threads=threads))(_vehicle(WHEEL_BASE))
    assert FakeFleet.instances[0].args[-1] == threads
    for wrong in (0, 1.5):
        with pytest.raises(ValueError, match="threads must be"):
            ExecutorSpec("autoware_control", _params(params_dir, threads=wrong))(
                _vehicle(WHEEL_BASE)
            )


def test_the_executor_refuses_wheel_bases_off_the_vehicle_models(binding, params_dir):
    with pytest.raises(ValueError, match="wheel base of 2.8"):
        _executor_with(params_dir, _vehicle(WHEEL_BASE, WHEEL_BASE + 0.06))
    executor = _executor_with(params_dir, _vehicle(WHEEL_BASE, WHEEL_BASE + 0.04))
    rows = torch.tensor([True, False])
    with pytest.raises(ValueError, match="wheel base of 2.8"):
        executor.restart(rows, _vehicle(WHEEL_BASE + 0.06))
    executor.restart(rows, _vehicle(WHEEL_BASE))


def _executor_with(params_dir: str, vehicle: torch.Tensor) -> AutowareControlExecutor:
    return ExecutorSpec("autoware_control", _params(params_dir))(vehicle)


@pytest.mark.parametrize("latency", [float("nan"), float("inf"), -0.01, 1e10])
def test_a_latency_that_is_not_a_finite_nonnegative_time_is_refused(binding, params_dir, latency):
    """Not a finite non-negative time, or more seconds than int64 nanoseconds hold (a value
    pasted in nanoseconds, say): refused before it becomes an arrival time."""
    with pytest.raises(ValueError, match="planner_latency_s|int64 nanoseconds"):
        ExecutorSpec("autoware_control", _params(params_dir, planner_latency_s=latency))(
            _vehicle(WHEEL_BASE)
        )


def test_a_new_plan_is_stamped_now_and_arrives_after_the_latency(binding, params_dir):
    executor = _executor(params_dir)
    moved = _tick(executor, [0, 0], [True, True]).pose
    (fleet,) = FakeFleet.instances
    reset, receive, advance = fleet.calls
    assert reset[0] == "reset" and reset[1].tolist() == [0, 1] and reset[3] == 0
    # [x, y, yaw, speed, steering, acceleration] from the last pose and the histories
    np.testing.assert_allclose(reset[2][0], [0.0, 0.0, 0.0, 5.0, 0.01, 0.5 / DT])
    assert receive[0] == "receive" and receive[1].tolist() == [0, 1]
    assert receive[2].shape == (2, 3, 7)
    assert receive[3].tolist() == [0, 0]
    assert receive[4].tolist() == [round(LATENCY_S * NS_PER_S)] * 2
    assert advance == ("advance", advance[1], round(DT * NS_PER_S))
    # a later tick on the same plan sends nothing and restarts nothing, and the clock moves on
    moved = _tick(executor, [1, 1], [True, True], at=moved).pose
    assert [call[0] for call in fleet.calls[3:]] == ["advance"]
    assert fleet.calls[3][2] == 2 * round(DT * NS_PER_S)
    # a replan of one row is stamped at the new time
    _tick(executor, [0, 2], [True, True], at=moved)
    receive = fleet.calls[-2]
    assert receive[1].tolist() == [0] and receive[3].tolist() == [2 * round(DT * NS_PER_S)]


def test_the_executor_reports_the_binding_steering_and_yaw_rate_and_holds_inactive_rows(
    binding, params_dir
):
    executor = _executor(params_dir)
    executed = _tick(executor, [0, 0], [True, False])
    (fleet,) = FakeFleet.instances
    assert fleet.calls[0][1].tolist() == [0]  # only the active row restarts
    assert fleet.calls[-1][1].tolist() == [0]  # and advances
    assert executed.pose[0, 0].item() == 1.0 and executed.pose[1, 0].item() == 0.0
    assert executed.steering.tolist() == [STEERING, 0.0]
    assert executed.yaw_rate.tolist() == [YAW_RATE, 0.0]
    assert executed.speed[1].item() == 4.0


def test_a_binding_returning_another_shape_is_refused_with_its_interface(
    binding, params_dir, monkeypatch
):
    monkeypatch.setattr(
        FakeFleet, "advance", lambda self, rows, time_ns: (np.zeros((len(rows), 6)), None)
    )
    with pytest.raises(ValueError, match=r"shape \(2, 6\).*\(2, 7\)"):
        _tick(_executor(params_dir), [0, 0], [True, True])


def test_a_binding_with_another_or_no_interface_version_is_refused(binding, params_dir):
    _executor(params_dir)  # the fixture's binding reports the current version
    binding.interface_version = AUTOWARE_CONTROL_INTERFACE_VERSION + 1
    with pytest.raises(ValueError, match="interface version"):
        _executor(params_dir)
    del binding.interface_version
    with pytest.raises(ValueError, match="interface version None"):
        _executor(params_dir)


def test_executor_build_is_empty_for_the_others_and_the_commits_for_the_binding(binding):
    assert executor_build("placed") == {}
    assert executor_build("pure_pursuit") == {}
    assert executor_build("autoware_control") == {
        "pilot_auto_control": "def456",
        "autoware_universe": "abc123",
    }


def test_a_missing_binding_stops_before_anything_is_read(monkeypatch, params_dir):
    monkeypatch.setitem(sys.modules, "autoware_control", None)  # an import of it fails
    with pytest.raises(MissingExtra, match="autoware_control is not installed"):
        executor_build("autoware_control")
    with pytest.raises(MissingExtra):
        _executor(params_dir)


def _simulator(executor) -> BatchedReplaySimulator:
    route = sim_route(40, 0)
    frames = {key: torch.as_tensor(value)[None] for key, value in sim_frames(route).items()}
    store = FrameStore(frames, slot_groups=SLOT_GROUPS)
    return BatchedReplaySimulator(
        sim_episodes(store, route, 40, max_steps=30), executor, SimulatorConfig()
    )


def _roll(sim: BatchedReplaySimulator, ticks: int = 6):
    step = sim.reset()
    out = []
    for _ in range(ticks):
        rows = torch.nonzero(step.replan).flatten()
        step = sim.step(sim_forward_plans(rows) if len(rows) else None, None)
        out.append(
            (
                sim.pose.clone(),
                sim.speed.clone(),
                sim.history_steering[:, -1].clone(),
                sim.history_yaw_rate[:, -1].clone(),
            )
        )
    return out


def test_the_simulator_takes_the_steering_and_yaw_rate_the_executor_reports(binding, params_dir):
    sim = _simulator(_executor(params_dir, rows=1))
    out = _roll(sim, 3)
    assert out[-1][2].item() == pytest.approx(STEERING)
    assert out[-1][3].item() == pytest.approx(YAW_RATE)
    kinematic = _simulator(ExecutorSpec("placed")(_vehicle(WHEEL_BASE)))
    assert _roll(kinematic, 3)[-1][2].item() != pytest.approx(STEERING)


def test_a_concurrent_executor_gives_the_results_of_a_sequential_one(binding, params_dir):
    class Sequential(AutowareControlExecutor):
        concurrent = False

    concurrent = _simulator(_executor(params_dir, rows=1))
    sequential = _simulator(Sequential(**_params(params_dir), vehicle=_vehicle(WHEEL_BASE)))
    assert concurrent.executing is not None and sequential.executing is None
    for a, b in zip(_roll(concurrent), _roll(sequential), strict=True):
        for left, right in zip(a, b, strict=True):
            assert torch.equal(left, right)
    concurrent.results()
    assert concurrent.executing._shutdown  # the worker is gone with the rollout


def test_the_native_step_finishes_before_an_exception_of_the_recording_leaves(binding, params_dir):
    FakeFleet.advance_seconds = 0.3
    sim = _simulator(_executor(params_dir, rows=1))
    step = sim.reset()

    def failing(active, predicted):
        raise RuntimeError("the observers failed")

    sim._record = failing
    rows = torch.nonzero(step.replan).flatten()
    with pytest.raises(RuntimeError, match="observers failed"):
        sim.step(sim_forward_plans(rows), None)
    assert FakeFleet.finished.is_set()


def test_the_simulator_refuses_plans_without_the_published_columns():
    sim = _simulator(ExecutorSpec("placed")(_vehicle(WHEEL_BASE)))
    step = sim.reset()
    rows = torch.nonzero(step.replan).flatten()
    with pytest.raises(ValueError, match="7 columns"):
        sim.step(sim_forward_plans(rows)[..., :4], None)
