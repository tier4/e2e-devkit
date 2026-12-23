"""Plan publication and external executor contracts on the replay simulator."""

import threading
import time

import numpy as np
import pytest
import torch

from e2e_devkit.data.plans import PLAN_WIDTH, published_plans
from e2e_devkit.sim.batched.executors import Executed, ExecutorSpec, PlacedTrackingExecutor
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
STEERING, YAW_RATE = 0.03, 0.07


class RecordingExecutor(PlacedTrackingExecutor):
    """Report explicit wheel feedback while the simulator scores the previous tick."""

    concurrent = True
    finished = threading.Event()

    def __init__(self, vehicle, delay=0.0):
        super().__init__()
        self.delay = delay
        self.finished.clear()

    @staticmethod
    def build():
        return {"controller": "abc123", "vehicle_model": "def456"}

    def execute(self, *args, **kwargs):
        step = super().execute(*args, **kwargs)
        time.sleep(self.delay)
        self.finished.set()
        return Executed(
            step.pose,
            step.speed,
            torch.full_like(step.speed, STEERING),
            torch.full_like(step.speed, YAW_RATE),
        )


def _executor(delay=0.0):
    return ExecutorSpec(f"{__name__}:RecordingExecutor", {"delay": delay})(_vehicle(WHEEL_BASE))


def test_executor_spec_records_the_external_build_only():
    assert ExecutorSpec().build() == {}
    assert ExecutorSpec("pure_pursuit").build() == {}
    assert ExecutorSpec(f"{__name__}:RecordingExecutor").build() == {
        "controller": "abc123",
        "vehicle_model": "def456",
    }
    with pytest.raises(TypeError, match="ExternalExecutor"):
        ExecutorSpec("builtins:str").build()


def _vehicle(*wheel_bases: float) -> torch.Tensor:
    return torch.tensor([[3.8, 4.8, 1.9, base, 0.0] for base in wheel_bases], dtype=torch.float64)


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


def test_the_simulator_takes_the_steering_and_yaw_rate_the_executor_reports():
    sim = _simulator(_executor())
    out = _roll(sim, 3)
    assert out[-1][2].item() == pytest.approx(STEERING)
    assert out[-1][3].item() == pytest.approx(YAW_RATE)
    kinematic = _simulator(ExecutorSpec("placed")(_vehicle(WHEEL_BASE)))
    assert _roll(kinematic, 3)[-1][2].item() != pytest.approx(STEERING)


def test_a_concurrent_executor_gives_the_results_of_a_sequential_one():
    class Sequential(RecordingExecutor):
        concurrent = False

    concurrent = _simulator(_executor())
    sequential = _simulator(Sequential(vehicle=_vehicle(WHEEL_BASE)))
    assert concurrent.executing is not None and sequential.executing is None
    for a, b in zip(_roll(concurrent), _roll(sequential), strict=True):
        for left, right in zip(a, b, strict=True):
            assert torch.equal(left, right)
    concurrent.results()
    assert concurrent.executing._shutdown  # the worker is gone with the rollout


def test_the_native_step_finishes_before_an_exception_of_the_recording_leaves():
    sim = _simulator(_executor(delay=0.3))
    step = sim.reset()

    def failing(active, predicted):
        raise RuntimeError("the observers failed")

    sim._record = failing
    rows = torch.nonzero(step.replan).flatten()
    with pytest.raises(RuntimeError, match="observers failed"):
        sim.step(sim_forward_plans(rows), None)
    assert RecordingExecutor.finished.is_set()


def test_the_simulator_refuses_plans_without_the_published_columns():
    sim = _simulator(ExecutorSpec("placed")(_vehicle(WHEEL_BASE)))
    step = sim.reset()
    rows = torch.nonzero(step.replan).flatten()
    with pytest.raises(ValueError, match="7 columns"):
        sim.step(sim_forward_plans(rows)[..., :4], None)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_published_predictions_keep_motion_per_row_and_fill_only_missing_fields(device):
    """A mixed replay uses candidate zero, even when only some plans carry motion."""
    from t4scene import PlanningOutput

    from e2e_devkit.data.plans import published_predictions

    poses = np.zeros((2, 2, 3))
    poses[0, :, 0] = [1.0, 2.0]
    poses[1, :, 0] = [8.0, 12.0]
    speed = torch.tensor([[-1.0, -1.0], [0.0, 0.0]], device=device, requires_grad=True)
    outputs = [
        PlanningOutput(
            100,
            200_000_000,
            poses,
            longitudinal_velocity_mps=np.array([[0.0, 2.0], [9.0, 9.0]]),
            front_wheel_angle_rad=np.array([[-0.1, 0.1], [0.2, 0.2]]),
        ),
        PlanningOutput(
            200, 100_000_000, np.repeat(poses, 2, axis=1), acceleration_mps2=np.zeros((2, 4))
        ),
        PlanningOutput(
            300,
            200_000_000,
            poses,
            longitudinal_velocity_mps=speed,
            front_wheel_angle_rad=np.zeros((2, 2)),
        ),
    ]
    result = published_predictions(outputs, 100_000_000, torch.device(device))
    assert result.device.type == device
    result[..., 4].sum().backward()
    torch.testing.assert_close(speed.grad, speed.new_tensor([[2.5, 1.5], [0.0, 0.0]]))
    rows = result.detach().cpu().numpy()
    np.testing.assert_allclose(rows[0, :, 0], [0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(rows[0, :, 4], [0.0, 0.0, 1.0, 2.0])
    np.testing.assert_allclose(rows[0, :, 5], [0.0, 10.0, 10.0, 0.0])
    np.testing.assert_allclose(rows[0, :, 6], [-0.1, -0.1, 0.0, 0.1], atol=1e-12)
    np.testing.assert_allclose(rows[1, :, 4], [10.0, 0.0, 10.0, 0.0])
    np.testing.assert_array_equal(rows[1, :, 5:], 0.0)
    np.testing.assert_array_equal(rows[2, :, 4], -1.0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_publication_respects_source_precision_and_mixed_batch_order(device):
    """Publication matches the double-precision replay grid regardless of batch partners."""
    from t4scene import PlanningOutput

    from e2e_devkit.data.plans import published_predictions

    poses = torch.tensor([[[1.00001, 0.0, 0.3], [2.00003, 0.1, 0.6]]], device=device)
    first = PlanningOutput(0, 200_000_000, poses)
    speed = np.full((1, 2), 2.000000001)
    second = PlanningOutput(0, 200_000_000, poses.double())
    third = PlanningOutput(0, 200_000_000, poses, longitudinal_velocity_mps=speed)
    ts = 100_000_000
    target = torch.device(device)
    solo = published_predictions([first], ts, target)
    assert solo.dtype == torch.float64
    mixed = published_predictions([first, second, first, third], ts, target)
    assert mixed.dtype == torch.float64
    torch.testing.assert_close(mixed[[0, 2]], solo.expand(2, -1, -1), rtol=0, atol=0)
    torch.testing.assert_close(mixed[3, :, 4], mixed.new_full((4,), speed[0, 0]), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    ("dtype", "period_ns", "x"),
    [
        (np.float32, 200_000_000, [0.2, 0.22, 0.24, 0.26, 0.29, 0.31]),
        (np.float64, 200_000_000, [0.19, 0.21, 0.23, 0.25, 0.28, 0.31]),
        (np.float64, 300_000_000, [0.15, 0.18, 0.21, 0.27, 0.33, 0.39]),
        (np.float32, 500_000_000, [0.125, 0.1875, 0.375, 0.5, 0.625, 0.75]),
    ],
)
def test_placed_keeps_the_original_low_speed_decision(device, dtype, period_ns, x):
    """Rounding the interpolated one-second displacement can switch the placed executor."""
    from t4scene import PlanningOutput

    from e2e_devkit.data.plans import published_predictions

    poses = np.zeros((1, len(x), 3), dtype=dtype)
    poses[0, :, 0] = x
    plan = published_predictions(
        [PlanningOutput(0, period_ns, poses)], 100_000_000, torch.device(device)
    )
    history = torch.tensor([[[-0.1, 0, 1, 0], [0, 0, 1, 0]]], dtype=torch.float64, device=device)
    result = PlacedTrackingExecutor().execute(
        pose=history[:, -1],
        speed=history.new_ones(1),
        plan=plan[..., :4],
        motion=plan[..., 4:],
        plan_step=torch.zeros(1, dtype=torch.long, device=device),
        history=history,
        history_speed=history.new_ones((1, 2)),
        history_steering=history.new_zeros((1, 2)),
        active=torch.ones(1, dtype=torch.bool, device=device),
        dt=DT,
    )
    assert result.pose[0, 0].item() == pytest.approx(0.02)
