"""PlacedTrackingExecutor: a moving ego is placed on a plan pose ahead of it, a slow one moves by the plan's mean step over its next second, and with no ego moves backwards or sideways."""

import math

import pytest
import torch

from e2e_devkit.geometry.angles import cos_sin_to_yaw, turn, yaw_to_cos_sin
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world, rotate
from e2e_devkit.sim.batched.executors import PlacedTrackingExecutor
from tests.fixtures.closed_loop import step_executor

YAW = 0.5
EGO = torch.tensor([10.0, 5.0, math.cos(YAW), math.sin(YAW)], dtype=torch.float64)


def _world(points: torch.Tensor) -> torch.Tensor:
    """Points `(N, 2)` in the ego frame as world poses `(N, 4)` `[x, y, cos, sin]` with the ego's heading."""
    facing = torch.zeros_like(points)
    facing[:, 0] = 1.0
    return pose_to_world(torch.cat((points, facing), -1), EGO)


def _plan(start: tuple[float, float], step: float, side: float = 0.0) -> torch.Tensor:
    """80 poses: `start` (x, y) off the ego in its frame, then `step` forward and `side` left per tick."""
    k = torch.arange(80, dtype=torch.float64)
    return _world(torch.stack((start[0] + step * k, start[1] + side * k), -1))


def _ego_frame(pose: torch.Tensor) -> tuple[float, float]:
    x, y = pose_to_local(pose, EGO)[:2].tolist()
    return x, y


def _history(moved: float) -> torch.Tensor:
    """Eight ticks ending at the ego, `moved` m apart along its heading."""
    back = torch.arange(7, -1, -1, dtype=torch.float64) * moved
    return _world(torch.stack((-back, torch.zeros_like(back)), -1))[None]


def _execute(plan: torch.Tensor, moved: float) -> tuple[torch.Tensor, torch.Tensor]:
    pose, speed = step_executor(
        PlacedTrackingExecutor(),
        EGO[None],
        torch.zeros(1, dtype=torch.float64),
        plan[None],
        torch.zeros(1, dtype=torch.long),
        _history(moved),
        0.1,
    )
    return pose[0], speed[0]


# plan, how far the ego moved over the tick before (m), expected move in the ego frame (None: it stays)
CASES = {
    "standing, stop plan 4 cm behind": (_plan((-0.039, -0.031), -0.0005), 0.0, None),
    "standing, stop plan 1.4 cm ahead": (_plan((0.014, 0.001), 0.0), 0.0, None),
    "standing, plan 1.4 cm ahead creeping 0.5 cm a tick": (
        _plan((0.014, 0.001), 0.005),
        0.0,
        (0.005, 0.0),
    ),
    "standing, start plan behind with a sideways step": (
        _plan((-0.046, 0.002), 0.016, 0.02),
        0.0,
        (0.016, 0.0),
    ),
    "creeping 1 cm a tick, start plan ahead": (_plan((0.05, 0.0), 0.06), 0.01, (0.06, 0.0)),
    "rolling at 0.3 m/s, start plan ahead": (_plan((0.05, 0.0), 0.06), 0.03, (0.05, 0.0)),
    "moving at 5 m/s, plan pose ahead": (_plan((0.5, 0.0), 0.5), 0.5, (0.5, 0.0)),
    "moving, plan pose behind, its step ahead": (_plan((-0.02, 0.0), 0.3), 0.3, (0.3, 0.0)),
    "moving, plan pose and its step behind": (_plan((-0.02, 0.0), -0.001), 0.05, None),
    "moving at 0.5 m/s, stop plan 3 cm ahead": (_plan((0.03, 0.0), 0.0), 0.05, None),
    "moving, plan pose 42 deg off (within 45 deg)": (_plan((0.5, 0.45), 0.5), 0.5, (0.5, 0.45)),
}


@pytest.mark.parametrize("name", CASES)
def test_an_ego_moves_forward_only(name: str) -> None:
    plan, moved, want = CASES[name]
    pose, speed = _execute(plan, moved)
    if want is None:
        assert torch.equal(pose, EGO)
        assert speed.item() == pytest.approx(moved * 3 / 0.8)
    else:
        assert _ego_frame(pose) == pytest.approx(want, abs=1e-12)
        assert cos_sin_to_yaw(pose[2:4]).item() == pytest.approx(YAW)
        assert speed.item() > 0


def test_a_moving_ego_is_placed_on_a_plan_pose_ahead() -> None:
    plan = _plan((0.5, 0.0), 0.5)
    pose, speed = _execute(plan, 0.5)
    assert torch.equal(pose, plan[0])
    assert speed.item() == pytest.approx(5.0)


def test_a_standing_ego_at_the_plan_end_stays() -> None:
    plan = _plan((0.014, 0.0), 0.005)
    pose, _ = step_executor(
        PlacedTrackingExecutor(),
        EGO[None],
        torch.zeros(1, dtype=torch.float64),
        plan[None],
        torch.tensor([79]),
        _history(0.0),
        0.1,
    )
    assert torch.equal(pose[0], EGO)


def _ahead_of(pose: torch.Tensor, distances: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Poses `(N, 4)` `distances` ahead of `pose` `(4,)` along its heading, facing `heading` `(2,)`."""
    xy = pose[:2] + distances[:, None] * pose[2:4]
    return torch.cat((xy, heading.expand(len(distances), 2)), -1)


def _replan_standing() -> torch.Tensor:
    """150 ticks replanned every tick with a stop plan that starts 1 cm ahead of the ego, creeps 1 mm a tick and points 0.5 deg to its left; the ego's last pose."""
    executor = PlacedTrackingExecutor()
    pose, history = EGO[None].clone(), _history(0.0).clone()
    k = torch.arange(80, dtype=torch.float64)
    left = yaw_to_cos_sin(torch.tensor(math.radians(0.5), dtype=torch.float64))
    for _ in range(150):
        plan = _ahead_of(pose[0], 0.01 + 0.001 * k, rotate(pose[0, 2:4], left))[None]
        pose, _ = step_executor(
            executor,
            pose,
            torch.zeros(1, dtype=torch.float64),
            plan,
            torch.zeros(1, dtype=torch.long),
            history,
            0.1,
        )
        history = torch.cat((history[:, 1:], pose[:, None]), 1)
    return pose[0]


def test_a_standing_ego_follows_the_plan_speed_not_its_offset_over_replans() -> None:
    """Placed on every plan, the ego would go 1 cm a tick and turn 0.5 deg a tick on the spot; it goes the plan's 1 mm a tick and keeps its heading."""
    kept = _replan_standing()
    assert _ego_frame(kept) == pytest.approx((0.15, 0.0), abs=1e-9)
    assert turn(EGO[2:4], kept[2:4]).item() == pytest.approx(0.0, abs=1e-12)


def test_a_batch_moves_each_ego_as_it_would_alone() -> None:
    names = list(CASES)
    plans = torch.stack([CASES[n][0] for n in names])
    histories = torch.cat([_history(CASES[n][1]) for n in names])
    zeros = torch.zeros(len(names), dtype=torch.float64)
    poses, speeds = step_executor(
        PlacedTrackingExecutor(),
        EGO.expand(len(names), 4),
        zeros,
        plans,
        torch.zeros(len(names), dtype=torch.long),
        histories,
        0.1,
    )
    for i, name in enumerate(names):
        pose, speed = _execute(CASES[name][0], CASES[name][1])
        assert torch.equal(poses[i], pose), name
        assert torch.equal(speeds[i], speed), name


@pytest.mark.parametrize("offset", [0.01, 0.019, 0.021, 0.03, 0.04])
def test_a_moving_ego_given_stop_plans_ahead_stops(offset: float) -> None:
    """From 0.5 m/s, a stop plan every tick that starts `offset` ahead of the ego: the ego stops instead of moving by the offset each replan."""
    executor = PlacedTrackingExecutor()
    pose, history = EGO[None].clone(), _history(0.05).clone()
    for _ in range(50):
        distances = torch.full((80,), offset, dtype=torch.float64)
        plan = _ahead_of(pose[0], distances, pose[0, 2:4])[None]
        pose, speed = step_executor(
            executor,
            pose,
            torch.zeros(1, dtype=torch.float64),
            plan,
            torch.zeros(1, dtype=torch.long),
            history,
            0.1,
        )
        history = torch.cat((history[:, 1:], pose[:, None]), 1)
    assert torch.equal(pose[0], EGO)
    assert speed.item() == 0.0


def _poses(xs: list[float]) -> torch.Tensor:
    """A plan whose poses lie `xs` ahead of the ego along its heading, the last one held up to 80."""
    xs = xs + [xs[-1]] * (80 - len(xs))
    return _world(
        torch.stack(
            (torch.tensor(xs, dtype=torch.float64), torch.zeros(80, dtype=torch.float64)), -1
        )
    )


def test_a_standing_ego_ignores_the_offset_in_a_stop_plans_first_step() -> None:
    """A stop plan 1 cm ahead whose first step closes another 1 cm of offset: the ego moves by the plan's mean step over its next second (1 cm / 10 ticks), not by that first step."""
    pose, _ = _execute(_poses([0.01, 0.02]), 0.0)
    assert _ego_frame(pose) == pytest.approx((0.001, 0.0), abs=1e-12)


def test_a_standing_ego_follows_a_slow_start() -> None:
    """A start plan 1.5 mm off the ego that steps 4.5 mm first but goes 18 cm over its next second: the ego moves by that mean step, 1.8 cm, not 4.5 mm."""
    pose, _ = _execute(_poses([0.0015 * k * k for k in range(1, 81)]), 0.0)
    assert _ego_frame(pose)[0] == pytest.approx(0.0015 * (121 - 1) / 10, abs=1e-12)
