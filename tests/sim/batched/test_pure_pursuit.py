"""PurePursuitExecutor against a reference implementation of the replay plant (`advance`, `AutowareLongitudinal`) on fixed inputs.

`pure_pursuit_golden.json` holds, per case, the pose `[x, y, cos, sin]`, speed and curvature of each of the first ticks of a drive that
the reference `advance` produced: an ego at (10, -5) heading 0.4 rad at 4 m/s (or standing, for the Autoware controller) following, every tick,
a plan of 30 steps of 0.1 s along a circle of curvature 0.03 + 0.005 k at tick k, accelerating at 0.5 m/s^2 from its speed, expressed in the ego frame.
The Autoware controller's case is this model's own drive, recorded when it began to add the planned acceleration.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from e2e_devkit.geometry.transforms import pose_to_world
from e2e_devkit.sim.batched.executors import ExecutorSpec, PurePursuitExecutor
from e2e_devkit.sim.batched.longitudinal import (
    DELAY_COMPENSATION_S,
    LOOKAHEAD_S,
    NODE_VELOCITY_WINDOW,
    AutowareLongitudinal,
)
from tests.fixtures.closed_loop import step_executor

GOLDEN = json.loads((Path(__file__).parent / "pure_pursuit_golden.json").read_text())
DT = 0.1
VEHICLE = torch.tensor([[4.0, 5.0, 2.0, 2.8, 0.0]], dtype=torch.float64)


def _local_plan(speed: float, curvature: float) -> torch.Tensor:
    t = torch.arange(1, 31, dtype=torch.float64) * DT
    s = (speed * t + 0.25 * t * t).clamp(min=0.0)
    angle = curvature * s
    return torch.stack(
        (angle.sin() / curvature, (1 - angle.cos()) / curvature, angle.cos(), angle.sin()), -1
    )


def _drive(executor: PurePursuitExecutor, speed: float, steps: int, offset: float = 0.0):
    """The `[x, y, cos, sin, speed]` rows of `steps` ticks, from the reference case's start, given the vehicle's base_link offset."""
    heading = torch.tensor([math.cos(0.4), math.sin(0.4)], dtype=torch.float64)
    pose = torch.cat((torch.tensor([10.0, -5.0], dtype=torch.float64), heading))[None]
    # the previous pose: 0.5 m back with the heading 0.005 rad less, so the start curvature is 0.01
    before = torch.cat(
        (pose[0, :2] - 0.5 * heading, torch.tensor([math.cos(0.395), math.sin(0.395)]))
    )
    history = torch.stack((before, pose[0]))[None]
    out = []
    for k in range(steps):
        local = _local_plan(speed, 0.03 + 0.005 * k)
        world = pose_to_world(local[None], pose[:, None])
        pose, new_speed = step_executor(
            executor,
            pose,
            torch.tensor([speed], dtype=torch.float64),
            world,
            torch.zeros(1, dtype=torch.long),
            history,
            DT,
        )
        history = torch.cat((history[:, 1:], pose[:, None]), 1)
        speed = float(new_speed[0])
        out.append([*pose[0].tolist(), speed])
    return np.array(out)


@pytest.mark.parametrize(
    ("case", "speed", "params"),
    [
        ("first_step", 4.0, {"lookahead_s": 1.0}),
        (
            "lags",
            4.0,
            {"lookahead_s": 1.0, "steer_lag_s": 0.3, "steer_delay_s": 0.2, "accel_lag_s": 0.2},
        ),
        (
            "autoware_pure_pursuit",
            0.0,
            {
                "lookahead_s": None,
                "longitudinal": "autoware",
                "controller_speed_lag_s": 0.14,
                "accel_lag_s": 0.2,
            },
        ),
    ],
)
def test_the_plant_follows_the_reference_replay_on_fixed_inputs(case, speed, params) -> None:
    """Pose and speed of every tick match the golden file to 1e-8, its precision.

    The file holds the reference `advance`'s drives, except in the Autoware case: that one is this
    model's own drive, so it only shows that the model has not changed.
    """
    executor = PurePursuitExecutor(VEHICLE, **params)
    got = _drive(executor, speed, len(GOLDEN[case]))
    want = np.array(GOLDEN[case])[:, [0, 1, 2, 3, 4]]
    np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.mark.parametrize("planned", [1.0, -1.0])
def test_the_autoware_controller_adds_half_the_planned_acceleration(planned: float) -> None:
    """Replanned from its own speed at a steady acceleration, the ego settles where the control law puts it.

    The speed the controller reads ahead is the plan's one look-ahead time, one delay compensation and
    half the node's averaging window later; it commands half that error and half the acceleration.
    At 20 m/s the speed hardly changes over the look-ahead distance, so distance and time agree.
    """
    ahead_s = LOOKAHEAD_S + DELAY_COMPENSATION_S + (NODE_VELOCITY_WINDOW - 2) / 2 * DT
    t = np.arange(1, 81) * DT
    ego = AutowareLongitudinal(speed=20.0, accel=0.0, dt=DT)
    speeds = [ego.speed]
    for _ in range(40):
        distance = ego.speed * t + 0.5 * planned * t * t
        ego.follow(np.stack((distance, np.zeros_like(distance)), -1), accel_lag_s=0.2)
        speeds.append(ego.speed)
    settled = (speeds[-1] - speeds[-11]) / (10 * DT)
    assert settled == pytest.approx(planned * (0.5 * ahead_s + 0.5), rel=0.05)


def test_the_autoware_controller_brakes_for_a_stop_inside_its_look_ahead_distance() -> None:
    """Braking at 1.5 m/s^2 from 3 m/s to a line 3 m ahead, the ego stops within 0.5 m of the line.

    The look-ahead point is past the line from the start and stands, with no acceleration: only the
    planned braking at the target stops the ego in time. Without it the ego runs over 2 m past.
    """
    speed, braking = 3.0, 1.5
    line = speed**2 / (2 * braking)
    t = np.arange(1, 81) * DT
    ego = AutowareLongitudinal(speed=speed, accel=-braking, dt=DT)
    driven = 0.0
    for _ in range(100):
        now = math.sqrt(2 * braking * max(line - driven, 0.0))  # the plan's speed at the ego
        braked = np.minimum(t, now / braking)
        distance = now * braked - 0.5 * braking * braked**2
        driven += ego.follow(np.stack((distance, np.zeros_like(distance)), -1), accel_lag_s=0.2)
    assert ego.speed == 0.0
    assert driven == pytest.approx(line, abs=0.5)


def _ahead(poses: torch.Tensor, offset: float) -> torch.Tensor:
    """The poses `(..., 4)` moved `offset` m along their own headings."""
    return torch.cat((poses[..., :2] + offset * poses[..., 2:4], poses[..., 2:4]), -1)


def test_a_vehicle_whose_base_link_is_ahead_of_its_rear_axle_pivots_about_the_axle() -> None:
    """With base_link 1 m ahead of the rear axle, the base_link poses it is given and returns are the rear-axle poses of a vehicle without offset moved 1 m along their headings."""
    shifted = VEHICLE.clone()
    shifted[:, 4] = 1.0
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    world = pose_to_world(torch.stack([_local_plan(4.0, 0.05)]), pose[:, None])
    history = torch.stack((pose[0] - torch.tensor([0.4, 0, 0, 0]), pose[0]))[None]
    speed, step = torch.tensor([4.0], dtype=torch.float64), torch.zeros(1, dtype=torch.long)
    first, first_speed = step_executor(
        PurePursuitExecutor(VEHICLE), pose, speed, world, step, history, DT
    )
    second, second_speed = step_executor(
        PurePursuitExecutor(shifted),
        _ahead(pose, 1.0),
        speed,
        _ahead(world, 1.0),
        step,
        _ahead(history, 1.0),
        DT,
    )
    np.testing.assert_allclose(_ahead(second, -1.0).numpy(), first.numpy(), atol=1e-9)
    assert float(second_speed[0]) == pytest.approx(float(first_speed[0]))


def test_executor_spec_gives_vehicle_models_their_vehicles() -> None:
    """`ExecutorSpec` hands the batch's vehicles to the executors that have a vehicle model, and builds the others without."""
    assert ExecutorSpec("pure_pursuit")(VEHICLE).vehicle.tolist() == VEHICLE.tolist()
    assert ExecutorSpec("placed")(VEHICLE).half_window == 4


def test_executor_spec_history_covers_what_the_simulator_and_executor_read() -> None:
    """The simulator reads the previous pose; the placed executor reads `half_window` rows back."""
    assert ExecutorSpec("pure_pursuit").history_frames == 2
    assert ExecutorSpec("placed").history_frames == 4
    assert ExecutorSpec("placed", {"half_window": 7}).history_frames == 7
