"""The Simple-turn kernel measures only the pose-segment pairs that can decide it, and gives what
measuring every pair gives."""

import math

import pytest
import torch

from e2e_devkit.evaluation.evaluators.behavior.metrics import within_steps
from e2e_devkit.evaluation.evaluators.behavior.road_border import evaluate_road_border_contact
from e2e_devkit.geometry.boxes import box_border_distance, ego_box

STEP_S = 0.1


def _cases(seed):
    """Curving drives `(N, T, 4)` beside borders at 0 to 3 m, others far off, padding polylines,
    repeated points and a zero-length segment."""
    generator = torch.Generator().manual_seed(seed)
    count, steps, lines, points = 48, 40, 7, 9

    def rand(*size):
        return torch.rand(*size, generator=generator, dtype=torch.float64)

    speed = 2 + 10 * rand(count, 1)
    yaw_rate = (rand(count, 1) - 0.5) * 0.1
    yaw = yaw_rate * torch.arange(1, steps + 1) * STEP_S
    x = torch.cumsum(speed * torch.cos(yaw) * STEP_S, 1)
    y = torch.cumsum(speed * torch.sin(yaw) * STEP_S, 1)
    poses = torch.stack((x, y, torch.cos(yaw), torch.sin(yaw)), -1)
    along = torch.linspace(-10, 60, points, dtype=torch.float64)
    side = torch.where(rand(count, lines, 1) < 0.5, -1.0, 1.0)
    offset = side * (1.5 + 6 * rand(count, lines, 1))
    offset[:, -2] += 80 + 60 * rand(count, 1)  # far away
    bend = (rand(count, lines, 1) - 0.5) * 0.002 * along**2
    borders = torch.stack((along.expand(count, lines, -1), offset + bend), -1)
    borders[:, -1] = 0.0  # padding
    borders[:, 0, -3:] = borders[:, 0, -4:-3]  # repeated last points
    borders[:, 1, 4] = borders[:, 1, 3]  # a zero-length segment inside a line
    shape = torch.tensor([3.8, 4.8, 1.9], dtype=torch.float64).expand(count, -1)
    return poses, shape, borders


def _dense(poses, shape, borders, contact_m, horizon_s):
    """Every pose-segment pair measured: the kernel's result before pruning."""
    offset, length, width = (value[:, None] for value in ego_box(shape))
    valid = (borders.abs().sum((-2, -1)) > 0)[..., None].expand(borders.shape[:-1])
    distance = box_border_distance(poses, offset, length, width, borders, valid)
    steps = torch.full((len(poses),), round(horizon_s / STEP_S))
    judged = distance.masked_fill(~within_steps(steps, distance.shape[1], "cpu"), math.inf)
    contact = judged <= contact_m
    touched = contact.any(1)
    nearest = judged.amin(1)
    first = (contact.int().argmax(1) + 1).double() * STEP_S
    return (
        (~touched).double() * 100.0,
        torch.where(torch.isfinite(nearest), nearest, math.nan),
        torch.where(touched, first, math.nan),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("contact_m", [0.0, 0.5])
def test_the_pruned_kernel_gives_what_every_pair_gives(seed, contact_m):
    poses, shape, borders = _cases(seed)
    data = {
        "ego_shape": shape,
        "road_borders": borders,
        "step_s": torch.tensor([STEP_S], dtype=torch.float64),
    }
    result = evaluate_road_border_contact(poses, data, {"horizon_s": 3.0, "contact_m": contact_m})
    details = result.details["simple_turn"]
    success, nearest, first = _dense(poses, shape, borders, contact_m, 3.0)
    assert 0 < int((success == 0).sum()) < len(poses)  # both verdicts occur
    torch.testing.assert_close(result.scores["success_rate_percent"], success, rtol=0, atol=0)
    for name, expected in (("min_border_distance_m", nearest), ("first_contact_seconds", first)):
        torch.testing.assert_close(details[name], expected, rtol=0, atol=0, equal_nan=True)


def test_a_border_parallel_to_a_straight_drive_is_measured_however_its_gap_rounds():
    """A box driving along x beside a border along x: their bounding boxes' gap is the distance
    itself, and it can round a little above it; the nearest distance is still the dense one."""
    count, steps = 400, 20
    x = torch.arange(1, steps + 1, dtype=torch.float64) * 1.3
    poses = torch.zeros(count, steps, 4, dtype=torch.float64)
    poses[..., 0], poses[..., 2] = x, 1.0
    poses[..., 1] = (torch.arange(count, dtype=torch.float64) * 0.0137)[:, None]
    lateral = 1.0 + 7.3 * torch.arange(count, dtype=torch.float64) / count
    along = torch.linspace(-5.17, 40.3, 6, dtype=torch.float64)
    borders = torch.stack((along.expand(count, -1), lateral[:, None].expand(-1, 6)), -1)[:, None]
    shape = torch.tensor([3.83, 4.81, 1.93], dtype=torch.float64).expand(count, -1)
    data = {
        "ego_shape": shape,
        "road_borders": borders,
        "step_s": torch.tensor([STEP_S], dtype=torch.float64),
    }
    result = evaluate_road_border_contact(poses, data, {"horizon_s": 2.0, "contact_m": 0.0})
    _, nearest, _ = _dense(poses, shape, borders, 0.0, 2.0)
    torch.testing.assert_close(
        result.details["simple_turn"]["min_border_distance_m"], nearest, rtol=0, atol=0
    )


def test_a_border_inside_the_box_is_found_with_a_negative_contact_m():
    """A negative contact_m asks for a border point that deep inside the box: the bound is then
    negative, and the pairs of gap 0 are still measured."""
    poses = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    shape = torch.tensor([[3.8, 4.8, 1.9]], dtype=torch.float64)
    borders = torch.tensor([[[[1.0, 0.1], [2.0, 0.1]]]], dtype=torch.float64)
    data = {
        "ego_shape": shape,
        "road_borders": borders,
        "step_s": torch.tensor([STEP_S], dtype=torch.float64),
    }
    result = evaluate_road_border_contact(poses, data, {"horizon_s": STEP_S, "contact_m": -0.2})
    success, nearest, first = _dense(poses, shape, borders, -0.2, STEP_S)
    assert float(success[0]) == 0.0 and float(nearest[0]) == pytest.approx(-0.85)
    details = result.details["simple_turn"]
    torch.testing.assert_close(result.scores["success_rate_percent"], success, rtol=0, atol=0)
    torch.testing.assert_close(details["min_border_distance_m"], nearest, rtol=0, atol=0)
    torch.testing.assert_close(details["first_contact_seconds"], first, rtol=0, atol=0)
