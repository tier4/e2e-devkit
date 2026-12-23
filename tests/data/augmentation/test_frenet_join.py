"""The Frenet join from a displaced ego back onto its recording (e2e_devkit.data.augmentation.frenet_join)."""

import pytest
import torch

from e2e_devkit.data.augmentation.frenet_join import FrenetJoin

STEPS = 80
DT = 0.1


def _straight(
    speed: float, offset_y: float = 0.0, steps: int = STEPS
) -> tuple[torch.Tensor, torch.Tensor]:
    """The recorded poses `(1, 1 + T, 4)` and speeds `(1, 1 + T)` of an ego driving along +x at `speed`, `offset_y` to the side of the live ego, from its current frame over `steps` frames."""
    t = torch.arange(steps + 1, dtype=torch.float64) * DT
    poses = torch.zeros(1, steps + 1, 4, dtype=torch.float64)
    poses[0, :, 0] = speed * t
    poses[0, :, 1] = offset_y
    poses[0, :, 2] = 1.0
    return poses, torch.full((1, steps + 1), speed, dtype=torch.float64)


def _join(
    speed: float, offset_y: float, live_speed: float, steps: int = STEPS
) -> tuple[torch.Tensor, ...]:
    """The join from the origin onto a straight recording beside it, over `steps` frames."""
    poses, speeds = _straight(speed, offset_y, steps)
    return FrenetJoin(DT)(poses, speeds, torch.zeros_like(speeds), torch.tensor([live_speed]))


def test_the_join_starts_at_the_live_ego_and_ends_on_the_recording() -> None:
    """From 1 m beside a 8 m/s recording, the label leaves the origin at the live speed and is the recording once merged."""
    poses, speeds, _, feasible = _join(8.0, 1.0, 8.0)
    assert feasible.tolist() == [True]
    assert poses[0, 0, 0].item() == pytest.approx(0.8, abs=0.02)
    assert abs(poses[0, 0, 1].item()) < 0.05
    assert speeds[0, 0].item() == pytest.approx(8.0, abs=0.1)
    assert torch.allclose(poses[0, -10:, :2], _straight(8.0, 1.0)[0][0, -10:, :2], atol=1e-6)


def test_an_impossible_join_is_infeasible() -> None:
    """A fast ego crossing its recording at a right angle cannot turn onto it within the limits."""
    poses, speeds = _straight(15.0)
    crossing = poses[..., [1, 0, 3, 2]]
    *_, feasible = FrenetJoin(DT)(crossing, speeds, torch.zeros_like(speeds), torch.tensor([15.0]))
    assert feasible.tolist() == [False]


def test_a_join_that_cannot_end_inside_the_label_is_infeasible() -> None:
    """From 2 m beside a 8 m/s recording, no merge within the limits ends inside 1 s; over 8 s one does and the label ends on the recording."""
    *_, short = _join(8.0, 2.0, 8.0, steps=10)
    poses, _, _, feasible = _join(8.0, 2.0, 8.0)
    assert short.tolist() == [False]
    assert feasible.tolist() == [True]
    assert torch.allclose(poses[0, -1, :2], _straight(8.0, 2.0)[0][0, -1, :2], atol=1e-6)


def test_a_standstill_ego_departs_with_the_recording() -> None:
    """An ego at rest on its recording follows the recording exactly."""
    poses, _, _, feasible = _join(5.0, 0.0, 0.0)
    assert feasible.tolist() == [True]
    assert torch.allclose(poses[0, :, :2], _straight(5.0)[0][0, 1:, :2], atol=1e-6)


def test_a_standstill_ego_beside_a_recording_that_never_departs() -> None:
    """A standing ego on a recording that stands throughout stays where it is; one standing beside it cannot join without moving, so it has no feasible join."""
    on, _, _, feasible_on = _join(0.0, 0.0, 0.0)
    _, _, _, feasible_beside = _join(0.0, 0.5, 0.0)
    assert feasible_on.tolist() == [True] and feasible_beside.tolist() == [False]
    assert torch.allclose(on[0, :, :2], torch.zeros(STEPS, 2, dtype=on.dtype), atol=1e-9)
