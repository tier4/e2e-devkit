"""The contracts every geometry function keeps: dtype, batching and gradients."""

from __future__ import annotations

import pytest
import torch

from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.boxes import box_border_distance, box_clearance, box_corners
from e2e_devkit.geometry.segments import segment_projection
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world

FORWARD = [0.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_functions_keep_the_input_dtype(dtype):
    poses = torch.tensor([FORWARD, [5.0, 0.0, 0.0, 1.0]], dtype=dtype)
    zero = torch.zeros(2, dtype=dtype)
    corners = box_corners(poses, zero, zero + 4.0, zero + 2.0)
    assert corners.dtype == dtype
    assert box_clearance(corners[0], corners[1]).dtype == dtype
    assert pose_to_local(poses, poses[:1]).dtype == dtype
    assert segment_projection(poses[:, :2], poses[:, :2], poses[:, :2] + 1)[1].dtype == dtype


def test_zero_distances_on_a_segment_and_a_zero_length_one_have_finite_gradients():
    points = torch.tensor([[1.0, 0.0], [3.0, 3.0]], dtype=torch.float64, requires_grad=True)
    starts = torch.tensor([[0.0, 0.0], [3.0, 3.0]], dtype=torch.float64)
    ends = torch.tensor([[2.0, 0.0], [3.0, 3.0]], dtype=torch.float64)
    along, distance = segment_projection(points, starts, ends)
    yaw = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    origin = torch.cat((points[0], yaw_to_cos_sin(yaw)[0]))
    moved = pose_to_world(torch.tensor(FORWARD, dtype=torch.float64), origin)
    (distance.sum() + moved.sum()).backward()
    assert along[1, 1].item() == 0.0 and distance.diagonal().tolist() == [0.0, 0.0]
    assert torch.isfinite(points.grad).all() and torch.isfinite(yaw.grad).all()


def test_box_border_distance_gives_each_row_and_step_its_own_distance():
    first = [FORWARD, [0.0, 1.0, 1.0, 0.0]]
    poses = torch.tensor([first, [FORWARD, FORWARD]], dtype=torch.float64)
    size = torch.full((2, 2), 2.0, dtype=torch.float64)
    borders = torch.tensor(
        [[[[-5.0, 3.0], [5.0, 3.0]]], [[[-5.0, -4.0], [5.0, -4.0]]]], dtype=torch.float64
    )
    valid = torch.ones(2, 1, 2, dtype=torch.bool)
    distance = box_border_distance(poses, 0 * size, size, size, borders, valid)
    assert torch.allclose(distance, torch.tensor([[2.0, 1.0], [3.0, 3.0]], dtype=torch.float64))
