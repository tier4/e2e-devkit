"""Properties that hold for any input: frame round trips with broadcast origins, box contact agreeing between functions and unchanged by a rigid motion, and CPU / CUDA agreement."""

from __future__ import annotations

import pytest
import torch

from e2e_devkit.geometry.angles import (
    cos_sin_to_yaw,
    turn,
    wrap_angle,
    xy_cos_sin_to_xy_yaw,
    xy_yaw_to_xy_cos_sin,
)
from e2e_devkit.geometry.boxes import box_clearance, box_corners, boxes_intersect
from e2e_devkit.geometry.transforms import (
    matrix_points,
    matrix_to_pose,
    planar_matrix,
    pose_to_local,
    pose_to_world,
    to_local,
    to_world,
    unit,
)


def random_poses(count: int, generator: torch.Generator, spread: float = 50.0) -> torch.Tensor:
    xy = (torch.rand(count, 2, generator=generator, dtype=torch.float64) - 0.5) * spread
    yaw = (torch.rand(count, generator=generator, dtype=torch.float64) - 0.5) * 4 * torch.pi
    return xy_yaw_to_xy_cos_sin(torch.cat((xy, yaw[:, None]), -1))


def test_frame_changes_round_trip_broadcast_and_agree_with_their_matrices():
    generator = torch.Generator().manual_seed(1)
    poses = random_poses(500, generator).reshape(50, 10, 4)
    origins = random_poses(50, generator)[:, None]
    local = pose_to_local(poses, origins)
    assert torch.allclose(pose_to_world(local, origins), poses)
    assert torch.allclose(turn(origins[..., 2:4], poses[..., 2:4]), cos_sin_to_yaw(local[..., 2:4]))
    points = poses[..., :2]
    local_points = to_local(points, origins[..., :2], unit(origins[..., 2:4]))
    assert torch.allclose(to_world(local_points, origins[..., :2], unit(origins[..., 2:4])), points)
    assert torch.allclose(matrix_points(local_points, planar_matrix(origins)), points)
    assert torch.allclose(matrix_to_pose(planar_matrix(poses)), poses)
    yaws = xy_cos_sin_to_xy_yaw(poses)[..., 2]
    assert torch.allclose(wrap_angle(yaws), yaws)


def test_box_contact_agrees_with_clearance_and_survives_a_common_rigid_motion():
    generator = torch.Generator().manual_seed(3)
    count = 2000
    first, second = random_poses(count, generator, 12.0), random_poses(count, generator, 12.0)
    sizes = 0.5 + torch.rand(4, count, generator=generator, dtype=torch.float64) * 4
    zero = torch.zeros(count, dtype=torch.float64)
    motion = random_poses(1, generator)[0]

    def contact(a: torch.Tensor, b: torch.Tensor):
        one = box_corners(a, zero, sizes[0], sizes[1])
        two = box_corners(b, zero, sizes[2], sizes[3])
        return box_clearance(one, two), boxes_intersect(one, two)

    clearance, hit = contact(first, second)
    moved_clearance, moved_hit = contact(*pose_to_world(torch.stack((first, second)), motion))
    assert hit.any() and not hit.all()
    assert torch.equal(hit, clearance <= 0.0)
    assert torch.allclose(moved_clearance, clearance, atol=1e-9)
    assert torch.equal(moved_hit, hit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_and_cpu_agree():
    generator = torch.Generator().manual_seed(4)
    first, second = random_poses(1000, generator, 12.0), random_poses(1000, generator, 12.0)
    zero = torch.zeros(1000, dtype=torch.float64)
    size = torch.full((1000,), 3.0, dtype=torch.float64)

    def clearance(device: str) -> torch.Tensor:
        a = box_corners(first.to(device), zero.to(device), size.to(device), size.to(device))
        b = box_corners(second.to(device), zero.to(device), size.to(device), size.to(device))
        return box_clearance(a, b).cpu()

    assert torch.allclose(clearance("cuda"), clearance("cpu"), atol=1e-9)
