"""Angles and planar frame transforms on `[x, y, cos, sin]` poses: wrapping, turns, continuous yaws, heading/yaw/quaternion conversions, a hand-computed quarter turn, and point and vector columns moved into a frame."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from e2e_devkit.geometry.angles import (
    cos_sin_to_yaw,
    quaternion_to_yaw,
    turn,
    unwrap_yaws,
    unwrapped_yaws,
    wrap_angle,
    xy_cos_sin_to_xy_yaw,
    xy_yaw_to_xy_cos_sin,
    yaw_to_cos_sin,
)
from e2e_devkit.geometry.transforms import (
    columns_to_local,
    frame_square_bounds,
    is_planar,
    matrix_points,
    matrix_to_pose,
    planar_matrix,
    pose_to_world,
    rotate,
    to_local,
    unit,
)


def f64(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_wrap_angle_maps_into_minus_pi_to_pi():
    angles = f64([0.0, math.pi, -math.pi, 3 * math.pi, 7.0, -7.0])
    wrapped = wrap_angle(angles)
    assert ((wrapped >= -math.pi) & (wrapped < math.pi)).all()
    assert torch.allclose(yaw_to_cos_sin(wrapped), yaw_to_cos_sin(angles))


def test_yaw_heading_and_quaternion_conversions_agree():
    yaw = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64)
    assert torch.allclose(cos_sin_to_yaw(yaw_to_cos_sin(yaw)), yaw)
    assert torch.allclose(cos_sin_to_yaw(3.0 * yaw_to_cos_sin(yaw)), yaw)
    half = yaw / 2
    quaternion = torch.stack([0 * half, 0 * half, half.sin(), half.cos()], dim=-1)
    assert torch.allclose(quaternion_to_yaw(quaternion), yaw)
    poses = torch.stack([yaw, -yaw, yaw], dim=-1)
    assert torch.allclose(xy_cos_sin_to_xy_yaw(xy_yaw_to_xy_cos_sin(poses)), poses)


def test_turns_and_continuous_yaws_cross_pi_without_jumping():
    yaw = f64([3.0, 3.1, -3.1, -3.0])
    headings = yaw_to_cos_sin(yaw)
    assert torch.allclose(turn(headings[:-1], headings[1:]), f64([0.1, 2 * math.pi - 6.2, 0.1]))
    expected = f64([3.0, 3.1, 2 * math.pi - 3.1, 2 * math.pi - 3.0])
    assert torch.allclose(unwrapped_yaws(f64(2.9), headings), expected)
    yaws = torch.cumsum(torch.randn(3, 50, dtype=torch.float64), -1) * 2
    assert torch.allclose(
        unwrap_yaws(wrap_angle(yaws)), torch.from_numpy(np.unwrap(wrap_angle(yaws).numpy()))
    )


def test_unit_faces_zero_headings_along_x():
    assert unit(f64([[3.0, 4.0], [0.0, 0.0]])).tolist() == [[0.6, 0.8], [1.0, 0.0]]


def test_a_quarter_turn_moves_points_vectors_and_poses_as_expected():
    heading = yaw_to_cos_sin(f64(math.pi / 2))
    assert torch.allclose(rotate(f64([1.0, 0.0]), heading), f64([0.0, 1.0]))
    position, point = f64([10.0, 5.0]), f64([10.0, 7.0])
    assert torch.allclose(to_local(point, position, heading), f64([2.0, 0.0]))
    origin = torch.cat((position, heading))
    assert torch.allclose(
        pose_to_world(f64([[2.0, 0.0, 1.0, 0.0]]), origin), f64([[10.0, 7.0, 0.0, 1.0]]), atol=1e-12
    )
    matrix = planar_matrix(origin)
    assert torch.allclose(matrix_points(f64([[2.0, 0.0]]), matrix), point[None])
    assert torch.allclose(
        matrix_points(f64([[2.0, 0.0]]), matrix, translate=False), f64([[0.0, 2.0]])
    )
    assert torch.allclose(matrix_to_pose(matrix), origin)


def test_columns_move_as_points_turn_as_vectors_and_keep_the_rest():
    rows = f64([[2.0, 1.0, 1.0, 0.0, 5.0, 0.0, 9.0]])
    for (dx, dy, yaw), expected in (
        ((1.0, -1.0, 0.0), [[1.0, 2.0, 1.0, 0.0, 4.0, 1.0, 9.0]]),
        ((0.0, 0.0, math.pi / 2), [[1.0, -2.0, 0.0, -1.0, 0.0, -5.0, 9.0]]),
        ((1.0, 1.0, math.pi / 2), [[0.0, -1.0, 0.0, -1.0, -1.0, -4.0, 9.0]]),
    ):
        moved = columns_to_local(rows, f64([dx, dy]), yaw_to_cos_sin(f64(yaw)), (0, 4), (2,))
        assert torch.allclose(moved, f64(expected), atol=1e-12)


def test_columns_broadcast_one_frame_per_leading_row_and_keep_the_dtype():
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(3, 4, 5, 6, generator=generator)
    positions = torch.randn(3, 1, 1, 2, generator=generator)
    headings = yaw_to_cos_sin(torch.randn(3, 1, 1, generator=generator))
    moved = columns_to_local(rows, positions, headings, (0,), (2, 4))
    assert moved.dtype == torch.float32
    assert torch.equal(moved[..., :2], to_local(rows[..., :2], positions, headings))
    assert torch.equal(moved[..., 4:], rotate(rows[..., 4:], headings, inverse=True))
    half = columns_to_local(rows.half(), positions, headings, (0,), (2, 4))
    assert half.dtype == torch.float16
    for shape in ((0, 4, 5, 6), (3, 0, 5, 6)):
        empty = torch.zeros(shape)
        assert (
            columns_to_local(empty, positions[: shape[0]], headings[: shape[0]], (0,), (2,)).shape
            == shape
        )


def test_columns_seen_from_more_frames_than_rows_keep_the_rest_in_every_frame():
    generator = torch.Generator().manual_seed(1)
    rows = torch.randn(1, 7, 5, generator=generator)
    positions = torch.randn(3, 1, 2, generator=generator)
    headings = yaw_to_cos_sin(torch.randn(3, 1, generator=generator))
    moved = columns_to_local(rows, positions, headings, (0,), (2,))
    assert moved.shape == (3, 7, 5)
    assert torch.equal(moved[..., :2], to_local(rows[..., :2], positions, headings))
    assert torch.equal(moved[..., 2:4], rotate(rows[..., 2:4], headings, inverse=True))
    assert torch.equal(moved[..., 4:], rows[..., 4:].expand(3, 7, 1))


def test_columns_seen_from_several_positions_under_one_heading_turn_in_every_frame():
    generator = torch.Generator().manual_seed(2)
    rows = torch.randn(1, 7, 5, generator=generator)
    positions = torch.randn(3, 1, 2, generator=generator)
    heading = yaw_to_cos_sin(torch.tensor(0.7))
    for points, vectors in (((0,), (2,)), ((), (0,))):
        columns = rows if points else rows[..., :2]
        moved = columns_to_local(columns, positions, heading, points, vectors)
        assert moved.shape == (3, 7, columns.shape[-1])
        assert torch.equal(
            moved,
            columns_to_local(columns, positions, heading.expand_as(positions), points, vectors),
        )
        for col in vectors:
            turned = rotate(rows[..., col : col + 2], heading, inverse=True)
            assert torch.equal(moved[..., col : col + 2], turned.expand(3, 7, 2))


def test_columns_that_overlap_or_run_past_the_row_are_refused():
    rows = torch.zeros(2, 6)
    position, heading = torch.zeros(2), f64([1.0, 0.0]).float()
    for points, vectors in (((0,), (1,)), ((2,), (2,)), ((0,), (5,)), ((6,), ()), ((-1,), ())):
        with pytest.raises(ValueError, match="overlap or run past"):
            columns_to_local(rows, position, heading, points, vectors)


def test_a_rolled_and_pitched_pose_comes_back_from_its_planar_pose_height_and_up_axis():
    yaw, pitch, roll = 0.7, -0.09, 0.04
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    about_z = torch.tensor([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=torch.float64)
    about_y = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=torch.float64)
    about_x = torch.tensor([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=torch.float64)
    recorded = torch.eye(4, dtype=torch.float64)
    recorded[:3, :3] = about_z @ about_y @ about_x
    recorded[:3, 3] = torch.tensor([12.0, -3.0, 41.5])
    rebuilt = planar_matrix(matrix_to_pose(recorded), recorded[2, 3], recorded[:3, 2])
    torch.testing.assert_close(rebuilt, recorded, atol=1e-12, rtol=0)


def test_rotation_matrices_to_quaternions_preserve_tilt_and_half_turns():
    from e2e_devkit.geometry.angles import matrix_to_quaternion, yaw_to_quaternion

    rotations = torch.tensor(
        [
            [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
            [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        ],
        dtype=torch.float64,
    )
    actual = matrix_to_quaternion(rotations)
    expected = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], [2**-0.5, 0, 0, 2**-0.5]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        yaw_to_quaternion(torch.tensor([0.0, torch.pi], dtype=torch.float64)),
        expected.new_tensor([[0, 0, 0, 1], [0, 0, 1, 0]]),
    )


def test_a_registration_is_planar_when_its_z_axis_has_no_horizontal_part():
    tilted = torch.eye(4, dtype=torch.float64)
    tilted[0, 2] = 0.1
    batch = torch.stack([torch.eye(4, dtype=torch.float64), tilted])
    assert is_planar(batch).tolist() == [True, False]


def test_frame_square_bounds_box_the_square_around_each_frame_in_map_axes():
    to_frame = torch.eye(4, dtype=torch.float64)
    to_frame[:2, 3] = torch.tensor([-3.0, -1.0])  # the frame stands at (3, 1) of the map
    lower, upper = frame_square_bounds(to_frame[None], 2.0)
    torch.testing.assert_close(
        lower, torch.tensor([[1.0 - 1e-6, -1.0 - 1e-6]], dtype=torch.float64)
    )
    torch.testing.assert_close(upper, torch.tensor([[5.0 + 1e-6, 3.0 + 1e-6]], dtype=torch.float64))
    quarter = planar_matrix(torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64))
    lower, upper = frame_square_bounds(quarter, 2.0)  # a quarter turn keeps the square's extent
    torch.testing.assert_close(upper, torch.full((1, 2), 2.0 + 1e-6, dtype=torch.float64))
    # Leading dims batch: one frame alone, and a (2, 3) grid of frames.
    single = frame_square_bounds(to_frame, 2.0)
    torch.testing.assert_close(single[0], frame_square_bounds(to_frame[None], 2.0)[0][0])
    grid = to_frame.expand(2, 3, 4, 4)
    assert frame_square_bounds(grid, 2.0)[1].shape == (2, 3, 2)
