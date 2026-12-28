"""Polylines: arc lengths, thinning, projection onto a chain of segments, interpolation at arc lengths and planar poses at times."""

from __future__ import annotations

import math

import pytest
import torch

from e2e_devkit.geometry.polylines import (
    arc_lengths,
    chord_breaks,
    interpolate_at_arc,
    interpolate_poses,
    point_headings,
    polylines_meet_square,
    poses_at_times,
    project_onto_segments,
    segment_lengths,
    thinning_mask,
)
from e2e_devkit.geometry.segments import segment_projection


def f64(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


L_SHAPE = f64([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 5.0]])


def test_segment_lengths_are_the_distances_between_consecutive_points():
    assert segment_lengths(L_SHAPE).tolist() == [10.0, 0.0, 5.0]
    assert segment_lengths(L_SHAPE[None].expand(2, -1, -1)).shape == (2, 3)


def test_arc_lengths_repeat_at_a_zero_length_segment():
    assert arc_lengths(L_SHAPE).tolist() == [0.0, 10.0, 10.0, 15.0]


def test_projection_holds_or_extends_past_the_chain_ends():
    points = f64([[4.0, 1.0], [11.0, 3.0], [-2.0, 0.5], [10.0, 9.0]])
    held = project_onto_segments(points, L_SHAPE[:-1], L_SHAPE[1:])
    assert held.tolist() == pytest.approx([4.0, 13.0, 0.0, 15.0])
    extended = project_onto_segments(points, L_SHAPE[:-1], L_SHAPE[1:], extend_ends=True)
    assert extended.tolist() == pytest.approx([4.0, 13.0, -2.0, 19.0])
    point = f64([[1.0, 1.0], [1.0, 1.0]])
    assert project_onto_segments(points, point[:1], point[1:]).tolist() == [0.0] * 4


def test_interpolation_is_linear_inside_and_held_outside():
    arc = f64([[0.0, 1.0, 1.0, 3.0]])
    values = f64([[0.0, 10.0, 10.0, 30.0]])
    s = f64([[-1.0, 0.5, 1.0, 2.0, 5.0]])
    assert interpolate_at_arc(arc, values, s).tolist() == [[0.0, 5.0, 10.0, 20.0, 30.0]]
    assert interpolate_at_arc(arc, values, s[:, None]).shape == (1, 1, 5)


def test_extend_end_continues_the_last_interval_and_holds_the_start():
    arc = f64([[0.0, 1.0, 3.0]])
    values = f64([[0.0, 10.0, 30.0]])
    s = f64([[-1.0, 2.0, 3.0, 4.0]])
    assert interpolate_at_arc(arc, values, s, extend_end=True).tolist() == [[0.0, 20.0, 30.0, 40.0]]


def test_value_channels_share_the_knots_and_match_each_channel_alone():
    arc = f64([[0.0, 1.0, 3.0]])
    values = f64([[[0.0, 5.0], [10.0, 6.0], [30.0, 8.0]]])
    s = f64([[-1.0, 0.5, 2.0, 4.0]])
    result = interpolate_at_arc(arc, values, s, extend_end=True)
    assert result.shape == (1, 4, 2)
    for channel in range(2):
        alone = interpolate_at_arc(arc, values[..., channel], s, extend_end=True)
        assert result[..., channel].tolist() == alone.tolist()


def test_pose_interpolation_turns_through_pi_the_short_way():
    times = f64([[0.0, 1.0]])
    poses = f64([[[0.0, 0.0, 3.0], [2.0, 4.0, -3.0]]])
    result = interpolate_poses(times, poses, f64([[0.5]]))
    assert result[0, 0].tolist() == pytest.approx([1.0, 2.0, math.pi])


def test_poses_at_times_start_from_zero_and_hold_or_extrapolate_the_end():
    poses = f64([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.2]]])
    times = f64([0.05, 0.15, 0.3])
    held = poses_at_times(poses, 0.1, times)
    extended = poses_at_times(poses, 0.1, times, extrapolate=True)
    assert held[0, :, 0].tolist() == pytest.approx([0.5, 1.5, 2.0])
    assert held[0, :, 2].tolist() == pytest.approx([0.0, 0.1, 0.2])
    assert extended[0, 2].tolist() == pytest.approx([3.0, 0.0, 0.4])


def test_a_repeated_knot_gives_its_last_value():
    arc = f64([[0.0, 1.0, 1.0, 2.0, 2.0]])
    values = f64([[0.0, 10.0, 20.0, 30.0, 40.0]])
    s = f64([[1.0, 2.0]])
    assert interpolate_at_arc(arc, values, s).tolist() == [[20.0, 40.0]]


def test_thinning_keeps_points_a_spacing_apart_and_the_last_one():
    x = f64([0.0, 0.2, 0.6, 0.7, 1.4, 1.405])
    xy = torch.stack([x, torch.zeros_like(x)], -1)
    assert thinning_mask(xy, 0.5).tolist() == [True, False, True, False, True, False]
    assert thinning_mask(xy[:-1], 0.5).tolist() == [True, False, True, False, True]
    assert thinning_mask(xy, 0.5, end_spacing=0.001).tolist()[-1] is True
    assert thinning_mask(xy.flip(-1), 0.5).tolist() == [True, False, True, False, True, False]
    at_spacing = f64([[0.0, 0.0], [0.5, 0.0], [0.6, 0.0]])
    assert thinning_mask(at_spacing, 0.5).tolist() == [True, True, True]


def test_thinning_a_batch_equals_its_rows_alone():
    x = f64([0.0, 0.2, 0.6, 0.7, 1.4, 1.405])
    xy = torch.stack([x, torch.zeros_like(x)], -1)
    batch = torch.stack([xy, xy.flip(-2)])
    assert thinning_mask(batch, 0.5).tolist() == [thinning_mask(row, 0.5).tolist() for row in batch]
    assert thinning_mask(batch[:0], 0.5).shape == (0, 6)


def test_polylines_meet_square_by_their_bounding_boxes():
    inside = [[5.0, 5.0], [6.0, 6.0]]
    right_of_it = [[12.0, -3.0], [30.0, 3.0]]
    across_it = [[-20.0, 9.0], [20.0, 9.0]]
    at_its_corner = [[-15.0, -10.0], [-10.0, -10.0], [-10.0, -15.0]]
    just_outside = [[11.0, 0.0], [11.0, 1.0]]
    lines = [inside, right_of_it, across_it, at_its_corner, just_outside]
    ends = torch.tensor([i == len(line) - 1 for line in lines for i in range(len(line))])
    points = f64([point for line in lines for point in line])
    assert polylines_meet_square(points, ends, 10.0).tolist() == [True, False, True, True, False]


def test_point_headings_skip_repeated_vertices_and_end_at_the_polyline_boundary():
    points = f64([[0, 0], [1, 0], [1, 0], [1, 2], [9, 9], [8, 9]])
    ends = torch.tensor([False, False, False, True, False, True])
    torch.testing.assert_close(
        point_headings(points, ends), f64([[1, 0], [0, 1], [0, 1], [0, 1], [-1, 0], [-1, 0]])
    )
    with pytest.raises(ValueError, match="distinct"):
        point_headings(points[:2], torch.tensor([True, True]))


def test_values_per_frame_are_read_at_fractional_frames_without_spreading_an_unknown_neighbour():
    """Two rows of three frames, the second with two valid frames and NaN padding: between frames the read interpolates, past a row's frames it holds the last, and exactly on a frame beside an unknown one it reads that frame alone."""
    from e2e_devkit.geometry.polylines import interpolate_at_frames

    values = torch.tensor(
        [[[0.0], [10.0], [20.0]], [[5.0], [7.0], [float("nan")]]], dtype=torch.float64
    )
    places = torch.tensor([[0.5, 2.0, -1.0], [0.25, 1.0, 3.0]], dtype=torch.float64)
    read = interpolate_at_frames(values, places, torch.tensor([3, 2]))
    assert read[..., 0].tolist() == [[5.0, 20.0, 0.0], [5.5, 7.0, 7.0]]


def test_chord_breaks_keep_chords_on_the_polyline():
    straight = torch.stack((torch.arange(25.0) * 5.0, torch.zeros(25)), -1).double()
    turn = torch.linspace(0.0, 1.5 * math.pi, 25, dtype=torch.float64)
    loop = torch.stack((8.0 * turn.sin(), 8.0 * (1.0 - turn.cos())), -1)
    valid = torch.ones(2, 25, dtype=torch.bool)
    valid[1, 20:] = False
    kept = chord_breaks(torch.stack((straight, loop)), valid, 0.5, 40.0)
    assert torch.nonzero(kept[0])[:, 0].tolist() == [0, 8, 16, 24]
    assert not kept[1, 20:].any() and kept[1, 0] and kept[1, 19]
    picked = torch.nonzero(kept[1])[:, 0].tolist()
    for a, b in zip(picked, picked[1:], strict=False):
        _, gap = segment_projection(loop[a + 1 : b], loop[a][None], loop[b][None])
        assert gap.numel() == 0 or float(gap.max()) <= 0.5
