"""Segment geometry: nearest segments, nearest-segment offsets and segment intersections."""

import math

import pytest
import torch

from e2e_devkit.geometry.segments import (
    crossing_parameters,
    nearest_segment,
    nearest_segment_offsets,
    parts_between,
    same_level,
    segment_projection,
    segments_intersect,
    segments_near_points,
)


def test_nearest_segment_broadcasts_and_takes_the_first_of_equal_segments():
    """Points batched `(B, P, 2)` against one segment set `(S, 2)`: the nearest index, foot parameter and distance."""
    starts = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    ends = torch.tensor([[10.0, 0.0], [10.0, 10.0], [10.0, 0.0]], dtype=torch.float64)
    points = torch.tensor(
        [[[5.0, 2.0], [-2.0, 0.0]], [[13.0, 5.0], [10.0, 12.0]]], dtype=torch.float64
    )
    index, along, distance = nearest_segment(points, starts, ends)
    assert index.tolist() == [[0, 0], [1, 1]]
    assert torch.allclose(along, torch.tensor([[0.5, -0.2], [0.5, 1.2]], dtype=torch.float64))
    assert torch.allclose(distance, torch.tensor([[2.0, 2.0], [3.0, 2.0]], dtype=torch.float64))


def test_nearest_segment_offsets_are_signed_left_and_measure_the_overshoot():
    """A point left of a +x segment has a positive lateral offset; one past its end reports how far; chunking does not matter."""
    starts, ends = torch.tensor([[0.0, 0.0]]), torch.tensor([[10.0, 0.0]])
    lateral, longitudinal = nearest_segment_offsets(
        torch.tensor([[5.0, 2.0], [5.0, -1.0], [13.0, 0.5]]), starts, ends, max_pairs=1
    )
    assert torch.allclose(lateral, torch.tensor([2.0, -1.0, 0.5]))
    assert torch.allclose(longitudinal, torch.tensor([0.0, 0.0, 3.0]))


def test_nearest_segment_offsets_measure_a_micrometre_segment_by_its_length():
    """A point 1 m left of and 1 m beyond a 2 um segment is 1 m off both ways; a zero-length segment gives zero offsets."""
    point = torch.tensor([[1.000002, 1.0]], dtype=torch.float64)
    starts = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    ends = torch.tensor([[0.000002, 0.0]], dtype=torch.float64)
    lateral, longitudinal = nearest_segment_offsets(point, starts, ends)
    assert lateral.item() == pytest.approx(1.0) and longitudinal.item() == pytest.approx(1.0)
    assert nearest_segment_offsets(point, starts, starts) == (
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    )


def test_nearest_segment_offsets_take_each_row_s_own_valid_segments():
    """Rows of points `(B, P, 2)` against rows of segments `(B, S, 2)`: the second row's masked segment is nearer and not used; chunking does not matter; a row without a segment raises."""
    starts = torch.tensor([[[0.0, 0.0], [10.0, 0.0]], [[0.0, 5.0], [0.0, 0.0]]])
    ends = torch.tensor([[[10.0, 0.0], [10.0, 10.0]], [[10.0, 5.0], [10.0, 0.0]]])
    points = torch.tensor([[[5.0, 2.0], [12.0, 5.0]], [[5.0, 2.0], [15.0, 5.5]]])
    valid = torch.tensor([[True, True], [True, False]])
    for max_pairs in (1, 100):
        lateral, longitudinal = nearest_segment_offsets(
            points, starts, ends, max_pairs, valid=valid
        )
        assert lateral.tolist() == [[2.0, -2.0], [-3.0, 0.5]]
        assert longitudinal.tolist() == [[0.0, 0.0], [0.0, 5.0]]
    with pytest.raises(ValueError, match="at least one segment"):
        nearest_segment_offsets(points, starts, ends, valid=torch.tensor([[True], [False]]) & valid)


def test_crossings_and_strict_intersections():
    a0, a1 = torch.tensor([[0.0, 0.0]]), torch.tensor([[4.0, 0.0]])
    b0 = torch.tensor([[1.0, -1.0], [0.0, 1.0], [4.0, -1.0]])
    b1 = torch.tensor([[1.0, 1.0], [4.0, 1.0], [4.0, 1.0]])
    t = crossing_parameters(a0, a1, b0, b1)
    assert t[0].item() == pytest.approx(0.25) and math.isnan(t[1].item()) and t[2].item() == 1.0
    # Just beyond the end: missed without a tolerance, at the end with one.
    along = a0.double(), a1.double()
    beyond = (
        torch.tensor([[4.0 + 1e-12, -1.0]], dtype=torch.float64),
        torch.tensor([[4.0 + 1e-12, 1.0]], dtype=torch.float64),
    )
    assert math.isnan(crossing_parameters(*along, *beyond).item())
    assert crossing_parameters(*along, *beyond, tolerance=1e-9).item() == 1.0
    touching = segments_intersect(a0, a1, b0, b1)
    strict = segments_intersect(a0, a1, b0, b1, touching=False)
    assert touching.tolist() == [True, False, True] and strict.tolist() == [True, False, False]


def test_parts_between_clip_segments_to_a_range_along_an_axis():
    # From x = -4 to 4 against [-2, 2]: the middle half. Backwards: the same part, entered from the other end.
    # Beyond the range: none. Ending on its edge: a part of one point, which counts. Across it (no run along x):
    # all of it inside the range, none of it outside.
    start_x = torch.tensor([-4.0, 4.0, 3.0, 2.0, 1.0, 5.0], dtype=torch.float64)
    end_x = torch.tensor([4.0, -4.0, 6.0, 5.0, 1.0, 5.0], dtype=torch.float64)
    enter, leave, within = parts_between(start_x, end_x, -2.0, 2.0, 1e-6)
    assert within.tolist() == [True, True, False, True, True, False]
    assert enter[[0, 1, 3, 4]].tolist() == pytest.approx([0.25, 0.25, 0.0, 0.0])
    assert leave[[0, 1, 3, 4]].tolist() == pytest.approx([0.75, 0.75, 0.0, 1.0])
    # The range may differ per segment.
    half = torch.tensor([1.0, 4.0], dtype=torch.float64)
    enter, leave, within = parts_between(start_x[:2], end_x[:2], -half, half, 1e-6)
    assert enter.tolist() == pytest.approx([0.375, 0.0]) and leave.tolist() == pytest.approx(
        [0.625, 1.0]
    )


def test_nearest_segment_mask_excludes_padding_and_reports_an_empty_row():
    starts = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]]).expand(2, -1, -1)
    query = torch.tensor([[[2.0, 0.0]], [[2.0, 0.0]]])
    valid = torch.tensor([[True, False, False], [False, False, False]])
    indices, _, distances = nearest_segment(query, starts, starts, valid=valid)
    assert indices[0, 0] == 0
    assert distances[0, 0] == 2
    assert distances[1, 0].isinf()


def test_a_height_is_on_the_level_within_the_metres_plus_the_grade_of_its_distance():
    """With 4 m and 5 %: 5 m above is another level right at the reference and the same level 20 m away, below as above, and an unknown height on either side counts as the same level."""
    heights = torch.tensor([15.0, 15.0, 5.0, 5.0, math.nan, 15.0], dtype=torch.float64)
    reference = torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, math.nan], dtype=torch.float64)
    distances = torch.tensor([0.0, 20.0, 0.0, 20.0, 0.0, 0.0], dtype=torch.float64)
    level = same_level(heights, reference, distances, 4.0, 0.05)
    assert level.tolist() == [False, True, False, True, True, True]


def test_segments_near_points_never_drops_a_segment_within_the_distance() -> None:
    generator = torch.Generator().manual_seed(1)
    segments = (torch.rand(2000, 2, 2, generator=generator, dtype=torch.float64) - 0.5) * 400.0
    points = (torch.rand(5, 2, generator=generator, dtype=torch.float64) - 0.5) * 100.0
    distance = segment_projection(points, segments[:, 0], segments[:, 1])[1].amin(0)
    near = segments_near_points(points, segments[:, 0], segments[:, 1], 50.0)
    assert near[distance <= 50.0].all()
    assert not near.all()
    exact = torch.tensor([[[0.0, 50.0], [1.0, 50.0]], [[0.0, 50.1], [1.0, 50.1]]]).double()
    origin = torch.zeros(1, 2).double()
    assert segments_near_points(origin, exact[:, 0], exact[:, 1], 50.0).tolist() == [True, False]
    # Leading dims broadcast: two rows of the same points and segments give the same answer.
    rows = segments_near_points(points.expand(2, -1, -1), segments[:, 0], segments[:, 1], 50.0)
    assert torch.equal(rows, near.expand(2, -1))
