"""Box corners, box clearance, box-to-border distance and lateral room on hand-computed cases."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import e2e_devkit.geometry.boxes as boxes_module
from e2e_devkit.geometry.boxes import (
    box_border_distance,
    box_clearance,
    box_corners,
    box_corners_3d,
    box_lateral_room,
    boxes_intersect,
    boxes_near,
    ego_box,
    ego_box_centres,
    enclosing_boxes_at_yaw,
    grouped_box_clearance,
)

EGO_SHAPE = (4.0, 5.0, 2.0)


def test_the_ego_box_centre_lies_ahead_of_base_link_and_back():
    """A box reaching 4 m ahead with a 5 m length is centred 1.5 m ahead of base_link, along the heading."""
    shape = torch.tensor(EGO_SHAPE, dtype=torch.float64)
    poses = torch.tensor([[1.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    centres = ego_box_centres(shape, poses)
    torch.testing.assert_close(centres[:, :2], torch.tensor([[2.5, 2.0], [0.0, 1.5]]).double())
    torch.testing.assert_close(ego_box_centres(shape, centres, inverse=True), poses)


def test_enclosing_boxes_of_packed_polygons_at_distinct_yaws():
    """A quarter-turned rectangle and a triangle have independently known centres and extents."""
    vertices = torch.tensor(
        [[11, 21], [11, 25], [9, 25], [9, 21], [-4, 2], [-1, 2], [-2, 3]],
        dtype=torch.float64,
    )
    centres, sides = enclosing_boxes_at_yaw(
        vertices, torch.tensor([0, 4, 7]), vertices.new_tensor([math.pi / 2, 0])
    )
    torch.testing.assert_close(centres, vertices.new_tensor([[10, 23], [-2.5, 2.5]]))
    torch.testing.assert_close(sides, vertices.new_tensor([[4, 2], [3, 1]]))


def straight_poses(xs: np.ndarray, y: float = 0.0) -> torch.Tensor:
    """Poses `(T, 4)` along +x at `y`."""
    poses = torch.zeros(len(xs), 4)
    poses[:, 0] = torch.as_tensor(xs, dtype=torch.float32)
    poses[:, 1] = y
    poses[:, 2] = 1.0
    return poses


def _ego(poses: torch.Tensor) -> torch.Tensor:
    return box_corners(poses, *ego_box(torch.tensor(EGO_SHAPE, dtype=poses.dtype)))


def _box(x: float, y: float, heading: float, length: float, width: float) -> torch.Tensor:
    pose = torch.tensor([[x, y, math.cos(heading), math.sin(heading)]], dtype=torch.float64)
    zero = torch.zeros(1, dtype=torch.float64)
    return box_corners(pose, zero, zero + length, zero + width)


def test_the_ego_box_spans_base_link_to_front():
    """The ego box `[base_link_to_front, length, width]` reaches `base_link_to_front` ahead of the pose and `length - base_link_to_front` behind it."""
    corners = _ego(straight_poses(np.zeros(1))[None])[0, 0]
    assert sorted(set(corners[:, 0].tolist())) == pytest.approx([-1.0, 4.0])
    assert sorted(set(corners[:, 1].tolist())) == pytest.approx([-1.0, 1.0])


def test_box_clearance_broadcasts_ego_boxes_against_neighbour_boxes():
    """Ego boxes `(N, 1, T)` against neighbours `(1, K, T)` give `(N, K, T)`: 5 m to a neighbour 5 m past the ego front, negative for one on the ego."""
    ego = _ego(straight_poses(np.zeros(1))[None])
    neighbors = torch.stack([straight_poses(np.array([10.0])), straight_poses(np.array([2.0]))])
    size = torch.full((2, 1), 2.0)
    distances = box_clearance(ego[:, None], box_corners(neighbors, size * 0, size, size)[None])
    assert distances.shape == (1, 2, 1)
    assert distances[0, 0, 0].item() == pytest.approx(5.0)
    assert distances[0, 1, 0].item() < 0.0


def test_box_clearance_is_the_gap_apart_and_the_separating_depth_when_overlapping():
    first = _box(0.0, 0.0, 0.0, 4.0, 2.0)
    assert float(box_clearance(first, _box(7.0, 0.0, 0.0, 4.0, 2.0))) == pytest.approx(3.0)
    assert float(box_clearance(first, _box(5.0, 5.0, 0.0, 4.0, 2.0))) == pytest.approx(
        math.hypot(1.0, 3.0)
    )
    assert float(box_clearance(first, _box(3.5, 0.0, 0.0, 4.0, 2.0))) == pytest.approx(-0.5)
    assert float(box_clearance(first, _box(0.0, 0.0, 0.0, 1.0, 1.0))) == pytest.approx(-1.5)
    assert float(box_clearance(first, _box(0.0, 3.0, math.pi / 2, 2.0, 2.0))) == pytest.approx(1.0)


def test_touching_boxes_have_exactly_zero_clearance_and_a_finite_gradient():
    """Boxes sharing an edge or a corner are in contact (clearance 0, so `<= 0` checks hold), and the clearance stays differentiable there."""
    first = _box(0.0, 0.0, 0.0, 4.0, 2.0)
    for other in (_box(4.0, 0.0, 0.0, 4.0, 2.0), _box(4.0, 2.0, 0.0, 4.0, 2.0)):
        assert float(box_clearance(first, other)) == 0.0
    poses = torch.tensor([[4.0, 2.0, 1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    zero = torch.zeros(1, dtype=torch.float64)
    box_clearance(first, box_corners(poses, zero, zero + 4.0, zero + 2.0)).sum().backward()
    assert torch.isfinite(poses.grad).all()


def test_boxes_overlapping_or_touching_intersect():
    first = _box(0.0, 0.0, 0.0, 2.0, 2.0)
    others = torch.cat([_box(x, y, 0.0, 2.0, 2.0) for x, y in ((1.5, 0), (2, 0), (2, 2), (2.5, 0))])
    assert boxes_intersect(first, others).tolist() == [True, True, True, False]


def test_box_corners_3d_stack_the_footprint_at_the_bottom_and_top():
    """A 4 x 2 x 1.5 box centred at height 1: both faces are the footprint, at z 0.25 and 1.75."""
    pose = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    one = torch.ones((), dtype=torch.float64)
    corners = box_corners_3d(pose, one, one * 4.0, one * 2.0, one * 1.5)
    footprint = box_corners(pose, one * 0, one * 4.0, one * 2.0)
    assert torch.allclose(corners[:, :2], torch.cat((footprint, footprint)))
    assert corners[:4, 2].tolist() == [0.25] * 4 and corners[4:, 2].tolist() == [1.75] * 4


def test_border_distance_matches_shapely_and_is_signed_continuous_and_differentiable_through_crossings():
    """A 4.8 m x 1.9 m footprint (base_link 1.4 m behind its centre) swept toward, onto, across and past borders, at headings that are not multiples of 90 degrees, and turned in place across them, against shapely as the reference.

    Borders: a straight one (no border point ever inside the box), a corner, a polyline of several
    segments whose points pass inside the box, and a short segment. Each sweep also ends with the
    footprint wholly past the border, where the distance is the positive gap on the far side.
    Checked for every pose:
    - apart (shapely distance above `TOUCH`): the function equals shapely's distance within `EXACT`;
    - shapely `intersects` holds exactly where the function is at most 0, away from touching (`TOUCH`),
      and the function is negative wherever the border enters the box's interior (the box shrunk by
      `TOUCH` still intersects), with or without a border point inside it;
    - overlapping: the depth is the smallest separating move. Moving the box by the returned depth
      times 1 + `DEPTH_REL` along one of the separating axes of the deepest segment (the box's sides
      and the segment's normal) just separates it (shapely distance above 0 and at most twice
      `DEPTH_REL` times the depth), and moving it by the depth times 1 - `DEPTH_REL` along any of
      them still intersects;
    - continuity: one sweep step changes the distance by at most the step (1 m per m of translation),
      or by at most the footprint's radius per radian of turn;
    - every overlapping pose has a gradient of norm 1 with respect to the box's position.
    Invalid points, zero padding, repeated points and empty borders are checked last, with finite
    gradients."""
    from shapely.affinity import translate
    from shapely.geometry import LineString, Polygon

    exact, touch, depth_rel = 1e-9, 1e-7, 1e-3
    offset_m, length_m, width_m = 1.4, 4.8, 1.9
    radius_m = math.hypot(offset_m + length_m / 2, width_m / 2)
    borders = {
        "straight": [(-30.0, 2.5), (30.0, 2.5)],
        "corner": [(-30.0, 2.5), (3.0, 2.5), (3.0, 30.0)],
        "polyline": [(-30.0, 2.5), (-1.0, 3.2), (0.5, 2.2), (2.0, 3.0), (3.5, 2.4), (30.0, 2.6)],
        "short": [(1.0, 2.4), (2.2, 2.9)],
    }
    lateral = np.arange(-2.0, 8.0, 0.05)
    turn = np.arange(-math.pi, math.pi, 0.02)
    sweeps = []
    for name in borders:
        for heading in (0.31, -0.67, 1.13, 2.6):
            sweeps.append((name, "lateral", [(1.0, y, heading) for y in lateral], 0.05))
            along = [(x, 2.0, heading) for x in np.arange(-12, 12, 0.05)]
            sweeps.append((name, "along", along, 0.05))
        sweeps.append((name, "turn", [(0.5, 1.8, h) for h in turn], 0.02 * radius_m))

    def footprint(x, y, heading):
        cos, sin = math.cos(heading), math.sin(heading)
        cx, cy = x + offset_m * cos, y + offset_m * sin
        half = ((length_m / 2, width_m / 2), (-length_m / 2, width_m / 2))
        corners = [(dx, dy) for dx, dy in half] + [(-dx, -dy) for dx, dy in half]
        return Polygon([(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos) for dx, dy in corners])

    def measure(points, poses):
        pose = torch.tensor(
            [[(x, y, math.cos(h), math.sin(h)) for x, y, h in poses]], dtype=torch.float64
        ).requires_grad_()
        count = len(poses)
        line = torch.tensor(points, dtype=torch.float64)[None, None]
        distance = box_border_distance(
            pose,
            torch.full((1, count), offset_m, dtype=torch.float64),
            torch.full((1, count), length_m, dtype=torch.float64),
            torch.full((1, count), width_m, dtype=torch.float64),
            line,
            torch.ones(line.shape[:-1], dtype=torch.bool),
        )[0]
        distance.sum().backward()
        return distance.detach().numpy(), pose.grad[0, :, :2].norm(dim=-1).numpy()

    crossings = {"no point inside": 0, "point inside": 0, "wholly past": 0}
    for name, kind, poses, step in sweeps:
        points = borders[name]
        line = LineString(points)
        distance, gradient = measure(points, poses)
        segments = [points[i : i + 2] for i in range(len(points) - 1)]
        per_segment = np.stack([measure(segment, poses)[0] for segment in segments])
        assert np.abs(np.diff(distance)).max() <= step + exact, (name, kind)
        for index, (x, y, heading) in enumerate(poses):
            box = footprint(x, y, heading)
            reference, value = line.distance(box), distance[index]
            if reference > touch:
                assert value == pytest.approx(reference, abs=exact), (name, kind, index)
            if abs(value) > touch:
                assert line.intersects(box) == (value <= 0.0), (name, kind, index)
            if line.intersects(box.buffer(-touch)):
                assert value < -touch, (name, kind, index)
            if value >= -touch:
                if value > touch and kind == "lateral" and y > 5.0:
                    crossings["wholly past"] += 1
                continue
            inside = any(box.contains(LineString([p, p]).centroid) for p in points)
            crossings["point inside" if inside else "no point inside"] += 1
            assert gradient[index] == pytest.approx(1.0, abs=1e-6), (name, kind, index)
            deepest = int(np.argmin(per_segment[:, index]))
            start, end = np.array(segments[deepest])
            normal = np.array([start[1] - end[1], end[0] - start[0]]) / np.linalg.norm(end - start)
            forward = np.array([math.cos(heading), math.sin(heading)])
            sides = (forward, np.array([-forward[1], forward[0]]))
            segment = LineString(segments[deepest])
            moves = [sign * axis for axis in (*sides, normal) for sign in (1.0, -1.0)]
            depth = -value
            separated = [
                segment.distance(translate(box, *(move * depth * (1 + depth_rel))))
                for move in moves
            ]
            assert any(0.0 < gap <= 2 * depth_rel * depth for gap in separated), (name, kind, index)
            assert all(
                segment.intersects(translate(box, *(move * depth * (1 - depth_rel))))
                for move in moves
            ), (name, kind, index)
    assert all(count > 0 for count in crossings.values()), crossings

    pose = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]], dtype=torch.float64)
    offset, length, width = (
        torch.tensor([[value]], dtype=torch.float64) for value in (1.0, 4.0, 2.0)
    )

    def distance(points: list, valid: list) -> float:
        points = torch.tensor(points, dtype=torch.float64).reshape(1, 1, -1, 2)
        valid = torch.tensor(valid).reshape(1, 1, -1)
        moved = pose.clone().requires_grad_()
        value = box_border_distance(moved, offset, length, width, points, valid)
        value.sum().backward()
        assert torch.isfinite(moved.grad).all()
        return float(value)

    assert distance([[-5.0, 3.0], [5.0, 3.0], [9.0, -9.0]], [True, True, False]) == 2.0
    assert (
        distance([[-5.0, 3.0], [5.0, 3.0], [0.0, 0.0], [0.0, 0.0]], [True, True, False, False])
        == 2.0
    )
    assert distance([[-5.0, 3.0], [-5.0, 3.0], [5.0, 3.0]], [True] * 3) == pytest.approx(2.0)
    inside = [[1.0, 0.0], [1.5, 0.0], [9.0, 9.0]]
    assert math.isinf(distance(inside, [True, False, False]))
    for shape in ((1, 2, 0), (1, 2, 1), (1, 0, 3)):
        empty = torch.zeros((*shape, 2), dtype=torch.float64)
        none = torch.zeros(shape, dtype=torch.bool)
        assert math.isinf(float(box_border_distance(pose, offset, length, width, empty, none)))
    border = torch.tensor([[[[-5.0, 3.0], [5.0, 3.0]]]], dtype=torch.float64)
    present = torch.ones(1, 1, 2, dtype=torch.bool)
    no_steps = box_border_distance(
        pose[:, :0], offset[:, :0], length[:, :0], width[:, :0], border, present
    )
    assert no_steps.shape == (1, 0)


def test_lateral_room_is_the_gap_to_lines_alongside_the_box_and_negative_through_it():
    # A 4 m x 2 m box at the origin facing +x; lane lines at y = 2 (left) and y = -1.5 (right) running along it.
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    starts = torch.tensor([[[-10.0, 2.0], [-10.0, -1.5]]], dtype=torch.float64)
    ends = torch.tensor([[[10.0, 2.0], [10.0, -1.5]]], dtype=torch.float64)
    valid = torch.ones(1, 2, dtype=torch.bool)
    room = box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, starts, ends, valid)
    assert room[0].tolist() == pytest.approx([1.0, 0.5])
    # Only the part alongside the box counts: a line that bends in beyond the box's length does not.
    bent_starts = torch.tensor([[[-10.0, 2.0], [2.0, 2.0]]], dtype=torch.float64)
    bent_ends = torch.tensor([[[2.0, 2.0], [6.0, 1.0]]], dtype=torch.float64)
    room = box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, bent_starts, bent_ends, valid)
    assert room[0, 0].item() == pytest.approx(1.0)
    assert room[0, 1].item() == math.inf
    # A line through the box leaves no room on either side; an invalid segment is ignored.
    through = torch.tensor([[[0.5, -3.0], [-10.0, 2.0]]], dtype=torch.float64)
    through_ends = torch.tensor([[[0.5, 3.0], [10.0, 2.0]]], dtype=torch.float64)
    room = box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, through, through_ends, valid)
    assert (room < 0).all()
    room = box_lateral_room(
        pose, 0.0 * one, 4.0 * one, 2.0 * one, through, through_ends, torch.tensor([[False, True]])
    )
    assert room[0, 0].item() == pytest.approx(1.0)
    # A line on the box's axis is through it on both sides; one through its left half only leaves the right free.
    on_axis = torch.tensor([[[-10.0, 0.0], [-10.0, 0.5]]], dtype=torch.float64)
    on_axis_ends = torch.tensor([[[10.0, 0.0], [10.0, 0.5]]], dtype=torch.float64)
    only = torch.tensor([[True, False]])
    room = box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, on_axis, on_axis_ends, only)
    assert room[0].tolist() == pytest.approx([-1.0, -1.0])
    room = box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, on_axis, on_axis_ends, ~only)
    assert room[0].tolist() == [pytest.approx(-0.5), math.inf]
    # A line touching the box's front line (x = 2) with one end is alongside it, whichever way it runs from there.
    touching = torch.tensor([[[2.0, 3.0], [2.0, 3.0]]], dtype=torch.float64)
    touching_ends = torch.tensor([[[5.0, 3.0], [2.0, 5.0]]], dtype=torch.float64)
    for only in (torch.tensor([[True, False]]), torch.tensor([[False, True]])):
        room = box_lateral_room(
            pose, 0.0 * one, 4.0 * one, 2.0 * one, touching, touching_ends, only
        )
        assert room[0].tolist() == [pytest.approx(2.0), math.inf]
    # One just past the front line is not.
    past = torch.tensor([[[2.001, 3.0], [2.001, 3.0]]], dtype=torch.float64)
    room = box_lateral_room(
        pose, 0.0 * one, 4.0 * one, 2.0 * one, past, touching_ends + 0.001, valid
    )
    assert room[0].tolist() == [math.inf, math.inf]


def test_lateral_room_turns_with_the_box_and_follows_its_centre_offset():
    # Turned 90 degrees (facing +y) with its centre 1 m ahead of the pose: its left is -x.
    pose = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    starts = torch.tensor([[[-3.0, -10.0], [3.0, -10.0]]], dtype=torch.float64)
    ends = torch.tensor([[[-3.0, 10.0], [3.0, 10.0]]], dtype=torch.float64)
    valid = torch.ones(1, 2, dtype=torch.bool)
    room = box_lateral_room(pose, 1.0 * one, 4.0 * one, 2.0 * one, starts, ends, valid)
    assert room[0].tolist() == pytest.approx([2.0, 2.0])
    # A short line beside the box but past its front (y > 3) is not alongside it.
    short = torch.tensor([[[-1.5, 3.5], [3.0, -10.0]]], dtype=torch.float64)
    short_ends = torch.tensor([[[-1.5, 5.0], [3.0, 10.0]]], dtype=torch.float64)
    room = box_lateral_room(pose, 1.0 * one, 4.0 * one, 2.0 * one, short, short_ends, valid)
    assert room[0, 0].item() == math.inf


def test_boxes_near_keeps_every_pair_box_clearance_puts_within_the_distance():
    generator = torch.Generator().manual_seed(0)
    xy = torch.rand(2, 4000, 2, generator=generator, dtype=torch.float64) * 30 - 15
    heading = torch.rand(2, 4000, generator=generator, dtype=torch.float64) * 2 * math.pi
    pose = torch.cat((xy, heading.cos()[..., None], heading.sin()[..., None]), -1)
    size = torch.rand(2, 4000, 2, generator=generator, dtype=torch.float64) * 4 + 0.5
    first, second = box_corners(pose, torch.zeros_like(heading), size[..., 0], size[..., 1])
    clearance = box_clearance(first, second)
    near = boxes_near(first, second, 2.0)
    assert (clearance < 2.0).any() and not near.all()
    assert near[clearance < 2.0].all()
    assert bool(boxes_near(_box(0, 0, 0, 4, 2), _box(5.5, 0, 0, 4, 2), 2.0))
    assert not bool(boxes_near(_box(0, 0, 0, 4, 2), _box(20, 0, 0, 4, 2), 2.0))


def _random_boxes(count, generator):
    xy = torch.rand(count, 2, generator=generator, dtype=torch.float64) * 30 - 15
    heading = torch.rand(count, generator=generator, dtype=torch.float64) * 2 * math.pi
    pose = torch.cat((xy, heading.cos()[:, None], heading.sin()[:, None]), -1)
    size = torch.rand(count, 2, generator=generator, dtype=torch.float64) * 4 + 0.5
    return box_corners(pose, torch.zeros_like(heading), size[:, 0], size[:, 1])


def test_grouped_clearance_is_the_smallest_of_each_groups_pairs_and_inf_without_one():
    generator = torch.Generator().manual_seed(1)
    first, second = _random_boxes(6, generator), _random_boxes(9, generator)
    measured = torch.rand(6, 9, generator=generator) < 0.4
    measured[2] = False
    owner = torch.tensor([0, 0, 1, 1, 2, 3])
    one, other = torch.nonzero(measured, as_tuple=True)
    smallest = grouped_box_clearance(first, second, one, other, owner[one], 5)
    dense = box_clearance(first[:, None], second[None]).masked_fill(~measured, math.inf)
    expected = torch.stack(
        [
            dense[owner == g].amin()
            if (owner == g).any()
            else torch.tensor(math.inf, dtype=torch.float64)
            for g in range(5)
        ]
    )
    assert torch.equal(smallest, expected)
    assert math.isinf(smallest[4]) and smallest.dtype == torch.float64


def test_grouped_clearance_of_no_pair_is_inf_for_every_group():
    boxes = _random_boxes(3, torch.Generator().manual_seed(2))
    none = torch.zeros(0, dtype=torch.long)
    assert torch.equal(
        grouped_box_clearance(boxes, boxes, none, none, none, 2),
        torch.full((2,), math.inf, dtype=torch.float64),
    )


def test_grouped_clearance_in_chunks_equals_one_call(monkeypatch):
    generator = torch.Generator().manual_seed(3)
    first, second = _random_boxes(40, generator), _random_boxes(50, generator)
    one, other = (torch.randint(0, n, (1000,), generator=generator) for n in (40, 50))
    group = torch.randint(0, 7, (1000,), generator=generator)
    whole = grouped_box_clearance(first, second, one, other, group, 7)
    monkeypatch.setattr(boxes_module, "PAIR_CHUNK", 64)
    assert torch.equal(grouped_box_clearance(first, second, one, other, group, 7), whole)


def test_boxes_near_broadcasts_every_box_against_every_other():
    generator = torch.Generator().manual_seed(1)
    xy = torch.rand(70, 2, generator=generator, dtype=torch.float64) * 30 - 15
    heading = torch.rand(70, generator=generator, dtype=torch.float64) * 2 * math.pi
    pose = torch.cat((xy, heading.cos()[..., None], heading.sin()[..., None]), -1)
    corners = box_corners(pose, torch.zeros(70, dtype=torch.float64), heading + 2, heading + 1)
    first, second = corners[:30], corners[30:]
    near = boxes_near(first[:, None], second[None], 2.0)
    assert near.shape == (30, 40)
    pairs = boxes_near(
        first[:, None].expand(30, 40, 4, 2).reshape(-1, 4, 2),
        second[None].expand(30, 40, 4, 2).reshape(-1, 4, 2),
        2.0,
    )
    assert near.flatten().tolist() == pairs.tolist()
    assert near[box_clearance(first[:, None], second[None]) < 2.0].all()


def test_ego_shape_corners_place_the_box_of_an_ego_shape_at_base_link_poses():
    """The box of an `EgoShape` at `[x, y, yaw]` poses; integer poses are promoted, not
    truncated; a shape with base_link off the rear axle, or without it stated, is refused."""
    from t4scene.data.ego import EgoShape

    from e2e_devkit.geometry.boxes import ego_shape_corners

    shape = EgoShape(
        length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0, base_link_to_rear_axle=0.0
    )
    corners = ego_shape_corners(torch.zeros(3, dtype=torch.float64), shape)
    assert corners.amin(0).tolist() == [-1.0, -1.0] and corners.amax(0).tolist() == [3.0, 1.0]
    fractional = EgoShape(
        length=4.6, width=1.9, wheel_base=2.7, base_link_to_front=3.8, base_link_to_rear_axle=0.0
    )
    whole = ego_shape_corners(torch.zeros(1, 3, dtype=torch.int64), fractional)
    assert whole.dtype == torch.float64
    torch.testing.assert_close(whole[0, 0], torch.tensor([3.8, 0.95], dtype=torch.float64))
    torch.testing.assert_close(
        whole, ego_shape_corners(torch.zeros(1, 3, dtype=torch.float64), fractional)
    )
    off_axle = EgoShape(
        length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=2.0, base_link_to_rear_axle=1.0
    )
    with pytest.raises(ValueError, match="base_link_to_rear_axle must be 0"):
        ego_shape_corners(torch.zeros(3), off_axle)
    unstated = EgoShape(length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0)
    with pytest.raises(ValueError, match="base_link_to_rear_axle"):
        ego_shape_corners(torch.zeros(3), unstated)
