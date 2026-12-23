"""Point-in-polygon on hand-computed cases (convex, concave, holes, padding edges), segments against rings, ring areas, self-intersection and the area of convex rings inside polygons."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import torch
from shapely import affinity

from e2e_devkit.geometry import polygons
from e2e_devkit.geometry.polygons import (
    convex_areas_inside,
    points_in_polygons,
    polygon_edges,
    polygons_containing,
    polygons_distance,
    ray_crossings,
    segments_intersect_rings,
    self_intersects,
    signed_area,
    union_outline,
)


def padded(*rings: list[list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Rings as points `(N, P, 2)` padded with zeros, and their point counts."""
    size = max(len(ring) for ring in rings)
    points = torch.zeros(len(rings), size, 2, dtype=torch.float64)
    for i, ring in enumerate(rings):
        points[i, : len(ring)] = torch.tensor(ring, dtype=torch.float64)
    return points, torch.tensor([len(ring) for ring in rings])


def test_ring_areas_are_signed_by_orientation():
    square = [[0, 0], [2, 0], [2, 2], [0, 2]]
    points, count = padded(square, square[::-1], [[0, 0], [3, 0], [0, 1]])
    assert signed_area(points, count).tolist() == [4.0, -4.0, 1.5]


def test_a_small_ring_keeps_its_area_at_map_coordinates():
    centimetre = [[0, 0], [0.01, 0], [0.01, 0.01], [0, 0.01]]
    points, count = padded(centimetre)
    at_map = points + torch.tensor([500000.0, 4000000.0], dtype=torch.float64)
    torch.testing.assert_close(
        signed_area(at_map, count), signed_area(points, count), rtol=1e-6, atol=0
    )


def test_rings_and_polylines_meeting_themselves():
    bowtie = [[0, 0], [2, 2], [2, 0], [0, 2]]
    square = [[0, 0], [2, 0], [2, 2], [0, 2]]
    # The fifth vertex touches the first edge.
    touching = [[0, 0], [4, 0], [4, 2], [2, 2], [2, 0], [1, 1], [0, 2]]
    points, count = padded(bowtie, square, touching)
    rings = self_intersects(points, count, closed=True, touching=True)
    crossings = self_intersects(points, count, closed=True, touching=False)
    # Open: the square's last edge back to the start is not there, the bowtie still crosses.
    paths = self_intersects(points, count, closed=False, touching=False)
    assert rings.tolist() == [True, False, True]
    assert crossings.tolist() == [True, False, False]
    assert paths.tolist() == [True, False, False]


def test_segments_against_a_ring_match_shapely_including_touching_and_containment():
    rng = np.random.default_rng(100)
    starts, ends = rng.uniform(-3, 3, (2, 200, 2))
    starts[:4] = [[-2, 0], [-1, 1], [0, 0], [2, 2]]
    ends[:4] = [[2, 0], [1, 1], [0.5, 0.5], [3, 3]]
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    actual = segments_intersect_rings(
        torch.from_numpy(starts), torch.from_numpy(ends), torch.from_numpy(ring)
    )
    expected = [
        shapely.intersects(shapely.LineString([a, b]), shapely.Polygon(ring))
        for a, b in zip(starts, ends, strict=True)
    ]
    assert actual.tolist() == expected
    broadcast = segments_intersect_rings(
        torch.from_numpy(starts)[None],
        torch.from_numpy(ends)[None],
        torch.from_numpy(ring)[None, None].expand(3, 1, 4, 2),
    )
    assert torch.equal(broadcast, actual.expand(3, -1))


def test_ray_crossings_mark_each_edge_the_x_ray_crosses():
    square = torch.tensor([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]], dtype=torch.float64)
    points = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [3.0, 1.0]], dtype=torch.float64)
    crossed = ray_crossings(points[:, None], square, square.roll(-1, 0))
    assert crossed.tolist() == [
        [False, True, False, False],
        [False, True, False, True],
        [False, False, False, False],
    ]


def ring_edges(*rings: list[list[float]], edges: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The edges of closed rings, as one polygon padded with collapsed edges to `edges`."""
    starts, ends = [], []
    for ring in rings:
        closed = np.asarray(ring + ring[:1], dtype=np.float64)
        starts.extend(closed[:-1])
        ends.extend(closed[1:])
    while len(starts) < edges:
        starts.append(np.zeros(2))
        ends.append(np.zeros(2))
    return torch.tensor(np.asarray([starts])), torch.tensor(np.asarray([ends]))


def test_convex_concave_and_holed_polygons():
    points = torch.tensor(
        [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [0.5, 1.5], [1.5, 1.5], [-1.0, 0.0]],
        dtype=torch.float64,
    )
    square = ring_edges([[0, 0], [2, 0], [2, 2], [0, 2]], edges=12)
    # An L: the square without its top-right quarter.
    ell = ring_edges([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], edges=12)
    holed = ring_edges(
        [[0, 0], [2, 0], [2, 2], [0, 2]], [[0.8, 0.8], [1.2, 0.8], [1.2, 1.2], [0.8, 1.2]], edges=12
    )
    starts = torch.cat((square[0], ell[0], holed[0]))
    ends = torch.cat((square[1], ell[1], holed[1]))
    inside = points_in_polygons(points[None], starts[:, None], ends[:, None])
    assert inside.tolist() == [
        [True, False, False, True, True, False],
        [False, False, False, True, False, False],
        [False, False, False, True, True, False],
    ]


@pytest.mark.parametrize("budget", [polygons.MAX_POINT_SEGMENT_PAIRS, 40, 3])
def test_distance_to_a_union_of_padded_rings_matches_shapely(monkeypatch, budget):
    """Two overlapping lanelet-like rings (one concave, the other padded shorter) and a self-crossing one, read as the loops it makes: the distance of a grid of points to their union is shapely's repaired union, zero inside either, in one chunk or many."""
    monkeypatch.setattr(polygons, "MAX_POINT_SEGMENT_PAIRS", budget)
    first = [[0, 0], [10, 0], [10, 4], [5, 2], [0, 4]]
    second = [[8, 1], [16, 1], [16, 5], [8, 5]]
    bowtie = [[20, 0], [24, 4], [24, 0], [20, 4]]
    points, count = padded(first, second, bowtie)
    starts, ends, valid = polygon_edges(points, count)
    xs, ys = torch.meshgrid(torch.linspace(-3, 27, 61), torch.linspace(-3, 8, 23), indexing="ij")
    query = torch.stack((xs, ys), -1).reshape(-1, 2).double()
    union = shapely.union_all(
        [
            shapely.Polygon(first),
            shapely.Polygon(second),
            shapely.make_valid(shapely.Polygon(bowtie)),
        ]
    )
    expected = shapely.distance(union, shapely.points(query.numpy()))
    np.testing.assert_allclose(
        polygons_distance(query, starts, ends, valid).numpy(), expected, atol=1e-12
    )


def test_polygons_containing_gives_the_pairs_of_the_full_ray_cast():
    generator = np.random.default_rng(0)
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], dtype=float)
    triangle = np.array([[2, 2], [9, 2], [2, 9], [2, 2], [2, 2]], dtype=float)  # padded
    rings = torch.from_numpy(np.stack([square, triangle, square + 20]))
    starts, ends = rings[:, :-1], rings[:, 1:]
    points = torch.from_numpy(generator.uniform(-2, 25, (400, 2)))
    point, polygon = polygons_containing(points, starts, ends)
    expected = points_in_polygons(points[:, None], starts[None], ends[None]).nonzero(as_tuple=True)
    assert torch.equal(torch.stack([point, polygon]), torch.stack(expected))
    for max_pairs in (1, 7, 30):  # a point at a time, and chunks cutting through the points
        chunked = polygons_containing(points, starts, ends, max_pairs=max_pairs)
        assert torch.equal(torch.stack(chunked), torch.stack(expected))


def oriented_edges(region) -> tuple[torch.Tensor, torch.Tensor]:
    """The edges of every ring of a shapely (multi)polygon, interiors on their left."""
    rings = shapely.get_rings(shapely.get_parts(shapely.orient_polygons(region)))
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[1:] == ring[:-1]
    return torch.from_numpy(xy[:-1][same]), torch.from_numpy(xy[1:][same])


def test_the_area_of_boxes_inside_polygons_matches_shapely():
    """Boxes inside, outside, across edges and over holes of two separate holed polygons, near the origin and at map coordinates: shapely's intersection areas."""
    holed = shapely.Polygon(
        [[0, 0], [30, 0], [30, 12], [18, 6], [0, 12]], holes=[[[4, 2], [9, 2], [9, 5], [4, 5]]]
    )
    region = shapely.union_all([holed, shapely.Polygon([[40, 0], [55, 0], [55, 9], [40, 9]])])
    region = region.buffer(0.3)  # rounded corners: many short edges, as a widened lane has
    rng = np.random.default_rng(0)
    centres = rng.uniform([-5, -5], [60, 15], size=(300, 2))
    headings = rng.uniform(-np.pi, np.pi, 300)
    length, width = rng.uniform(1, 8, 300), rng.uniform(1, 3, 300)
    local = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / 2  # counter-clockwise
    box = local[None] * np.stack([length, width], -1)[:, None]
    rotation = np.stack(
        [np.cos(headings), -np.sin(headings), np.sin(headings), np.cos(headings)], -1
    )
    corners = np.einsum("nij,nkj->nki", rotation.reshape(-1, 2, 2), box) + centres[:, None]
    for offset in (0.0, 90_000.0):  # map coordinates need float64 and a local origin
        moved = affinity.translate(region, offset, offset)
        starts, ends = oriented_edges(moved)
        shifted = corners + offset
        expected = shapely.area(shapely.intersection(shapely.polygons(shifted), moved))
        got = convex_areas_inside(torch.from_numpy(shifted), starts, ends).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-8)
    assert 0 < (expected > 0).sum() < len(expected)  # some boxes overlap, some do not
    assert ((expected > 0) & (expected < shapely.area(shapely.polygons(corners)) - 1e-9)).sum() > 20


def test_a_box_edge_along_a_polygon_edge_keeps_the_area_on_its_own_side():
    """Boxes with an edge exactly on a lane's edge, inside and outside it, with two edges on it, equal to it, and touching it at a corner: the area inside is the overlap's."""
    lane = lambda x0: oriented_edges(shapely.box(x0, -2, 20, 2))  # noqa: E731
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]  # noqa: E731
    rings = torch.tensor(
        [
            box(0, -1, 4, 1),
            box(0, 0, 4, 2),
            box(0, -4, 4, -2),
            box(0, -2, 4, 2),
            box(16, 0, 20, 2),
            box(20, 2, 24, 4),
            box(-4, -1, 0, 1),
        ],
        dtype=torch.float64,
    )
    for x0, expected in ((-5, [8, 8, 0, 16, 8, 0, 8]), (0, [8, 8, 0, 16, 8, 0, 0])):
        starts, ends = lane(x0)
        for shift in (0.0, 90_000.0):
            got = convex_areas_inside(rings + shift, starts + shift, ends + shift)
            torch.testing.assert_close(got, torch.tensor(expected, dtype=torch.float64))
    whole = torch.tensor([box(0, -2, 20, 2)], dtype=torch.float64)
    torch.testing.assert_close(
        convex_areas_inside(whole, *lane(0)), torch.tensor([80.0], dtype=torch.float64)
    )


def test_boxes_on_a_grid_shared_with_the_polygons_read_shapelys_areas():
    """Boxes and holed, notched polygons with every coordinate on one integer grid, so edges lie along each other and vertices coincide or sit on edges all the time, at every quarter turn of the grid: shapely's intersection areas."""
    region = shapely.union_all(
        [
            shapely.Polygon(
                [[0, 0], [12, 0], [12, 4], [8, 4], [8, 8], [0, 8]],
                holes=[[[2, 2], [5, 2], [5, 5], [2, 5]]],
            ),
            shapely.box(14, 0, 18, 6),
        ]
    )
    rng = np.random.default_rng(3)
    low = rng.integers(-2, 17, size=(600, 2))
    size = rng.integers(1, 6, size=(600, 2))
    x0, y0, x1, y1 = low[:, 0], low[:, 1], low[:, 0] + size[:, 0], low[:, 1] + size[:, 1]
    corners = np.stack(
        [np.stack(c, -1) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], axis=1
    ).astype(np.float64)
    diamonds = np.stack(
        [np.stack(c, -1) for c in ((x0 + 1, y0), (x0 + 2, y0 + 1), (x0 + 1, y0 + 2), (x0, y0 + 1))],
        axis=1,
    ).astype(np.float64)
    rings = np.concatenate([corners, diamonds])
    # Whole turns of the grid keep every coincidence exact, and meet each tie from another side.
    for turn in ([1, 0, 0, 1], [0, -1, 1, 0], [-1, 0, 0, -1], [0, 1, -1, 0]):
        turned = affinity.affine_transform(region, [*turn, 0, 0])
        moved = rings @ np.array(turn, dtype=np.float64).reshape(2, 2).T
        starts, ends = oriented_edges(turned)
        expected = shapely.area(shapely.intersection(shapely.polygons(moved), turned))
        got = convex_areas_inside(torch.from_numpy(moved), starts, ends).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-9, err_msg=str(turn))
    assert ((expected > 0) & (expected < shapely.area(shapely.polygons(rings)))).sum() > 100


@pytest.mark.gpu
def test_the_area_of_boxes_inside_polygons_is_the_same_on_cuda():
    region = shapely.Polygon(
        [[0, 0], [10, 0], [10, 10], [0, 10]], holes=[[[4, 4], [6, 4], [6, 6], [4, 6]]]
    )
    starts, ends = oriented_edges(region.buffer(0.5))
    generator = torch.Generator().manual_seed(1)
    centres = torch.rand(500, 1, 2, generator=generator, dtype=torch.float64) * 14 - 2
    local = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=torch.float64)
    rings = centres + local * 1.5
    cpu = convex_areas_inside(rings, starts, ends)
    gpu = convex_areas_inside(rings.cuda(), starts.cuda(), ends.cuda()).cpu()
    torch.testing.assert_close(gpu, cpu, atol=1e-9, rtol=0)


def test_boxes_wholly_inside_outside_or_over_a_hole():
    """A box wholly inside reads its area, one outside 0, one over a hole the part around it."""
    region = shapely.Polygon(
        [[0, 0], [10, 0], [10, 10], [0, 10]], holes=[[[4, 4], [6, 4], [6, 6], [4, 6]]]
    )
    starts, ends = oriented_edges(region)
    square = lambda x, y, s: [[x + s, y + s], [x - s, y + s], [x - s, y - s], [x + s, y - s]]  # noqa: E731
    rings = torch.tensor(
        [square(2, 2, 1), square(20, 20, 1), square(5, 5, 2), square(10, 5, 1)], dtype=torch.float64
    )
    torch.testing.assert_close(
        convex_areas_inside(rings, starts, ends),
        torch.tensor([4.0, 0.0, 12.0, 2.0], dtype=torch.float64),
    )


def _ring_edges(rings: list[list[list[float]]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed rings as edges `(K, E, 2)`, shorter ones padded with edges collapsed onto their last point."""
    size = max(len(ring) for ring in rings)
    starts = torch.zeros(len(rings), size, 2, dtype=torch.float64)
    ends = torch.zeros_like(starts)
    for i, ring in enumerate(rings):
        points = torch.tensor(ring, dtype=torch.float64)
        starts[i], ends[i] = points[-1], points[-1]
        starts[i, : len(ring)], ends[i, : len(ring)] = points, points.roll(-1, dims=0)
    return starts, ends


def test_the_outline_of_a_union_of_polygons_matches_shapely():
    square = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]]
    cases = {
        "apart": [square, [[20.0, 0.0], [24.0, 0.0], [22.0, 3.0]]],
        "across": [square, [[4.0, -2.0], [7.0, -2.0], [7.0, 6.0], [4.0, 6.0]]],
        "corner over corner": [square, [[8.0, 2.0], [14.0, 2.0], [14.0, 7.0], [8.0, 7.0]]],
        "one inside the other": [square, [[2.0, 1.0], [5.0, 1.0], [5.0, 3.0]]],
        "neighbours with other vertices": [
            square,
            [[10.0, 1.0], [15.0, 1.0], [15.0, 3.0], [10.0, 3.0]],
        ],
        "three in a row": [
            square,
            [[10.0, 0.0], [20.0, 0.0], [20.0, 4.0], [10.0, 4.0]],
            [[20.0, 0.0], [30.0, 0.0], [30.0, 4.0], [20.0, 4.0]],
        ],
    }
    for name, rings in cases.items():
        expected = shapely.union_all([shapely.Polygon(ring) for ring in rings]).boundary
        whole = union_outline(*_ring_edges(rings))
        # Chunked down to a few edge pairs at a time, it draws the same outline.
        for starts, ends in (whole, union_outline(*_ring_edges(rings), max_pairs=64)):
            drawn = shapely.union_all(shapely.linestrings(torch.stack((starts, ends), 1).numpy()))
            length = torch.linalg.vector_norm(ends - starts, dim=-1).sum().item()
            assert length == pytest.approx(expected.length), name
            assert drawn.symmetric_difference(expected).length == pytest.approx(0.0, abs=1e-9), name
    none = torch.zeros(0, 4, 2, dtype=torch.float64)
    assert [edge.shape for edge in union_outline(none, none)] == [(0, 2), (0, 2)]


def test_a_seam_goes_and_a_duplicate_stays_once_in_the_outline():
    square = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]]
    beside = [[10.0, 0.0], [20.0, 0.0], [20.0, 4.0], [10.0, 4.0]]
    starts, ends = union_outline(*_ring_edges([square, beside, square]))
    edges = sorted(zip(map(tuple, starts.tolist()), map(tuple, ends.tolist()), strict=True))
    assert (
        len(edges) == 6
    )  # the rectangle of both, the seam at x = 10 gone, the duplicate's edges once
    assert not any(a[0] == 10.0 and b[0] == 10.0 for a, b in edges)
