"""Which lanes of a native map contain points or lie near a ring, how close their centrelines come to an axis, the outline of lanes (e2e_devkit.maps.lane_queries), and the drivable-area test of `MapQueries.covered`."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import torch
from lanelet2.core import (
    AttributeMap,
    Lanelet,
    LaneletMap,
    LineString3d,
    Point3d,
    TrafficLight,
    getId,
)
from t4scene import T4Frame
from t4scene.data.map import MapData

from e2e_devkit.geometry.boxes import box_lateral_room
from e2e_devkit.maps.frames import origin_matrix
from e2e_devkit.maps.lane_queries import (
    lane_centres_beside,
    lane_edges,
    lanes_containing,
    lanes_near,
    lanes_union_outline,
)
from e2e_devkit.maps.queries import map_queries


def native_road():
    """One 4 m wide lane (ID 20) along +x from (100, 100) to (120, 100.5), with a stop line and a traffic light (e2e-devkit's test map)."""

    def point(identity, x, y):
        return Point3d(identity, x, y, 3)

    left = LineString3d(
        10, [point(1, 100, 102), point(2, 120, 102)], AttributeMap({"type": "line_thin"})
    )
    right = LineString3d(
        11, [point(3, 100, 98), point(4, 120, 98)], AttributeMap({"type": "line_thin"})
    )
    lane = Lanelet(20, left, right, AttributeMap({"subtype": "road"}))
    lane.centerline = LineString3d(12, [point(5, 100, 100), point(6, 120, 100.5)])
    stop = LineString3d(13, [point(7, 109, 98), point(8, 109, 102)])
    bulb = LineString3d(14, [point(9, 150, 103), point(15, 150, 104)])
    lane.addRegulatoryElement(TrafficLight(30, AttributeMap(), [bulb], stop))
    native = LaneletMap()
    native.add(lane)
    native.add(point(40, 108, 100))
    return native


def _lane(identity, left, right):
    """A vehicle lane (subtype road) between `left` and `right`."""
    return Lanelet(identity, left, right, AttributeMap({"subtype": "road"}))


def test_a_point_inside_a_lane_gets_its_id_and_its_centreline_heading():
    hits = lanes_containing(
        lane_edges(MapData(native_road(), scope="full", has_elevation=False)),
        [[105.0, 105.0], [110.0, 100.0]],
    )
    assert hits.point_index.tolist() == [1]
    assert hits.lane_ids.tolist() == [20]
    np.testing.assert_allclose(hits.headings, [[20.0, 0.5] / np.hypot(20.0, 0.5)])


def test_a_point_where_lanes_overlap_lies_in_each_of_them():
    def boundary(xs, y):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x in xs])

    native = LaneletMap()
    native.add(_lane(31, boundary((0, 10), 2), boundary((0, 10), -2)))
    native.add(_lane(32, boundary((15, 5), -1), boundary((15, 5), 3)))  # opposite direction
    hits = lanes_containing(
        lane_edges(MapData(native, scope="full", has_elevation=False)),
        [[7.0, 0.0], [2.0, 0.0], [12.0, 1.0]],
    )
    assert sorted(zip(hits.point_index.tolist(), hits.lane_ids.tolist(), strict=True)) == [
        (0, 31),
        (0, 32),
        (1, 31),
        (2, 32),
    ]
    headings = dict(
        zip(
            zip(hits.point_index.tolist(), hits.lane_ids.tolist(), strict=True),
            hits.headings,
            strict=True,
        )
    )
    np.testing.assert_allclose(
        [headings[0, 31], headings[0, 32]], [[1.0, 0.0], [-1.0, 0.0]], atol=1e-12
    )


def test_only_the_lanes_asked_for_are_tested_and_their_pairs_are_the_whole_maps():
    def boundary(xs, y):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x in xs])

    native = LaneletMap()
    native.add(_lane(31, boundary((0, 10), 2), boundary((0, 10), -2)))
    native.add(_lane(32, boundary((15, 5), -1), boundary((15, 5), 3)))  # opposite direction
    data = MapData(native, scope="full", has_elevation=False)
    points = [[7.0, 0.0], [2.0, 0.0], [12.0, 1.0]]
    whole = lanes_containing(lane_edges(data), points)
    for wanted in ([32], [31], [32, 31, 32], []):
        hits = lanes_containing(lane_edges(data), points, lane_ids=wanted)
        kept = np.isin(whole.lane_ids, wanted)
        order = np.lexsort((hits.lane_ids, hits.point_index))
        expected = np.lexsort((whole.lane_ids[kept], whole.point_index[kept]))
        assert hits.point_index[order].tolist() == whole.point_index[kept][expected].tolist()
        assert hits.lane_ids[order].tolist() == whole.lane_ids[kept][expected].tolist()
        np.testing.assert_array_equal(hits.headings[order], whole.headings[kept][expected])
    with pytest.raises(ValueError, match="not vehicle lanes of the map"):
        lanes_containing(lane_edges(data), points, lane_ids=[99])


def test_a_repeated_centreline_vertex_does_not_decide_the_heading():
    def line(points):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x, y in points])

    native = LaneletMap()
    lane = _lane(41, line([(-2, 0), (-2, 6)]), line([(2, 0), (2, 6)]))  # northbound
    lane.centerline = line([(0, 1), (0, 1), (0, 5)])
    native.add(lane)
    hits = lanes_containing(
        lane_edges(MapData(native, scope="full", has_elevation=False)), [[0.0, 0.5]]
    )
    assert hits.lane_ids.tolist() == [41]
    np.testing.assert_allclose(hits.headings, [[0.0, 1.0]], atol=1e-12)


def _three_lanes():
    """Two lanes side by side (31 left of 32, sharing their bound at y = 0) and 33 continuing 31 ahead."""

    def line(points):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x, y in points])

    shared = line([(0, 0), (10, 0)])
    left_31 = line([(0, 3.5), (10, 3.5)])
    native = LaneletMap()
    native.add(_lane(31, left_31, shared))
    native.add(_lane(32, shared, line([(0, -3.5), (10, -3.5)])))
    native.add(_lane(33, line([(10, 3.5), (20, 3.5)]), line([(10, 0), (20, 0)])))
    return MapData(native, scope="full", has_elevation=False)


def test_lanes_near_a_ring_are_those_within_the_radius_of_it():
    data = _three_lanes()
    footprint = [[2.0, 1.0], [6.0, 1.0], [6.0, 2.5], [2.0, 2.5]]  # inside lane 31
    assert sorted(lanes_near(lane_edges(data), footprint, 0.5).tolist()) == [31]
    assert sorted(lanes_near(lane_edges(data), footprint, 1.5).tolist()) == [31, 32]
    assert sorted(lanes_near(lane_edges(data), footprint, 4.5).tolist()) == [31, 32, 33]
    far = [[x + 1e3, y] for x, y in footprint]  # no lane's bounding box comes near
    assert lanes_near(lane_edges(data), far, 4.5).tolist() == []


def test_the_outline_of_lanes_drops_the_edges_they_share():
    data = _three_lanes()
    starts, ends = lanes_union_outline(
        lane_edges(data), [33, 31, 31], "cpu"
    )  # in any order, repeats counted once
    segments = {
        tuple(sorted([tuple(a), tuple(b)]))
        for a, b in zip(starts.tolist(), ends.tolist(), strict=True)
    }
    # The joint at x = 10 between 31 and 33 is gone; the bound 31 shares with 32 (not selected) stays.
    assert ((10.0, 0.0), (10.0, 3.5)) not in segments
    assert any(a[1] == 0.0 and b[1] == 0.0 for a, b in segments)
    xs = sorted({x for segment in segments for x, _ in segment})
    assert xs[0] == 0.0 and xs[-1] == 20.0


def test_lane_centres_beside_a_box_axis_measure_only_the_parts_alongside_it():
    data = _three_lanes()
    # An axis along y = 1 from x = 2 to 6: 31's centreline (y = 1.75) is 0.75 away, 32's (y = -1.75) 2.75 and
    # 33 (x from 10) has no part alongside.
    offset, heading = lane_centres_beside(
        lane_edges(data), [31, 32, 33], [0.0, 1.0, 1.0, 0.0], 2.0, 6.0
    )
    assert offset.tolist() == [pytest.approx(0.75), pytest.approx(2.75), float("inf")]
    np.testing.assert_allclose(heading[:2], [[1.0, 0.0], [1.0, 0.0]])
    # The IDs are looked up in any order, whatever order the map holds its lanes in.
    offset, _ = lane_centres_beside(lane_edges(data), [33, 31], [0.0, 1.0, 1.0, 0.0], 2.0, 6.0)
    assert offset.tolist() == [float("inf"), pytest.approx(0.75)]
    assert lane_centres_beside(lane_edges(data), [], [0.0, 1.0, 1.0, 0.0], 2.0, 6.0)[0].shape == (
        0,
    )
    # The pose's heading need not be a unit vector.
    offset, heading = lane_centres_beside(lane_edges(data), [31], [0.0, 1.0, 2.0, 0.0], 2.0, 6.0)
    assert offset.tolist() == [pytest.approx(0.75)]
    np.testing.assert_allclose(heading, [[1.0, 0.0]])
    # A centreline ending where the span begins touches it with one point, which counts: 33 starts at x = 10.
    offset, _ = lane_centres_beside(lane_edges(data), [31, 33], [0.0, 1.0, 1.0, 0.0], 10.0, 12.0)
    assert offset.tolist() == [pytest.approx(0.75), pytest.approx(0.75)]


def test_an_id_that_is_not_a_lane_of_the_map_raises_in_both_queries():
    data, empty = _three_lanes(), MapData(LaneletMap(), scope="full", has_elevation=False)
    for lane_ids, on in (([31, 99], data), ([31], empty)):
        with pytest.raises(ValueError, match="not vehicle lanes of the map"):
            lane_centres_beside(lane_edges(on), lane_ids, [0.0, 1.0, 1.0, 0.0], 2.0, 6.0)
        with pytest.raises(ValueError, match="not vehicle lanes of the map"):
            lanes_union_outline(lane_edges(on), lane_ids, "cpu")


def test_the_outline_of_no_lane_is_empty():
    data = _three_lanes()
    far = [[1e3, 0.0], [1e3 + 4.0, 0.0], [1e3 + 4.0, 2.0], [1e3, 2.0]]
    for lane_ids, on in (
        ([], data),
        (lanes_near(lane_edges(data), far, 1.0), data),
        ([], MapData(LaneletMap(), scope="full", has_elevation=False)),
    ):
        starts, ends = lanes_union_outline(lane_edges(on), lane_ids, "cpu")
        assert starts.shape == ends.shape == (0, 2)


def _outline_against_shapely(data, lane_ids):
    """The outline's length, and how much of it and of shapely's union boundary the other lacks."""
    starts, ends = lanes_union_outline(lane_edges(data), lane_ids, "cpu")
    drawn = shapely.union_all(shapely.linestrings(torch.stack((starts, ends), dim=1).numpy()))
    queries = map_queries(data)
    chosen = [
        p
        for lane_id, p in zip(queries.lane_ids, queries.lane_polygons, strict=True)
        if lane_id in lane_ids
    ]
    boundary = shapely.union_all(chosen).boundary
    return (
        float(torch.linalg.vector_norm(ends - starts, dim=-1).sum()),
        boundary.length,
        drawn.symmetric_difference(boundary).length,
    )


def test_the_outline_of_overlapping_lanes_is_cut_where_they_cross():
    def line(points):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x, y in points])

    native = LaneletMap()
    native.add(_lane(51, line([(0, 3.5), (10, 3.5)]), line([(0, 0), (10, 0)])))  # eastbound
    native.add(_lane(52, line([(5, 5), (5, -2)]), line([(8, 5), (8, -2)])))  # across it
    native.add(_lane(53, line([(9, 3.5), (14, 6)]), line([(9, 0), (14, 2.5)])))  # branching off it
    native.add(
        _lane(54, line([(4, 0), (10, 0)]), line([(4, -3.5), (10, -3.5)]))
    )  # below, from x = 4
    data = MapData(native, scope="full", has_elevation=False)
    for lane_ids in ([51, 52], [51, 53], [51, 54], [51, 52, 53, 54]):
        length, expected, differing = _outline_against_shapely(data, lane_ids)
        assert length == pytest.approx(expected)
        assert differing == pytest.approx(0.0, abs=1e-9)
    # The crossing lane's edges inside 51 are gone and 51's bounds are open between x = 5 and 8.
    starts, ends = lanes_union_outline(lane_edges(data), [51, 52], "cpu")
    middles = ((starts + ends) / 2).tolist()
    assert not any(0.0 < y < 3.5 and 0.0 < x < 10.0 for x, y in middles)
    assert not any(5.0 < x < 8.0 and y in (0.0, 3.5) for x, y in middles)


def _merge_as_maps_draw_it():
    """A merge with the defects of real maps, which draw each lane on its own: 71 runs east with 72 merging into it
    from its right, their common bound drawn twice with vertices that do not line up; 73 continues 71 from a joint
    with its own points; 74 lies left of 71 across a 9 cm gap."""

    def line(points):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x, y in points])

    native = LaneletMap()
    native.add(_lane(71, line([(0, 3.5), (20, 3.5)]), line([(0, 0), (7, 0), (20, 0)])))
    native.add(_lane(72, line([(0, 0), (12, 0), (20, 0)]), line([(0, -3.5), (20, -3.5)])))
    native.add(_lane(73, line([(20, 3.5), (40, 3.5)]), line([(20, 0), (40, 0)])))
    native.add(_lane(74, line([(0, 7.09), (20, 7.09)]), line([(0, 3.59), (9, 3.59), (20, 3.59)])))
    return MapData(native, scope="full", has_elevation=False)


def _room_at(data, lane_ids, x, y):
    """`[left, right]` room of a 4 m x 2 m box facing east at `(x, y)` in the outline of `lane_ids`."""
    starts, ends = lanes_union_outline(lane_edges(data), lane_ids, "cpu")
    one = torch.ones(1, dtype=torch.float64)
    pose = torch.tensor([[x, y, 1.0, 0.0]], dtype=torch.float64)
    valid = torch.ones(1, len(starts), dtype=torch.bool)
    return box_lateral_room(pose, 0.0 * one, 4.0 * one, 2.0 * one, starts[None], ends[None], valid)[
        0
    ]


def test_the_outline_of_a_merge_drawn_lane_by_lane_has_no_seam_and_keeps_a_gap():
    data = _merge_as_maps_draw_it()
    for lane_ids in ([71, 72], [71, 73], [71, 72, 73], [71, 74], [71, 72, 73, 74]):
        length, expected, differing = _outline_against_shapely(data, lane_ids)
        assert length == pytest.approx(expected)
        assert differing == pytest.approx(0.0, abs=1e-9)
    # The bound 71 and 72 share is inside their union although its vertices differ (x = 7 against x = 12), and so
    # is the joint to 73: a box in 71 has the whole of 72 to its right. One reaching past the joint (72 ends
    # there) is held by 73's right bound.
    starts, ends = lanes_union_outline(lane_edges(data), [71, 72, 73], "cpu")
    middles = ((starts + ends) / 2).tolist()
    assert not any(y == 0.0 and 0.0 < x < 20.0 for x, y in middles)
    assert not any(x == 20.0 and 0.0 < y < 3.5 for x, y in middles)
    assert _room_at(data, [71, 72, 73], 10.0, 1.75).tolist() == pytest.approx([0.75, 4.25])
    assert _room_at(data, [71, 72, 73], 17.9, 1.75).tolist() == pytest.approx([0.75, 4.25])
    assert _room_at(data, [71, 72, 73], 19.0, 1.75).tolist() == pytest.approx([0.75, 0.75])
    # The 9 cm between 71 and 74 is not part of either lane: both of its sides stay in the outline, and the room to
    # the left ends at 71's own bound instead of stepping over the gap into 74.
    starts, ends = lanes_union_outline(lane_edges(data), [71, 74], "cpu")
    heights = {round(y, 2) for (x, y) in ((starts + ends) / 2).tolist() if 0.0 < x < 20.0}
    assert {3.5, 3.59} <= heights
    assert _room_at(data, [71, 74], 10.0, 1.75).tolist() == pytest.approx([0.75, 0.75])


def test_the_outline_does_not_depend_on_the_other_lanes_of_the_map():
    """A long lane elsewhere in the map pads every lane to its length: the selected lanes' outline is drawn from their own edges."""

    def line(points):
        return LineString3d(getId(), [Point3d(getId(), float(x), float(y), 0) for x, y in points])

    def road(long_lane):
        native = LaneletMap()
        native.add(_lane(61, line([(0, 3.5), (10, 3.5)]), line([(0, 0), (10, 0)])))
        native.add(_lane(62, line([(5, 5), (5, -2)]), line([(8, 5), (8, -2)])))
        if long_lane:
            xs = np.linspace(100.0, 600.0, 1000)
            native.add(
                _lane(
                    63, line(zip(xs, xs * 0 + 3.5, strict=True)), line(zip(xs, xs * 0, strict=True))
                )
            )
        return MapData(native, scope="full", has_elevation=False)

    def segments(data):
        starts, ends = lanes_union_outline(lane_edges(data), [61, 62], "cpu")
        return sorted(zip(map(tuple, starts.tolist()), map(tuple, ends.tolist()), strict=True))

    assert segments(road(long_lane=True)) == segments(road(long_lane=False))


def test_the_outline_of_duplicate_lanes_keeps_their_edges_once():
    def line(points):
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x, y in points])

    left, right = line([(0, 3.5), (10, 3.5)]), line([(0, 0), (10, 0)])
    native = LaneletMap()
    native.add(_lane(41, left, right))
    native.add(_lane(42, line([(0, 3.5), (10, 3.5)]), line([(0, 0), (10, 0)])))
    starts, ends = lanes_union_outline(
        lane_edges(MapData(native, scope="full", has_elevation=False)), [41, 42], "cpu"
    )
    segments = sorted(
        tuple(sorted([tuple(a), tuple(b)]))
        for a, b in zip(starts.tolist(), ends.tolist(), strict=True)
    )
    assert segments == [
        ((0.0, 0.0), (0.0, 3.5)),
        ((0.0, 0.0), (10.0, 0.0)),
        ((0.0, 3.5), (10.0, 3.5)),
        ((10.0, 0.0), (10.0, 3.5)),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_outline_drawn_on_a_gpu_is_the_cpus():
    data = _three_lanes()
    cpu = lanes_union_outline(lane_edges(data), [31, 32, 33], "cpu")
    gpu = lanes_union_outline(lane_edges(data), [31, 32, 33], "cuda")
    assert all(edge.device.type == "cuda" for edge in gpu)
    for a, b in zip(cpu, gpu, strict=True):
        assert torch.equal(a, b.cpu())


def test_the_drivable_area_covers_boxes_inside_it_and_on_its_edge():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    # Inside lane 31, across the outer bound of lane 32 (y = -3.5), outside, and on that bound.
    shifts = [[4.0, 1.0], [4.0, -4.0], [14.0, -3.0], [4.0, -3.5]]
    corners = square[None] + np.array(shifts)[:, None]
    assert map_queries(_three_lanes()).covered(corners).tolist() == [True, False, False, True]


def test_a_frame_without_registered_coordinates_is_refused_clearly():
    """A frame has no planar origin to fall back to, so it says which coordinates are missing."""
    with pytest.raises(ValueError, match="registered map and Scene coordinates"):
        origin_matrix(T4Frame(frame_index=0, timestamp_ns=0))
