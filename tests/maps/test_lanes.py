"""A Lanelet2 map's lanes as the arrays a Scene reader builds its map tensors from."""

import numpy as np
import pytest
from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData

from e2e_devkit.maps.lane_index import EvaluationMapGeometry
from e2e_devkit.maps.lanes import (
    LINE_TYPES,
    lane_bound_types,
    lane_geometry,
    lane_speed_limits,
    resample,
)


def _loop_resample(waypoints, num_points):
    """A plain-loop arc-length resampler."""
    distances = np.zeros(len(waypoints))
    for i in range(1, len(waypoints)):
        diff = waypoints[i] - waypoints[i - 1]
        distances[i] = distances[i - 1] + float(np.sqrt(np.sum(diff**2)))
    result = [waypoints[0]]
    step = distances[-1] / (num_points - 1)
    seg = 0
    for i in range(1, num_points - 1):
        target = i * step
        while seg + 1 < len(distances) and distances[seg + 1] < target:
            seg += 1
        seg = min(seg, len(distances) - 2)
        length = max(distances[seg + 1] - distances[seg], 1e-6)
        t = max(0.0, min(1.0, (target - distances[seg]) / length))
        result.append(waypoints[seg] + t * (waypoints[seg + 1] - waypoints[seg]))
    result.append(waypoints[-1])
    return np.asarray(result)


def test_resampling_matches_a_plain_loop():
    rng = np.random.default_rng(0)
    lines = [rng.normal(size=(n, 3)) * 30 for n in (2, 3, 7, 40, 300)]
    lines.append(np.repeat(lines[1], 2, axis=0))  # repeated points: zero-length segments
    lines.append(np.zeros((4, 3)))  # no length at all
    for line in lines:
        for count in (20, 40):
            assert np.array_equal(resample(line, count), _loop_resample(line, count))


def _map(bound_type="line_thin"):
    ids = iter(range(1000, 9999))

    def line(xy, **attributes):
        points = [Point3d(next(ids), x, y, 0.0) for x, y in xy]
        return LineString3d(next(ids), points, AttributeMap(attributes))

    native = LaneletMap()
    native.add(
        Lanelet(
            7,
            line([(0, 2), (10, 2), (30, 2)], type=bound_type),
            line([(0, -2), (30, -2)], type="curbstone"),
            AttributeMap({"subtype": "road"}),
        )
    )
    native.add(  # a crosswalk lanelet: not a lane
        Lanelet(
            8,
            line([(40, 3), (44, 3)], type="zebra_marking"),
            line([(40, -3), (44, -3)], type="zebra_marking"),
            AttributeMap({"subtype": "crosswalk"}),
        )
    )
    return native


def test_a_map_gives_its_lanes_resampled_to_the_callers_point_count():
    native = _map()
    for count in (7, 20):
        lanes = lane_geometry(native, count)
        assert lanes.ids.tolist() == [7]
        assert lanes.centre.shape == lanes.left.shape == lanes.right.shape == (1, count, 3)
        np.testing.assert_allclose(lanes.centre[0, [0, -1], :2], [[0, 0], [30, 0]])
    lanelet = native.laneletLayer[7]
    assert tuple(LINE_TYPES[k] for k in lane_bound_types(lanelet)) == ("line_thin", "curbstone")


def test_a_bound_of_an_unknown_line_type_is_refused():
    with pytest.raises(ValueError, match="line type 'painted'"):
        lane_bound_types(_map(bound_type="painted").laneletLayer[7])


def test_a_lane_is_a_road_highway_or_shoulder_lanelet_open_to_vehicles():
    native = _map()
    ids = iter(range(20_000, 29_999))
    bound = lambda y: LineString3d(  # noqa: E731
        next(ids),
        [Point3d(next(ids), x, y, 0.0) for x in (0, 10)],
        AttributeMap({"type": "line_thin"}),
    )
    kinds = {
        9: {"subtype": "road_shoulder"},
        10: {"subtype": "highway"},
        11: {"subtype": "bicycle_lane"},
        12: {"subtype": "pedestrian_lane"},
        13: {"subtype": "walkway"},
        14: {"subtype": "road", "participant:vehicle": "no"},
        15: {"subtype": "road", "participant:vehicle": "yes"},
        16: {},
    }
    for identity, attributes in kinds.items():
        native.add(Lanelet(identity, bound(10 + identity), bound(11 + identity), attributes))
    assert lane_geometry(native, 20).ids.tolist() == [7, 9, 10, 15]


def test_route_lane_window_matches_full_map_without_sampling_unrequested_lanes(monkeypatch):
    native = _map()
    bounds = [
        LineString3d(i, [Point3d(i * 10 + j, x, y, 0) for j, x in enumerate((0, 30))])
        for i, y in ((501, 7), (502, 4))
    ]
    native.add(Lanelet(9, *bounds, AttributeMap({"subtype": "road"})))
    full = EvaluationMapGeometry(native, has_elevation=True)
    transform = np.eye(4)
    positions = full.near_lanes(transform, 20.0, {7})
    full_ids, _, full_bounds = full.lane_window(transform, 20.0)
    subset = EvaluationMapGeometry(native, has_elevation=True)
    calls = 0

    def counted(values, n):
        nonlocal calls
        calls += 1
        return resample(values, n)

    monkeypatch.setattr("e2e_devkit.maps.lanes.resample", counted)
    for _ in range(2):
        assert subset.drivable_route({7})
        assert not subset.drivable_route({8})  # the crosswalk is not a drivable lane
        ids, rows, bounds = subset.lane_window(transform, 20.0, {7})
        np.testing.assert_array_equal(ids, full.lanes.ids[positions], strict=True)
        np.testing.assert_array_equal(rows, full.lane_rows(positions, transform), strict=True)
        np.testing.assert_array_equal(bounds, full_bounds[np.isin(full_ids, [7])], strict=True)
    assert calls == 2
    # Another route resamples only its lanes not sampled before, and its window is the full map's.
    positions = full.near_lanes(transform, 20.0, {7, 9})
    ids, rows, bounds = subset.lane_window(transform, 20.0, {9, 7})
    np.testing.assert_array_equal(ids, full.lanes.ids[positions], strict=True)
    np.testing.assert_array_equal(rows, full.lane_rows(positions, transform), strict=True)
    np.testing.assert_array_equal(bounds, full_bounds[np.isin(full_ids, [7, 9])], strict=True)
    assert calls == 4
    assert "lanes" not in vars(subset)


def test_lane_speed_limits_come_from_the_speed_limit_tag_in_km_per_h():
    native = LaneletMap()
    ids = iter(range(1, 100))
    lanes = []
    for y, limit in ((0.0, "40"), (3.5, None), (7.0, "60.0")):
        bounds = [
            LineString3d(
                next(ids), [Point3d(next(ids), 0, side, 0), Point3d(next(ids), 10, side, 0)]
            )
            for side in (y + 3.5, y)
        ]
        lane = Lanelet(next(ids), *bounds)
        lane.attributes["subtype"] = "road"
        if limit is not None:
            lane.attributes["speed_limit"] = limit
        native.add(lane)
        lanes.append(lane.id)
    data = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    found, limits = lane_speed_limits(data)
    assert found.tolist() == sorted(lanes)
    assert dict(zip(found.tolist(), limits.tolist(), strict=True)) == pytest.approx(
        {lanes[0]: 40 / 3.6, lanes[1]: np.nan, lanes[2]: 60 / 3.6}, nan_ok=True
    )


def test_lane_window_samples_only_the_lanes_the_spatial_index_finds(monkeypatch):
    native = _map()
    far = [
        LineString3d(i, [Point3d(i * 10 + j, x, y, 0) for j, x in enumerate((900, 930))])
        for i, y in ((601, 7), (602, 4))
    ]
    native.add(Lanelet(11, *far, AttributeMap({"subtype": "road"})))
    full = EvaluationMapGeometry(native, has_elevation=True)
    transform = np.eye(4)
    positions = full.near_lanes(transform, 20.0)
    assert 11 in full.lanes.ids and 11 not in full.lanes.ids[positions]
    window = EvaluationMapGeometry(native, has_elevation=True)
    sampled = []
    monkeypatch.setattr(
        "e2e_devkit.maps.lanes.resample",
        lambda values, n: sampled.append(values) or resample(values, n),
    )
    ids, rows, bounds = window.lane_window(transform, 20.0)
    np.testing.assert_array_equal(ids, full.lanes.ids[positions], strict=True)
    np.testing.assert_array_equal(rows, full.lane_rows(positions, transform), strict=True)
    np.testing.assert_array_equal(bounds, full._lane_bounds[positions], strict=True)
    assert len(sampled) == 2 * len(positions)  # the left and right bounds of the lanes found
    assert "lanes" not in vars(window)
