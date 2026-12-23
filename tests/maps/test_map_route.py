"""Route queries on plain polylines and on a native map (e2e_devkit.maps.route)."""

from __future__ import annotations

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, getId
from t4scene.data.map import MapData
from t4scene.data.route import RouteData, RouteSegment

from e2e_devkit.maps.route import (
    route_ahead,
    route_centerlines,
    route_segments,
)
from tests.fixtures.maps import native_road


def _straight(x0: float, x1: float, y: float = 0.0, n: int = 5) -> np.ndarray:
    return np.stack([np.linspace(x0, x1, n), np.full(n, y)], axis=1)


def test_the_road_ahead_runs_the_horizon_along_the_route_from_the_point() -> None:
    route = [_straight(0, 20), _straight(20, 40)]
    ahead = route_ahead(route, (5.0, 0.3), 25.0)
    np.testing.assert_allclose(ahead[0], [5.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(ahead[-1], [30.0, 0.0], atol=1e-9)
    assert np.all(np.diff(ahead[:, 0]) > 0)  # the shared vertex is not repeated
    # Past the route's end it stops there; off the route there is none.
    np.testing.assert_allclose(route_ahead(route, (5.0, 0.0), 99.0)[-1], [40.0, 0.0])
    assert route_ahead(route, (5.0, 9.0), 25.0, max_distance_m=3.0).shape == (0, 2)
    assert route_ahead([], (5.0, 0.0), 25.0).shape == (0, 2)


def test_the_road_ahead_starts_at_the_lanelet_the_point_is_on() -> None:
    # The route doubles back: the point on the second lanelet must not be
    # projected onto the first, which passes 2 m away.
    route = [_straight(0, 20, 2.0), np.array([[20.0, 2.0], [20.0, 0.0]]), _straight(20, 0, 0.0)]
    ahead = route_ahead(route, (10.0, 0.0), 5.0)
    np.testing.assert_allclose(ahead[[0, -1]], [[10.0, 0.0], [5.0, 0.0]], atol=1e-9)


def test_the_native_centrelines_are_read_in_route_order() -> None:
    data = MapData(native_road(), scope="full", has_elevation=True)
    line, missing = route_centerlines(data, ["20", 999])
    assert missing.shape == (0, 3)
    np.testing.assert_allclose(line[:, :2], [[100.0, 100.0], [120.0, 100.5]])
    ahead = route_ahead([line[:, :2]], (110.0, 101.0), 5.0)
    length = np.hypot(20.0, 0.5)
    s0 = (10.0 * 20.0 + 1.0 * 0.5) / length  # where (110, 101) projects
    np.testing.assert_allclose(
        ahead[-1], [100.0, 100.0] + (s0 + 5.0) * np.array([20.0, 0.5]) / length
    )


@pytest.mark.parametrize("next_y", [10.0, 0.0])
def test_missing_lanelet_breaks_the_native_route_even_if_its_neighbours_touch(next_y):
    def boundary(x, y):
        return LineString3d(getId(), [Point3d(getId(), xx, y, 0) for xx in (x, x + 10)])

    native = LaneletMap()
    for lane_id, x, y in [(20, 0, 0), (22, 10, next_y)]:
        native.add(Lanelet(lane_id, boundary(x, y + 1), boundary(x, y - 1)))

    lines = route_centerlines(MapData(native, scope="local", has_elevation=True), [20, 21, 22])
    assert lines[1].shape == (0, 3)
    lines = [line[:, :2] for line in lines]
    np.testing.assert_allclose(route_ahead(lines, (9, 2), 3, 3), [[9, 0], [10, 0]])
    np.testing.assert_allclose(route_ahead(lines, (12, next_y), 3, 0), [[12, next_y], [15, next_y]])


def test_disconnected_sampled_lines_do_not_create_a_segment():
    lines = [_straight(0, 10, n=2), _straight(10, 20, y=10, n=2)]
    np.testing.assert_allclose(route_ahead(lines, (9, 2), 3), [[9, 0], [10, 0]])


def test_independently_sampled_shared_endpoints_join_despite_roundoff():
    shared_x = 1.1
    first = _straight(5.2, 5.2 + (shared_x - 5.2), n=2)
    following = _straight(shared_x, 0, n=2)
    np.testing.assert_allclose(
        route_ahead([first, following], (2, 0), 3), [[2, 0], [1.1, 0], [0, 0]]
    )


@pytest.mark.parametrize("horizon", [-1.0, np.nan])
def test_invalid_horizon_is_rejected(horizon):
    with pytest.raises(ValueError, match="horizon_m"):
        route_ahead([_straight(0, 10)], (0, 0), horizon)


@pytest.mark.parametrize("invalid_row", [0, 1])
def test_nonfinite_route_geometry_cannot_create_a_connecting_segment(invalid_row):
    following = _straight(10, 110, n=3)
    following[invalid_row] = np.nan
    with pytest.raises(ValueError, match="finite coordinates"):
        route_ahead([_straight(0, 10), following], (9, 0), 3)


def test_route_segments_are_plain_lanelet_ids_and_preferred_ids():
    route = RouteData(
        [
            RouteSegment([np.int64(11), 21], preferred_lane_id=np.int64(21)),
            RouteSegment([12], None),
        ],
        timestamp_ns=5,
    )
    assert route_segments(route) == (((11, 21), 21), ((12,), None))
    assert route_segments(route) == route_segments(RouteData(list(route.segments), timestamp_ns=9))
