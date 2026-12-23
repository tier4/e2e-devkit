"""Locate a pose on ordered lanelet centrelines and return the road ahead.

Polylines and poses use finite coordinates in a shared planar frame in metres. Use
``route_centerlines`` for native map geometry, or pass sampled polylines directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from t4scene.data.map import MapData
from t4scene.data.route import RouteData

from e2e_devkit.common.validation import require_float

from .native import points

__all__ = ["route_ahead", "route_bounds", "route_centerlines", "route_segments"]


# Independently sampled shared endpoints may differ by floating-point roundoff.
_ENDPOINT_TOLERANCE_M = 1e-6


def _route_lines(
    data: MapData, lane_ids: Iterable[int | str], read: Callable[[Any], Any]
) -> list[np.ndarray]:
    """Return one ``[P, 3]`` line per lanelet ID, as ``read`` takes it from the lanelet; ``[0, 3]`` for a missing lanelet."""
    layer = data.lanelet_map.laneletLayer
    return [
        points(read(layer[int(identity)])) if int(identity) in layer else np.empty((0, 3))
        for identity in lane_ids
    ]


def route_segments(route: RouteData) -> tuple[tuple[tuple[int, ...], int | None], ...]:
    """A route's segments as plain ints: each segment's lanelet IDs and its preferred lanelet ID (None for none)."""
    return tuple(
        (
            tuple(int(lane) for lane in segment.lane_ids),
            None if segment.preferred_lane_id is None else int(segment.preferred_lane_id),
        )
        for segment in route.segments
    )


def route_centerlines(data: MapData, lane_ids: Iterable[int | str]) -> list[np.ndarray]:
    """Return one native ``[P, 3]`` centreline per route ID in map coordinates.

    An empty ``[0, 3]`` line marks a missing lanelet and breaks the route."""
    return _route_lines(data, lane_ids, lambda lane: lane.centerline)


def route_bounds(
    data: MapData, lane_ids: Iterable[int | str]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return the native ``[P, 3]`` left and right bound lists of each route ID in map coordinates.

    An empty line marks a missing lanelet.
    """
    return (
        _route_lines(data, lane_ids, lambda lane: lane.leftBound),
        _route_lines(data, lane_ids, lambda lane: lane.rightBound),
    )


def _nearest_projection(
    polylines: Sequence[np.ndarray], xy: Sequence[float], max_distance_m: float
) -> tuple[int, int, np.ndarray] | None:
    """Return the polyline index, segment start index and projected point of ``xy``, or None.

    The nearest segment is found by ``geometry.segments.nearest_segment`` over every polyline's
    segments (a single point is a zero-length segment); ties go to the earlier segment. None when it
    is farther than ``max_distance_m`` or there is no point.
    """
    from e2e_devkit.geometry.arrays import float64
    from e2e_devkit.geometry.segments import nearest_segment

    point = np.asarray(xy, dtype=np.float64)[:2]
    if not np.isfinite(point).all():
        raise ValueError("xy must have finite coordinates")
    starts, ends, lanes, segments = [], [], [], []
    for index, polyline in enumerate(polylines):
        line = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(line).all():
            raise ValueError("polyline must have finite coordinates")
        if not len(line):
            continue
        count = max(len(line) - 1, 1)
        starts.append(line[:count])
        ends.append(line[1:] if len(line) > 1 else line)
        lanes.append(np.full(count, index))
        segments.append(np.arange(count))
    if not starts:
        return None
    start, end = np.concatenate(starts), np.concatenate(ends)
    nearest, along, distance = nearest_segment(float64(point[None]), float64(start), float64(end))
    k = int(nearest[0])
    if float(distance[0]) > max_distance_m:
        return None
    fraction = float(along[0])
    # Preserve exact endpoint coordinates at clamped projections.
    if fraction >= 1:
        closest = end[k]
    else:
        closest = start[k] + min(max(fraction, 0.0), 1.0) * (end[k] - start[k])
    return int(np.concatenate(lanes)[k]), int(np.concatenate(segments)[k]), closest


def route_ahead(
    polylines: Sequence[np.ndarray],
    xy: Sequence[float],
    horizon_m: float,
    max_distance_m: float = math.inf,
) -> np.ndarray:
    """Follow the nearest lanelet forward from the projection of ``xy``.

    Continue across endpoints within one micrometre in route order until the horizon, an
    empty lanelet, a gap or the route end. Return an empty ``[0, 2]`` line
    when no lanelet is within ``max_distance_m``.
    """
    require_float(horizon_m, "horizon_m", minimum=0.0, finite=False)
    projection = _nearest_projection(polylines, xy, max_distance_m)
    if projection is None:
        return np.empty((0, 2))
    index, segment, start = projection
    line = np.asarray(polylines[index], dtype=np.float64).reshape(-1, 2)
    pieces = [start[None, :], line[segment + 1 :]]
    for following in polylines[index + 1 :]:
        candidate = np.asarray(following, dtype=np.float64).reshape(-1, 2)
        if not len(candidate) or np.linalg.norm(line[-1] - candidate[0]) > _ENDPOINT_TOLERANCE_M:
            break
        pieces.append(candidate[1:])
        line = candidate

    path = np.concatenate(pieces)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path = path[np.r_[True, lengths > 0]]
    stations = np.r_[0.0, np.cumsum(lengths[lengths > 0])]
    end = int(np.searchsorted(stations, horizon_m))
    if end == len(path):
        return path
    if stations[end] == horizon_m:
        return path[: end + 1]
    fraction = (horizon_m - stations[end - 1]) / (stations[end] - stations[end - 1])
    goal = path[end - 1] + fraction * (path[end] - path[end - 1])
    return np.vstack((path[:end], goal))


def route_lane_ids(route: RouteData) -> tuple[int, ...]:
    """The lanelet IDs a route is judged along: its preferred lanes, as the planner sees them.

    A route without a preference has none. Scoring's on-route test uses the whole corridor,
    ``route.lane_ids``, instead.
    """
    return route.preferred_lane_ids
