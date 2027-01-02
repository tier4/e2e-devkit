"""A native map's lanes: which lanelets are lanes, their resampled bounds and centre lines,
their bound line types, membership, topology and outlines, as IDs and arrays.

A lane (``is_lane``, ``native_lanes``) is a road, highway or road-shoulder lanelet open to
vehicles. ``lane_geometry`` resamples each lane's bounds by arc length to the caller's point
count, shared by evaluation, drawing and vector-map planners; ``LINE_TYPES`` is Autoware's
Lanelet2 bound-type vocabulary. ``lane_successors``, ``lane_neighbors`` and ``lane_outlines``
are the topology and outlines, and ``lane_speed_limits`` the posted limits, shared read-only
per map. Coordinates are those of the loaded
map's points, the local metres of a Scene's ``MapData.lanelet_map``. No torch, shapely or
``map_queries``: the data layer imports this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from t4scene.data.map import MapData

from .native import attribute, per_map, points

#: Lanelet bound ``type`` values; a bound's kind indexes this.
LINE_TYPES = (
    "crosswalk",
    "curbstone",
    "guard_rail",
    "line_thick",
    "line_thin",
    "pedestrian_marking",
    "road_border",
    "road_shoulder",
    "virtual",
    "zebra_marking",
)
#: Lanelet subtypes a lane is made of: the ones a vehicle drives on. A crosswalk lanelet is a
#: polygon instead; walkways, pedestrian and bicycle lanes are neither.
LANE_SUBTYPES = ("road", "highway", "road_shoulder")
#: Boundary types read as ``virtual``.
_SILENT_VIRTUAL = ("wall",)


@dataclass(frozen=True)
class LaneGeometry:
    """``L`` lanes. Points are ``[L, P, 3]``; the centre line is the mean of the bounds."""

    ids: np.ndarray
    centre: np.ndarray
    left: np.ndarray
    right: np.ndarray


def resample(points: np.ndarray, count: int) -> np.ndarray:
    """Return ``count`` points equally spaced by arc length along the polyline ``points``, the first and last kept."""
    if len(points) < 2:
        raise ValueError(f"at least two points are required, got {len(points)}")
    arc = np.concatenate(([0.0], np.cumsum(np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1)))))
    target = np.arange(1, count - 1) * (arc[-1] / (count - 1) if count > 1 else 0.0)
    segment = np.clip(np.searchsorted(arc, target, side="left") - 1, 0, len(arc) - 2)
    start = arc[segment]
    t = np.clip((target - start) / np.maximum(arc[segment + 1] - start, 1e-6), 0.0, 1.0)
    inner = points[segment] + t[:, None] * (points[segment + 1] - points[segment])
    return np.concatenate((points[:1], inner, points[-1:]))


def is_lane(lanelet: Any) -> bool:
    """Whether a lanelet is a lane: of a :data:`LANE_SUBTYPES` subtype and open to vehicles.

    This is the one definition of a lane, for model inputs, evaluation and drawing alike.
    """
    return (
        attribute(lanelet, "subtype", "") in LANE_SUBTYPES
        and attribute(lanelet, "participant:vehicle", "") != "no"
    )


def _line_type(line: Any, lanelet: Any) -> int:
    name = attribute(line, "type", "")
    if name in LINE_TYPES:
        return LINE_TYPES.index(name)
    if name in _SILENT_VIRTUAL:
        return LINE_TYPES.index("virtual")
    raise ValueError(
        f"lanelet {lanelet.id}'s bound {line.id} has line type {name!r}, not one of {LINE_TYPES}"
    )


def lane_bound_types(lanelet: Any) -> tuple[int, int]:
    """The left and right bound codes in the vector map's line-type vocabulary."""
    return _line_type(lanelet.leftBound, lanelet), _line_type(lanelet.rightBound, lanelet)


def native_lanes(native: Any) -> list[Any]:
    """The lanes (:func:`is_lane`) of a loaded Lanelet2 map (``native``), in map order."""
    return [lanelet for lanelet in native.laneletLayer if is_lane(lanelet)]


def lane_geometry(
    native: Any, lane_points: int, *, lane_ids: Iterable[int] | None = None
) -> LaneGeometry:
    """Resample all lanes or the requested lane IDs; centre lines are the mean of their bounds."""
    ids, left, right = [], [], []
    lanes = (
        native_lanes(native) if lane_ids is None else map(native.laneletLayer.__getitem__, lane_ids)
    )
    for lanelet in lanes:
        ids.append(lanelet.id)
        left.append(resample(points(lanelet.leftBound), lane_points))
        right.append(resample(points(lanelet.rightBound), lane_points))
    bounds_shape = (len(ids), lane_points, 3)
    left_xyz = np.asarray(left, dtype=np.float64).reshape(bounds_shape)
    right_xyz = np.asarray(right, dtype=np.float64).reshape(bounds_shape)
    return LaneGeometry(
        np.asarray(ids, dtype=np.int64), 0.5 * (left_xyz + right_xyz), left_xyz, right_xyz
    )


def missing_lane_ids(data: MapData, lane_ids: Iterable[int | str]) -> list[int]:
    """The sorted IDs of `lane_ids` that are not lanelets of the map."""
    layer = data.lanelet_map.laneletLayer
    return sorted({int(identity) for identity in lane_ids if int(identity) not in layer})


@per_map
def junction_lanes(data: MapData) -> np.ndarray:
    """The sorted IDs of the lanes through junctions: those with Autoware's ``turn_direction`` tag, which every lanelet of an intersection carries; read once per native map, so read-only."""
    ids = np.array(
        sorted(
            lane.id
            for lane in native_lanes(data.lanelet_map)
            if attribute(lane, "turn_direction") is not None
        ),
        dtype=np.int64,
    )
    ids.flags.writeable = False
    return ids


@per_map
def lane_successors(data: MapData) -> dict[int, list[int]]:
    """The lane IDs, in map order, each with the lanes that follow it; shared read-only per map.

    A lane follows another when its bounds start at the points the other's bounds end at (Lanelet2
    shares those points between consecutive lanelets).
    """
    lanes = native_lanes(data.lanelet_map)
    starts: dict[tuple[int, int], list[int]] = {}
    for lane in lanes:
        starts.setdefault((lane.leftBound[0].id, lane.rightBound[0].id), []).append(lane.id)
    successors: dict[int, list[int]] = {lane.id: [] for lane in lanes}
    for lane in lanes:
        for after in starts.get((lane.leftBound[-1].id, lane.rightBound[-1].id), ()):
            if after != lane.id:
                successors[lane.id].append(after)
    return successors


@per_map
def lane_neighbors(data: MapData) -> dict[int, set[int]]:
    """The lane IDs, each with its same-direction lateral neighbours; shared read-only per map.

    Neighbours share the lane's oriented left or right bound.
    """
    lanes = native_lanes(data.lanelet_map)
    neighbors: dict[int, set[int]] = {lane.id: set() for lane in lanes}
    right_bounds: dict[tuple[int, bool], list[int]] = {}
    for lane in lanes:
        bound = lane.rightBound
        right_bounds.setdefault((bound.id, bound.inverted()), []).append(lane.id)
    for lane in lanes:
        bound = lane.leftBound
        for identity in right_bounds.get((bound.id, bound.inverted()), ()):
            neighbors[lane.id].add(identity)
            neighbors[identity].add(lane.id)
    return neighbors


@per_map
def lane_outlines(data: MapData) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
    """The lane IDs, in map order, and the native outline `(P, 3)` of each in map coordinates.

    Read once per shared native map (`per_map`), so both are tuples and the outlines are read-only.
    """
    lanes = native_lanes(data.lanelet_map)
    outlines = tuple(points(lane.polygon3d()) for lane in lanes)
    for outline in outlines:
        outline.flags.writeable = False
    return tuple(lane.id for lane in lanes), outlines


#: Kilometres per hour in one metre per second: Lanelet2 ``speed_limit`` tags are in km/h.
KMH_PER_MPS = 3.6


@per_map
def lane_speed_limits(data: MapData) -> tuple[np.ndarray, np.ndarray]:
    """The lane IDs `[L]`, sorted, and each lane's speed limit `[L]` in m/s from its ``speed_limit`` tag in km/h (Autoware's lanelet attribute), NaN for a lane without one; read once per shared native map (`per_map`), read-only."""
    lanes = sorted(native_lanes(data.lanelet_map), key=lambda lane: lane.id)
    ids = np.array([lane.id for lane in lanes], dtype=np.int64)
    limits = np.array(
        [float(attribute(lane, "speed_limit", "nan")) / KMH_PER_MPS for lane in lanes],
        dtype=np.float64,
    )
    ids.flags.writeable = False
    limits.flags.writeable = False
    return ids, limits
