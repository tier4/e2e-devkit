"""Lazy, shared map geometry for local trajectory evaluation.

Native map primitives must remain immutable while cached. Arrays
stay in map coordinates; ego transforms and dynamic route membership are local
to each query. Native spatial indices select complete intersecting primitives. Lanes are
resampled at `LANE_POINTS` points each. Bound categories are read for selected
lanes only, when an evaluator requests them.
"""

from collections.abc import Iterable, Sequence
from functools import cached_property
from typing import Any

import numpy as np
import torch
from t4scene.data.map import MapData

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polylines import polylines_meet_square
from e2e_devkit.geometry.segments import MIN_SEGMENT_M
from e2e_devkit.geometry.transforms import frame_square_bounds

from .frames import project_points
from .lanes import LaneGeometry, lane_bound_types, lane_geometry, native_lanes
from .native import per_map, points

#: Points per lane, bound and centre line alike. On real maps the resampled
#: bounds stay within 35 mm (99th percentile), 74 mm (99.9th) and 0.33 m (worst) of the native
#: ones, against the 0.05 m of `lane_follow`'s centre tolerance; 40 points give 75 mm, 187 mm
#: and 0.77 m. A count that grows with a lane's length does not help: the error is set by
#: corners that the spacing cuts, whatever the length.
LANE_POINTS = 80
#: How far a lane's native geometry can reach past its resampled bounds (the worst case above),
#: rounded up: a caller that measures native geometry grows a `near_lanes` search by it so the
#: search misses no lane (`lane_queries.lanes_near`).
RESAMPLED_BOUNDS_MARGIN_M = 0.5


class EvaluationMapGeometry:
    """Geometry of one map, prepared lazily: only what consumers request is computed and cached."""

    def __init__(self, native: Any, has_elevation: bool) -> None:
        self._native_map = native
        self.has_elevation = has_elevation
        self._lines: dict[tuple[int, bool], np.ndarray] = {}
        self._bounds: dict[tuple[tuple[int, bool], ...], np.ndarray] = {}
        self._bound_types: dict[int, tuple[int, int]] = {}
        self._lane_rows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    @cached_property
    def lanes(self) -> LaneGeometry:
        """The map's lanes, `LANE_POINTS` points each, in map axes."""
        lanes = lane_geometry(self._native_map, LANE_POINTS)
        for array in (lanes.ids, lanes.centre, lanes.left, lanes.right):
            array.flags.writeable = False
        return lanes

    def bound_types(self, lane_ids: Iterable[int]) -> np.ndarray:
        """The left and right bound codes for the requested lane IDs."""
        rows = []
        for lane_id in lane_ids:
            identity = int(lane_id)
            if identity not in self._bound_types:
                self._bound_types[identity] = lane_bound_types(
                    self._native_map.laneletLayer[identity]
                )
            rows.append(self._bound_types[identity])
        return np.asarray(rows, dtype=np.int64).reshape(-1, 2)

    @cached_property
    def _drivable_ids(self) -> frozenset[int]:
        return frozenset(lane.id for lane in native_lanes(self._native_map))

    @cached_property
    def _lane_bounds(self) -> np.ndarray:
        """`[min x, min y, max x, max y]` `(L, 4)` of each lane's bounds."""
        return self._bounds_of(self.lanes)

    @staticmethod
    def _bounds_of(lanes: LaneGeometry) -> np.ndarray:
        xy = np.concatenate((lanes.left, lanes.right), axis=1)[..., :2]
        return np.concatenate((xy.min(axis=1), xy.max(axis=1)), axis=1)

    def drivable_route(self, ids: Iterable[int]) -> bool:
        """Whether every lanelet ID of `ids` is a lane of the map."""
        return all(int(identity) in self._drivable_ids for identity in ids)

    def near_lanes(
        self,
        transform: np.ndarray,
        range_m: float | None,
        ids: Iterable[int] | None = None,
        *,
        geometry: tuple[LaneGeometry, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Return the positions in `lanes`, in order of lanelet ID, of the lanes found around the planar `transform`.

        Only lanes with an ID of `ids` are considered, when given. With `range_m` and no tilt the lanes
        found are those whose bounds meet the square of half-size `range_m` in the frame's axes;
        otherwise all are.
        """
        lanes, bounds = (self.lanes, self._lane_bounds) if geometry is None else geometry
        lane_ids = lanes.ids
        found: np.ndarray = np.ones(len(lane_ids), dtype=bool)
        if range_m is not None and not np.any(transform[:2, 2] != 0):
            lower, upper = (
                bound[0].numpy() for bound in frame_square_bounds(float64(transform)[None], range_m)
            )
            found = np.asarray((bounds[:, :2] <= upper).all(1) & (bounds[:, 2:] >= lower).all(1))
        if ids is not None:
            found &= np.isin(lane_ids, list(ids))
        return np.flatnonzero(found)[np.argsort(lane_ids[found], kind="stable")]

    def lane_rows(
        self, positions: np.ndarray, transform: np.ndarray, *, lanes: LaneGeometry | None = None
    ) -> np.ndarray:
        """Return the rows `(K, P, 8)` `[x, y, 1, 0, left - centre, right - centre]` of the lanes at `positions` (`near_lanes`), in the frame of `transform`."""
        lanes = self.lanes if lanes is None else lanes
        for side in (lanes.left, lanes.right):
            steps = np.linalg.norm(np.diff(side[positions, :, :2], axis=1), axis=-1)
            if bool((steps.sum(axis=1) <= MIN_SEGMENT_M).any()):
                raise ValueError("degenerate lane boundary")
        xyz = np.stack([side[positions] for side in (lanes.centre, lanes.left, lanes.right)])
        xy = project_points(
            xyz.reshape(-1, 3), transform, has_elevation=self.has_elevation
        ).reshape(3, len(positions), LANE_POINTS, 2)
        ones = np.ones_like(xy[0, ..., :1])
        return np.concatenate((xy[0], ones, 0 * ones, xy[1] - xy[0], xy[2] - xy[0]), axis=-1)

    def _requested_lanes(self, ids: Iterable[int]) -> tuple[LaneGeometry, np.ndarray]:
        """Return the geometry and bounds (as `lanes` and `_lane_bounds` hold them) of the lanes `ids`, in ID order.

        Each lane is resampled once per map, whatever requests it is part of.
        """
        ids = sorted({int(identity) for identity in ids})
        missing = [identity for identity in ids if identity not in self._lane_rows]
        if missing:
            lanes = lane_geometry(self._native_map, LANE_POINTS, lane_ids=missing)
            bounds = self._bounds_of(lanes)
            for row, identity in enumerate(missing):
                self._lane_rows[identity] = (
                    lanes.centre[row],
                    lanes.left[row],
                    lanes.right[row],
                    bounds[row],
                )
        if not ids:
            lanes = lane_geometry(self._native_map, LANE_POINTS, lane_ids=())
            return lanes, self._bounds_of(lanes)
        centre, left, right, bounds = (
            np.stack(column) for column in zip(*(self._lane_rows[i] for i in ids), strict=True)
        )
        return LaneGeometry(np.asarray(ids, dtype=np.int64), centre, left, right), bounds

    def lane_window(
        self, transform: np.ndarray, range_m: float | None, ids: Iterable[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the IDs, rows (`lane_rows`) and map-axis bounds of the lanes that `near_lanes` finds around the planar `transform`.

        Only lanes with an ID of `ids` are considered, when given. Only the lanes the map's spatial
        index finds there are resampled; their raw bounds hold their resampled points, so every lane
        the exact test keeps is found.
        """
        found = {lane.id for lane in self.nearby(self._native_map.laneletLayer, transform, range_m)}
        wanted = self._drivable_ids if ids is None else {int(identity) for identity in ids}
        lanes, bounds = self._requested_lanes(found & wanted)
        near = self.near_lanes(transform, range_m, geometry=(lanes, bounds))
        return lanes.ids[near], self.lane_rows(near, transform, lanes=lanes), bounds[near]

    def bounds(self, *lines: Any) -> np.ndarray:
        """Return the map-frame bounds `[min x, min y, max x, max y]` of the points of `lines` taken together.

        This is the box the map's spatial index holds for a line string, or for a lanelet given its
        left and right bounds.
        """
        key = tuple((line.id, line.inverted()) for line in lines)
        if key not in self._bounds:
            xy = np.concatenate([self.line(line)[:, :2] for line in lines])
            value = np.concatenate((xy.min(axis=0), xy.max(axis=0)))
            value.flags.writeable = False
            self._bounds[key] = value
        return self._bounds[key]

    def line(self, line: Any) -> np.ndarray:
        key = (line.id, line.inverted())
        if key not in self._lines:
            value = points(line)
            value.flags.writeable = False
            self._lines[key] = value
        return self._lines[key]

    def nearby(self, layer: Any, transform: np.ndarray, range_m: float | None) -> Any:
        """Return the elements of `layer` that may meet the ego-aligned square (the whole layer without a range or for a tilt); callers test exact projected bounds (`within_window`)."""
        if range_m is None or np.any(transform[:2, 2] != 0):
            return layer
        from lanelet2.core import BasicPoint2d, BoundingBox2d

        lower, upper = frame_square_bounds(float64(transform)[None], range_m)
        return layer.search(
            BoundingBox2d(BasicPoint2d(*lower[0].tolist()), BasicPoint2d(*upper[0].tolist()))
        )


def within_window(lines: Sequence[np.ndarray], range_m: float | None) -> list[bool]:
    """Return whether each of `lines` (each `(P, 2)` planar points) has its bounding box meet the window `[-range_m, range_m]` on both axes.

    The test is conservative: a line that crosses the window is kept whole. All lines are tested in
    one `polylines_meet_square` call, on the CPU, where the Lanelet2 map gives them. An empty line
    never meets it; with no `range_m` every non-empty line does.
    """
    present = [i for i, line in enumerate(lines) if len(line)]
    inside = [False] * len(lines)
    if not present:
        return inside
    if range_m is None:
        meets = [True] * len(present)
    else:
        stops = np.cumsum([len(lines[i]) for i in present])
        ends = np.zeros(stops[-1], dtype=bool)
        ends[stops - 1] = True
        xy = torch.from_numpy(np.concatenate([np.asarray(lines[i])[:, :2] for i in present]))
        meets = polylines_meet_square(xy, torch.from_numpy(ends), range_m).tolist()
    for i, meet in zip(present, meets, strict=True):
        inside[i] = meet
    return inside


def evaluation_map_geometry(data: MapData) -> EvaluationMapGeometry:
    """Share prepared geometry across registrations with the same elevation policy."""
    return _evaluation_map_geometry(data, data.has_elevation)


@per_map
def _evaluation_map_geometry(data: MapData, has_elevation: bool) -> EvaluationMapGeometry:
    """Cache derived evaluation geometry by native map and elevation mode (`per_map`)."""
    return EvaluationMapGeometry(data.lanelet_map, has_elevation)
