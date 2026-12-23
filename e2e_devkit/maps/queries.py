"""Shapely geometry of a Lanelet2 map and the drivable-area, border and red-light queries on it."""

from collections.abc import Callable, Hashable, Sequence
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
import torch
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import triangulate
from t4scene import T4Frame
from t4scene.data.ego import EgoShape
from t4scene.data.map import MapData
from t4scene.data.traffic_light import SignalState, SignalStatus, TrafficLights

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import ego_box_params, ego_shape_corners
from e2e_devkit.geometry.segments import MIN_SEGMENT_M, same_level

from .borders import border_lines
from .frames import ego_transform, map_to_frame, project_points, require_planar
from .lanes import lane_outlines, native_lanes
from .native import AREA_SUBTYPES, TRAFFIC_LIGHT_SUBTYPE, attribute, per_map, points
from .route import route_centerlines
from .signals import interpret_lane_signal

#: Statuses read as a steady light. Recorded Autoware recognition leaves every element's status
#: UNKNOWN, so requiring ON would never find a crossing on recorded data. OFF and FLASHING are not
#: steady; a missing status stays unresolved.
_STEADY = frozenset({SignalStatus.ON, SignalStatus.UNKNOWN})


def _area(area: Any) -> Polygon:
    return Polygon(
        [(p.x, p.y) for p in area.outerBoundPolygon()],
        [[(p.x, p.y) for p in ring] for ring in area.innerBoundPolygons()],
    )


def _usable(polygon: Polygon) -> BaseGeometry:
    # Sampling can produce crossing rings. Keep every polygonal component;
    # buffer(0) can discard one half of a bow-tie. Do not change the native map.
    repaired = shapely.make_valid(polygon) if not polygon.is_valid else polygon
    if repaired.geom_type == "Polygon" and repaired.area > 0:
        # The union of one polygon is that polygon, vertex for vertex.
        return repaired
    return shapely.union_all(
        [
            part
            for part in shapely.get_parts(repaired)
            if part.geom_type in {"Polygon", "MultiPolygon"} and part.area > 0
        ]
    )


def exterior_rings(
    polygon: BaseGeometry, offset: Sequence[float] | np.ndarray = (0.0, 0.0)
) -> list[np.ndarray]:
    """The hole-free rings `(P, 2)` that cover `polygon` less `offset` exactly, repairing an invalid polygon first.

    A polygon with holes is partitioned into Delaunay triangles clipped to it: dropping the triangles that cross an edge can also discard valid area in a concave polygon.
    """
    if offset[0] or offset[1]:
        polygon = translate(polygon, xoff=-offset[0], yoff=-offset[1])
    if not polygon.is_valid:
        polygon = shapely.make_valid(polygon)
    if polygon.geom_type in {"GeometryCollection", "MultiPolygon"}:
        return [ring for part in polygon.geoms for ring in exterior_rings(part)]
    if polygon.geom_type != "Polygon" or polygon.is_empty or polygon.area <= 0:
        return []
    if not polygon.interiors:
        return [np.asarray(polygon.exterior.coords)]
    rings = []
    for triangle in triangulate(polygon):
        clipped = triangle.intersection(polygon)
        for part in shapely.get_parts(clipped):
            if part.geom_type == "Polygon" and part.area > 0:
                if part.interiors:
                    raise ValueError("intersection partition retained a polygon hole")
                rings.append(np.asarray(part.exterior.coords))
    return rings


def ring_parts(shell: np.ndarray, holes: Sequence[np.ndarray] = ()) -> list[np.ndarray]:
    """`exterior_rings` of the polygon with outer ring `shell` and hole rings `holes`, each `(P, 2)`."""
    return exterior_rings(Polygon(shell, list(holes)))


class MapQueries:
    """Static evaluation geometry, prepared once per native map."""

    def __init__(self, data: MapData) -> None:
        native = data.lanelet_map
        self._lanes = native_lanes(native)
        self.lane_ids, outlines = lane_outlines(data)
        self.lane_id_set = frozenset(self.lane_ids)
        self.lane_polygons = [_usable(Polygon(outline[:, :2])) for outline in outlines]
        polygon_of = dict(zip(self.lane_ids, self.lane_polygons, strict=True))
        self.intersections = [
            _usable(_area(area))
            for area in native.areaLayer
            if attribute(area, "subtype") in AREA_SUBTYPES
        ]
        self.drivable = shapely.union_all(self.lane_polygons + self.intersections)
        shapely.prepare(self.drivable)
        self.borders = [LineString(line[:, :2]) for line in border_lines(data)]
        self.borders = [line for line in self.borders if line.length > MIN_SEGMENT_M]
        self.border_index = shapely.STRtree(self.borders)
        self._stops = []
        self.stop_heights = []
        unresolved_stops = []
        for lane, polygon in zip(self._lanes, self.lane_polygons, strict=True):
            center = None
            for reg in lane.regulatoryElements:
                if attribute(reg, "subtype") != TRAFFIC_LIGHT_SUBTYPE:
                    continue
                lines = reg.parameters["ref_line"] if "ref_line" in reg.parameters else []  # noqa: SIM401 -- native parameter map has no get()
                for line in lines:
                    if center is None:
                        center = route_centerlines(data, [lane.id])[0][:, :2]
                    coords = points(line)[:, :2]
                    if len(coords) < 2 or len(center) < 2:
                        continue
                    # Lane travel direction near the stop line, not the chord of a curved lane.
                    mid = coords.mean(0)
                    segments = center[1:] - center[:-1]
                    mids = (center[1:] + center[:-1]) / 2
                    usable = np.flatnonzero(np.linalg.norm(segments, axis=1) > MIN_SEGMENT_M)
                    if not len(usable):
                        continue
                    i = usable[np.argmin(np.linalg.norm(mids[usable] - mid, axis=1))]
                    # A shared stop line may span lanes with different arrow permissions.
                    stop = LineString(coords)
                    parts = [
                        part
                        for part in shapely.get_parts(stop.intersection(polygon))
                        if part.geom_type == "LineString" and part.length > MIN_SEGMENT_M
                    ]
                    for part in parts:
                        self._stops.append((lane, part, segments[i]))
                        self.stop_heights.append(float(points(line)[:, 2].mean()))
                    if not parts:
                        unresolved_stops.append(stop)
        self.stop_index = shapely.STRtree([line for _, line, _ in self._stops])
        self.has_stops = bool(self._stops)
        located = {lane.id for lane, _, _ in self._stops}
        unlocated_signals = [
            lane
            for lane in self._lanes
            if lane.id not in located
            and any(
                attribute(reg, "subtype") == TRAFFIC_LIGHT_SUBTYPE
                for reg in lane.regulatoryElements
            )
        ]
        self.unlocated_signal_index = shapely.STRtree(
            [polygon_of[lane.id] for lane in unlocated_signals] + unresolved_stops
        )

    def covered(self, corners: np.ndarray) -> np.ndarray | None:
        """Return whether the drivable area covers each footprint of `corners` `(N, 4, 2)` in native map axes, as `(N,)` bools; None without drivable geometry."""
        if self.drivable.is_empty:
            return None
        return shapely.covers(
            self.drivable, shapely.polygons(np.asarray(corners, dtype=np.float64))
        )

    def red_light_crossing(
        self,
        previous_front: npt.ArrayLike,
        current_front: npt.ArrayLike,
        lights: TrafficLights | None,
        *,
        height: float | None = None,
        level: tuple[float, float] | None = None,
        _signal_cache: dict[int, Any] | None = None,
    ) -> bool | None:
        """Front crosses a red stop line in its lane's direction; None if unresolved.

        Standing at a line and moving parallel to it are not crossings. A path
        without controlled stop-line crossings does not require a light message.
        A selected element counts when its status is steady (see ``_STEADY``).
        With ``height``, the front's height in the map's axes, and ``level``,
        the thresholds ``(metres, grade)`` of ``geometry.segments.same_level``,
        a stop line that is not on the front's road level at its distance from
        the front is not crossed.
        """
        if (height is None) != (level is None):
            raise ValueError("the height of a level test and its thresholds go together")
        return self.red_light_crossings(
            np.asarray(previous_front, dtype=float)[None],
            np.asarray(current_front, dtype=float)[None],
            [0],
            lambda _: lights,
            heights=None if height is None else np.array([height]),
            level=level,
            signal_caches={0: {} if _signal_cache is None else _signal_cache},
        )[0]

    def red_light_crossings(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        served: Sequence[Any],
        lights_at: Callable[[Any], TrafficLights | None],
        *,
        heights: np.ndarray | None = None,
        level: tuple[float, float] | None = None,
        signal_caches: dict[Hashable, dict[int, Any]] | None = None,
    ) -> list[bool | None]:
        """Return `red_light_crossing` of every segment from `previous` to `current` `(N, 2)`, as a list.

        One query of the stop lines serves all segments; the stop lines each crosses are read one by one.

        `served[i]` keys the signals of segment `i`: `lights_at(served[i])` gives its lights
        and `signal_caches[served[i]]` (a dict, filled here) the lanes' signals read from them,
        shared by the segments with one key. `heights` `(N,)` are the fronts' heights in the map's
        axes, NaN where unknown (no level test there), with `level`.
        """
        if (heights is None) != (level is None):
            raise ValueError("the heights of a level test and its thresholds go together")
        a, b = np.asarray(previous), np.asarray(current)
        if not np.isfinite([a, b]).all():
            raise ValueError("traffic-light evaluation requires finite front positions")
        # np.linalg.norm of each vector: a batched norm may round its last digit differently.
        moving = np.array([np.linalg.norm(step) >= MIN_SEGMENT_M for step in b - a], dtype=bool)
        if self.drivable.is_empty:
            return [None if go else False for go in moving]
        live = np.flatnonzero(moving)
        paths = shapely.linestrings(np.stack((a[live], b[live]), axis=1))
        unknown = np.zeros(len(a), dtype=bool)
        unknown[live[self.unlocated_signal_index.query(paths, predicate="intersects")[0]]] = True
        # Without a stop line to read a segment is unresolved when it meets an unlocated signal.
        results = [None if open_ else False for open_ in unknown]
        cuts, stops = self.stop_index.query(paths, predicate="intersects")
        found: dict[int, list[int]] = {}
        for cut, stop in zip(live[cuts].tolist(), stops.tolist(), strict=True):
            found.setdefault(cut, []).append(stop)
        signal_caches = {} if signal_caches is None else signal_caches
        for tick, indices in found.items():
            key = served[tick]
            height = (
                None if heights is None or not np.isfinite(heights[tick]) else float(heights[tick])
            )
            results[tick] = self._crossing(
                a[tick],
                b[tick],
                indices,
                bool(unknown[tick]),
                partial(lights_at, key),
                height,
                level,
                signal_caches.setdefault(key, {}),
            )
        return results

    def _crossing(
        self,
        a: np.ndarray,
        b: np.ndarray,
        stops: list[int],
        unknown: bool,
        lights: Callable[[], TrafficLights | None],
        height: float | None,
        level: tuple[float, float] | None,
        signals: dict[int, Any],
    ) -> bool | None:
        """Return `red_light_crossing` of the segment `a` to `b`, given the indices `stops` of the stop lines it meets (as `stop_index` lists them) and whether it meets an unlocated signal."""
        observed = False
        for index in stops:
            lane, line, direction = self._stops[index]
            if height is not None:
                if level is None:
                    raise ValueError("the height of a level test and its thresholds go together")
                if not bool(
                    same_level(
                        torch.tensor(self.stop_heights[index]),
                        torch.tensor(height),
                        torch.tensor(line.distance(shapely.Point(b))),
                        *level,
                    )
                ):
                    continue
            if np.dot(b - a, direction) <= 0 or not _forward_crossing(a, b, line, direction):
                continue
            if lane.id not in signals:
                signals[lane.id] = interpret_lane_signal(lane, lights())
            signal = signals[lane.id]
            state = signal.state if signal.status in _STEADY else None
            if state == SignalState.RED:
                return True
            if state in {SignalState.GREEN, SignalState.YELLOW}:
                observed = True
            else:
                unknown = True
        return False if observed or not unknown else None


@per_map
def map_queries(data: MapData) -> MapQueries:
    """Share prepared geometry across registrations of one immutable native map."""
    return MapQueries(data)


def _forward_crossing(
    a: np.ndarray, b: np.ndarray, line: LineString, direction: np.ndarray
) -> bool:
    for start, end in zip(np.asarray(line.coords)[:-1], np.asarray(line.coords)[1:], strict=True):
        edge = end - start
        normal = np.array([-edge[1], edge[0]])
        if np.dot(normal, direction) < 0:
            normal = -normal
        before, after = np.dot(a - start, normal), np.dot(b - start, normal)
        if before <= 0 and after > 0 and LineString([a, b]).intersects(LineString([start, end])):
            return True
    return False


def frame_footprints(
    frame: T4Frame, poses: np.ndarray | torch.Tensor, shape: EgoShape | None
) -> np.ndarray:
    """Return the ego footprints, one shapely polygon each in native map axes, of predicted poses `(T, 3)` in current-ego axes.

    The frame's transform is solved once.
    """
    transform = np.linalg.solve(map_to_frame(frame), ego_transform(frame))
    if frame.map is None:
        raise ValueError("the frame has no map")
    require_planar(transform, frame.map.has_elevation)
    corners = ego_shape_corners(float64(poses), shape).numpy()
    xyz = np.concatenate([corners, np.zeros((*corners.shape[:-1], 1))], axis=-1)
    return shapely.polygons(project_points(xyz, transform).reshape(corners.shape))


def drivable_compliance(
    frame: T4Frame, poses: np.ndarray | torch.Tensor, shape: EgoShape | None
) -> float:
    """Road-border DAC: any footprint/border intersection fails; otherwise pass."""
    queries = map_queries(frame.map)
    if not queries.borders:
        return 1.0
    footprints = frame_footprints(frame, poses, shape)
    _, hits = queries.border_index.query(footprints, predicate="intersects")
    return 0.0 if len(hits) else 1.0


def traffic_light_compliance(
    frame: T4Frame, poses: np.ndarray | torch.Tensor, shape: EgoShape | None
) -> float:
    """Red stop-line crossings of the front centre, using the anchor's signals."""
    queries = map_queries(frame.map)
    from e2e_devkit.geometry.angles import yaw_to_cos_sin
    from e2e_devkit.geometry.transforms import to_world

    front = _front_offset(shape)
    pose = float64(poses).reshape(-1, 3)
    ahead = pose.new_tensor([front, 0.0]).expand(len(pose), 2)
    centre = to_world(ahead, pose[:, :2], yaw_to_cos_sin(pose[:, 2])).numpy()
    xyz = np.column_stack((centre, np.zeros(len(centre))))
    transform = np.linalg.solve(map_to_frame(frame), ego_transform(frame))
    positions = project_points(xyz, transform)
    observed = False
    signals: dict[int, Any] = {}  # Only this trajectory call shares the anchor observation.
    for a, b in zip(positions[:-1], positions[1:], strict=True):
        violation = queries.red_light_crossing(a, b, frame.traffic_lights, _signal_cache=signals)
        if violation is True:
            return 0.0
        observed |= violation is not None
    return 1.0 if observed else float("nan")


def _front_offset(shape: EgoShape | None) -> float:
    offset, length, _ = ego_box_params(shape)
    return offset + length / 2
