"""The map's driving lanes read in Scene coordinates: which lane a box is in, for the contact
rules and the closed-loop judges.

``LaneLayout`` is the contact rule's view (``contacts.contact``): the lanelets of
``maps.queries.map_queries`` (crosswalks, walkways and bicycle lanes excluded), their topology
(a lanelet follows another when its bounds start at the points the other's end at), a lane
as a lanelet with up to ``CHAIN_DEPTH`` lanelets before and after (``chains``, ``flags``),
whether a box lies wholly in one lane that runs its way (``same_way``: the oncoming-in-lane
exception, and margin's lanes running the ego's way), and whether a box reaches into a lane
running a given way (``enters_way``: the oncoming-in-lane exception).

``PathLaneLayout`` adds the lane a box is in, grown along a drive's path (``start_lanes``:
margin's lane the ego starts in), whether boxes stay in a lane (``inside``) and how much of each
box is in it (``share_inside``: the lane goal's measure). The lane is built on the CPU with
shapely, once per episode: a union of Lanelet2 lanelet polygons, widened, which
``e2e_devkit.geometry`` does not implement. Whether boxes stay in it is asked every row, so
``inside`` and ``share_inside`` pack the lane's ring edges once and test every box in one batched
torch call on the boxes' device.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
import torch
from shapely.geometry import LineString, Polygon
from t4scene.data.map import MapData

from e2e_devkit.geometry.angles import turn, yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polygons import convex_areas_inside, points_in_polygons, signed_area
from e2e_devkit.geometry.transforms import matrix_points, matrix_to_pose, rotate
from e2e_devkit.maps.frames import map_to_frame, require_planar
from e2e_devkit.maps.lanes import lane_successors
from e2e_devkit.maps.native import per_map
from e2e_devkit.maps.queries import map_queries
from e2e_devkit.maps.route import route_centerlines

# Lanelets before and after one lanelet that still belong to its lane.
CHAIN_DEPTH = 2


@dataclass(frozen=True)
class _MapLanes:
    """What `LaneLayout` reads of a native map alone, in the map's coordinates, shared read-only.

    `ids` are the lane IDs; `polygons` their polygons by ID, and `array` the same in the order of
    `ids`; `index` a spatial index of them; `successors` and `predecessors` the lanes that follow
    and precede each.
    """

    ids: tuple[int, ...]
    polygons: dict[int, Polygon]
    array: npt.NDArray[np.object_]
    index: shapely.STRtree
    successors: dict[int, list[int]]
    predecessors: dict[int, list[int]]


@per_map
def _map_lanes(data: MapData) -> _MapLanes:
    queries = map_queries(data)
    ids = tuple(queries.lane_ids)
    array = np.empty(len(ids), dtype=object)
    array[:] = queries.lane_polygons
    successors = lane_successors(data)
    predecessors: dict[int, list[int]] = {i: [] for i in ids}
    for lane_id, following in successors.items():
        for after in following:
            predecessors[after].append(lane_id)
    return _MapLanes(
        ids,
        dict(zip(ids, queries.lane_polygons, strict=True)),
        array,
        shapely.STRtree(array),
        successors,
        predecessors,
    )


class LaneLayout:
    """The map's driving lanes for the contact rule, read in Scene coordinates.

    Lanelets come from ``maps.queries.map_queries`` (crosswalks, walkways and
    bicycle lanes excluded). A lanelet follows another when its bounds start at
    the points the other's end at (Lanelet2 shares those points between
    consecutive lanelets); a lane is a lanelet with up to CHAIN_DEPTH of them
    before and after.
    """

    def __init__(self, scene: Any) -> None:
        """scene carries the map and the global origins that register it, e.g. a T4Scene."""
        self.queries = map_queries(scene.map)
        self.to_map = np.linalg.inv(map_to_frame(scene))
        self.has_elevation = scene.map.has_elevation
        lanes = _map_lanes(scene.map)  # the map's own part, built once per native map
        self.ids, self.polygons, self._polygons = lanes.ids, lanes.polygons, lanes.array
        self.index, self.successors, self.predecessors = (
            lanes.index,
            lanes.successors,
            lanes.predecessors,
        )
        self._scene_map = scene.map
        self._chains: dict[int, list[Polygon]] = {}
        self._centerlines: dict[int, LineString] = {}
        self._widened: dict[tuple[int, float], list[Polygon]] = {}
        self._narrowed: dict[tuple[int, float], Polygon] = {}

    def _paths(self, start: int, links: dict[int, list[int]]) -> Iterator[tuple[int, ...]]:
        paths: list[tuple[int, ...]] = [()]
        for _ in range(CHAIN_DEPTH):
            grown: list[tuple[int, ...]] = []
            for path in paths:
                following = links[path[-1] if path else start]
                grown.extend([(*path, i) for i in following] if following else [path])
            paths = grown
        return iter(paths)

    def chains(self, lane_id: int) -> list[Polygon]:
        """Every lane through lanelet lane_id, as one polygon each."""
        if lane_id not in self._chains:
            self._chains[lane_id] = [
                shapely.union_all([self.polygons[i] for i in {lane_id, *before, *after}])
                for before in self._paths(lane_id, self.predecessors)
                for after in self._paths(lane_id, self.successors)
            ]
        return self._chains[lane_id]

    def native_points(self, xy: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Points `(N, 2)` in Scene coordinates, in the map's (``_map_xy`` on the CPU, as numpy)."""
        return self._map_xy(float64(xy).reshape(-1, 2)).numpy()

    def _native(self, corners: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Boxes `(N, 4, 2)` in Scene coordinates, in the map's."""
        return self.native_points(corners).reshape(-1, 4, 2)

    def _map_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """Return points `(..., 2)` in Scene coordinates as the map's, float64 on their device.

        It is ``maps.frames.project_points`` for points on the ground (z = 0), and like it refuses a
        tilted map without elevation.
        """
        require_planar(self.to_map, self.has_elevation)
        transform = torch.as_tensor(self.to_map, dtype=torch.float64, device=xy.device)
        return matrix_points(xy.to(torch.float64), transform)

    def flags(self, corners: npt.ArrayLike) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """(straddles lanes, off the road) per ego box `(T, 4, 2)` in Scene coordinates.

        A box straddles lanes when its corners lie in more than one lanelet and no
        single lane holds all four. Without drivable geometry (an empty map) every
        corner is off the road, as NAVSIM's non-drivable flag reads it, so a side
        contact then counts as the ego's fault.
        """
        native = self._native(corners)
        drivable = self.queries.drivable
        points = shapely.points(native)
        off_road = ~shapely.covers(drivable, points).all(axis=1)
        straddles = np.zeros(len(native), dtype=bool)
        if not self.ids:
            return straddles, off_road
        # Every (tick, lane) whose bounds meet the box, and of those the lanes holding a corner.
        ticks, lanes = self.index.query(shapely.polygons(native))
        held = shapely.covers(self._polygons[lanes][:, None], points[ticks]).any(axis=1)
        ticks, lanes = ticks[held], lanes[held]
        for tick in np.flatnonzero(np.bincount(ticks, minlength=len(native)) > 1):
            touched = [self.ids[i] for i in lanes[ticks == tick]]
            straddles[tick] = not any(
                shapely.covers(chain, points[tick]).all()
                for lane_id in touched
                for chain in self.chains(lane_id)
            )
        return straddles, off_road

    def same_way(
        self, corners: npt.ArrayLike, yaw: npt.ArrayLike, *, tolerance_m: float
    ) -> npt.NDArray[np.bool_]:
        """`(N,)` whether each box `(N, 4, 2)` lies wholly in one lane that runs its way.

        The lane is a lanelet under the box centre, or with the centre on its edge,
        with its chains (``chains``), widened by tolerance_m as the start lane is
        (``PathLaneLayout.start_lanes``); it runs the box's way when its centerline, at
        the point nearest the box centre, heads within 90 degrees of yaw `(N,)` (Scene
        axes). A box across lanes, or in a lane running the other way, gives False.
        """
        native = self._native(corners)
        headings = self._map_headings(yaw)
        centres = shapely.points(native.mean(axis=1))
        same = np.zeros(len(native), dtype=bool)
        if not self.ids or not len(native):
            return same
        # A centre exactly on the seam of two lanelets lies under neither (``within``).
        boxes, lanes = self.index.query(centres, predicate="covered_by")
        for box, index in zip(boxes.tolist(), lanes.tolist(), strict=True):
            if same[box]:
                continue
            lane_id = self.ids[index]
            if not self._runs(lane_id, centres[box], headings[box]):
                continue
            vertices = shapely.points(native[box])
            same[box] = any(
                shapely.covers(chain, vertices).all() for chain in self._wide(lane_id, tolerance_m)
            )
        return same

    def enters_way(
        self, corners: npt.ArrayLike, yaw: npt.ArrayLike, *, tolerance_m: float
    ) -> npt.NDArray[np.bool_]:
        """`(N,)` whether each box `(N, 4, 2)` reaches more than tolerance_m into a lanelet that
        runs within 90 degrees of yaw `(N,)` (Scene axes), the way tested as ``same_way`` tests it,
        at the point of the lanelet's centerline nearest the box centre."""
        native = self._native(corners)
        headings = self._map_headings(yaw)
        boxes = shapely.polygons(native)
        centres = shapely.points(native.mean(axis=1))
        enters = np.zeros(len(native), dtype=bool)
        if not self.ids or not len(native):
            return enters
        hits, lanes = self.index.query(boxes, predicate="intersects")
        for box, index in zip(hits.tolist(), lanes.tolist(), strict=True):
            if enters[box]:
                continue
            lane_id = self.ids[index]
            if self._runs(lane_id, centres[box], headings[box]):
                enters[box] = shapely.intersects(boxes[box], self._narrow(lane_id, tolerance_m))
        return enters

    def _map_headings(self, yaw: npt.ArrayLike) -> torch.Tensor:
        """Headings `(N, 2)` (cos, sin) of yaw `(N,)` in Scene axes, turned to the map's."""
        to_map = matrix_to_pose(float64(self.to_map))[2:4]
        return rotate(yaw_to_cos_sin(float64(yaw)), to_map)

    def _runs(self, lane_id: int, point: Any, heading: torch.Tensor) -> bool:
        """Whether lane_id's centerline, at its point nearest `point` (map coordinates), heads
        within 90 degrees of `heading` (cos, sin)."""
        line = self._centerline(lane_id)
        at = line.line_locate_point(point)
        ahead = np.asarray(line.interpolate(min(at + 0.5, line.length)).coords[0])
        behind = np.asarray(line.interpolate(max(at - 0.5, 0.0)).coords[0])
        return abs(float(turn(float64(ahead - behind), heading))) <= math.pi / 2

    def _narrow(self, lane_id: int, tolerance_m: float) -> Polygon:
        """The lanelet lane_id shrunk by tolerance_m: a box touching it reaches deeper in."""
        key = (lane_id, tolerance_m)
        if key not in self._narrowed:
            self._narrowed[key] = self.polygons[lane_id].buffer(-tolerance_m)
        return self._narrowed[key]

    def _wide(self, lane_id: int, tolerance_m: float) -> list[Polygon]:
        """The chains through lane_id (``chains``), widened by tolerance_m."""
        key = (lane_id, tolerance_m)
        if key not in self._widened:
            self._widened[key] = [chain.buffer(tolerance_m) for chain in self.chains(lane_id)]
        return self._widened[key]

    def _centerline(self, lane_id: int) -> LineString:
        """The centerline of lane_id in the map's coordinates, not the Scene's (cached)."""
        if lane_id not in self._centerlines:
            self._centerlines[lane_id] = LineString(
                route_centerlines(self._scene_map, [lane_id])[0][:, :2]
            )
        return self._centerlines[lane_id]


class PathLaneLayout(LaneLayout):
    """``LaneLayout`` with lanes grown along a drive's path, all in Scene coordinates."""

    def _along(
        self, lane_id: int, links: dict[int, list[int]], path: LineString, reach_m: float
    ) -> set[int]:
        """Every lanelet reached from lane_id through `links` while each one lies within reach_m of `path`."""
        seen, todo = {lane_id}, [lane_id]
        while todo:
            current = todo.pop()
            for following in dict.fromkeys(links[current]):
                if following not in seen and self.polygons[following].distance(path) <= reach_m:
                    seen.add(following)
                    todo.append(following)
        return seen

    def _grow(
        self, lane_ids: Iterable[int], path: LineString, *, reach_m: float, tolerance_m: float
    ) -> Polygon:
        """The lanelets lane_ids (at least one) grown along path, widened."""
        lanes: set[int] = set()
        for lane_id in lane_ids:
            lanes |= self._along(lane_id, self.successors, path, reach_m)
            lanes |= self._along(lane_id, self.predecessors, path, reach_m)
        return shapely.union_all([self.polygons[i] for i in lanes]).buffer(tolerance_m)

    def lane_along(
        self, lane_ids: Iterable[int], path: npt.ArrayLike, *, reach_m: float, tolerance_m: float
    ) -> Polygon:
        """The lane through the lanelets lane_ids (at least one) along a path `(P, 2)` (Scene axes).

        The lanelets with those they lead to and those that lead to them, as far as they lie
        within reach_m of the path (as ``start_lanes`` grows a lane), widened by tolerance_m.
        """
        line = LineString(self.native_points(path))
        return self._grow(lane_ids, line, reach_m=reach_m, tolerance_m=tolerance_m)

    def start_lanes(
        self,
        corners: npt.ArrayLike,
        path: npt.ArrayLike,
        *,
        reach_m: float,
        tolerance_m: float,
    ) -> list[Polygon | None]:
        """The lane each box `(R, 4, 2)` starts in along a path `(P, 2)` (Scene axes); None for a box no lane holds wholly.

        The lane is every lanelet under the box's centre with the lanelets they
        lead to and those that lead to them (shared bound points, one way each:
        not sideways), as far as they lie within reach_m of the path: where the
        drive goes, not every branch of every junction it passes, and on past a
        stretch where the drive swung out of the lane. A short fork lane next to the
        path, such as a turn pocket, joins the lane: it lies within reach_m of the
        path where it starts. The lane is widened by tolerance_m: a wide vehicle in a
        narrow lane pokes a few centimetres over its lines.

        When the lanelets under the centre give no lane that holds the box (a
        centre exactly on lanelet edges lies under none of them, or only under a
        crossing lanelet), each lanelet under the centre or with it on an edge grows
        a lane of its own, kept only when it holds the box. On a seam between
        consecutive lanelets that finds the lane found just before or after it; on
        the line between two side-by-side lanes it finds none, as just beside the
        line, instead of joining both lanes into one.

        Every box at once: one index query for all their centres, each distinct set of
        seed lanelets grown once (a shapely union of lanelets, widened: ``geometry`` has no
        polygon union), and whether each lane holds each box in one torch call
        (``inside``). The loop over the boxes that remains only picks each box's lane
        from those tables.
        """
        native = self._native(corners)
        line = LineString(self.native_points(path))
        centres = shapely.points(native.mean(axis=1))
        under: dict[int, list[int]] = {}
        for row, index in zip(*self.index.query(centres, predicate="within").tolist(), strict=True):
            under.setdefault(row, []).append(index)
        on_edge: dict[int, list[int]] = {}
        for row, index in zip(
            *self.index.query(centres, predicate="covered_by").tolist(), strict=True
        ):
            on_edge.setdefault(row, []).append(index)
        # Each box's first choice: the lanelets under its centre; then, when that lane does
        # not hold it, each lanelet under or edging its centre on its own.
        first = {row: tuple(sorted(found)) for row, found in under.items()}
        keys = list(dict.fromkeys([*first.values(), *((i,) for f in on_edge.values() for i in f)]))
        lanes = {
            key: self._grow(
                [self.ids[int(index)] for index in key],
                line,
                reach_m=reach_m,
                tolerance_m=tolerance_m,
            )
            for key in keys
        }
        holds = np.ones((len(keys), len(native)), dtype=bool)
        if keys:
            boxes = torch.as_tensor(np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2))
            holds = self.inside(boxes, [lanes[key] for key in keys]).numpy()
        held_by = {key: holds[position] for position, key in enumerate(keys)}
        found: list[Polygon | None] = []
        for row in range(len(native)):
            key = first.get(row)
            if key is not None and held_by[key][row]:
                found.append(lanes[key])
                continue
            held = [i for i in on_edge.get(row, []) if held_by[(i,)][row]]
            found.append(shapely.union_all([lanes[(i,)] for i in held]) if held else None)
        return found

    @staticmethod
    def _edges(lanes: Sequence[Polygon], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the edges of every ring of each lane (exteriors and holes), as starts and ends `(L, E, 2)` in the map's coordinates on `device`.

        Each ring has its interior on its left. A lane with fewer edges is padded with edges collapsed
        onto its last point (they never cross).
        """
        packed = []
        for lane in lanes:  # one shapely read per lane (a handful per episode)
            rings = shapely.get_rings(shapely.get_parts(shapely.orient_polygons(lane)))
            xy, ring = shapely.get_coordinates(rings, return_index=True)
            same = ring[1:] == ring[:-1]  # consecutive points of one ring (rings are closed)
            packed.append(np.stack([xy[:-1][same], xy[1:][same]], axis=1))  # (E, 2, 2)
        size = max(len(edges) for edges in packed)
        padded = np.stack(
            [
                np.concatenate([e, np.repeat(e[-1:, 1:], size - len(e), 0).repeat(2, 1)])
                for e in packed
            ]
        )
        edges = torch.as_tensor(padded, dtype=torch.float64, device=device)
        return edges[:, :, 0], edges[:, :, 1]

    def inside(self, corners: torch.Tensor, lanes: Sequence[Polygon]) -> torch.Tensor:
        """Return `(L, N)` whether all four corners of each box `(N, 4, 2)` (Scene coordinates) lie in each lane (``start_lanes``), on the boxes' device.

        One even-odd test of every corner against every lane's ring edges
        (``geometry.polygons.points_in_polygons``); a corner exactly on an edge may land
        either side (shapely's ``covers`` counts it in), which the widened lane makes moot.
        """
        starts, ends = self._edges(lanes, corners.device)
        points = self._map_xy(corners)[None]  # (1, N, 4, 2) against (L, 1, 1, E, 2)
        return points_in_polygons(points, starts[:, None, None], ends[:, None, None]).all(dim=-1)

    def share_inside(self, corners: torch.Tensor, lane: Polygon) -> torch.Tensor:
        """Return `(N,)` the share, 0 to 1, of each box's area `(N, 4, 2)` (Scene coordinates, counter-clockwise) that lies in the polygon `lane`, on the boxes' device.

        `lane` is a lane of ``start_lanes``, or any polygon. The areas are
        ``geometry.polygons.convex_areas_inside``. A clockwise box raises ValueError; a box of no area
        has a share of 0.
        """
        native = self._map_xy(corners)
        area = signed_area(native, torch.full(native.shape[:1], 4, device=native.device))
        starts, ends = self._edges([lane], corners.device)
        held = convex_areas_inside(native, starts[0], ends[0])
        if bool((area < 0).any()):  # the one host read, after the device work is queued
            raise ValueError("share_inside needs counter-clockwise boxes")
        positive = area > 0
        share = held / torch.where(positive, area, torch.ones_like(area))
        return torch.where(positive, share.clamp(0.0, 1.0), torch.zeros_like(share))
