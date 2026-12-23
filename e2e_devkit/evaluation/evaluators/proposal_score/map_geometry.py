"""Native map geometry and ego-footprint tests prepared for the scoring kernels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from t4scene import T4Frame
from t4scene.data.map import MapData

from e2e_devkit.evaluation.evaluators.proposal_score.types import NavSimScoringError
from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
    extract_track_arrays,
    pack_rings_numpy,
    ring_bounds,
    split_rows,
)
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import is_planar
from e2e_devkit.maps.frames import ego_transform, map_to_frame, project_points
from e2e_devkit.maps.lanes import lane_neighbors, lane_outlines
from e2e_devkit.maps.lines import area_rings
from e2e_devkit.maps.native import per_map
from e2e_devkit.maps.queries import exterior_rings, map_queries, ring_parts
from e2e_devkit.maps.route import route_centerlines

# The lane rings, DDC on-route rings, route centerlines, intersection rings, lane IDs and coverage.
MapLayers = tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[int],
    dict[str, float],
]


@per_map
def _route_ddc_lane_ids(data: MapData, route_ids: tuple[int, ...]) -> frozenset[int]:
    """The lane IDs of the route's road sections: `route_ids` (a tuple) and every same-direction lateral neighbor.

    These are the lanes of the driving-direction check (DDC). Cached with the map: `map_layers`
    and `map_scene_arrays` both ask for it, once per case each.
    """
    selected = set()
    pending = list(route_ids)
    if not pending:
        return frozenset()
    neighbors = lane_neighbors(data)
    while pending:
        identity = pending.pop()
        if identity in selected or identity not in neighbors:
            continue
        selected.add(identity)
        pending.extend(neighbors[identity] - selected)
    return frozenset(selected)


def _ddc_lane_ids(frame: T4Frame) -> frozenset[int]:
    """The lane IDs of the frame's route sections, including every same-direction lateral neighbor."""
    return _route_ddc_lane_ids(frame.map, () if frame.route is None else frame.route.lane_ids)


def _projected_layers(frame: T4Frame, registered: Registration) -> MapLayers:
    """Lane rings, DDC on-route rings, route centerlines, intersections, IDs and coverage.

    Geometry uses current-ego axes. Lane IDs align with lane rings, including
    multiple rings when an invalid native polygon has been repaired.
    """
    if not isinstance(frame.map, MapData):
        raise ValueError("map-dependent scoring requires a public Lanelet2 map")
    queries = map_queries(frame.map)
    transform = np.linalg.solve(registered.ego, map_to_frame(frame))
    has_elevation = frame.map.has_elevation

    def project(line: np.ndarray) -> np.ndarray:
        return project_points(line, transform, has_elevation=has_elevation)

    route_ids = () if frame.route is None else frame.route.lane_ids
    routes = [i for i in route_ids if i in queries.lane_id_set]
    lane_rings, lane_ids = [], []
    for identity, outline in zip(*lane_outlines(frame.map), strict=True):
        parts = ring_parts(project(outline))
        lane_rings.extend(parts)
        lane_ids.extend([identity] * len(parts))
    ddc_ids = _ddc_lane_ids(frame)
    ddc_rings = [
        ring for ring, lane_id in zip(lane_rings, lane_ids, strict=True) if lane_id in ddc_ids
    ]
    centerlines = [project(line) for line in route_centerlines(frame.map, routes)]
    intersections = []
    for outer, holes in area_rings(frame.map):
        intersections.extend(ring_parts(project(outer), [project(hole) for hole in holes]))
    coverage = {
        "dac_border_frac": float(bool(queries.borders)),
        "ddc_route_frac": float(bool(routes)),
        "lane_centerline_frac": float(bool(centerlines)),
        "traffic_light_route_frac": float(queries.has_stops),
    }
    return lane_rings, ddc_rings, centerlines, intersections, lane_ids, coverage


class StaticMapGeometry:
    """Immutable map geometry in fixed map axes, with a fixed nearby origin.

    The origin is subtracted once in float64 before uploading float64 tensors (scoring is float64 on every device).
    It belongs to the map, never to a Scene or ego pose. Route membership and
    traffic-light states are deliberately not cached here.
    """

    def __init__(self, data: MapData) -> None:
        queries = map_queries(data)
        self.offset = (
            (np.asarray(queries.drivable.bounds[:2]) + queries.drivable.bounds[2:]) / 2
            if not queries.drivable.is_empty
            else np.zeros(2)
        )
        self.rings, self.ids = [], []
        for identity, polygon in zip(queries.lane_ids, queries.lane_polygons, strict=True):
            parts = exterior_rings(polygon, self.offset)
            self.rings.extend(parts)
            self.ids.extend([identity] * len(parts))
        self.intersection_rings = [
            r for p in queries.intersections for r in exterior_rings(p, self.offset)
        ]
        self.lane_id_set = queries.lane_id_set
        self.centers: dict[int, np.ndarray] = {}
        self.ring_indices: dict[int, list[int]] = {}
        for index, identity in enumerate(self.ids):
            self.ring_indices.setdefault(identity, []).append(index)

    def lane_center(self, data: MapData, identity: int) -> np.ndarray:
        """The lanelet's centreline `(P, 2)` in the map's axes less the origin `offset`, read from the map `data` once."""
        if identity not in self.centers:
            self.centers[identity] = route_centerlines(data, [identity])[0][:, :2] - self.offset
        return self.centers[identity]

    @cached_property
    def arrays(self) -> dict[str, np.ndarray]:
        """Pack only when a tensor consumer needs these buffers."""
        rings = self.rings + self.intersection_rings
        packed = pack_rings_numpy(rings) if rings else np.empty((0, 1, 2), dtype=np.float64)
        return {
            "map_rings": packed,
            "map_bboxes": ring_bounds(packed),
            "map_drivable_idx": np.arange(len(rings), dtype=np.int64),
            "map_lane_idx": np.arange(len(self.rings), dtype=np.int64),
            "map_lane_ids": np.asarray(self.ids, dtype=np.int64),
            "map_intersection_idx": np.arange(len(self.rings), len(rings), dtype=np.int64),
        }


@per_map
def static_map_geometry(data: MapData) -> StaticMapGeometry:
    """Cache prepared geometry in the native map coordinates."""
    return StaticMapGeometry(data)


@dataclass(frozen=True)
class Registration:
    """How one frame sits in the scoring axes, solved once per frame: the current ego pose matrix, whether the fixed map axes apply (`static`) and the current-ego to scoring transform."""

    ego: np.ndarray
    static: bool
    to_scoring: np.ndarray


def registration(frame: T4Frame) -> Registration:
    ego = ego_transform(frame)
    to_frame = map_to_frame(frame)
    # A tilted map needs its elevation projected into the ego plane; a planar rigid change of
    # coordinates is not equivalent.
    static = False
    if not map_queries(frame.map).drivable.is_empty:
        transform = np.linalg.solve(ego, to_frame)
        static = (
            bool(is_planar(float64(transform)))
            and bool(is_planar(float64(transform.T)))
            and np.linalg.det(transform[:2, :2]) > 0
        )
    if not static:
        return Registration(ego, False, np.eye(4))
    to_scoring = np.linalg.solve(to_frame, ego)
    to_scoring[:2, 3] -= static_map_geometry(frame.map).offset
    return Registration(ego, True, to_scoring)


def move_poses(poses: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Poses ``[..., 3]`` ``(x, y, yaw)`` or ``[..., 4]`` ``(x, y, cos, sin)`` (torch) through a scoring transform ``[4, 4]`` (or one per leading row ``[..., 1, 4, 4]``) (``geometry.transforms.matrix_points``); a yaw stays continuous, turned by the transform's yaw."""
    from e2e_devkit.geometry.angles import cos_sin_to_yaw
    from e2e_devkit.geometry.transforms import matrix_points

    out = poses.clone()
    out[..., :2] = matrix_points(poses[..., :2], transform)
    if poses.shape[-1] == 4:
        out[..., 2:4] = matrix_points(poses[..., 2:4], transform, translate=False)
    else:
        out[..., 2] = poses[..., 2] + cos_sin_to_yaw(transform[..., :2, 0])
    return out


def scoring_boxes(registered: Registration, boxes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Transform annotation boxes into the scoring axes after checking their planar footprints."""
    from e2e_devkit.geometry.transforms import matrix_points

    transform = registered.to_scoring @ np.linalg.inv(registered.ego)
    matrix = float64(transform)
    # Every frame's boxes move in one call, then split back at the frame boundaries.
    cuts = np.cumsum([len(box) for box in boxes])[:-1]
    out = np.array(np.concatenate(boxes), dtype=np.float64, copy=True)
    planar = out[:, [0, 1, 6]]
    if not (np.isfinite(planar).all() and np.isfinite(out[:, 3:5]).all()):
        raise NavSimScoringError(
            "NavSim collision scoring requires finite x, y, yaw, width, and length "
            "for every tracked footprint"
        )
    # Both fixed-map scoring and the ego-frame fallback are planar.
    # Unknown elevation must not erase observed XY through 0 * NaN.
    out[:, [0, 1, 6]] = move_poses(float64(planar), matrix).numpy()
    out[:, 2] = out[:, 2] * transform[2, 2] + transform[2, 3]
    out[:, 7:9] = matrix_points(float64(out[:, 7:9]), matrix, translate=False).numpy()
    return split_rows(out, cuts)


def map_layers(frame: T4Frame, registered: Registration) -> MapLayers:
    """Shared lane rings, DDC on-route rings and route centerlines in fixed map axes.

    DDC rings include same-direction lateral lanes; centerlines retain route membership.
    Tilted registrations retain the elevation-aware ego-plane projection path.
    Returned arrays are read-only by convention, like the underlying native map.
    """
    if not isinstance(frame.map, MapData):
        raise ValueError("map-dependent scoring requires a public Lanelet2 map")
    if not registered.static:
        return _projected_layers(frame, registered)
    geometry = static_map_geometry(frame.map)
    queries = map_queries(frame.map)
    route_ids = () if frame.route is None else frame.route.lane_ids
    routes = [identity for identity in route_ids if identity in geometry.lane_id_set]
    ddc_indices = sorted(
        {i for identity in _ddc_lane_ids(frame) for i in geometry.ring_indices.get(identity, ())}
    )
    return (
        geometry.rings,
        [geometry.rings[i] for i in ddc_indices],
        [geometry.lane_center(frame.map, identity) for identity in routes],
        geometry.intersection_rings,
        geometry.ids,
        {
            "dac_border_frac": float(bool(queries.borders)),
            "ddc_route_frac": float(bool(routes)),
            "lane_centerline_frac": float(bool(routes)),
            "traffic_light_route_frac": float(queries.has_stops),
        },
    )


def map_scene_arrays(
    frame: T4Frame,
    registered: Registration,
    boxes: Sequence[np.ndarray],
    labels: list[np.ndarray],
    *,
    layers: MapLayers | None = None,
    interval_s: float,
    track_ids: Sequence[Sequence[str | None] | None] | None,
) -> dict[str, np.ndarray]:
    """Geometry buffers for the scoring kernels, independent of model tensors."""
    lanes, _, centers, intersections, lane_ids, _ = (
        map_layers(frame, registered) if layers is None else layers
    )
    ddc_ids = _ddc_lane_ids(frame)
    if registered.static:
        geometry = static_map_geometry(frame.map)
        arrays = dict(geometry.arrays)
        indices = sorted(
            {i for identity in ddc_ids for i in geometry.ring_indices.get(identity, ())}
        )
    else:
        rings = lanes + intersections
        packed = pack_rings_numpy(rings) if rings else np.empty((0, 1, 2))
        arrays = {
            "map_rings": packed,
            "map_bboxes": ring_bounds(packed),
            "map_drivable_idx": np.arange(len(rings), dtype=np.int64),
            "map_lane_idx": np.arange(len(lanes), dtype=np.int64),
            "map_lane_ids": np.asarray(lane_ids, dtype=np.int64),
            "map_intersection_idx": np.arange(len(lanes), len(rings), dtype=np.int64),
        }
        indices = [i for i, identity in enumerate(lane_ids) if identity in ddc_ids]
    arrays["map_on_route_idx"] = np.array(indices, dtype=np.int64)
    if not centers:
        # The bundled oracle computes unused progress when no route was supplied.
        centers = [np.array([[0.0, 0.0], [1.0, 0.0]])]
    arrays["centerline"] = np.concatenate(centers)
    if len(arrays["centerline"]) < 2:
        raise ValueError("proposal scoring requires a usable centerline")
    arrays.update(
        extract_track_arrays(
            scoring_boxes(registered, boxes), labels, interval_s=interval_s, track_ids=track_ids
        )
    )
    return arrays


def road_coverage_known(frame: T4Frame) -> bool:
    """Whether leaving the roads is evidence for `frame`: its map has drivable geometry. One
    answer for the frame; every footprint is judged against the same roads."""
    return not map_queries(frame.map).drivable.is_empty


def route_coverage_known(frame: T4Frame) -> bool:
    """Whether absence from the resolved route is evidence of deviation for `frame`: it has a
    route whose lanes are all in its map, and the map has roads."""
    selected = () if frame.route is None else frame.route.lane_ids
    lanes = map_queries(frame.map).lane_id_set
    if not len(selected) or any(i not in lanes for i in selected):
        return False
    return road_coverage_known(frame)
