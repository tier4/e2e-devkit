"""Queries on the vehicle lanes of a native map: which contain points or lie near a ring, how close their centrelines come to an axis, and the outline of a set of them.

The queries run on the lanes packed as edge and centreline segments once per map (`lane_edges`).

Points are in map coordinates, metres. The packed lanes are the vehicle lanes of `map_queries`
(crosswalks, walkways and bicycle lanes excluded); a lane whose polygon has holes or several parts
is tested over all of its rings. A heading comes from the nearest centreline segment of non-zero
length; a lane whose centreline has none is never reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
import torch
from t4scene.data.map import MapData

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polygons import (
    points_in_polygons,
    polygons_containing,
    union_outline,
)
from e2e_devkit.geometry.segments import (
    MIN_SEGMENT_M,
    nearest_segment,
    parts_between,
    segment_projection,
    segments_intersect,
)
from e2e_devkit.geometry.transforms import to_local, unit

from .lane_index import (
    RESAMPLED_BOUNDS_MARGIN_M,
    EvaluationMapGeometry,
    evaluation_map_geometry,
)
from .native import per_map
from .queries import map_queries
from .route import route_centerlines


@dataclass(frozen=True)
class LaneHits:
    """Every (point, lane) pair where the point lies inside the lane, ordered by point."""

    point_index: np.ndarray  # [K] index into the queried points
    lane_ids: np.ndarray  # [K]
    headings: np.ndarray  # [K, 2] unit [cos, sin] of the lane centreline segment nearest the point


@dataclass(frozen=True)
class LaneEdges:
    """The vehicle lanes of one map as packed float64 CPU segments (`lane_edges`), the input of the lane queries.

    Lanes are in the map's order.
    """

    ids: np.ndarray  # [L]
    edge_starts: torch.Tensor  # [L, E, 2] every ring's edges, padded with collapsed edges
    edge_ends: torch.Tensor  # [L, E, 2]
    center_starts: torch.Tensor  # [L, S, 2] non-zero centreline segments, padded with the last one
    center_ends: torch.Tensor  # [L, S, 2]
    # The map's spatial lane search, for the candidates of `lanes_near`.
    index: EvaluationMapGeometry

    @cached_property
    def order(self) -> np.ndarray:
        """The rows `[L]` of the lanes sorted by ID (the rows are in the map's order, which is not sorted)."""
        return np.argsort(self.ids)

    def rows(self, lane_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return the row `[K]` of each lane ID of `lane_ids` `[K]`, in any order.

        Raises ValueError for an ID that is not a vehicle lane of the map: skipped silently, it would
        read as "no lane there".
        """
        wanted = np.asarray(lane_ids, dtype=np.int64).reshape(-1)
        if not len(wanted):
            return wanted
        if len(self.ids):
            slot = np.searchsorted(self.ids, wanted, sorter=self.order)
            found = self.order[np.minimum(slot, len(self.ids) - 1)]
            missing = wanted[self.ids[found] != wanted]
        else:
            found, missing = wanted, wanted
        if len(missing):
            raise ValueError(f"not vehicle lanes of the map: {missing[:5].tolist()}")
        return found


def _segments(
    coords: np.ndarray, line: np.ndarray, owner: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the segments between consecutive points `[N, 2]` of the same line `[N]` (starts, ends), and each segment's owner (`owner[line]`)."""
    same = line[1:] == line[:-1]
    return coords[:-1][same], coords[1:][same], owner[line[:-1][same]]


def _pack(
    starts: np.ndarray, ends: np.ndarray, group: np.ndarray, groups: int, repeat_last: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return segments `[N, 2]` sorted by `group` `[N]` (each group non-empty) as starts and ends `[groups, max count, 2]`.

    A row is padded with its last segment repeated (`repeat_last`) or collapsed onto its last end point.
    """
    count = np.bincount(group, minlength=groups)
    first = np.cumsum(count) - count
    slot = np.arange(len(group)) - first[group]
    last = first + count - 1
    packed_starts = np.repeat((starts if repeat_last else ends)[last][:, None], count.max(), 1)
    packed_ends = np.repeat(ends[last][:, None], count.max(), 1)
    packed_starts[group, slot] = starts
    packed_ends[group, slot] = ends
    return packed_starts.astype(np.float64), packed_ends.astype(np.float64)


@per_map
def lane_edges(data: MapData) -> LaneEdges:
    """The vehicle lanes of `data` packed as polygon edges and non-zero centreline segments, prepared once per native map (`per_map`).

    A lane without both is left out.
    """
    queries = map_queries(data)
    index = evaluation_map_geometry(data)
    parts, part_lane = shapely.get_parts(np.asarray(queries.lane_polygons), return_index=True)
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    coords, coord_ring = shapely.get_coordinates(rings, return_index=True)
    edge_starts, edge_ends, edge_lane = _segments(coords, coord_ring, part_lane[ring_part])
    # Lanelet2 has no bulk accessor: one native read per lane, once per map.
    centers = [line[:, :2] for line in route_centerlines(data, queries.lane_ids)]
    center_lane = np.repeat(np.arange(len(centers)), [len(c) for c in centers])
    center_starts, center_ends, segment_lane = _segments(
        np.concatenate(centers) if centers else np.empty((0, 2)),
        center_lane,
        np.arange(len(centers)),
    )
    # A zero-length segment (a repeated vertex) has no direction to give a heading.
    directed = np.hypot(*(center_ends - center_starts).T) > MIN_SEGMENT_M
    center_starts, center_ends = center_starts[directed], center_ends[directed]
    segment_lane = segment_lane[directed]
    usable = np.intersect1d(edge_lane, segment_lane)
    if not len(usable):
        empty = torch.empty((0, 1, 2), dtype=torch.float64)
        return LaneEdges(np.empty(0, dtype=np.int64), empty, empty, empty, empty, index)
    edges = np.isin(edge_lane, usable)
    segments = np.isin(segment_lane, usable)
    packed_edges = _pack(
        edge_starts[edges],
        edge_ends[edges],
        np.searchsorted(usable, edge_lane[edges]),
        len(usable),
        repeat_last=False,
    )
    packed_centers = _pack(
        center_starts[segments],
        center_ends[segments],
        np.searchsorted(usable, segment_lane[segments]),
        len(usable),
        repeat_last=True,
    )
    starts, ends, centres, centre_ends = (
        torch.from_numpy(array) for array in (*packed_edges, *packed_centers)
    )
    return LaneEdges(
        np.asarray(queries.lane_ids, dtype=np.int64)[usable],
        starts,
        ends,
        centres,
        centre_ends,
        index,
    )


def lanes_containing(
    lanes: LaneEdges, xy: np.ndarray, lane_ids: Sequence[int] | np.ndarray | None = None
) -> LaneHits:
    """Return every lane of `lanes` (`lane_edges`) containing each point `xy` `[N, 2]`, with the lane's heading there.

    A point inside several overlapping lanes gives one pair per lane, a point off every lane none.
    `lane_ids` `[K]` tests only those lanes instead of the whole map (lanes found near the points
    already, say); the pairs are the ones the whole map gives for those lanes.
    """
    query = float64(xy).reshape(-1, 2)
    if lane_ids is None:
        point, lane = polygons_containing(query, lanes.edge_starts, lanes.edge_ends)
    else:
        rows = torch.as_tensor(np.unique(lanes.rows(lane_ids)), dtype=torch.long)
        point, lane = polygons_containing(query, lanes.edge_starts[rows], lanes.edge_ends[rows])
        lane = rows[lane]
    starts, ends = lanes.center_starts[lane], lanes.center_ends[lane]
    segment, _, _ = nearest_segment(query[point, None], starts, ends)
    rows = torch.arange(len(point))
    step = ends[rows, segment[:, 0]] - starts[rows, segment[:, 0]]
    return LaneHits(
        point_index=point.numpy(),
        lane_ids=lanes.ids[lane.numpy()],
        headings=unit(step).numpy(),
    )


def lane_tangents(lanes: LaneEdges, lane_ids: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The unit direction `[N, 2]` of the centreline of lane `lane_ids[i]` (`lane_edges`) at `xy[i]`, turning continuously.

    The directions of consecutive centreline segments are blended linearly from one segment's
    midpoint to the next (their mean at the vertex between them), so a polyline drawn through a
    curve gives the curve's tangent, not its chords'. The point's nearest segment of the lane
    places it. An ID that is not a vehicle lane of the map raises ValueError.
    """
    query = float64(xy).reshape(-1, 2)
    rows = torch.as_tensor(lanes.rows(lane_ids), dtype=torch.long)
    starts, ends = lanes.center_starts[rows], lanes.center_ends[rows]  # [N, S, 2]
    segment, along, _ = nearest_segment(query[:, None], starts, ends)
    segment, along = segment[:, 0], along[:, 0].clamp(0.0, 1.0)
    # A lane's padding repeats its last segment, whose direction it shares.
    direction = unit(ends - starts)
    points = torch.arange(len(query))
    here = direction[points, segment]
    before = direction[points, (segment - 1).clamp_min(0)]
    after = direction[points, (segment + 1).clamp_max(starts.shape[1] - 1)]
    toward = torch.where((along < 0.5)[:, None], before, after)
    share = (0.5 - along).abs()[:, None]
    return unit((1.0 - share) * here + share * toward).numpy()


def lanes_near(lanes: LaneEdges, ring: np.ndarray, radius_m: float) -> np.ndarray:
    """Return the IDs `[K]` of the lanes of `lanes` (`lane_edges`) within `radius_m` of the closed ring `ring` `[V, 2]` (a footprint, say).

    A lane is within `radius_m` when it touches or overlaps the ring, or has an edge or vertex that
    near. The candidates come from the map's lane search (`EvaluationMapGeometry.near_lanes`) around
    the ring; only the exact distances are computed here.
    """
    if not len(lanes.ids):
        return lanes.ids
    corners = float64(ring).reshape(-1, 2)
    ring_starts, ring_ends = corners, corners.roll(-1, dims=0)
    low, high = corners.amin(0), corners.amax(0)
    # A square around the ring's box centre that holds the ring grown by the radius.
    to_centre = np.eye(4)
    to_centre[:2, 3] = -((low + high) / 2).numpy()
    half_m = float((high - low).amax()) / 2 + radius_m + RESAMPLED_BOUNDS_MARGIN_M
    found = lanes.index.lanes.ids[lanes.index.near_lanes(to_centre, half_m)]
    ids = lanes.ids[np.isin(lanes.ids, found)]
    candidates = torch.as_tensor(lanes.rows(ids), dtype=torch.long)
    starts, ends = lanes.edge_starts[candidates], lanes.edge_ends[candidates]  # [L, E, 2]
    count = starts.shape[0]
    # Ring corners to lane edges, and lane vertices to ring edges: their smallest distance is the gap when apart.
    to_lanes = segment_projection(corners.expand(count, -1, -1), starts, ends)[1].amin((-2, -1))
    to_ring = segment_projection(starts, ring_starts, ring_ends)[1].amin((-2, -1))
    crossing = (
        segments_intersect(
            starts[:, :, None], ends[:, :, None], ring_starts[None, None], ring_ends[None, None]
        )
        .flatten(1)
        .any(-1)
    )
    inside = (
        points_in_polygons(corners[None], starts[:, None], ends[:, None]).any(-1)
        | (points_in_polygons(starts[:, :1], ring_starts, ring_ends)[:, 0])
    )
    near = (torch.minimum(to_lanes, to_ring) <= radius_m) | crossing | inside
    return ids[near.numpy()]


def lane_centres_beside(
    lanes: LaneEdges,
    lane_ids: Sequence[int] | np.ndarray,
    pose: np.ndarray | torch.Tensor,
    low: float,
    high: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return how close the centreline of each lane `lane_ids` `[K]` of `lanes` comes to the x axis of `pose`, and which way it heads there.

    `pose` is `[x, y, cos, sin]`; its heading need not be a unit vector. The axis is taken between
    `low` and `high` along it (the longitudinal axis of a box, say). The result is the smallest |y|
    `[K]` over the lane's parts with `low <= x <= high` in `pose` axes (inf when no part lies there),
    and the unit heading `[K, 2]` `[cos, sin]` in `pose` axes of the part that attains it. An ID that
    is not a vehicle lane of the map raises ValueError.
    """
    rows = torch.as_tensor(lanes.rows(lane_ids), dtype=torch.long)
    pose = float64(pose)
    heading = unit(pose[2:4])
    starts = to_local(lanes.center_starts[rows], pose[:2], heading)  # [K, S, 2]
    ends = to_local(lanes.center_ends[rows], pose[:2], heading)
    step = ends - starts
    # The part of every centreline segment with low <= x <= high, as `box_lateral_room` clips to a box's length.
    enter, leave, within = parts_between(starts[..., 0], ends[..., 0], low, high, MIN_SEGMENT_M)
    y_in = starts[..., 1] + enter * step[..., 1]
    y_out = starts[..., 1] + leave * step[..., 1]
    crosses = (y_in * y_out) <= 0
    offset = torch.where(crosses, 0.0, torch.minimum(y_in.abs(), y_out.abs()))
    offset = torch.where(within, offset, torch.inf)
    best = offset.argmin(-1)
    return offset.gather(1, best[:, None])[:, 0], unit(
        step.gather(1, best[:, None, None].expand(-1, 1, 2))[:, 0]
    )


def lanes_union_outline(
    lanes: LaneEdges, lane_ids: Sequence[int] | np.ndarray, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the outline of the union of the lanes `lane_ids` `[K]` of `lanes`, as `geometry.polygons.union_outline` draws it.

    The result is the parts `[E, 2]` (starts, ends) of the lanes' polygon edges with the lanes on one
    side only, computed and returned on `device`. Every edge is tested against every other, so a GPU
    pays from a few lanes on; the map's lanes stay on the CPU and only the selected lanes' edges
    move. No lane selected gives no edge; an ID that is not a vehicle lane of the map raises
    ValueError.
    """
    rows = torch.as_tensor(np.unique(lanes.rows(lane_ids)), dtype=torch.long)
    starts, ends = lanes.edge_starts[rows], lanes.edge_ends[rows]  # [K, E, 2]
    # Every lane is padded to the longest lane of the map: keep only the edges the selected lanes have.
    used = (starts != ends).any(-1).any(0).nonzero()
    width = int(used[-1]) + 1 if len(used) else 0
    return union_outline(starts[:, :width].to(device), ends[:, :width].to(device))
