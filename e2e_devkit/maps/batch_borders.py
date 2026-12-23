"""The road-border segments of a batch of episodes near their routes, and the nearest of them around live poses."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from e2e_devkit.geometry.segments import same_level as on_level
from e2e_devkit.geometry.segments import segment_projection, segments_near_points
from e2e_devkit.geometry.transforms import to_local, unit

NEAREST_SEGMENTS = 384
ROUTE_MARGIN_M = 100.0
ROWS_PER_CHUNK = 32
ROUTE_POINTS_PER_CHUNK = 64
SAME_LEVEL_M = 4.0
"""How far above or below the ego, in metres, map geometry right at it may be and still be on its road level (`geometry.segments.same_level`).

A road border or stop line further off is on another level (a bridge, an overpass or a stacked
road), which no vehicle on this level can hit or cross. The value equals DiffusionPlanner2's map
input filter, so the judge and that model agree on what the same level is.
"""
SAME_LEVEL_GRADE = 0.05
"""How much further off, per metre of its distance from the ego, map geometry may be and still be on its road level: a road climbs or falls away from the ego. The value equals DiffusionPlanner2's map input filter."""


def route_gap(
    segments: torch.Tensor, poses: np.ndarray | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the distance `(N,)` from each segment `(N, 2, 2)` to the nearest of the route's poses `(F, >=2)`, and the index `(N,)` of that pose.

    Poses are taken `ROUTE_POINTS_PER_CHUNK` at a time.
    """
    route = torch.as_tensor(poses[:, :2], dtype=segments.dtype, device=segments.device)
    chunks = [
        segment_projection(chunk, segments[:, 0], segments[:, 1])[1].min(0)
        for chunk in route.split(ROUTE_POINTS_PER_CHUNK)
    ]
    gaps = torch.stack([gap for gap, _ in chunks])
    picks = torch.stack([pick + i * ROUTE_POINTS_PER_CHUNK for i, (_, pick) in enumerate(chunks)])
    best = gaps.argmin(0, keepdim=True)
    return gaps.gather(0, best)[0], picks.gather(0, best)[0]


def _pad(rows: Sequence[torch.Tensor], shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rows of different lengths `(n_i, *shape)` zero-padded into one tensor `(B, N, *shape)`, at least one wide, and the padding mask `(B, N)`."""
    device = rows[0].device
    padded = pad_sequence([row.double().reshape(-1, *shape) for row in rows], batch_first=True)
    if padded.shape[1] == 0:
        padded = padded.new_zeros(len(rows), 1, *shape)
    count = torch.as_tensor([len(row) for row in rows], device=device)
    return padded, torch.arange(padded.shape[1], device=device) >= count[:, None]


class BatchBorders:
    """Each row's road-border segments within `ROUTE_MARGIN_M` of its route, as `segments` `(B, S, 2, 2)` with the padding mask `padding`.

    A row's route grows by the judged points that would reach past them (`cover`).
    """

    def __init__(
        self,
        maps: Sequence[torch.Tensor],
        routes: Sequence[torch.Tensor],
        levels: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        same_level: tuple[float, float] | None = None,
    ) -> None:
        """Keep each row's map segments `(N, 2, 2)` and route points `(F, 2)`, and select the segments near each route.

        With `levels`, each row's segment heights `(N,)` and route heights `(F,)` in one frame, a row's
        selected segments are only the borders on its route's road level: `geometry.segments.same_level`
        with the thresholds `same_level` `(metres, grade)`, against the height of the route's nearest
        pose at their distance from the route. A border or a route pose of unknown height (NaN) stays.
        """
        if (levels is None) != (same_level is None):
            raise ValueError("the heights of a level test and its thresholds go together")
        self.maps, self.routes = list(maps), list(routes)
        if len(self.maps) != len(self.routes) or (levels is not None and len(levels) != len(maps)):
            raise ValueError("one map, one route and, with levels, one level pair per row")
        self._levels: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float]] | None
        ] = [
            None
            if levels is None or same_level is None
            else (*levels[row], self.routes[row], same_level)
            for row in range(len(self.routes))
        ]
        self.kept = [self._select(row) for row in range(len(self.routes))]
        self._stack()

    def _select(self, row: int) -> torch.Tensor:
        """Return the segments of row `row`'s map within `ROUTE_MARGIN_M` of its route that are on its route's road level, in map order.

        Only the segments near the route's bounding box are projected, onto the route in the map's
        dtype, as the box test also does. The level test uses each segment's gap to the route as first
        given; the grown points (appended after it) only extend the route, so that projection is shared.
        """
        segments = self.maps[row]
        route = self.routes[row][:, :2].to(segments)
        near = segments_near_points(route, segments[:, 0], segments[:, 1], ROUTE_MARGIN_M)
        candidates = near.nonzero().flatten()
        pieces = segments[candidates]
        level = self._levels[row]
        if level is None:
            return pieces[route_gap(pieces, route)[0] < ROUTE_MARGIN_M]
        heights, route_heights, first_route, thresholds = level
        gap, nearest = route_gap(pieces, first_route)
        whole = gap
        if len(route) > len(first_route):
            whole = torch.minimum(gap, route_gap(pieces, route[len(first_route) :])[0])
        keep = on_level(heights[candidates], route_heights[nearest], gap, *thresholds)
        return pieces[keep & (whole < ROUTE_MARGIN_M)]

    def _stack(self) -> None:
        """Pad the rows' segments and routes into tensors."""
        self.segments, self.padding = _pad(self.kept, (2, 2))
        self.route_points, self.route_padding = _pad(self.routes, (2,))

    def cover(self, rows: torch.Tensor, points: torch.Tensor, reach: torch.Tensor | None) -> None:
        """Make the segments of each of `rows` `(R,)` include every border within `reach` `(R,)` of its judged world points `(R, P, 2)`.

        A row whose points come within `reach` of the edge of its route's `ROUTE_MARGIN_M` adds them to
        its route and selects its segments again.
        """
        slack = ROUTE_MARGIN_M - (0.0 if reach is None else reach.to(points))
        far = []
        for chunk, chunk_points, chunk_slack in zip(
            rows.split(ROWS_PER_CHUNK),
            points.split(ROWS_PER_CHUNK),
            torch.as_tensor(slack, device=points.device).expand(len(rows)).split(ROWS_PER_CHUNK),
            strict=True,
        ):
            gap = torch.cdist(chunk_points, self.route_points[chunk])
            gap = gap.masked_fill(self.route_padding[chunk][:, None], math.inf).amin(-1)
            far.append(gap.amax(-1) >= chunk_slack)
        uncovered = torch.cat(far).nonzero().flatten().tolist()
        if not uncovered:
            return
        for index in uncovered:
            row = int(rows[index])
            self.routes[row] = torch.cat((self.routes[row], points[index]))
            self.kept[row] = self._select(row)
        self._stack()

    def replace(self, rows: list[int], other: BatchBorders) -> None:
        """Give `rows` the maps, routes and selected segments of the rows of `other`, in order."""
        for row, source in zip(rows, range(len(other.maps)), strict=True):
            self.maps[row] = other.maps[source]
            self.routes[row] = other.routes[source]
            self.kept[row] = other.kept[source]
            self._levels[row] = other._levels[source]
        self._stack()

    def near(
        self,
        rows: torch.Tensor,
        pose: torch.Tensor,
        path: torch.Tensor | None = None,
        reach: torch.Tensor | None = None,
        within_reach: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the `NEAREST_SEGMENTS` segments of each of `rows` `(R,)` nearest its world pose, as polylines `(R, K, 2, 2)` in the pose's frame, and their validity `(R, K, 2)`.

        `pose` `(R, 4)` is `[x, y, cos, sin]`. Given `path`, the world points `(R, T, 2)` the row is
        judged along, the nearest segments are by point-to-segment distance to the pose and the path.
        Past a row's segment count the segments are zero and invalid. Rows are taken `ROWS_PER_CHUNK` at
        a time.

        `reach` `(R,)` is the farthest a row's judged footprint (with its margin) extends from its pose
        and each path point. Given it, raise when a segment past the cutoff could lie within it. With
        `within_reach`, `K` is only as wide as the most segments a row has within its reach (at least 1),
        for a caller that needs only the segments its footprints can meet. That width is read on the
        host, so `within_reach` is for CPU callers; a GPU caller keeps `K` fixed.

        The level test is not applied here but when the segments are selected (`__init__`, `cover`),
        against the route's heights.
        """
        pose = pose.double()
        points = pose[:, None, :2]
        if path is not None:
            points = torch.cat((points, path[..., :2].double()), 1)
        self.cover(rows, points, reach)
        count = min(NEAREST_SEGMENTS, self.segments.shape[1])
        ranked = min(count + 1, self.segments.shape[1])
        gaps, picks, next_gaps = [], [], []
        for chunk, chunk_points in zip(
            rows.split(ROWS_PER_CHUNK), points.split(ROWS_PER_CHUNK), strict=True
        ):
            segments = self.segments[chunk]
            distance = segment_projection(chunk_points, segments[:, :, 0], segments[:, :, 1])[
                1
            ].amin(-2)
            distance = distance.masked_fill(self.padding[chunk], math.inf)
            gap, index = distance.topk(ranked, largest=False)
            gaps.append(gap[:, :count])
            next_gaps.append(gap[:, count:])
            picks.append(segments.gather(1, index[:, :count, None, None].expand(-1, -1, 2, 2)))
        nearest = torch.cat(gaps)
        dropped_nearest = torch.cat(next_gaps)
        if (
            reach is not None
            and dropped_nearest.shape[1] > 0
            and bool((dropped_nearest[:, 0] <= reach.to(dropped_nearest)).any())
        ):
            raise ValueError(
                f"more than {NEAREST_SEGMENTS} road-border segments lie within the ego"
                " footprint's reach; the border distance would miss some"
            )
        chosen = torch.cat(picks)
        found = torch.isfinite(nearest)
        local = to_local(chosen, pose[:, None, None, :2], unit(pose[:, None, None, 2:4]))
        local = local.masked_fill(~found[..., None, None], 0.0)
        width = NEAREST_SEGMENTS
        if within_reach:
            if reach is None:
                raise ValueError("within_reach needs the reach of each row")
            width = max(1, int((nearest <= reach.to(nearest)[:, None]).sum(1).amax()))
            local, found = local[:, :width], found[:, :width]
            count = min(count, width)
        out = pose.new_zeros(len(rows), width, 2, 2)
        valid = torch.zeros(out.shape[:-1], dtype=torch.bool, device=pose.device)
        out[:, :count] = local
        valid[:, :count] = found[..., None]
        return out, valid
