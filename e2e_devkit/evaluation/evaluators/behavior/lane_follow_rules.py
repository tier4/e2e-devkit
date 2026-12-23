"""Lane-follow success, the painted-line rule, on the route lanes of the Scene evidence.

Over the horizon, against the union of the route lanelets (the route's preferred lanelets, as the
planner sees them):
  - the ego box centre never leaves the route lanes by more than `centre_tolerance_m`;
  - the tyres, the ego box narrowed by `tyre_inset_m` on each side, never reach more than
    `max_line_depth_m` onto a painted route-lane bound (`line_thin`, `line_thick` or `road_border`
    in `route_lane_types`), a line being `line_half_width_m` either side of the bound; once a tyre
    crosses a bound, the depth adds how far its corners lie outside the route lanes. Virtual
    bounds, such as those inside an intersection, may be crossed freely.
The horizon is 8 s, or a sample's span when one is given (`spans`: the case's `span_s`, the window
the case was selected over, e.g. up to the intersection exit). Poses before the start or past the
end of the ego's own route lane, where the scene holds no route lane (the evidence's route lanes
stop at the edge of the frame's map window, `map_range_m`), are not scored; a pose outside a bend
of that lane still is. A sample with no scored pose fails.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    judged_steps,
    resolve_lane_tensor,
    span_details,
    step_seconds,
)
from e2e_devkit.evaluation.evaluators.behavior.source_lane import (
    SOURCE_PATH_MARGIN_M,
    source_lane_paths,
)
from e2e_devkit.geometry.boxes import box_border_distance, box_corners, ego_box
from e2e_devkit.geometry.polygons import polygon_edges, polygons_distance
from e2e_devkit.geometry.segments import MIN_SEGMENT_M, segment_projection
from e2e_devkit.maps.lanes import LINE_TYPES

PAST_LANE_END_M = 1e-3
LINE_TYPE_NUM = len(LINE_TYPES)
LINE_TYPE_LINE_THICK = LINE_TYPES.index("line_thick")
LINE_TYPE_LINE_THIN = LINE_TYPES.index("line_thin")
LINE_TYPE_ROAD_BORDER = LINE_TYPES.index("road_border")
PAINTED_LINE_TYPES = frozenset({LINE_TYPE_LINE_THICK, LINE_TYPE_LINE_THIN, LINE_TYPE_ROAD_BORDER})
NO_LINE = -1
DEFAULT_PARAMETERS = {
    "horizon_s": 8.0,
    "centre_tolerance_m": 0.05,
    "tyre_inset_m": 0.10,
    "line_half_width_m": 0.075,
    "max_line_depth_m": 0.10,
    "chain_tolerance_m": 1.0,
}


class PaintedLines(NamedTuple):
    """The route-lane bounds of `G` scenes, two per lanelet.

    `kinds` `(G, L)` are the line types (`NO_LINE` for an unpainted bound). `borders` `(G, L, K, 2)`
    are the polylines with point validity `valid` `(G, L, K)` (none on an unpainted bound).
    `lower` / `upper` `(G, L, K - 1, 2)` are the bounding box of each segment, infinite-empty where
    there is no segment.
    """

    kinds: torch.Tensor
    borders: torch.Tensor
    valid: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor


class RouteGeometry(NamedTuple):
    """The route lanelets of `G` scenes as polygon edges, and their painted bounds.

    The edges are `(G, M, E, 2)` with their validity `(G, M, E)` (`polygon_edges`).
    """

    edge_starts: torch.Tensor
    edge_ends: torch.Tensor
    edge_valid: torch.Tensor
    lines: PaintedLines


def line_kinds(one_hots: torch.Tensor) -> torch.Tensor:
    """The line type `(...)` of one-hot rows `(..., LINE_TYPE_NUM)`, `NO_LINE` when empty."""
    return torch.where(
        one_hots.any(-1),
        one_hots.argmax(-1),
        torch.full_like(one_hots[..., 0], NO_LINE, dtype=torch.long),
    )


def route_geometry(route_lanes: torch.Tensor, route_lane_types: torch.Tensor) -> RouteGeometry:
    """The polygons of the route lanelets of `G` scenes, and their painted bounds, all scenes at once.

    `route_lanes` `(G, S, P, 8)` is in the lane layout `[x, y, dx, dy, left_dx, left_dy, right_dx,
    right_dy]`. A lanelet needs at least two points; its ring goes out along the left bound and
    back along the right one. The bound types are read from `route_lane_types`
    `(G, S, 2 * LINE_TYPE_NUM)` `[left one-hot, right one-hot]`. Everything is built on the lanes'
    device. A lanelet whose ring crosses itself is read by the even-odd test as the loops it
    makes, as a repair would give.
    """
    scenes, slots, points_per_lane = route_lanes.shape[:3]
    real = route_lanes.abs().sum(-1) > 0
    counts = real.sum(-1)
    counts = torch.where(counts >= 2, counts, torch.zeros_like(counts))
    if bool((counts == 0).all(-1).any()):
        raise ValueError("lane_follow found no usable route lanelet in this scene")
    order = torch.sort((~real).int(), dim=-1, stable=True).indices
    lanes = route_lanes.double()
    points = lanes.gather(2, order[..., None].expand_as(lanes))
    point_real = real.gather(2, order)
    left, right = points[..., :2] + points[..., 4:6], points[..., :2] + points[..., 6:8]
    flat_left, flat_right = left.flatten(0, 1), right.flatten(0, 1)
    flat_counts = counts.flatten()
    index = torch.arange(2 * points_per_lane, device=lanes.device).expand(len(flat_counts), -1)
    on_left = index < flat_counts[:, None]
    back = (2 * flat_counts[:, None] - 1 - index).clamp(0, points_per_lane - 1)
    ring = torch.where(
        on_left[..., None],
        flat_left.gather(1, index.clamp(max=points_per_lane - 1)[..., None].expand(-1, -1, 2)),
        flat_right.gather(1, back[..., None].expand(-1, -1, 2)),
    )
    starts, ends, valid = (
        part.unflatten(0, (scenes, slots)) for part in polygon_edges(ring, 2 * flat_counts)
    )
    kinds = torch.stack(
        (
            line_kinds(route_lane_types[..., :LINE_TYPE_NUM]),
            line_kinds(route_lane_types[..., LINE_TYPE_NUM:]),
        ),
        -1,
    ).to(lanes.device)
    painted = torch.isin(kinds, torch.tensor(sorted(PAINTED_LINE_TYPES), device=kinds.device))
    bounds = torch.stack((left, right), 2).flatten(1, 2)
    bound_valid = (point_real[:, :, None] & painted[..., None]).flatten(1, 2)
    bounds = bounds.masked_fill(~bound_valid[..., None], 0.0)
    linked = (bound_valid[..., :-1] & bound_valid[..., 1:])[..., None]
    segment_starts, segment_ends = bounds[..., :-1, :], bounds[..., 1:, :]
    lines = PaintedLines(
        kinds=torch.where(painted, kinds, NO_LINE).flatten(1, 2),
        borders=bounds,
        valid=bound_valid,
        lower=torch.where(linked, torch.minimum(segment_starts, segment_ends), torch.inf),
        upper=torch.where(linked, torch.maximum(segment_starts, segment_ends), -torch.inf),
    )
    return RouteGeometry(starts, ends, valid, lines)


def route_distance(points: torch.Tensor, geometry: RouteGeometry) -> torch.Tensor:
    """The distance `(G, Q)` of each scene's points `(G, Q, 2)` to the union of its route lanelets, zero on them."""
    return polygons_distance(points, geometry.edge_starts, geometry.edge_ends, geometry.edge_valid)


def packed_rows(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For a mask `(G, Q)`, the indices `(G, W)` of each row's set entries packed to the front, `W` the most any row has, and which of them are set `(G, W)` (the rest pad the shorter rows)."""
    width = int(mask.sum(1).max()) if mask.numel() else 0
    order = torch.sort((~mask).int(), dim=1, stable=True).indices[:, :width]
    return order, mask.gather(1, order)


def masked_route_distance(
    points: torch.Tensor, mask: torch.Tensor, geometry: RouteGeometry
) -> torch.Tensor:
    """`route_distance` `(G, Q, C)` of the points `(G, Q, C, 2)` of the entries set in `mask` `(G, Q)`, zero elsewhere, only those measured."""
    out = points.new_zeros(points.shape[:3])
    order, kept = packed_rows(mask)
    if not order.shape[1]:
        return out
    corners = points.shape[2]
    picked = points.gather(1, order[..., None, None].expand(-1, -1, corners, 2))
    distance = route_distance(picked.flatten(1, 2), geometry).unflatten(1, (-1, corners))
    distance = torch.where(kept[..., None], distance, 0.0)
    return out.scatter(1, order[..., None].expand(-1, -1, corners), distance)


def painted_line_depth(
    poses: torch.Tensor,
    center_offset: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    geometry: RouteGeometry,
    line_half_width_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per pose `(G, Q)` of `G` scenes, the deepest reach of the tyre box onto a painted line, and that line's type.

    The tyre boxes are `length` by `width` `(G, Q)`, centred `center_offset` `(G, Q)` ahead of the
    poses `(G, Q, 4)` `[x, y, cos, sin]`. The reach onto a line is `line_half_width_m` minus the
    distance to the line, plus how far the corners lie outside the route lanes once the box
    crosses the line. A pose with no line in reach gets `-line_half_width_m` and `NO_LINE`.
    """
    lines = geometry.lines
    depth = poses.new_full(poses.shape[:2], -line_half_width_m)
    kinds = torch.full(poses.shape[:2], NO_LINE, dtype=torch.long, device=poses.device)
    if not lines.kinds.shape[1] or not poses.shape[1]:
        return depth, kinds
    corners = box_corners(poses, center_offset, length, width)
    # Only a line with a segment whose bounding box comes within `line_half_width_m` of the box's
    # can be in reach: this cheap test keeps `box_border_distance` to those (pose, line) pairs.
    low, high = corners.amin(-2) - line_half_width_m, corners.amax(-2) + line_half_width_m
    near = (
        (
            (low[:, :, None, None] <= lines.upper[:, None])
            & (high[:, :, None, None] >= lines.lower[:, None])
        )
        .all(-1)
        .any(-1)
    )
    scene, step, line = near.nonzero(as_tuple=True)
    if not len(scene):
        return depth, kinds
    # `box_border_distance` goes negative once a line crosses the box; this rule counts a
    # crossed line as distance 0 and adds how far the corners lie outside the route lanes instead.
    distance = torch.full(near.shape, torch.inf, dtype=poses.dtype, device=poses.device)
    distance[scene, step, line] = box_border_distance(
        poses[scene, step][:, None],
        center_offset[scene, step][:, None],
        length[scene, step][:, None],
        width[scene, step][:, None],
        lines.borders[scene, line][:, None],
        lines.valid[scene, line][:, None],
    )[:, 0].clamp_min(0.0)
    reach = line_half_width_m - distance
    crossed = distance <= 0.0
    outside = masked_route_distance(corners, crossed.any(-1), geometry).amax(-1)
    reach = torch.where(crossed, reach + outside[..., None], reach)
    reach = torch.where(distance <= line_half_width_m, reach, -torch.inf)  # only lines within reach
    deepest, nearest = reach.max(dim=-1)  # the deepest line per pose
    better = deepest > depth
    return torch.where(better, deepest, depth), torch.where(
        better, lines.kinds.gather(1, nearest), kinds
    )


def past_path_ends(
    points: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    segment_ok: torch.Tensor | None = None,
) -> torch.Tensor:
    """How far `(..., Q)` each point `(..., Q, 2)` lies before the start or past the end of a polyline.

    The polyline is the segments `(p1, p2)` `(..., K, 2)`, only those set in `segment_ok`
    `(..., K)` when given. The distance is measured only at the first and last segment, so a point
    outside a bend between two inner segments is not past an end.
    """
    if segment_ok is None:
        segment_ok = torch.ones(p1.shape[:-1], dtype=torch.bool, device=p1.device)
    along, distance = segment_projection(points, p1, p2)
    nearest = distance.masked_fill(~segment_ok[..., None, :], torch.inf).argmin(-1)
    t_near = along.gather(-1, nearest[..., None])[..., 0]
    lengths = torch.linalg.vector_norm(p2 - p1, dim=-1)[..., None, :].expand_as(along)
    length = lengths.gather(-1, nearest[..., None])[..., 0]
    position = torch.arange(segment_ok.shape[-1], device=p1.device)
    first = segment_ok.int().argmax(-1)[..., None]
    last = (position * segment_ok).argmax(-1)[..., None]
    before = (nearest == first) & (t_near < 0.0)
    after = (nearest == last) & (t_near > 1.0)
    zero = torch.zeros_like(t_near)
    return torch.where(before, -t_near * length, torch.where(after, (t_near - 1.0) * length, zero))


def scored_steps(
    route_lanes: torch.Tensor,
    centres: torch.Tensor,
    within: torch.Tensor,
    scene: torch.Tensor,
    chain_tolerance_m: float,
) -> torch.Tensor:
    """Which box centres `(N, T)` lie alongside the ego's own route lane, not before its start or past its end.

    The centres `(N, T, 2)` are of predictions in the scenes `scene` `(N,)` of route lanes
    `(G, S, P, 8)`; only the judged steps `within` `(N, T)` count. A centre outside a bend of the
    lane is still alongside it. Each prediction's lane reaches `SOURCE_PATH_MARGIN_M` beyond its
    own farthest centre. Each scene's lane is rebuilt once for its farthest prediction
    (`source_lane_paths`); a nearer prediction's lane is its prefix ending where the rebuild would
    have stopped, so each prediction is scored as if alone. All on the centres' device.
    """
    lanes = route_lanes.float()
    reaches = torch.linalg.vector_norm(centres, dim=-1).masked_fill(~within, 0.0).amax(1)
    reaches = reaches + SOURCE_PATH_MARGIN_M
    required = reaches.new_full((lanes.shape[0],), -torch.inf).scatter_reduce(
        0, scene, reaches, reduce="amax"
    )
    paths = source_lane_paths(lanes, required, chain_tolerance_m)
    chained = paths.chained[scene]
    reached = chained & (paths.past_ego_m[scene].double() >= reaches[:, None])
    slot = torch.where(reached.any(-1), reached.int().argmax(-1), chained.sum(-1) - 1)
    end = paths.boundary[scene].gather(1, slot[:, None])
    # Nothing past the farthest prediction's lane end is read; segment `i` joins points `i` and `i + 1`.
    reach_points = int(end.max()) + 1 if len(end) else paths.path.shape[1]
    path = paths.path[scene, :reach_points]
    valid = paths.point_valid[scene, :reach_points]
    p1, p2 = path[:, :-1], path[:, 1:]
    position = torch.arange(p1.shape[1], device=path.device)
    segment_ok = (
        valid[:, :-1]
        & valid[:, 1:]
        & (torch.linalg.vector_norm(p2 - p1, dim=-1) > MIN_SEGMENT_M)
        & (position[None] < end)
    )
    past = past_path_ends(centres, p1.to(centres), p2.to(centres), segment_ok)
    return (past <= PAST_LANE_END_M) & within


def keep_lane(
    trajs: torch.Tensor,
    shapes: torch.Tensor,
    steps: torch.Tensor,
    lanes: torch.Tensor,
    geometry: RouteGeometry,
    p: dict,
    step_s: float,
) -> dict[str, torch.Tensor]:
    """The lane-keeping fields `(N,)` of samples `trajs` `(N, T, 4)` with ego shapes `(N, 3)`.

    The samples are judged over their `steps` of `step_s`, on the route `geometry` of their
    scenes: one scene `lanes` `(1, S, P, 8)` all samples share, or one per sample `(N, S, P, 8)`,
    measured in one batch either way. It also gives `line_depth_steps_m` `(N, T)`, the tyre depth
    onto a painted line at every step: minus the line half width where none is near or the step
    is not scored, minus infinity past `steps`.
    """
    half_line = float(p["line_half_width_m"])
    count, total = trajs.shape[:2]
    scenes = lanes.shape[0]
    rows = torch.arange(count, device=trajs.device)
    poses = trajs[..., :4].double().clone()
    poses[..., 2:] = poses[..., 2:] / torch.linalg.vector_norm(
        poses[..., 2:], dim=-1, keepdim=True
    ).clamp_min(1e-6)
    offset, length, width = ego_box(shapes.double().to(trajs.device))
    centres = poses[..., :2] + poses[..., 2:] * offset[:, None, None]
    judged = steps.to(trajs.device)
    within = torch.arange(total, device=trajs.device)[None] < judged[:, None]
    scene = rows if scenes == count else torch.zeros_like(rows)
    scored = scored_steps(lanes, centres, within, scene, float(p["chain_tolerance_m"]))

    def by_scene(values: torch.Tensor) -> torch.Tensor:
        """Per-step values `(N, T, ...)` as `(G, Q, ...)`, the steps of each scene in one row."""
        return values.reshape(scenes, -1, *values.shape[2:])

    scene_scored = by_scene(scored)
    centre_out = masked_route_distance(by_scene(centres)[..., None, :], scene_scored, geometry)
    centre_out = centre_out[..., 0].reshape(count, total).amax(1)
    tyre_width = width - 2 * float(p["tyre_inset_m"])
    order, kept = packed_rows(scene_scored)

    def picked(values: torch.Tensor) -> torch.Tensor:
        """The scored steps of per-step values `(N, T, ...)`, packed per scene `(G, W, ...)`."""
        values = by_scene(values)
        index = order.reshape(*order.shape, *(1,) * (values.dim() - 2))
        return values.gather(1, index.expand(-1, -1, *values.shape[2:]))

    def per_step(values: torch.Tensor) -> torch.Tensor:
        """Per-sample values `(N,)` repeated over the steps `(N, T)`."""
        return values[:, None].expand(-1, total)

    scored_depth, scored_kinds = painted_line_depth(
        picked(poses),
        picked(per_step(offset)),
        picked(per_step(length)),
        picked(per_step(tyre_width)),
        geometry,
        half_line,
    )
    depth = poses.new_full(scene_scored.shape, -half_line).scatter(
        1, order, torch.where(kept, scored_depth, -half_line)
    )
    kinds = torch.full_like(scene_scored, NO_LINE, dtype=torch.long).scatter(
        1, order, torch.where(kept, scored_kinds, NO_LINE)
    )
    depth = depth.reshape(count, total).masked_fill(~within, -torch.inf)
    kinds = kinds.reshape(count, total)
    worst = depth.argmax(1)
    worst_depth = depth[rows, worst]
    touched = worst_depth > -half_line
    return {
        "centre_out_m": centre_out,
        "line_depth_m": worst_depth,
        "line_type": torch.where(touched, kinds[rows, worst], NO_LINE).double(),
        "line_depth_seconds": torch.where(touched, (worst + 1).double() * step_s, torch.nan),
        "unscored_step_ratio": 1.0 - scored.sum(1).double() / judged,
        "line_depth_steps_m": depth,
    }


@torch.no_grad()
def lane_keeping(
    trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    steps: torch.Tensor,
    p: dict,
    step_s: float,
) -> dict[str, torch.Tensor]:
    """The lane-keeping fields of the poses `trajs` `(N, T, 4)` over their `steps`, per sample `(N,)`.

    The fields are the largest centre distance off the route lanes; the deepest tyre reach onto a
    painted line, with its line type and time (NaN when no tyre comes near a line); the share of
    steps past the route-lane ends; and `passed`, whether the centre and the tyres keep within
    their tolerances with at least one step scored (a sample with no scored step cannot show it
    kept its lane, so it fails). `line_depth_steps_m` `(N, T)` is per step, as in `keep_lane`.
    All samples are measured in one batch on the poses' device, against one shared scene's lanes
    or each against its own.
    """
    count = trajs.shape[0]
    lanes = resolve_lane_tensor(data["route_lanes"], count)
    types = data["route_lane_types"]
    types = types[None] if types.ndim == 2 else types
    # The evidence's `ego_shape` row: [base_link_to_front, length, width]
    shapes = data["ego_shape"].reshape(-1, 3)
    if lanes.shape[0] != 1 or len(types) != 1:
        lanes = lanes.expand(count, *lanes.shape[1:])
        types = types.expand(count, *types.shape[1:])
    lanes = lanes.to(trajs.device)
    geometry = route_geometry(lanes, types.to(trajs.device))
    out = keep_lane(trajs, shapes.expand(count, -1), steps, lanes, geometry, p, step_s)
    out = {key: value.to(trajs.dtype) for key, value in out.items()}
    out["centre_on_route_lanes"] = out["centre_out_m"] <= float(p["centre_tolerance_m"])
    out["off_painted_lines"] = out["line_depth_m"] <= float(p["max_line_depth_m"])
    out["scored"] = out["unscored_step_ratio"] < 1.0
    out["passed"] = out["centre_on_route_lanes"] & out["off_painted_lines"] & out["scored"]
    return out


@torch.no_grad()
def evaluate_lane_follow(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Lane-follow success over `horizon_s`, or a sample's judged span.

    The box centre stays on the route lanes and the tyres stay off their painted lines (see the
    module docstring).
    """
    p = {**DEFAULT_PARAMETERS, **parameters}
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 4:
        raise ValueError("lane_follow needs predicted poses (N, T, 4) [x, y, cos, sin]")
    step_s = step_seconds(data)
    steps = judged_steps(
        ego_trajs, spans, float(p["horizon_s"]), step_s=step_s, label="lane_follow"
    )
    result = lane_keeping(ego_trajs, data, steps, p, step_s)
    result.pop("line_depth_steps_m")  # per step, not a per-sample detail
    result |= span_details(steps, ego_trajs, step_s=step_s)
    passed = result.pop("passed")
    to_score = ego_trajs.dtype
    return MetricEvaluation(
        scores={"success_rate_percent": passed.to(to_score) * 100.0},
        details={"lane_follow": {key: value.to(to_score) for key, value in result.items()}},
    )
