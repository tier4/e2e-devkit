"""Batched segment geometry: projections, distances, nearest segments, intersections and clipping."""

from __future__ import annotations

import torch

#: A segment this short or shorter (m) has no direction; two points this close are one.
MIN_SEGMENT_M = 1e-6
#: A row of coordinates whose absolute values sum to this or less is padding (all zero), not a point.
PADDING_NORM = 1e-6

MAX_POINT_SEGMENT_PAIRS = 10_000_000


def segment_projection(
    points: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return, for points `(..., P, 2)` and segments `(..., S, 2)`, the foot parameter and the distance, both `(..., P, S)`.

    The parameter is the position of the point's foot on the segment's supporting line: 0 at the
    start, 1 at the end, unclamped, and 0 on a zero-length segment. The distance is from the point to
    the segment. Past an end it is measured from that end point, so two segments sharing a vertex
    give a point the same distance.
    """
    direction = ends - starts
    relative = points[..., :, None, :] - starts[..., None, :, :]
    length_sq = direction.square().sum(-1)
    length_sq = torch.where(length_sq > 0, length_sq, 1.0)
    along = (relative * direction[..., None, :, :]).sum(-1) / length_sq[..., None, :]
    closest = along.clamp(0.0, 1.0)[..., None] * direction[..., None, :, :]
    past_end = points[..., :, None, :] - ends[..., None, :, :]
    offset = torch.where((along >= 1.0)[..., None], past_end, relative - closest)
    return along, torch.linalg.vector_norm(offset, dim=-1)


def same_level(
    heights: torch.Tensor,
    reference: torch.Tensor,
    distances: torch.Tensor,
    level_m: float,
    grade: float,
) -> torch.Tensor:
    """Return whether heights `(...)` are on the road level of the reference heights `(...)` at `distances` `(...)` from them: within `level_m` plus `grade` times the distance. An unknown height (NaN) on either side counts as the same level."""
    return ~((heights - reference).abs() > level_m + grade * distances)


def segments_near_points(
    points: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, distance: float
) -> torch.Tensor:
    """Return whether each segment `(..., S)` may lie within `distance` of some of the points `(..., P, 2)`.

    The segments are `(..., S, 2)`. The test is that a segment's bounding box comes within `distance`
    (plus rounding slack) of the points' bounding box. It is `False` only for segments farther than
    `distance` from every point, so it can drop far segments before the exact `segment_projection`.
    """
    # The largest coordinate magnitude, as a 0-d tensor (no host sync); empty inputs count as 0.
    scale = torch.cat(
        [starts.new_zeros(1)]
        + [values.abs().nan_to_num(0.0).flatten() for values in (points, starts, ends)]
    ).amax()
    slack = distance + 8 * torch.finfo(starts.dtype).eps * scale
    low = (points.amin(-2) - slack)[..., None, :]
    high = (points.amax(-2) + slack)[..., None, :]
    return ((torch.maximum(starts, ends) >= low) & (torch.minimum(starts, ends) <= high)).all(-1)


def nearest_segment(
    points: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return, for points `(..., P, 2)`, the index, foot parameter and distance, each `(..., P)`, of the nearest segment of `(..., S, 2)`.

    The first of equally near segments wins. The parameter is unclamped, as in `segment_projection`.
    Segments where the validity mask `(..., S)` is false are ignored; a row with none valid has
    infinite distance.
    """
    along, distance = segment_projection(points, starts, ends)
    if valid is not None:
        distance = distance.masked_fill(~valid[..., None, :], torch.inf)
    index = distance.argmin(-1, keepdim=True)
    return index[..., 0], along.gather(-1, index)[..., 0], distance.gather(-1, index)[..., 0]


def nearest_segment_offsets(
    points: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    max_pairs: int = MAX_POINT_SEGMENT_PAIRS,
    *,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the lateral and longitudinal offsets `(..., P)` of each point `(..., P, 2)` from its nearest segment of `(..., S, 2)`.

    The lateral offset is signed, positive to the left of the segment's supporting line. The
    longitudinal one is the distance beyond the segment's ends, 0 beside it. The points and the
    segments have the same leading dims. Points are taken in chunks of at most `max_pairs`
    point-segment pairs. Segments where the validity mask `(..., S)` is false are ignored. Raises
    `ValueError` when a row has no segment.
    """
    if valid is None:
        valid = torch.ones(starts.shape[:-1], dtype=torch.bool, device=starts.device)
    if not bool(valid.any(-1).all()):
        raise ValueError("at least one segment is required")
    length_sq = (ends - starts).square().sum(-1)
    length = torch.where(length_sq > 0, length_sq, 1.0).sqrt()
    chunk = max(1, max_pairs // length.numel())
    lateral, longitudinal = [], []
    for part in points.split(chunk, dim=-2):
        nearest, t, _ = nearest_segment(part, starts, ends, valid=valid)
        start, end = (value.take_along_dim(nearest[..., None], -2) for value in (starts, ends))
        nearest_length = length.gather(-1, nearest)
        lateral.append(orientation(start, end, part) / nearest_length)
        longitudinal.append((t - t.clamp(0.0, 1.0)).abs() * nearest_length)
    return torch.cat(lateral, -1), torch.cat(longitudinal, -1)


def orientation(starts: torch.Tensor, ends: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Return the cross product `(...)` of `ends - starts` and `points - starts` `(..., 2)`: positive when the point lies left of the line `starts -> ends`, zero on it."""
    return (ends[..., 0] - starts[..., 0]) * (points[..., 1] - starts[..., 1]) - (
        ends[..., 1] - starts[..., 1]
    ) * (points[..., 0] - starts[..., 0])


def _on_segment(
    starts: torch.Tensor, ends: torch.Tensor, points: torch.Tensor, cross: torch.Tensor
) -> torch.Tensor:
    """Return whether the points, collinear with `starts -> ends` when `cross` is zero, lie on those segments."""
    low, high = torch.minimum(starts, ends), torch.maximum(starts, ends)
    return (cross == 0) & ((points >= low) & (points <= high)).all(-1)


def segments_intersect(
    first_starts: torch.Tensor,
    first_ends: torch.Tensor,
    second_starts: torch.Tensor,
    second_ends: torch.Tensor,
    touching: bool = True,
) -> torch.Tensor:
    """Return whether the segments `first_starts -> first_ends` and `second_starts -> second_ends` `(..., 2)` intersect.

    The segments broadcast against each other. Touching (an endpoint on the other segment, collinear
    overlap) counts. With `touching=False` only proper crossings do: each segment strictly separates
    the other's endpoints.
    """
    d1 = orientation(second_starts, second_ends, first_starts)
    d2 = orientation(second_starts, second_ends, first_ends)
    d3 = orientation(first_starts, first_ends, second_starts)
    d4 = orientation(first_starts, first_ends, second_ends)
    if not touching:
        return (d1 * d2 < 0.0) & (d3 * d4 < 0.0)
    proper = ((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0)) & (d1 != d2) & (d3 != d4)
    touches = (
        _on_segment(second_starts, second_ends, first_starts, d1)
        | _on_segment(second_starts, second_ends, first_ends, d2)
        | _on_segment(first_starts, first_ends, second_starts, d3)
        | _on_segment(first_starts, first_ends, second_ends, d4)
    )
    return proper | touches


def crossing_parameters(
    first_starts: torch.Tensor,
    first_ends: torch.Tensor,
    second_starts: torch.Tensor,
    second_ends: torch.Tensor,
    *,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Return the parameter `t` `(...)` along `first_starts -> first_ends` `(..., 2)` where it crosses `second_starts -> second_ends` `(..., 2)`.

    The segments broadcast against each other. `t` is NaN where they do not cross or are parallel.
    A crossing up to `tolerance` (in segment parameter) beyond either segment's ends counts, with `t`
    clamped to `[0, 1]`: a line through a shared vertex of consecutive segments then meets one of
    them whichever side rounding puts it on.
    """
    first, second = first_ends - first_starts, second_ends - second_starts
    offset = second_starts - first_starts
    denominator = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    t = (offset[..., 0] * second[..., 1] - offset[..., 1] * second[..., 0]) / denominator
    u = (offset[..., 0] * first[..., 1] - offset[..., 1] * first[..., 0]) / denominator
    low, high = -tolerance, 1.0 + tolerance
    hit = (denominator.abs() > 1e-9) & (t >= low) & (t <= high) & (u >= low) & (u <= high)
    return torch.where(hit, t.clamp(0.0, 1.0), torch.full_like(t, torch.nan))


def parts_between(
    start_x: torch.Tensor,
    end_x: torch.Tensor,
    low: torch.Tensor | float,
    high: torch.Tensor | float,
    min_run: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the part of segments running from `start_x` to `end_x` `(...)` along one axis that lies within `low <= x <= high`.

    The result is the parameters `enter` and `leave` `(...)` on the segment (0 at its start, 1 at its
    end) and whether there is such a part `(...)`. A single point (a segment touching the range with
    one end) counts. A segment advancing no more than `min_run` along the axis runs across the range:
    all of it lies within when its start does, none otherwise.
    """
    run = end_x - start_x
    along = run.abs() > min_run
    safe = torch.where(along, run, torch.ones_like(run))
    first, second = (low - start_x) / safe, (high - start_x) / safe
    enter, leave = torch.minimum(first, second), torch.maximum(first, second)
    within = torch.where(
        along, (enter <= 1.0) & (leave >= 0.0), (start_x >= low) & (start_x <= high)
    )
    enter = torch.where(along, enter.clamp(0.0, 1.0), torch.zeros_like(enter))
    leave = torch.where(along, leave.clamp(0.0, 1.0), torch.ones_like(leave))
    return enter, leave, within
