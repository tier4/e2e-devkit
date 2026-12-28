"""Batched polyline geometry: thinning, arc lengths, projection onto chains, and interpolation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from e2e_devkit.geometry.angles import unwrap_yaws
from e2e_devkit.geometry.segments import MIN_SEGMENT_M, nearest_segment, segment_projection
from e2e_devkit.geometry.transforms import unit


def thinning_mask(points: torch.Tensor, spacing: float, end_spacing: float = 0.01) -> torch.Tensor:
    """Return which points `(..., T)` of polylines `(..., T, 2)` to keep: the first, each at least `spacing` from the previous kept one, and the last unless it is within `end_spacing` of the last kept one."""
    kept = torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
    kept[..., 0] = True
    last = points[..., 0, :]
    for k in range(1, points.shape[-2]):
        far = (points[..., k, :] - last).square().sum(-1) >= spacing**2
        kept[..., k] = far
        last = torch.where(far[..., None], points[..., k, :], last)
    kept[..., -1] |= (points[..., -1, :] - last).square().sum(-1) >= end_spacing**2
    return kept


def segment_lengths(points: torch.Tensor) -> torch.Tensor:
    """Return the length `(..., P - 1)` of each segment of polylines `(..., P, 2)`."""
    return torch.linalg.vector_norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)


def arc_lengths(points: torch.Tensor) -> torch.Tensor:
    """Return the cumulative arc length `(..., P)` of polylines `(..., P, 2)`, zero at the first point."""
    return F.pad(segment_lengths(points).cumsum(-1), (1, 0))


def point_headings(points: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Return the unit headings `(P, 2)` `[cos, sin]` of polylines laid end to end as points `(P, 2)`.

    `ends` `(P,)` marks each polyline's last point. A point faces its polyline's next distinct point;
    a point with none after it faces like the polyline's last segment of non-zero length. Raises
    `ValueError` for a polyline without two distinct points.
    """
    count = points.shape[0]
    if not count:
        return torch.empty_like(points)
    index = torch.arange(count, device=points.device)
    polyline = F.pad(ends[:-1], (1, 0)).cumsum(0)
    steps = torch.linalg.vector_norm(torch.diff(points, dim=0), dim=-1)
    # Segment i runs from point i to point i + 1 of the same polyline.
    directed = F.pad((steps > MIN_SEGMENT_M) & ~ends[:-1], (0, 1))
    following = torch.where(directed, index, count).flip(0).cummin(0).values.flip(0)
    preceding = torch.where(directed, index, -1).cummax(0).values
    ahead = (following < count) & (polyline[following.clamp(max=count - 1)] == polyline)
    behind = (preceding >= 0) & (polyline[preceding.clamp(min=0)] == polyline)
    if not (ahead | behind).all():
        raise ValueError("every polyline needs at least two distinct points to have a heading")
    segment = torch.where(ahead, following, preceding)
    return unit(points[segment + 1] - points[segment])


def polylines_meet_square(
    points: torch.Tensor, ends: torch.Tensor, half_size: float
) -> torch.Tensor:
    """Return whether the bounding box of each polyline `(L,)` meets the square `[-half_size, half_size]` on both axes.

    The polylines are laid end to end as points `(P, 2)`; `ends` `(P,)` marks each one's last point.
    """
    polyline = F.pad(ends[:-1], (1, 0)).cumsum(0)[:, None].expand(-1, 2)
    count = int(ends.sum())
    lower = points.new_full((count, 2), math.inf).scatter_reduce(0, polyline, points, "amin")
    upper = points.new_full((count, 2), -math.inf).scatter_reduce(0, polyline, points, "amax")
    return (lower <= half_size).all(-1) & (upper >= -half_size).all(-1)


def project_onto_segments(
    points: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    extend_ends: bool = False,
    min_length: float = MIN_SEGMENT_M,
) -> torch.Tensor:
    """Return the arc length `(P,)` of each point `(P, 2)` projected onto its nearest segment of a chain `(S, 2)`.

    The segments are laid end to end; those not longer than `min_length` are ignored. With
    `extend_ends` a point beyond the first or last segment is measured along that segment's line
    instead of held at the chain's end. The first of equally near segments wins.
    """
    length = torch.linalg.vector_norm(ends - starts, dim=-1)
    keep = length > min_length
    starts, ends, length = starts[keep], ends[keep], length[keep]
    cumulative = F.pad(length.cumsum(0)[:-1], (1, 0))
    if not len(length):
        # A chain with no segment longer than min_length has length zero.
        return points.new_zeros(points.shape[0])
    nearest, t, _ = nearest_segment(points, starts, ends)
    if extend_ends:
        lower = torch.where(nearest == 0, -math.inf, 0.0)
        upper = torch.where(nearest == len(length) - 1, math.inf, 1.0)
        t = torch.minimum(torch.maximum(t, lower.to(t)), upper.to(t))
    else:
        t = t.clamp(0.0, 1.0)
    return cumulative[nearest] + t * length[nearest]


def arc_at_projection(
    points: torch.Tensor, chains: torch.Tensor, segments: torch.Tensor
) -> torch.Tensor:
    """Return the arc length `(B, K)` of the foot of each point `(B, K, 2)` on its segment `(B, K)`.

    A segment is the one from chain point `i` to `i + 1` of the row's chain `(B, F, >=2)`. The foot
    is held within the segment; the arc length is measured from the chain's first point.
    """
    arc = arc_lengths(chains[..., :2])
    index = segments[..., None].expand(-1, -1, 2)
    starts = chains[..., :2].gather(1, index)
    ends = chains[..., :2].gather(1, (index + 1).clamp(max=chains.shape[1] - 1))
    foot = segment_projection(points[..., None, :], starts[..., None, :], ends[..., None, :])[0]
    length = torch.linalg.vector_norm(ends - starts, dim=-1)
    return arc.gather(1, segments) + foot[..., 0, 0].clamp(0.0, 1.0) * length


def interpolate_between(
    low: torch.Tensor,
    high: torch.Tensor,
    start: torch.Tensor,
    stop: torch.Tensor,
    s: torch.Tensor | float,
) -> torch.Tensor:
    """Return the values at `s` on the lines from `start` at `low` to `stop` at `high`, all broadcast together: linear, and `start` where `high - low` is not above 1e-9."""
    span = high - low
    return start + torch.where(span > 1e-9, (s - low) / span, 0.0) * (stop - start)


def interpolate_at_arc(
    arc: torch.Tensor, values: torch.Tensor, s: torch.Tensor, *, extend_end: bool = False
) -> torch.Tensor:
    """Return `values` `(C, T, ...)` given at the non-decreasing arc lengths `arc` `(C, T)`, linearly interpolated at `s` `(C, ...)`.

    The result has shape `(*s.shape, ...)`. Past either end it holds the first or last value; with
    `extend_end` it continues along the last interval past the last knot. At an arc length shared by
    several knots (a repeated vertex) the value is the last of them. Trailing value channels share
    one search.
    """
    flat = s.reshape(s.shape[0], -1)
    last = arc.shape[1] - 1
    index = (torch.searchsorted(arc.contiguous(), flat.contiguous(), right=True) - 1).clamp(
        0, last - 1
    )
    channels = values.reshape(values.shape[0], values.shape[1], -1)
    rows = index[..., None].expand(-1, -1, channels.shape[2])
    inside = interpolate_between(
        arc.gather(1, index)[..., None],
        arc.gather(1, index + 1)[..., None],
        channels.gather(1, rows),
        channels.gather(1, rows + 1),
        flat[..., None],
    )
    last_values = channels[:, -1:].expand_as(inside)
    if extend_end:
        last_values = torch.where((flat > arc[:, -1:])[..., None], inside, last_values)
    held = torch.where(
        (flat <= arc[:, :1])[..., None],
        channels[:, :1],
        torch.where((flat >= arc[:, -1:])[..., None], last_values, inside),
    )
    return held.reshape(*s.shape, *values.shape[2:])


def interpolate_at_frames(
    values: torch.Tensor, places: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Return values `(B, F, C)` given per frame, read at fractional frames `places` `(B, H)` into `(B, H, C)`.

    Values are interpolated linearly between the two frames around each place. A row has `counts`
    `(B,)` frames. A place before the first or past the last reads that frame. A place exactly on a
    frame reads it alone, so an unknown (NaN) neighbour or the padding past a row's frames does not
    spread, as it would through `interpolate_at_arc`.
    """
    last = (counts - 1)[:, None]
    frame = places.floor().long().clamp_min(0).minimum(last)
    along = (places - frame).clamp(0, 1)[..., None].to(values.dtype)
    rows = torch.arange(len(values), device=values.device)[:, None]
    low, high = values[rows, frame], values[rows, torch.minimum(frame + 1, last)]
    return torch.where(along > 0, torch.lerp(low, high, along), low)


def interpolate_poses(
    times: torch.Tensor, poses: torch.Tensor, targets: torch.Tensor, *, extend_end: bool = False
) -> torch.Tensor:
    """Return planar poses `(C, K, 3)` `[x, y, yaw]` at the times `targets` `(C, K)` from poses `(C, T, 3)` at the non-decreasing `times` `(C, T)`.

    The yaws are unwrapped in the poses' dtype, then x, y and yaw are interpolated linearly in
    float64 (`interpolate_at_arc`) and returned in the poses' dtype. Past either end the pose is
    held; with `extend_end` it continues along the last interval.
    """
    knots = torch.cat((poses[..., :2], unwrap_yaws(poses[..., 2])[..., None]), dim=-1)
    return interpolate_at_arc(
        times.double(), knots.double(), targets.double(), extend_end=extend_end
    ).to(poses.dtype)


def poses_at_times(
    poses: torch.Tensor, interval: float, times: torch.Tensor, *, extrapolate: bool = False
) -> torch.Tensor:
    """Return the plans `poses` `(B, N, 3)` `[x, y, yaw]` read at `times` `(K,)` seconds, as `(B, K, 3)` in their dtype and on their device.

    Pose `i` is at `(i + 1) * interval` seconds, after a current pose of zeros at 0 s. The poses are
    interpolated by `interpolate_poses`: held past the last pose or, with `extrapolate`, continued
    along the last interval.
    """
    knots = F.pad(poses, (0, 0, 1, 0))
    knot_times = torch.arange(knots.shape[1], dtype=torch.float64, device=poses.device) * interval
    return interpolate_poses(
        knot_times.expand(len(poses), -1),
        knots,
        times.to(device=poses.device, dtype=torch.float64).expand(len(poses), -1),
        extend_end=extrapolate,
    )


def chord_breaks(
    points: torch.Tensor, valid: torch.Tensor, tolerance: float, max_length: float
) -> torch.Tensor:
    """Return which points `(B, N)` of polylines `(B, N, 2)` (point validity `(B, N)`, the valid points a prefix) to keep so the chord between two kept points passes within `tolerance` of every point between them and spans at most `max_length` of arc: the first and last valid points, and from each kept point the farthest one such a chord reaches."""
    batch, count = points.shape[:2]
    arc = arc_lengths(points)
    between = torch.arange(count, device=points.device)
    first, last = between[:, None], between[None, :]
    starts = points[:, :, None].expand(batch, count, count, 2).reshape(batch, count * count, 2)
    ends = points[:, None, :].expand(batch, count, count, 2).reshape(batch, count * count, 2)
    _, distance = segment_projection(points, starts, ends)
    distance = distance.reshape(batch, count, count, count).permute(0, 2, 3, 1)
    inside = (between[None, None, :] > first[..., None]) & (
        between[None, None, :] < last[..., None]
    )
    deviation = distance.masked_fill(~inside[None], 0.0).amax(-1)
    reach = (
        (deviation <= tolerance)
        & (arc[:, None, :] - arc[:, :, None] <= max_length)
        & (last > first)[None]
        & valid[:, None, :]
    )
    farthest = torch.where(reach, between[None, None, :], -1).amax(-1)
    ends = valid.sum(-1) - 1
    kept = torch.zeros_like(valid)
    at = torch.zeros(len(points), dtype=torch.long, device=points.device)
    rows = torch.arange(len(points), device=points.device)
    kept[rows, at] = valid[:, 0]
    for _ in range(count - 1):
        at = torch.where(at < ends, farthest[rows, at].clamp(min=at + 1), at)
        kept[rows, at] = valid[rows, at]
    return kept


def compact_rows(
    values: torch.Tensor, kept: torch.Tensor, *, repeat_last: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the rows of `values` `(..., T, D)` where `kept` `(..., T)` is true, moved to the front of their axis in order, and their count `(...)`.

    The rows after them are the dropped ones in order. With `repeat_last` they are the last kept row
    repeated, and the axis is cut to the largest count.
    """
    order = torch.sort((~kept).to(torch.int8), dim=-1, stable=True).indices
    count = kept.sum(dim=-1)
    if repeat_last:
        order = order[..., : int(count.max())]
        slots = torch.arange(order.shape[-1], device=order.device)
        order = order.gather(-1, torch.minimum(slots.expand_as(order), count[..., None] - 1))
    return values.gather(-2, order[..., None].expand(*order.shape, values.shape[-1])), count
