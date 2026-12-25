"""The lane the ego travels on, rebuilt for every scene of a batch from its lane tensor.

The lane is the lanelet under the ego, chained forward through the successors that start where it
ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from e2e_devkit.geometry.segments import (
    MIN_SEGMENT_M,
    PADDING_NORM,
    segment_projection,
)

MIN_SOURCE_HEADING_ALIGNMENT = 0.8
SOURCE_DISTANCE_TIE_M = 0.1
# A source lane is searched this far (m) past the end of the drive's path.
SOURCE_PATH_MARGIN_M = 20.0


def valid_point_mask(lane: torch.Tensor) -> torch.Tensor:
    """The rows of lanelets `(..., P, D)` that hold a point, not padding."""
    return lane[..., :4].abs().sum(dim=-1) > PADDING_NORM


def lane_half_widths(lane: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The median `(left, right)` boundary offset lengths `(...)` of the points of lanelets `(..., P, D)`."""
    padding = ~valid_point_mask(lane)
    left, right = lane[..., 4:6].norm(dim=-1), lane[..., 6:8].norm(dim=-1)
    return (
        left.masked_fill(padding, torch.nan).nanmedian(dim=-1).values,
        right.masked_fill(padding, torch.nan).nanmedian(dim=-1).values,
    )


@dataclass(frozen=True)
class SourcePaths:
    """The ego's lane in each of `G` scenes, padded.

    `path` `(G, L, 2)` holds the path points, with validity `point_valid` `(G, L)`. Per chained
    lanelet slot `(G, D)`: `lanelets` is its lanelet (-1 in an unused slot), `chained` marks the
    used slots (the first is the source lanelet), `boundary` is the index of its last path point
    and `past_ego_m` the path's length up to it past the ego. `heading_aligned` `(G,)` says whether
    the source lanelet runs along the ego heading.
    """

    path: torch.Tensor
    point_valid: torch.Tensor
    boundary: torch.Tensor
    past_ego_m: torch.Tensor
    chained: torch.Tensor
    lanelets: torch.Tensor
    heading_aligned: torch.Tensor

    def segments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The paths' segments, starts and ends `(G, K, 2)`, and which of them `(G, K)` are longer than `MIN_SEGMENT_M`, not degenerate or padding; segment `i` joins the path points `i` and `i + 1`."""
        points = int(self.point_valid.sum(-1).max())
        starts, ends = self.path[:, : points - 1], self.path[:, 1:points]
        kept = self.point_valid[:, 1:points] & ((ends - starts).norm(dim=-1) > MIN_SEGMENT_M)
        return starts, ends, kept


def _source_lanelet(
    p1: torch.Tensor,
    p2: torch.Tensor,
    last: torch.Tensor,
    usable: torch.Tensor,
    segment_ok: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The source lanelet `(G,)` of each scene from its lanelets' segments `(G, S, P - 1, 2)` starts `p1` and ends `p2`, and whether it runs along the ego heading `(G,)`."""
    scenes, slots = p1.shape[:2]
    along, distance = segment_projection(p1.new_zeros(scenes, slots, 1, 2), p1, p2)
    distance = distance[:, :, 0].masked_fill(~segment_ok, torch.inf)
    segment = distance.argmin(-1)
    lane_distance = distance.gather(-1, segment[..., None])[..., 0].masked_fill(~usable, torch.inf)
    pick = segment[..., None, None].expand(-1, -1, 1, 2)
    start = p1.gather(2, pick)[:, :, 0]
    tangent = p2.gather(2, pick)[:, :, 0] - start
    aligned = usable & (tangent[..., 0] / tangent.norm(dim=-1) >= MIN_SOURCE_HEADING_ALIGNMENT)
    ahead = last - start
    ahead_ratio = ahead[..., 0] / ahead.norm(dim=-1).clamp_min(MIN_SEGMENT_M)
    closest = lane_distance.masked_fill(~aligned, torch.inf).amin(-1, keepdim=True)
    tied = aligned & (lane_distance <= closest + SOURCE_DISTANCE_TIE_M)
    choice = ahead_ratio.masked_fill(~tied, -torch.inf).argmax(-1)
    source = torch.where(aligned.any(-1), choice, lane_distance.argmin(-1))
    return source, aligned.any(-1)


def _pack_path(
    points: torch.Tensor,
    count: torch.Tensor,
    chain: torch.Tensor,
    past: torch.Tensor,
    heading_aligned: torch.Tensor,
) -> SourcePaths:
    """The `SourcePaths` of the chained lanelets `chain` `(G, S)` of the lanelet points `(G, S, P, 2)` with `count` `(G, S)` points each."""
    device = points.device
    slots, points_per_lane = points.shape[1:3]
    chained = chain >= 0
    lanelet = chain.clamp_min(0)
    grid = torch.arange(points_per_lane, device=device)
    leading = torch.arange(slots, device=device)[:, None] == 0
    kept = (
        chained[..., None] & (grid < count.gather(1, lanelet)[..., None]) & ((grid >= 1) | leading)
    )
    chained_points = points.gather(1, lanelet[..., None, None].expand(-1, -1, points_per_lane, 2))
    flat_kept = kept.flatten(1)
    packed = torch.sort((~flat_kept).int(), dim=1, stable=True).indices
    path = chained_points.flatten(1, 2).gather(1, packed[..., None].expand(-1, -1, 2))
    return SourcePaths(
        path=path,
        point_valid=flat_kept.gather(1, packed),
        boundary=kept.sum(-1).cumsum(-1) - 1,
        past_ego_m=past,
        chained=chained,
        lanelets=chain,
        heading_aligned=heading_aligned,
    )


def source_lane_paths(
    lanes: torch.Tensor, required_m: torch.Tensor, chain_tolerance_m: float
) -> SourcePaths:
    """The ego's lane from the ego origin in each of `G` scenes at once, on the lanes' device: lanes `(G, S, P, D>=8)`, each scene's lane covering `required_m` `(G,)` ahead of the ego.

    The source lanelet is the nearest one whose nearest segment heads within
    `MIN_SOURCE_HEADING_ALIGNMENT` of +x, ties within `SOURCE_DISTANCE_TIE_M` going to the
    one running most along +x (`heading_aligned`); without one, the nearest lanelet. Its
    successors are chained one lanelet per step for every scene together: the unused
    lanelet starting within `chain_tolerance_m` of the path's end whose overall direction
    best follows the path's last segment, until the path runs `required_m` past the ego.
    """
    scenes, slots, points_per_lane = lanes.shape[:3]
    device = lanes.device
    rows = torch.arange(scenes, device=device)
    real = lanes[..., :4].abs().sum(-1) > PADDING_NORM
    order = torch.sort((~real).int(), dim=-1, stable=True).indices
    points = lanes[..., :2].gather(2, order[..., None].expand(-1, -1, -1, 2))
    count = real.sum(-1)
    p1, p2 = points[:, :, :-1], points[:, :, 1:]
    lengths = (p2 - p1).norm(dim=-1)
    index = torch.arange(points_per_lane - 1, device=device)
    exists = index < (count - 1)[..., None]
    segment_ok = exists & (lengths > MIN_SEGMENT_M)
    usable = (count >= 2) & segment_ok.any(-1)
    if bool((~usable.any(-1)).any()):
        raise ValueError("no usable lanelet centerline in this scene")
    tip = (count - 1).clamp_min(0)[..., None, None].expand(-1, -1, 1, 2)
    last = points.gather(2, tip)[:, :, 0]

    source, heading_aligned = _source_lanelet(p1, p2, last, usable, segment_ok)

    first, second = p1[rows, source], p2[rows, source]
    source_ok, source_lengths = segment_ok[rows, source], lengths[rows, source]
    step_vector = second - first
    t = (-(first * step_vector).sum(-1) / source_lengths.square().clamp_min(1e-30)).clamp(0, 1)
    foot = (
        (first + t[..., None] * step_vector)
        .norm(dim=-1)
        .masked_fill(~source_ok, torch.inf)
        .argmin(-1)
    )
    behind = (source_lengths * (source_ok & (index[None] < foot[:, None]))).sum(-1)
    behind = behind + t[rows, foot] * source_lengths[rows, foot]

    def last_direction(chosen: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The unit direction `(G, 2)` of the last segment set in `ok` `(G, P - 1)` of each scene's lanelet `chosen` `(G,)`, and whether it has one."""
        at = (index[None] * ok).argmax(-1)
        vector = p2[rows, chosen, at] - p1[rows, chosen, at]
        return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-30), ok.any(-1)

    tail, _ = last_direction(source, source_ok)
    chain = torch.full((scenes, slots), -1, dtype=torch.long, device=device)
    chain[:, 0] = source
    used = torch.nn.functional.one_hot(source, slots).bool()
    end = last[rows, source]
    length = lengths[rows, source].masked_fill(~exists[rows, source], 0.0).sum(-1)
    past = torch.full((scenes, slots), torch.nan, dtype=points.dtype, device=device)
    past[:, 0] = length - behind
    active = (length - behind) < required_m
    first_points = points[:, :, 0]
    overall = last - first_points
    overall_norm = overall.norm(dim=-1).clamp_min(MIN_SEGMENT_M)
    for step in range(1, slots):
        if not bool(active.any()):
            break
        alignment = (tail[:, None] * overall).sum(-1) / overall_norm
        near = (first_points - end[:, None]).norm(dim=-1) <= chain_tolerance_m
        open_slots = usable & ~used & near & (alignment > 0.0)
        best = alignment.masked_fill(~open_slots, -torch.inf).argmax(-1)
        grows = active & open_slots.any(-1)
        chain[:, step] = torch.where(grows, best, -1)
        used = used | (torch.nn.functional.one_hot(best, slots).bool() & grows[:, None])
        joint_vector = points[rows, best, 1] - end
        joint = joint_vector.norm(dim=-1)
        inner = exists[rows, best] & (index[None] >= 1)
        length = torch.where(
            grows, length + joint + lengths[rows, best].masked_fill(~inner, 0.0).sum(-1), length
        )
        inner_tail, has_inner = last_direction(best, segment_ok[rows, best] & (index[None] >= 1))
        joint_tail = joint_vector / joint.clamp_min(1e-30)[:, None]
        appended_tail = torch.where(
            has_inner[:, None],
            inner_tail,
            torch.where((joint > MIN_SEGMENT_M)[:, None], joint_tail, tail),
        )
        tail = torch.where(grows[:, None], appended_tail, tail)
        end = torch.where(grows[:, None], last[rows, best], end)
        past[:, step] = torch.where(grows, length - behind, torch.nan)
        active = grows & ((length - behind) < required_m)

    return _pack_path(points, count, chain, past, heading_aligned)
