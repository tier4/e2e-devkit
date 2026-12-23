"""Simple-turn success: over the horizon, the ego box never touches a road border.

The ego box is the evidence's `ego_shape` box (`ego_shape[0]` from the pose to the front,
`ego_shape[1]` long, `ego_shape[2]` wide) on every predicted pose; the borders are the evidence's
`road_borders` polylines, in the same ego frame as the prediction, an all-zero polyline being
padding (as the closed-loop road-border check reads them). A pose touches a border when the
distance between the box and a border segment is at most `contact_m` (0 m: touching counts).
Painted lines and route lanes are not looked at: a turn may cut a lane line, but never the kerb.
The horizon is 8 s, or a sample's span when one is given (`spans`: the case's `span_s`).
"""

from __future__ import annotations

import math

import torch

from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    judged_steps,
    span_details,
    step_seconds,
    within_steps,
)
from e2e_devkit.geometry.boxes import box_border_distance, box_corners, ego_box
from e2e_devkit.geometry.segments import MAX_POINT_SEGMENT_PAIRS, MIN_SEGMENT_M

DEFAULT_PARAMETERS = {"horizon_s": 8.0, "contact_m": 0.0}
# The bounding-box gap equals the distance where the box is axis-aligned and the segment parallel,
# and can then round above it: a pair whose gap is within this of the bound is measured too.
GAP_SLACK_M = 1e-6


def _deciding_distance(
    poses: torch.Tensor,
    offset: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    borders: torch.Tensor,
    valid: torch.Tensor,
    judged: torch.Tensor,
    *,
    contact_m: float,
) -> torch.Tensor:
    """The `box_border_distance` `(N, T)` of the boxes posed `(N, T, 4)` and the border polylines
    `(N, S, P, 2)` wherever it can decide the rule, infinite elsewhere.

    The value is exact on each judged step where it is at most `contact_m`, and at each sample's
    nearest judged step.

    A (pose, segment) pair is measured only when the gap between the box's and the segment's
    bounding boxes, a lower bound of their distance, is at most `contact_m` or the distance of the
    sample's pair of the smallest gap, give or take `GAP_SLACK_M` of rounding. Each pair is
    measured as a two-point border, and the distance of a box to polylines is the least over their
    segments, so every measured value is the one the dense `box_border_distance` gives.

    Before that, a segment enters the per-step gaps only when its gap to the bounding box of the
    whole judged drive, a lower bound of its gap to every judged box, is within the same bound
    taken from one measured pair: the segment nearest that drive box at its nearest judged step."""
    count, steps = poses.shape[:2]
    starts, ends = borders[:, :, :-1].flatten(1, 2), borders[:, :, 1:].flatten(1, 2)
    linked = (valid[:, :, :-1] & valid[:, :, 1:]).flatten(1) & (
        torch.linalg.vector_norm(ends - starts, dim=-1) > MIN_SEGMENT_M
    )
    corners = box_corners(poses, offset, length, width)
    box_low, box_high = corners.amin(-2), corners.amax(-2)
    low, high = torch.minimum(starts, ends), torch.maximum(starts, ends)

    def gaps(
        lows: torch.Tensor, highs: torch.Tensor, seg_low: torch.Tensor, seg_high: torch.Tensor
    ) -> torch.Tensor:
        return torch.linalg.vector_norm(
            torch.maximum(seg_low - highs, lows - seg_high).clamp_min(0.0), dim=-1
        )

    # The segments that can come within the bound of the whole judged drive.
    drive_low = box_low.masked_fill(~judged[..., None], math.inf).amin(1)
    drive_high = box_high.masked_fill(~judged[..., None], -math.inf).amax(1)
    drive_gap = gaps(drive_low[:, None], drive_high[:, None], low, high).masked_fill(
        ~linked, math.inf
    )

    def measured(
        starts: torch.Tensor,
        ends: torch.Tensor,
        sample: torch.Tensor,
        step: torch.Tensor,
        segment: torch.Tensor,
    ) -> torch.Tensor:
        # The segments are passed: the drive-box stage measures the map's, the gap stage the kept ones.
        return (
            torch.cat(
                [
                    box_border_distance(
                        poses[n, t][:, None],
                        offset[n],
                        length[n],
                        width[n],
                        torch.stack((starts[n, s], ends[n, s]), 1)[:, None],
                        torch.ones((len(n), 1, 2), dtype=torch.bool, device=poses.device),
                    )[:, 0]
                    for n, t, s in zip(
                        *(
                            index.split(MAX_POINT_SEGMENT_PAIRS // 4)
                            for index in (sample, step, segment)
                        ),
                        strict=True,
                    )
                ]
            )
            if len(sample)
            else poses.new_empty(0)
        )

    if not steps or not drive_gap.shape[1]:
        return poses.new_full((count, steps), math.inf)
    nearest_segment_gap, segment = drive_gap.min(1)
    (sample,) = torch.isfinite(nearest_segment_gap).nonzero(as_tuple=True)
    at = segment[sample]
    step_gap = gaps(
        box_low[sample], box_high[sample], low[sample, at, None], high[sample, at, None]
    )
    step = step_gap.masked_fill(~judged[sample], math.inf).argmin(1)
    drive_bound = torch.full_like(nearest_segment_gap, float(contact_m))
    drive_bound[sample] = torch.maximum(
        drive_bound[sample], measured(starts, ends, sample, step, at)
    )
    near = drive_gap <= drive_bound.clamp_min(0.0)[:, None] + GAP_SLACK_M
    kept = int(near.sum(1).max())
    if not kept:
        return poses.new_full((count, steps), math.inf)
    order = torch.sort((~near).int(), dim=1, stable=True).indices[:, :kept]
    starts, ends = (value.gather(1, order[..., None].expand(-1, -1, 2)) for value in (starts, ends))
    low, high = (value.gather(1, order[..., None].expand(-1, -1, 2)) for value in (low, high))
    linked = near.gather(1, order)
    gap = gaps(box_low[:, :, None], box_high[:, :, None], low[:, None], high[:, None]).masked_fill(
        ~(judged[:, :, None] & linked[:, None]), math.inf
    )
    nearest_gap, nearest_pair = gap.flatten(1).min(1)
    (sample,) = torch.isfinite(nearest_gap).nonzero(as_tuple=True)
    pair = nearest_pair[sample]
    bound = torch.full_like(nearest_gap, float(contact_m))
    bound[sample] = torch.maximum(
        bound[sample],
        measured(starts, ends, sample, pair // starts.shape[1], pair % starts.shape[1]),
    )
    # A bounding-box gap is never negative: a negative bound (a border crossing the box,
    # contact_m < 0) still keeps the pairs of gap 0, among them every pair of a negative distance.
    reach = bound.clamp_min(0.0)[:, None, None] + GAP_SLACK_M
    sample, step, segment = (gap <= reach).nonzero(as_tuple=True)
    distance = poses.new_full((count * steps,), math.inf)
    distance.scatter_reduce_(
        0, sample * steps + step, measured(starts, ends, sample, step, segment), "amin"
    )
    return distance.view(count, steps)


@torch.no_grad()
def evaluate_road_border_contact(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Success when the ego box on the predicted poses `(N, T, 4)` `[x, y, cos, sin]` never touches a border.

    The box stays more than `contact_m` from every `road_borders` polyline over `horizon_s`, or a
    sample's judged span. The details give the span, the smallest box-to-border distance (NaN
    without borders) and the first touching step in seconds (NaN when none). It is measured in
    chunks of whole samples of at most `MAX_POINT_SEGMENT_PAIRS` pose-segment pairs, each pair only
    where it can decide the rule (`_deciding_distance`).
    """
    p = {**DEFAULT_PARAMETERS, **parameters}
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 4:
        raise ValueError("simple_turn needs predicted poses (N, T, 4) [x, y, cos, sin]")
    step_s = step_seconds(data)
    steps = judged_steps(
        ego_trajs, spans, float(p["horizon_s"]), step_s=step_s, label="simple_turn"
    )
    poses = ego_trajs[..., :4].double()
    shape = torch.as_tensor(data["ego_shape"]).to(poses)
    if shape.ndim == 1:  # one scene's ego box, shared by its samples
        shape = shape[None].expand(len(poses), -1)
    offset, length, width = (value[:, None] for value in ego_box(shape))
    borders = torch.as_tensor(data["road_borders"]).to(poses)
    if borders.ndim == 3:  # one scene's borders (S, P, 2), shared by its samples
        borders = borders[None].expand(len(poses), -1, -1, -1)
    # A polyline is padding when all its points are zero; a real vertex at the ego origin is kept.
    valid = (borders.abs().sum((-2, -1)) > 0)[..., None].expand(borders.shape[:-1])
    inside = within_steps(steps, poses.shape[1], poses.device)
    pairs = 4 * poses.shape[1] * max(borders.shape[1], 1) * max(borders.shape[2] - 1, 1)
    chunk = max(1, MAX_POINT_SEGMENT_PAIRS // pairs)
    contact_m = float(p["contact_m"])
    distance = torch.cat(
        [
            _deciding_distance(
                *(value[part] for value in (poses, offset, length, width, borders, valid, inside)),
                contact_m=contact_m,
            )
            for part in (slice(start, start + chunk) for start in range(0, len(poses), chunk))
        ]
    )
    judged = distance.masked_fill(~inside, math.inf)
    contact = judged <= float(p["contact_m"])
    touched = contact.any(dim=1)
    first = (contact.int().argmax(dim=1) + 1).to(poses) * step_s
    nearest = judged.amin(dim=1)
    nan = torch.full_like(nearest, math.nan)
    to_score = ego_trajs.dtype
    return MetricEvaluation(
        scores={"success_rate_percent": (~touched).to(to_score) * 100.0},
        details={
            "simple_turn": {
                **span_details(steps, nearest.to(to_score), step_s=step_s),
                "min_border_distance_m": torch.where(torch.isfinite(nearest), nearest, nan).to(
                    to_score
                ),
                "first_contact_seconds": torch.where(touched, first, nan).to(to_score),
            }
        },
    )
