"""Lane-change completion, with every lateral offset measured from the rebuilt source lane.

A sample succeeds when its final offset is beyond the lane tolerance on the side the recorded ego
moved to, and within the lane tolerance of the recorded ego's final offset. The lane tolerance is
the source lane's half width on that side, at least `minimum_lateral_shift_m`.
"""

from __future__ import annotations

import torch

from e2e_devkit.common.validation import require_float
from e2e_devkit.evaluation.defaults import DEFAULT_HORIZON_S
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    masked_max,
    recorded_steps,
    resolve_horizon_steps,
    resolve_lane_tensor,
    sample_horizon_steps,
    span_details,
    step_seconds,
)
from e2e_devkit.evaluation.evaluators.behavior.source_lane import (
    SOURCE_PATH_MARGIN_M,
    lane_half_widths,
    source_lane_paths,
)
from e2e_devkit.geometry.segments import nearest_segment, nearest_segment_offsets

DEFAULT_MINIMUM_LATERAL_SHIFT_M = 1.0
DEFAULT_CHAIN_TOLERANCE_M = 1.0


def resolve_gt_future(ego_trajs: torch.Tensor, data: dict[str, torch.Tensor]) -> torch.Tensor:
    """The recorded ego future `(N, T, D>=2)` on the prediction's device and dtype."""
    gt_future = data["ego_agent_future"]
    if gt_future.ndim != 3 or gt_future.shape[-1] < 2 or gt_future.shape[0] != len(ego_trajs):
        raise ValueError(
            f"lane_change ground truth must have shape (N, T, D>=2), got {tuple(gt_future.shape)}"
        )
    return gt_future.to(device=ego_trajs.device, dtype=ego_trajs.dtype)


@torch.no_grad()
def lane_change_components(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    horizon_steps: int,
    chain_tolerance_m: float,
    sample_steps: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The predicted and recorded signed lateral offsets from each sample's source lane.

    The offsets are `(N, horizon_steps)`, positive to the left. Per sample `(N,)` it also gives the
    lane's half widths at the last recorded position, the lanelet index, the heading alignment and
    the number of recorded steps before the future's zero padding, cut to the sample's judged
    steps `sample_steps` `(N,)` (default: `horizon_steps` for every sample).
    """
    gt_future = resolve_gt_future(ego_trajs, data)
    available_steps = min(ego_trajs.shape[1], gt_future.shape[1])
    if not 1 <= horizon_steps <= available_steps:
        raise ValueError(f"horizon_steps must be in [1, {available_steps}]")
    count = len(ego_trajs)
    lanes = resolve_lane_tensor(data["lanes"], count)
    if lanes.shape[-1] < 8:
        raise ValueError(f"lane_change needs the lane boundary-offset columns, got {lanes.shape}")
    lanes = lanes.to(ego_trajs).expand(count, -1, -1, -1)
    steps = recorded_steps(gt_future).clamp(max=horizon_steps)
    if sample_steps is not None:
        steps = torch.minimum(steps, sample_steps.to(steps))
    predicted_xy, gt_xy = ego_trajs[:, :horizon_steps, :2], gt_future[:, :horizon_steps, :2]
    # Only the judged poses set how far the lane is rebuilt: an unjudged tail (the batch's
    # longest span) could chain a successor that returns alongside the judged ones.
    farthest = torch.maximum(
        masked_max(predicted_xy.norm(dim=-1), steps), masked_max(gt_xy.norm(dim=-1), steps)
    )
    paths = source_lane_paths(lanes, farthest + SOURCE_PATH_MARGIN_M, chain_tolerance_m)
    starts, ends, kept = paths.segments()
    offsets, _ = nearest_segment_offsets(
        torch.cat((predicted_xy, gt_xy), dim=1), starts, ends, valid=kept
    )
    # The half widths of the lanelet that owns the end of the path segment nearest to the last
    # recorded position.
    rows = torch.arange(count, device=ego_trajs.device)
    segment, _, _ = nearest_segment(gt_xy[rows, steps - 1][:, None], starts, ends, valid=kept)
    owner = paths.lanelets.gather(1, torch.searchsorted(paths.boundary, segment + 1))[:, 0]
    left, right = lane_half_widths(lanes[rows, owner])
    return {
        "predicted_lateral_offset_m": offsets[:, :horizon_steps],
        "gt_lateral_offset_m": offsets[:, horizon_steps:],
        "lane_half_width_left_m": left,
        "lane_half_width_right_m": right,
        "source_lane_index": paths.lanelets[:, 0].to(ego_trajs.dtype),
        "source_lane_heading_aligned": paths.heading_aligned.to(ego_trajs.dtype),
        "recorded_steps": steps.to(ego_trajs.dtype),
    }


@torch.no_grad()
def evaluate_lane_change(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Lane-change success over `horizon_s`, or a sample's judged span.

    The judged steps end at the recorded future's last pose when its zero padding starts earlier.
    A sample fails when its source lane does not run along the ego or its recorded ego changed no
    lane.
    """
    horizon_s = float(parameters.get("horizon_s", DEFAULT_HORIZON_S))
    minimum_lateral_shift_m = float(
        parameters.get("minimum_lateral_shift_m", DEFAULT_MINIMUM_LATERAL_SHIFT_M)
    )
    chain_tolerance_m = float(parameters.get("chain_tolerance_m", DEFAULT_CHAIN_TOLERANCE_M))
    require_float(
        minimum_lateral_shift_m, "lane_change minimum_lateral_shift_m", minimum=0.0, inclusive=False
    )
    gt_future = resolve_gt_future(ego_trajs, data)
    available = min(ego_trajs.shape[1], gt_future.shape[1])
    step_s = step_seconds(data)
    default_steps = resolve_horizon_steps(horizon_s, available, step_s=step_s, label="lane_change")
    # Each sample over its own span (or the metric's horizon), never the chunk's longest span.
    sample_steps = sample_horizon_steps(
        spans, ego_trajs.shape[0], default_steps, available, ego_trajs.device, step_s=step_s
    )
    steps = int(sample_steps.max())
    components = lane_change_components(ego_trajs, data, steps, chain_tolerance_m, sample_steps)
    last = components["recorded_steps"].long()[:, None] - 1
    recorded = torch.arange(steps, device=last.device)[None] <= last
    predicted = components["predicted_lateral_offset_m"]
    gt = components["gt_lateral_offset_m"]
    initial_shift = gt[:, 0]
    gt_shift, predicted_shift = gt.gather(1, last)[:, 0], predicted.gather(1, last)[:, 0]
    direction = (gt_shift >= initial_shift).to(gt.dtype) * 2 - 1
    half_width = torch.where(
        direction > 0,
        components["lane_half_width_left_m"],
        components["lane_half_width_right_m"],
    )
    lane_tolerance = half_width.clamp(min=minimum_lateral_shift_m)
    tolerance_from_map = half_width >= minimum_lateral_shift_m
    aligned = components["source_lane_heading_aligned"] > 0.5
    gt_progress = gt_shift - initial_shift
    moved = direction * gt_progress > minimum_lateral_shift_m
    detected = moved & (direction * gt_shift > lane_tolerance)
    scorable = aligned & detected
    signed_progress = direction[:, None] * predicted
    crossed = scorable & (direction * predicted_shift > lane_tolerance)
    reached = scorable & ((predicted_shift - gt_shift).abs() <= lane_tolerance)
    beyond = (signed_progress > lane_tolerance[:, None]) & recorded
    first_beyond = (beyond.to(torch.int8).argmax(dim=1).to(gt.dtype) + 1) * step_s
    change_time = torch.where(
        scorable & beyond.any(dim=1),
        first_beyond,
        sample_steps.to(device=gt.device, dtype=gt.dtype) * step_s,
    )
    predicted_progress = predicted_shift - initial_shift
    completion = 1 - (predicted_progress - gt_progress).abs() / gt_progress.abs().clamp(
        min=minimum_lateral_shift_m
    )
    completion = torch.where(scorable, completion.clamp(0, 1), 0.0)
    to_score = gt.dtype
    return MetricEvaluation(
        scores={"success_rate_percent": (crossed & reached).to(to_score) * 100.0},
        details={
            "lane_change": {
                "gt_lane_change_detected": detected.to(to_score),
                "completion_ratio": completion,
                "final_lateral_offset_error_m": (predicted_shift - gt_shift).abs(),
                "lane_change_time_s": change_time,
                "predicted_lateral_shift_m": predicted_shift,
                "gt_lateral_shift_m": gt_shift,
                "initial_lateral_offset_m": initial_shift,
                "gt_direction": direction,
                "left_source_lane": crossed.to(to_score),
                "reached_gt_lane": reached.to(to_score),
                "lane_tolerance_m": lane_tolerance,
                "lane_tolerance_from_map": tolerance_from_map.to(to_score),
                "lane_half_width_left_m": components["lane_half_width_left_m"],
                "lane_half_width_right_m": components["lane_half_width_right_m"],
                "source_lane_index": components["source_lane_index"],
                "source_lane_heading_aligned": components["source_lane_heading_aligned"],
                **span_details(sample_steps, gt, components["recorded_steps"], step_s=step_s),
            }
        },
    )
