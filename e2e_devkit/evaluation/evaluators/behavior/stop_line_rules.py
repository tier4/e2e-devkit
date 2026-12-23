"""Stopping at a stop line: the predicted ego front stays short of the nearest stop line ahead on the chained current route lanes over the horizon, and either holds a sustained stop or can still stop before the line at the horizon."""

from __future__ import annotations

import math

import torch

from e2e_devkit.common.validation import require_float
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    judged_steps,
    span_details,
    step_seconds,
)
from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import (
    RouteChain,
    chain_positions,
    point_mask,
    route_chain,
    step_speeds,
    sustained_stops,
)
from e2e_devkit.geometry.polylines import compact_rows
from e2e_devkit.geometry.segments import crossing_parameters

#: How far (in segment parameter) beyond a segment's ends a stop line's crossing of the route chain still counts: a stop
#: line through a vertex of the chain (the joint of two route lanelets, where stop lines usually are) crosses at the end
#: of one segment and the start of the next, and rounding can put it just outside both.
VERTEX_TOLERANCE = 1e-9


def stop_line_positions(
    stop_lines: torch.Tensor,
    chain: RouteChain,
    ego_s: torch.Tensor,
    *,
    zero_is_padding: bool = True,
) -> torch.Tensor:
    """The arc length `(B,)` along each sample's chain of the nearest stop-line crossing beyond `ego_s` `(B,)`.

    The stop lines are `(B, S, P, D)`. The result is NaN without a crossing.
    """
    points = stop_lines[..., :2].double()
    batch, lines, width = points.shape[:3]
    if lines == 0 or width < 2 or chain.kept.shape[-1] == 0:
        return points.new_full((batch,), math.nan)
    points, counts = compact_rows(points, point_mask(points, zero_is_padding=zero_is_padding))
    real = (torch.arange(width - 1, device=points.device) < (counts - 1)[..., None]).reshape(
        batch, 1, -1
    )
    t = crossing_parameters(
        chain.starts[:, :, None],
        chain.ends[:, :, None],
        points[..., :-1, :].reshape(batch, 1, -1, 2),
        points[..., 1:, :].reshape(batch, 1, -1, 2),
        tolerance=VERTEX_TOLERANCE,
    )
    crossing = chain.cumulative[..., None] + t * chain.length[..., None]
    ahead = (
        chain.kept[..., None] & real & torch.isfinite(crossing) & (crossing > ego_s[:, None, None])
    )
    nearest = crossing.masked_fill(~ahead, math.inf).flatten(1).amin(dim=-1)
    return torch.where(torch.isfinite(nearest), nearest, math.nan)


@torch.no_grad()
def evaluate_stop_line(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    zero_is_padding: bool = True,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Stop-line success over `horizon_s`, or a sample's judged span.

    The ego front, `ego_shape[0]` ahead of the pose, never goes more than `stop_line_tolerance_m`
    (0 when `parameters` states none; `StopLineEvaluator` sets 0.5) past the nearest stop line
    ahead on the chained current route lanes. The prediction also either holds a sustained stop
    or ends at least `v ** 2 / (2 * stopping_deceleration_mps2)` short of the line moved forward
    by that tolerance, for its speed `v` there. A scene without such a stop line fails with
    `stop_line_found` 0. The evidence has one row per sample or one row for all.
    """
    horizon_s = float(parameters["horizon_s"])
    deceleration = float(parameters["stopping_deceleration_mps2"])
    require_float(
        deceleration, "stop_line stopping_deceleration_mps2", minimum=0.0, inclusive=False
    )
    tolerance = float(parameters.get("stop_line_tolerance_m", 0.0))
    require_float(tolerance, "stop_line stop_line_tolerance_m", minimum=0.0)
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 4:
        raise ValueError(f"ego_trajs must have shape (N, T, D>=4), got {tuple(ego_trajs.shape)}")
    step_s = step_seconds(data)
    steps = judged_steps(ego_trajs, spans, horizon_s, step_s=step_s, label="stop_line")
    trajectory = ego_trajs.double()
    index = torch.arange(trajectory.shape[1], device=trajectory.device)
    inside = index < steps[:, None]
    last = (steps - 1)[:, None]
    speed = step_speeds(trajectory[..., :2], steps, step_s)
    stopped, _, _ = sustained_stops((speed <= float(parameters["standstill_mps"])) & inside, step_s)
    end_speed = speed.gather(-1, last)[:, 0]

    chain = route_chain(
        data["route_lanes"], data.get("route_lane_valid"), zero_is_padding=zero_is_padding
    )
    rows = chain.found.shape[0]
    ego_s = chain_positions(chain, trajectory.new_zeros(rows, 1, 2), extend_ends=True)[:, 0]
    line_s = stop_line_positions(data["stop_lines"], chain, ego_s, zero_is_padding=zero_is_padding)
    heading = trajectory[..., 2:4] / torch.linalg.vector_norm(
        trajectory[..., 2:4], dim=-1, keepdim=True
    ).clamp(min=1e-6)
    front = trajectory[..., :2] + heading * data["ego_shape"][:, 0].double()[:, None, None]
    front_s = chain_positions(chain, front, extend_ends=True)

    found = (chain.found & torch.isfinite(line_s)).expand(ego_trajs.shape[0])
    nan = torch.full_like(end_speed, math.nan)
    line_distance = torch.where(found, line_s - ego_s, nan)
    front_margin = torch.where(
        found, line_s - front_s.masked_fill(~inside, -math.inf).amax(dim=-1), nan
    )
    end_gap = torch.where(found, line_s - front_s.gather(-1, last)[:, 0], nan)
    stopping_distance = end_speed**2 / (2 * deceleration)
    crossed = found & (front_margin < -tolerance)
    can_stop = found & (end_gap + tolerance >= stopping_distance)
    passed = found & ~crossed & (stopped | can_stop)

    def like(values: torch.Tensor) -> torch.Tensor:
        """The per-sample `values` in the prediction's dtype."""
        return values.to(ego_trajs.dtype)

    return MetricEvaluation(
        scores={"success_rate_percent": like(passed) * 100.0},
        details={
            "stop_line": {
                **span_details(steps, like(passed), step_s=step_s),
                "stop_line_tolerance_m": like(torch.full_like(end_speed, tolerance)),
                "stop_line_found": like(found),
                "stop_line_distance_m": like(line_distance),
                "min_front_to_stop_line_m": like(front_margin),
                "crossed_stop_line": like(crossed),
                "predicted_sustained_stop": like(stopped),
                "speed_at_horizon_mps": like(end_speed),
                "front_to_stop_line_at_horizon_m": like(end_gap),
                "stopping_distance_m": like(stopping_distance),
                "can_stop_before_line": like(can_stop),
            }
        },
    )
