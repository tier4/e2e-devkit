"""Stop-position overshoot: the predicted stop position along the chained current route lanes against the recorded one, both the median arc length of the last sustained stop or the terminal arc length."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from e2e_devkit.common.validation import require_float
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    MetricEvaluation,
    judged_steps,
    optional_horizon,
    span_details,
    step_seconds,
)
from e2e_devkit.geometry.polylines import compact_rows
from e2e_devkit.geometry.segments import (
    MAX_POINT_SEGMENT_PAIRS,
    MIN_SEGMENT_M,
    PADDING_NORM,
    segment_projection,
)
from e2e_devkit.sim.kinematics import speed_mps

SUSTAINED_STOP_DURATION_S = 0.5
ROUTE_CHAIN_GAP_M = 8.0


def point_mask(values: torch.Tensor, *, zero_is_padding: bool = True) -> torch.Tensor:
    """Which rows of `values` `(..., D)` are finite points; legacy tensors use zero padding, native geometry does not."""
    values = values.double()
    valid = torch.isfinite(values).all(dim=-1)
    if zero_is_padding:
        valid &= values.abs().sum(dim=-1) > PADDING_NORM
    return valid


@dataclass(frozen=True)
class RouteChain:
    """The chained current route lanes of each sample.

    `starts` and `ends` `(B, K, 2)` are its segments longer than `MIN_SEGMENT_M`, in chain order,
    padded at the end (`kept` `(B, K)` marks the real ones). `length` and `cumulative` `(B, K)` are
    their lengths and starting arc lengths, `count` `(B,)` the kept count and `found` `(B,)`
    whether the sample has a usable route lane.
    """

    starts: torch.Tensor
    ends: torch.Tensor
    kept: torch.Tensor
    length: torch.Tensor
    cumulative: torch.Tensor
    count: torch.Tensor
    found: torch.Tensor


def chained_lanes(
    first: torch.Tensor,
    last: torch.Tensor,
    usable: torch.Tensor,
    current: torch.Tensor,
    found: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which lanes `(B, L)` join the chain, and which of them join reversed (their end nearer).

    The lanes have first and last points `(B, L, 2)`. The chain starts at lane `current` `(B,)` and
    is followed in order by the `usable` lanes whose start or end lies within `ROUTE_CHAIN_GAP_M`
    of the chain's end, up to the first that does not.

    A lane's direction depends only on the previous usable lane's, so each lane's direction for
    both of the previous one's is a two-state map, and the maps are composed for all lanes in a
    log-depth scan.
    """
    batch, lanes = usable.shape
    lane = torch.arange(lanes, device=first.device)
    usable_before = torch.where(usable, lane, -1).cummax(dim=-1).values
    previous = F.pad(usable_before[:, :-1], (1, 0)).clamp(min=0)[..., None].expand(-1, -1, 2)
    ends = torch.stack((last.gather(1, previous), first.gather(1, previous)), dim=-2)
    forward = torch.linalg.vector_norm(first[:, :, None] - ends, dim=-1)
    reverse = torch.linalg.vector_norm(last[:, :, None] - ends, dim=-1)
    gap = torch.minimum(forward, reverse) > ROUTE_CHAIN_GAP_M
    reversed_ = reverse < forward
    after = usable & (lane > current[:, None])
    identity = torch.arange(2, device=first.device).expand(batch, lanes, 2)
    maps = torch.where(after[..., None], reversed_.long(), identity)
    maps = torch.where((lane == current[:, None])[..., None], 0, maps)
    shift = 1
    while shift < lanes:
        earlier = torch.cat((identity[:, :shift], maps[:, :-shift]), dim=1)
        maps = maps.gather(-1, earlier)
        shift *= 2
    entering = F.pad(maps[:, :-1, 0], (1, 0))[..., None]
    blocked = (after & gap.gather(-1, entering)[..., 0]).cumsum(dim=-1) > 0
    joined = after & ~blocked & found[:, None]
    flipped = joined & reversed_.gather(-1, entering)[..., 0]
    return joined | ((lane == current[:, None]) & found[:, None]), flipped


def _prefix_sums(values: torch.Tensor) -> torch.Tensor:
    """The inclusive prefix sums along the last axis of `values` by a log-depth scan of elementwise adds, so each sum depends only on the values up to it, not on how long its row is padded or which rows are stacked with it, as a CUDA `cumsum` does."""
    shift = 1
    while shift < values.shape[-1]:
        values = torch.cat((values[..., :shift], values[..., shift:] + values[..., :-shift]), -1)
        shift *= 2
    return values


def route_chain(
    route_lanes: torch.Tensor, valid: torch.Tensor | None = None, *, zero_is_padding: bool = True
) -> RouteChain:
    """The chain of route lanes `(B, L, P, D)` starting at the lane nearest to the ego.

    The nearest lane is found by its nearest segment, over the lanes with a segment longer than
    `MIN_SEGMENT_M`. It is chained with the following such lanes that start or end within
    `ROUTE_CHAIN_GAP_M` of the chain's end; a lane that ends there is reversed. `valid`
    `(B, L, P)`, when given, marks the route points in place of their positions (a point at the
    ego origin is not padding when its source row says so). A sample without a usable lane, or
    with a non-finite point on one, has no chain (`found` False).
    """
    points = route_lanes[..., :2].double()
    if valid is None:
        valid = point_mask(points, zero_is_padding=zero_is_padding)
    batch, lanes, width = valid.shape
    if lanes == 0 or width < 2:
        none = points.new_zeros(batch, 0)
        return RouteChain(
            starts=points.new_zeros(batch, 0, 2),
            ends=points.new_zeros(batch, 0, 2),
            kept=none.bool(),
            length=none,
            cumulative=none,
            count=none.long().sum(dim=-1),
            found=none.bool().any(dim=-1),
        )
    points, counts = compact_rows(points, valid.bool())
    slot = torch.arange(width, device=points.device)
    segment_ok = slot[:-1] < (counts - 1)[..., None]
    steps = torch.linalg.vector_norm(points[..., 1:, :] - points[..., :-1, :], dim=-1)
    usable = (segment_ok & (steps > MIN_SEGMENT_M)).any(dim=-1)
    finite = (torch.isfinite(points).all(dim=-1) | (slot >= counts[..., None])).all(dim=-1)
    found = usable.any(dim=-1) & ~(usable & ~finite).any(dim=-1)

    _, distance = segment_projection(
        points.new_zeros(batch, 1, 2),
        points[..., :-1, :].reshape(batch, -1, 2),
        points[..., 1:, :].reshape(batch, -1, 2),
    )
    nearby = (segment_ok & usable[..., None]).reshape(batch, 1, -1)
    current = distance.masked_fill(~nearby, math.inf).argmin(dim=-1)[:, 0] // (width - 1)

    end_slot = (counts - 1).clamp(min=0)[..., None, None].expand(-1, -1, 1, 2)
    included, flipped = chained_lanes(
        points[..., 0, :], points.gather(-2, end_slot)[..., 0, :], usable, current, found
    )
    order = torch.where(flipped[..., None], (counts[..., None] - 1 - slot).clamp(min=0), slot)
    points = points.gather(-2, order[..., None].expand_as(points))
    starts = points[..., :-1, :].reshape(batch, -1, 2)
    ends = points[..., 1:, :].reshape(batch, -1, 2)
    length = torch.linalg.vector_norm(ends - starts, dim=-1)
    kept = (included[..., None] & segment_ok).reshape(batch, -1) & (length > MIN_SEGMENT_M)
    count = kept.sum(dim=-1)
    size = int(count.max()) if batch else 0
    pack = torch.sort((~kept).to(torch.int8), dim=-1, stable=True).indices[:, :size]
    kept = kept.gather(-1, pack)
    length = length.gather(-1, pack) * kept
    return RouteChain(
        starts=starts.gather(-2, pack[..., None].expand(-1, -1, 2)),
        ends=ends.gather(-2, pack[..., None].expand(-1, -1, 2)),
        kept=kept,
        length=length,
        cumulative=F.pad(_prefix_sums(length)[..., :-1], (1, 0))[..., :size],
        count=count,
        found=found,
    )


def chain_positions(
    chain: RouteChain, points: torch.Tensor, *, extend_ends: bool = False
) -> torch.Tensor:
    """The arc length `(N, Q)` along each sample's chain of points `(N, Q, 2)`.

    The chain has `B` of 1 or `N` rows. Each point is projected onto its nearest kept segment (the
    first of equally near ones), as `geometry.polylines.project_onto_segments` measures it. The
    result is zero on a chain without segments. It is measured in chunks of at most
    `MAX_POINT_SEGMENT_PAIRS` point-segment pairs.
    """
    rows, queries = points.shape[:2]
    size = chain.kept.shape[-1]
    if size == 0:
        return points.new_zeros(rows, queries)

    def per_row(value: torch.Tensor) -> torch.Tensor:
        return value.expand(rows, *value.shape[1:])

    starts, ends, kept = per_row(chain.starts), per_row(chain.ends), per_row(chain.kept)
    length, cumulative, count = (
        per_row(chain.length),
        per_row(chain.cumulative),
        per_row(chain.count),
    )
    step = max(1, MAX_POINT_SEGMENT_PAIRS // (queries * size))
    parts = []
    for begin in range(0, rows, step):
        part = slice(begin, begin + step)
        along, distance = segment_projection(points[part], starts[part], ends[part])
        nearest = distance.masked_fill(~kept[part, None], math.inf).argmin(dim=-1, keepdim=True)
        t = along.gather(-1, nearest)[..., 0]
        nearest = nearest[..., 0]
        if extend_ends:
            lower = torch.where(nearest == 0, -math.inf, 0.0).to(t)
            upper = torch.where(nearest == count[part, None] - 1, math.inf, 1.0).to(t)
            t = torch.minimum(torch.maximum(t, lower), upper)
        else:
            t = t.clamp(0.0, 1.0)
        parts.append(cumulative[part].gather(-1, nearest) + t * length[part].gather(-1, nearest))
    return torch.cat(parts)


def step_speeds(xy: torch.Tensor, steps: torch.Tensor, step_s: float) -> torch.Tensor:
    """The speed `(N, T)` of positions `(N, T, 2)` as `speed_mps` gives it for each sample cut to its `steps` `(N,)` (zero for a one-step sample)."""
    return speed_mps(xy, interval_s=step_s).masked_fill((steps == 1)[:, None], 0.0)


def sustained_stops(
    stopped: torch.Tensor, step_s: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Whether each row of stopped steps `(N, T)` has a sustained stop, and where its last one is.

    A sustained stop is a run of consecutive stopped steps, `step_s` apart, lasting at least
    `SUSTAINED_STOP_DURATION_S`. Returns that flag `(N,)` and the `[start, end)` steps `(N,)` of the
    last such run.
    """
    index = torch.arange(stopped.shape[-1], device=stopped.device)
    run = index - torch.where(stopped, -1, index).cummax(dim=-1).values
    sustained = run >= max(1, round(SUSTAINED_STOP_DURATION_S / step_s))
    end = torch.where(sustained, index, -1).amax(dim=-1) + 1
    start = end - run.gather(-1, (end - 1).clamp(min=0)[:, None])[:, 0]
    return sustained.any(dim=-1), start, end


def stop_positions(
    xy: torch.Tensor, chain: RouteChain, steps: torch.Tensor, step_s: float, standstill_mps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The stop position `(N,)` along the chain of positions `(N, T, 2)` cut to their `steps` `(N,)`.

    A stop is a step at most `standstill_mps` fast. The position is the median arc length of the
    last sustained stop, else the terminal arc length. Also returns whether there was a sustained
    stop `(N,)`.
    """
    positions = chain_positions(chain, xy)
    index = torch.arange(xy.shape[1], device=xy.device)
    stopped, start, end = sustained_stops(
        (step_speeds(xy, steps, step_s) <= standstill_mps) & (index < steps[:, None]),
        step_s,
    )
    window = (index >= start[:, None]) & (index < end[:, None])
    ordered = positions.masked_fill(~window, math.inf).sort(dim=-1).values
    count = (end - start).clamp(min=1)
    upper = ordered.gather(-1, (count // 2)[:, None])[:, 0]
    lower = ordered.gather(-1, ((count - 1) // 2)[:, None])[:, 0]
    median = torch.where(count % 2 == 1, upper, (lower + upper) / 2)
    terminal = positions.gather(-1, (steps - 1)[:, None])[:, 0]
    return torch.where(stopped, median, terminal), stopped


def recorded_counts(future: torch.Tensor) -> torch.Tensor:
    """The number `(B,)` of leading recorded poses `[x, y, cos, sin, ...]` of futures `(B, T, D)` before their zero padding, at least one, as `metrics.recorded_steps` counts them."""
    real = torch.hypot(future[..., 2], future[..., 3]) > 0.5
    gap = torch.where(real.all(dim=-1), real.shape[-1], (~real).to(torch.int8).argmax(dim=-1))
    return gap.clamp(min=1)


@torch.no_grad()
def evaluate_stop_overshoot(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    zero_is_padding: bool = True,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Stop success: the predicted stop position lies at most `tolerance_m` beyond the recorded one.

    Positions are along the chained current route lanes, over the recorded future's horizon with
    its zero padding left out, cut to a sample's judged span (else `horizon_s` when set). The
    evidence has one row per sample or one row for all.
    """
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 2:
        raise ValueError(f"ego_trajs must have shape (N, T, D>=2), got {tuple(ego_trajs.shape)}")
    tolerance = float(parameters["tolerance_m"])
    standstill = float(parameters["standstill_mps"])
    require_float(tolerance, "stop_overshoot tolerance_m", minimum=0.0)
    batch_size = ego_trajs.shape[0]
    step_s = step_seconds(data)
    asked = judged_steps(
        ego_trajs, spans, optional_horizon(parameters), step_s=step_s, label="stop_overshoot"
    )
    chain = route_chain(
        data["route_lanes"], data.get("route_lane_valid"), zero_is_padding=zero_is_padding
    )
    if not bool(chain.found.all()):
        raise ValueError("route_lanes contains no usable centerline")
    gt_future = data["ego_agent_future"]
    steps = torch.minimum(recorded_counts(gt_future).to(asked), asked)
    gt_xy = gt_future[..., :2].double().expand(batch_size, -1, -1)
    gt_s, gt_stopped = stop_positions(gt_xy, chain, steps, step_s, standstill)
    pred_s, pred_stopped = stop_positions(
        ego_trajs[..., :2].double(), chain, steps, step_s, standstill
    )
    overshoot = (pred_s - gt_s).clamp(min=0.0).to(ego_trajs.dtype)
    passed = overshoot <= tolerance
    return MetricEvaluation(
        scores={"success_rate_percent": passed.to(ego_trajs.dtype) * 100.0},
        details={
            "stop_overshoot": {
                "overshoot_m": overshoot,
                "tolerance_m": torch.full_like(overshoot, tolerance),
                "gt_stop_position_s_m": gt_s.to(ego_trajs.dtype),
                "predicted_stop_position_s_m": pred_s.to(ego_trajs.dtype),
                "gt_sustained_stop": gt_stopped.to(ego_trajs.dtype),
                "predicted_sustained_stop": pred_stopped.to(ego_trajs.dtype),
                **span_details(asked, overshoot, steps, step_s=step_s),
            }
        },
    )
