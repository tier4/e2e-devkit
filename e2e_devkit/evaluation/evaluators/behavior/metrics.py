"""The scenario metrics of the open-loop evaluation.

Each scores the predicted ego trajectory `(N, T, 4)` `[x, y, cos, sin]` against the recorded ego
future, the start pose or the recorded neighbours.

Every metric takes `(ego_trajs, data, parameters, *, spans=None)`. `spans` `(N,)` is the span in
seconds each sample is judged over (the time its case was selected for); NaN or None means the
metric's own horizon.

Time convention: inside the metrics, horizons and spans are whole prediction steps of the Scene's
interval, `data["step_s"]` (`step_seconds`, which raises when the evidence states no `step_s`), as
`resolve_horizon_steps` and `sample_horizon_steps` count them (`span_steps` rounds). Seconds appear
only where they come in (a metric's `horizon_s`, a sample's span) and in the reported details
(`span_details`), as steps times the step.

The one exception is `object_avoidance` on rows with their own observation clocks
(`object_times_s`, the Scene path). It keeps the rows observed within the span or horizon, in
seconds, and reports that time, not a count of rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from e2e_devkit.common.timestamps import GRID_TOLERANCE_S, NS_PER_S, s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.geometry.angles import cos_sin_to_yaw, wrap_angle
from e2e_devkit.geometry.boxes import box_clearance, box_corners, ego_box
from e2e_devkit.geometry.segments import PADDING_NORM

DEFAULT_POSITION_TOLERANCE_M = 2.0
DEFAULT_HEADING_TOLERANCE_DEG = 10.0


def recorded_steps(future: torch.Tensor) -> int:
    """The number of leading recorded poses `[x, y, cos, sin, ...]` of a future `(T, D)` before its zero padding, at least one; a recorded pose has a unit heading pair."""
    real = torch.hypot(future[:, 2], future[:, 3]) > 0.5
    return max(1, len(real) if bool(real.all()) else int(torch.argmin(real.to(torch.int8))))


@dataclass(frozen=True)
class MetricEvaluation:
    """Per-sample scores `{name: (N,)}` averaged into the summary, and per-sample detail fields `{section: {name: (N,)}}` written to the details only."""

    scores: dict[str, torch.Tensor]
    details: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)


def step_seconds(data: dict[str, torch.Tensor]) -> float:
    """The prediction step in seconds of the evidence `data`: its Scene's interval, `data["step_s"]` (one value per row, all equal)."""
    if "step_s" not in data:
        raise KeyError("the evidence states no step_s, its Scene's interval")
    steps = data["step_s"].reshape(-1)
    if not bool((steps == steps[0]).all()):
        raise ValueError("the rows of one metric call must share a Scene interval")
    return float(steps[0])


def span_steps(span_s: Any, step_ns: int, rint: Callable[[Any], Any] = round) -> Any:
    """The steps of `step_ns` in a time span or horizon [s]: the one rounding of both.

    The nearest whole number, half to even, counted in integer nanoseconds: in floating point
    3.15 / 0.1 is below 31.5. For a float64 tensor of spans, `rint` is `torch.round`; NaN stays NaN.
    """
    return rint(rint(span_s * NS_PER_S) / step_ns)


def resolve_horizon_steps(horizon_s: float, total_steps: int, *, step_s: float, label: str) -> int:
    """The prediction steps of `horizon_s`, clamped to `total_steps`."""
    require_float(horizon_s, f"{label} horizon_s", minimum=0.0, inclusive=False)
    steps = min(span_steps(horizon_s, s_to_ns(step_s)), total_steps)
    if steps < 1:
        raise ValueError(f"{label} horizon selects zero prediction steps")
    return steps


def resolve_lane_tensor(lanes: torch.Tensor, batch_size: int) -> torch.Tensor:
    """The lanes as `(B, S, P, D)` with `B` 1 (shared) or `batch_size`."""
    original_shape = tuple(lanes.shape)
    if lanes.ndim == 5:
        if lanes.shape[1] != 1:
            raise ValueError(f"expected a singleton lane context axis, got {original_shape}")
        lanes = lanes[:, 0]
    if lanes.ndim == 3:
        lanes = lanes.unsqueeze(0)
    if lanes.ndim != 4 or lanes.shape[0] not in (1, batch_size):
        raise ValueError(f"lanes must be (S,P,D) or (N,S,P,D); got {original_shape}")
    return lanes


def check_spans(spans: torch.Tensor) -> None:
    """Raise unless every span `(N,)` in seconds is NaN (none given) or finite and positive."""
    bad = ~torch.isnan(spans) & ~(torch.isfinite(spans) & (spans > 0))
    if bool(bad.any()):
        raise ValueError(f"a span must be positive and finite (or None), got {spans[bad].tolist()}")


def sample_horizon_steps(
    spans: torch.Tensor | None,
    count: int,
    default_steps: int,
    total_steps: int,
    device: torch.device | str,
    *,
    step_s: float,
) -> torch.Tensor:
    """The judged steps `(count,)` of each sample on `device`, clamped to `[1, total_steps]`.

    A sample's steps are those of its span in seconds (`span_steps`). A NaN span, or no `spans`,
    gives `default_steps`. A span that is not positive and finite raises.
    """
    default = torch.full((count,), float(default_steps), dtype=torch.float64, device=device)
    if spans is None:
        return default.long().clamp(1, total_steps)
    spans = torch.as_tensor(spans, dtype=torch.float64, device=device).reshape(-1)
    if len(spans) != count:
        raise ValueError(f"got {len(spans)} spans for {count} samples")
    check_spans(spans)
    given = span_steps(spans, s_to_ns(step_s), torch.round)
    return torch.where(torch.isnan(spans), default, given).long().clamp(1, total_steps)


def judged_steps(
    ego_trajs: torch.Tensor,
    spans: torch.Tensor | None,
    horizon_s: float | None,
    *,
    step_s: float,
    label: str,
) -> torch.Tensor:
    """Each sample's judged steps `(N,)` on the prediction's device: its span if given, else `horizon_s` (None: the whole prediction), checked against the prediction length."""
    check_horizon(ego_trajs, 1)
    total = ego_trajs.shape[1]
    default_steps = (
        total
        if horizon_s is None
        else resolve_horizon_steps(horizon_s, total, step_s=step_s, label=label)
    )
    return sample_horizon_steps(
        spans, len(ego_trajs), default_steps, total, ego_trajs.device, step_s=step_s
    )


def optional_horizon(parameters: dict) -> float | None:
    """A metric's `horizon_s` when it is set, else None (the whole prediction): for the metrics that judge the whole prediction unless given a horizon."""
    value = parameters.get("horizon_s")
    return None if value is None else float(value)


def span_details(
    steps: torch.Tensor, like: torch.Tensor, judged: torch.Tensor | None = None, *, step_s: float
) -> dict[str, torch.Tensor]:
    """`{"horizon_s": (N,)}`, the time each sample was judged over, whether or not spans were given.

    A metric that also cuts a sample to its recorded future passes the steps it `judged` `(N,)`.
    `horizon_s` then reports those, and `requested_horizon_s` the steps `steps` it was asked for.
    """

    def seconds(values: torch.Tensor) -> torch.Tensor:
        return values.to(device=like.device, dtype=like.dtype) * step_s

    if judged is None:
        return {"horizon_s": seconds(steps)}
    return {"horizon_s": seconds(judged), "requested_horizon_s": seconds(steps)}


def masked_max(values: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """The largest of each sample's first `steps` values `(N,)` of `values` `(N, T)`."""
    inside = within_steps(steps, values.shape[1], values.device)
    return values.masked_fill(~inside, -torch.inf).max(dim=1).values


def within_steps(steps: torch.Tensor, total_steps: int, device: torch.device) -> torch.Tensor:
    """Which of `total_steps` steps `(N, total_steps)` lie within each sample's `steps` `(N,)`."""
    return torch.arange(total_steps, device=device)[None] < steps.to(device)[:, None]


def check_horizon(ego_trajs: torch.Tensor, horizon_steps: int) -> None:
    """Raise unless `ego_trajs` is `(N, T, D>=2)` and `horizon_steps` lies in `[1, T]`."""
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 2:
        raise ValueError(f"ego_trajs must have shape (N, T, D>=2), got {tuple(ego_trajs.shape)}")
    if not 1 <= horizon_steps <= ego_trajs.shape[1]:
        raise ValueError(f"horizon_steps must be in [1, {ego_trajs.shape[1]}]")


def arrival_inputs(
    ego_trajs: torch.Tensor, data: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The prediction and recorded future cut to their common steps, and the recorded future's last recorded step `(N,)`, step 0 always counting as recorded."""
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] != 4:
        raise ValueError(f"arrival prediction must be (N, T, 4), got {tuple(ego_trajs.shape)}")
    gt_future = data["ego_agent_future"]
    if gt_future.ndim != 3 or gt_future.shape[-1] != 4:
        raise ValueError(f"arrival ground truth must be (N, T, 4), got {tuple(gt_future.shape)}")
    gt_future = gt_future.to(device=ego_trajs.device, dtype=ego_trajs.dtype)
    steps = min(ego_trajs.shape[1], gt_future.shape[1])
    if steps < 1:
        raise ValueError("arrival needs at least one prediction and ground-truth step")
    ego_trajs, gt_future = ego_trajs[:, :steps], gt_future[:, :steps]
    recorded = gt_future.abs().sum(dim=-1) > PADDING_NORM
    recorded[:, 0] = True
    positions = torch.arange(steps, device=recorded.device)
    arrival_index = (recorded * positions).amax(dim=1)
    return ego_trajs, gt_future, arrival_index


@torch.no_grad()
def evaluate_arrival(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Arrival success: the prediction at the recorded future's last recorded step, no later than a sample's judged span (else `horizon_s` when set, else the whole prediction), lies within `position_tolerance_m` and `heading_tolerance_deg` of it."""
    position_tolerance_m = float(
        parameters.get("position_tolerance_m", DEFAULT_POSITION_TOLERANCE_M)
    )
    heading_tolerance_deg = float(
        parameters.get("heading_tolerance_deg", DEFAULT_HEADING_TOLERANCE_DEG)
    )
    require_float(position_tolerance_m, "arrival position_tolerance_m", minimum=0.0)
    require_float(heading_tolerance_deg, "arrival heading_tolerance_deg", minimum=0.0)
    ego_trajs, gt_future, arrival_index = arrival_inputs(ego_trajs, data)
    step_s = step_seconds(data)
    horizon = judged_steps(
        ego_trajs, spans, optional_horizon(parameters), step_s=step_s, label="arrival"
    )
    arrival_index = torch.minimum(arrival_index, horizon - 1)
    rows = torch.arange(ego_trajs.shape[0], device=ego_trajs.device)
    fde = (ego_trajs[rows, arrival_index, :2] - gt_future[rows, arrival_index, :2]).norm(dim=-1)
    prediction_yaw = cos_sin_to_yaw(ego_trajs[rows, arrival_index, 2:4])
    gt_yaw = cos_sin_to_yaw(gt_future[rows, arrival_index, 2:4])
    difference_rad = wrap_angle(prediction_yaw - gt_yaw).abs()
    heading_error_deg = torch.rad2deg(difference_rad)
    position_ok = fde <= position_tolerance_m
    heading_ok = heading_error_deg <= heading_tolerance_deg
    passed = position_ok & heading_ok
    return MetricEvaluation(
        scores={"success_rate_percent": passed.to(ego_trajs.dtype) * 100.0},
        details={
            "arrival": {
                "final_displacement_error_m": fde,
                "final_heading_error_deg": heading_error_deg,
                "final_heading_error_rad": torch.deg2rad(heading_error_deg),
                "position_tolerance_m": torch.full_like(fde, position_tolerance_m),
                "heading_tolerance_deg": torch.full_like(fde, heading_tolerance_deg),
                "position_within_tolerance": position_ok.to(ego_trajs.dtype),
                "heading_within_tolerance": heading_ok.to(ego_trajs.dtype),
                **span_details(horizon, fde, arrival_index + 1, step_s=step_s),
            }
        },
    )


@torch.no_grad()
def evaluate_departure(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Departure success: the prediction moves at least `minimum_displacement_m` away from the current ego position within `horizon_s`, or a sample's judged span."""
    horizon_s = float(parameters["horizon_s"])
    minimum = float(parameters["minimum_displacement_m"])
    step_s = step_seconds(data)
    steps = judged_steps(ego_trajs, spans, horizon_s, step_s=step_s, label="departure")
    initial_xy = data["ego_current_state"][:, :2].to(device=ego_trajs.device, dtype=ego_trajs.dtype)
    displacement = (ego_trajs[:, : int(steps.max()), :2] - initial_xy[:, None]).norm(dim=-1)
    maximum = masked_max(displacement, steps)
    return MetricEvaluation(
        scores={"success_rate_percent": (maximum >= minimum).to(ego_trajs.dtype) * 100.0},
        details={
            "departure": {
                **span_details(steps, maximum, step_s=step_s),
                "minimum_displacement_m": torch.full_like(maximum, minimum),
                "max_displacement_m": maximum,
                "departed": maximum >= minimum,
            }
        },
    )


@torch.no_grad()
def evaluate_yield_progress(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Yield success: the prediction advances along the current ego +x by at most `maximum_forward_progress_m` within `horizon_s`, or a sample's judged span."""
    horizon_s = float(parameters["horizon_s"])
    tolerance = float(parameters["maximum_forward_progress_m"])
    require_float(tolerance, "yield_progress maximum_forward_progress_m", minimum=0.0)
    step_s = step_seconds(data)
    steps = judged_steps(ego_trajs, spans, horizon_s, step_s=step_s, label="yield_progress")
    maximum = masked_max(ego_trajs[:, : int(steps.max()), 0], steps)
    yielded = maximum <= tolerance
    return MetricEvaluation(
        scores={"success_rate_percent": yielded.to(ego_trajs.dtype) * 100.0},
        details={
            "yield_progress": {
                **span_details(steps, maximum, step_s=step_s),
                "maximum_forward_progress_m": torch.full_like(maximum, tolerance),
                "max_forward_progress_m": maximum,
                "yielded": yielded,
            }
        },
    )


#: Neighbour boxes measured at once: more fall out of the cache and cost more than they save.
CHUNK = 256


def minimum_clearances(
    ego_trajs: torch.Tensor,
    ego_shape: torch.Tensor,
    future: torch.Tensor,
    agent_shape: torch.Tensor,
    judged: torch.Tensor,
    present: torch.Tensor | None = None,
    recorded: torch.Tensor | None = None,
) -> torch.Tensor:
    """The smallest signed clearance `(B,)` of each prediction `(B, T, 4+)` from its recorded neighbours.

    The neighbours' poses are `future` `(B, K, T', 4+)`. Their sizes `[width, length]` are
    `agent_shape`, static `(B, K, 2)` or per step `(B, K, T', 2)`. Only the steps marked in
    `judged` `(B, T)` are measured. A sample whose neighbours are recorded only after those steps
    is NaN (nothing measured). It raises, naming the first such sample, when no neighbour is
    recorded at all in the steps marked in `present` `(B, T')` (every step by default).
    `recorded` `(B,)` says a neighbour is recorded outside the steps given (the caller checked),
    so a sample without one in them is not an error but nothing measured.
    """
    seen = future[..., :4].abs().sum(dim=-1).gt(0)
    if present is not None:
        seen = seen & present.to(seen.device)[:, None]
    missing = ~seen.flatten(1).any(dim=-1)
    if recorded is not None:
        missing &= ~recorded.to(device=missing.device, dtype=torch.bool)
    if missing.any():
        raise ValueError(
            f"object_avoidance found no valid neighbor for sample {missing.tolist().index(True)}"
        )
    device, dtype = ego_trajs.device, ego_trajs.dtype
    steps = min(ego_trajs.shape[1], future.shape[2])
    future = future[:, :, :steps].to(device=device, dtype=dtype)
    valid = future[..., :4].abs().sum(dim=-1).gt(0) & judged[:, None, :steps]
    sizes = agent_shape.to(device=device, dtype=dtype)
    sizes = sizes[:, :, None] if sizes.ndim == 3 else sizes[:, :, :steps]
    # Only the neighbour slots with a valid step, over the steps any sample judges, are
    # measured: one transfer for where they are and how long, then one box per pair.
    measured = valid.any(dim=-1)
    rows = (judged[:, :steps] * torch.arange(1, steps + 1, device=device)).flatten()
    length = int(torch.cat((rows, rows.new_zeros(1))).amax())
    batch, slot = measured.nonzero(as_tuple=True)
    if not len(batch):
        return torch.full((len(ego_trajs),), torch.nan, device=device, dtype=dtype)
    future, valid, sizes = (value[batch, slot, :length] for value in (future, valid, sizes))
    width, length_m = sizes[..., 0], sizes[..., 1]
    neighbors = box_corners(future, torch.zeros_like(length_m), length_m, width)
    ego = box_corners(
        ego_trajs[:, :length, :4], *(value[:, None] for value in ego_box(ego_shape.to(ego_trajs)))
    )
    nearest = torch.cat(
        [
            box_clearance(ego[batch[i : i + CHUNK]], neighbors[i : i + CHUNK])
            .masked_fill(~valid[i : i + CHUNK], math.inf)
            .amin(dim=-1)
            for i in range(0, len(batch), CHUNK)
        ]
    )
    # Each sample's nearest over its measured neighbours; inf without one, NaN: nothing measured.
    per_slot = torch.full(measured.shape, math.inf, device=device, dtype=dtype)
    per_slot[batch, slot] = nearest
    return torch.where(measured.any(dim=-1), per_slot.amin(dim=-1), torch.nan)


def observed_limits(
    spans: torch.Tensor | None, horizon: float | None, count: int, step_s: float
) -> list[float]:
    """Each sample's judged time [s] for rows with their own clocks.

    It is the span rounded to whole steps (`span_steps`), else `horizon_s` rounded likewise, else
    infinity.
    """
    step_ns = s_to_ns(step_s)
    default = math.inf if horizon is None else span_steps(horizon, step_ns)
    limits = [default] * count
    if spans is not None:
        values = torch.as_tensor(spans, dtype=torch.float64).reshape(-1).tolist()
        limits = [default if math.isnan(v) else span_steps(v, step_ns) for v in values]
    return [v if math.isinf(v) else max(1, v) * step_s for v in limits]


@torch.no_grad()
def evaluate_object_avoidance(
    ego_trajs: torch.Tensor,
    data: dict[str, torch.Tensor],
    parameters: dict,
    *,
    spans: torch.Tensor | None = None,
) -> MetricEvaluation:
    """Object-avoidance success: the predicted ego box keeps a positive clearance from every recorded neighbour box over the prediction (or `horizon_s` when set), or a sample's judged span; `min_clearance_m` is NaN with `status_code` 2 when no neighbour is recorded within it.

    Rows are prediction steps of `step_s` unless `data` has `object_times_s` `(B, T)`: each row's
    observation time [s] from the anchor (the Scene path, which interpolates the prediction to
    those clocks). The judged rows are then those observed within the span (or horizon), not
    the first `round(span / step_s)` rows, and there may be none. The time judged is then given in
    seconds, not counted in rows: the span (or horizon), within `data["object_window_s"]` `(B,)`
    (the window the rows were read over) when given. `data["neighbor_recorded"]` `(B,)`, when
    given, says a neighbour is recorded in the sample's future outside the rows given.
    """
    if ego_trajs.ndim != 3 or ego_trajs.shape[-1] < 4:
        raise ValueError("ego_trajs must have shape (B, T, D>=4)")
    batch_size = ego_trajs.shape[0]
    horizon = optional_horizon(parameters)
    step_s = step_seconds(data)
    times = data.get("object_times_s")
    limits = None
    if times is None:
        steps = judged_steps(ego_trajs, spans, horizon, step_s=step_s, label="object_avoidance")
    else:
        future_rows = data["neighbor_agents_future"].shape[2]
        if tuple(times.shape) != (batch_size, future_rows) or future_rows != ego_trajs.shape[1]:
            raise ValueError(
                f"object_times_s {tuple(times.shape)} must give one time per neighbour row"
                f" ({batch_size}, {future_rows}), and the rows must match the"
                f" {ego_trajs.shape[1]} predicted steps"
            )
        if spans is not None:
            spans = torch.as_tensor(spans, dtype=torch.float64).reshape(-1)
            if len(spans) != batch_size:
                raise ValueError(f"got {len(spans)} spans for {batch_size} samples")
            check_spans(spans)
        limits = observed_limits(spans, horizon, batch_size, step_s)
        window = data.get("object_window_s")
        if window is not None:
            limits = [min(v, w) for v, w in zip(limits, window.reshape(-1).tolist(), strict=True)]
    recorded = data.get("neighbor_recorded")
    device, dtype = ego_trajs.device, ego_trajs.dtype
    if times is None:
        judged, present = torch.arange(ego_trajs.shape[1], device=device) < steps[:, None], None
    else:
        # The rows observed within each sample's judged time, compared as a Python float limit
        # compares: in the clock's dtype when it is floating, else in the default float dtype.
        limit = torch.tensor(
            [v + GRID_TOLERANCE_S for v in limits or ()],
            dtype=times.dtype if times.is_floating_point() else torch.get_default_dtype(),
            device=device,
        )
        judged = present = times.to(device) <= limit[:, None]
    clearance = minimum_clearances(
        ego_trajs,
        data["ego_shape"],
        data["neighbor_agents_future"],
        data["agent_shape"].to(device=device),
        judged,
        present,
        recorded,
    )
    collision = clearance <= 0.0
    # 2: no recorded neighbour within the judged span
    status = torch.where(clearance.isnan(), 2, collision.long())
    success_rate = (~collision).to(dtype) * 100.0
    return MetricEvaluation(
        scores={"success_rate_percent": success_rate},
        details={
            "object_avoidance": {
                "collision": collision.to(dtype),
                "min_clearance_m": clearance,
                "status_code": status,
                **(
                    span_details(steps, clearance, step_s=step_s)
                    if limits is None
                    else {"horizon_s": clearance.new_tensor(limits)}
                ),
            }
        },
    )
