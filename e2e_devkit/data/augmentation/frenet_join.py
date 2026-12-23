"""A batched Frenet join from a displaced ego back onto its recorded ego future.

It repairs a label: the future an ego that moved off its recording would drive. The recorded path
is the current recorded pose and future, thinned to points `PATH_SPACING_M` apart. The ego's offset
from the recorded ego, along and across the path, decays to zero with quintics over the shortest
candidate merge time that

- keeps the added lateral acceleration, lateral jerk, yaw rate, longitudinal acceleration and
  cornering within limits,
- never reverses or self-crosses, and
- ends by the label's last step (after a standstill ego's departure).

The label then equals the recording from the end of the merge.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from e2e_devkit.common.timestamps import NOMINAL_INTERVAL_S
from e2e_devkit.geometry.angles import cos_sin_to_yaw, turn, wrap_angle, yaw_to_cos_sin
from e2e_devkit.geometry.polygons import self_intersects
from e2e_devkit.geometry.polylines import (
    arc_lengths,
    compact_rows,
    interpolate_at_arc,
    thinning_mask,
)
from e2e_devkit.geometry.transforms import pose_to_local, rotate, to_world

from ..standstill import STANDSTILL_MPS

PATH_SPACING_M = 0.5
CURVATURE_SMOOTHING_STEPS = 5
CURVATURE_MIN_SPEED_MPS = 1.0
BRACKET_STEPS = 1000
BISECTION_STEPS = 60
MERGE_TIMES_S = (
    *(round(0.5 + 0.1 * k, 1) for k in range(16)),
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
    6.5,
    7.0,
    7.5,
)
"""The merge times tried, shortest first, up to 7.5 s for 8 s labels."""
LATERAL_ACCELERATION_LIMIT = 3.0
"""The largest lateral acceleration the merge adds, m/s²."""
LATERAL_JERK_LIMIT = 12.0
"""The largest lateral jerk of the merge, m/s³."""
YAW_RATE_LIMIT = 0.6
"""The largest yaw rate the merge adds, rad/s."""
LONGITUDINAL_ACCELERATION_LIMIT = 2.0
"""The largest change of speed per second the merge makes, m/s²."""
CURVE_ACCELERATION_MARGIN = 0.5
"""How much more cornering acceleration (m/s²) than the recording's the merge may take.

It applies where the merge is faster than the recording.
"""


@dataclass(frozen=True)
class RecordedPath:
    """Thinned recorded paths `(C, P)`, padded by repeating each path's last point.

    Fields: points `xy`, unit `tangent`s, `arc` lengths, `curvature`s and the index `last` `(C,)` of
    each path's last point.
    """

    xy: torch.Tensor
    tangent: torch.Tensor
    arc: torch.Tensor
    curvature: torch.Tensor
    last: torch.Tensor

    def at(self, s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The point x, y, unit tangent and curvature at arc lengths `s` `(C, K)`.

        Past either end the path continues as a circular arc with the end's curvature.
        """
        last = self.last[:, None]
        index = (torch.searchsorted(self.arc, s.contiguous(), right=True) - 1).clamp_min(0)
        index = torch.minimum(index, (last - 1).clamp_min(0))
        after = torch.minimum(index + 1, last)
        low, high = self.arc.gather(1, index), self.arc.gather(1, after)
        span = high - low
        frac = torch.where(span > 0, (s - low) / span.clamp_min(1e-12), torch.zeros_like(s))

        def lerp(values: torch.Tensor) -> torch.Tensor:
            """`values` `(C, P)` interpolated at `s`."""
            first = values.gather(1, index)
            return first + frac * (values.gather(1, after) - first)

        c, n = lerp(self.tangent[..., 0]), lerp(self.tangent[..., 1])
        norm = torch.sqrt(c * c + n * n).clamp_min(1e-6)
        inside = (
            lerp(self.xy[..., 0]),
            lerp(self.xy[..., 1]),
            c / norm,
            n / norm,
            lerp(self.curvature),
        )
        single = (self.last == 0)[:, None]
        first_curvature = torch.where(single, 0.0, self.curvature[:, :1])
        before = _continue(self.xy[:, :1], self.tangent[:, :1], first_curvature, s)
        end = self.arc.gather(1, last)
        beyond = _continue(
            self.xy.gather(1, last[..., None].expand(-1, -1, 2)),
            self.tangent.gather(1, last[..., None].expand(-1, -1, 2)),
            self.curvature.gather(1, last),
            s - end,
        )
        use_before = single | (s <= 0)
        use_beyond = ~use_before & (s >= end)
        return tuple(
            torch.where(use_before, b, torch.where(use_beyond, e, i))
            for b, e, i in zip(before, beyond, inside, strict=True)
        )


class FrenetJoin:
    """Join an ego at the origin facing +x at its live speed back onto the recorded ego future.

    The join runs in batches on a grid of `time_step_s`. A standstill ego departs with the
    recording at its speed.
    """

    def __init__(self, time_step_s: float = NOMINAL_INTERVAL_S) -> None:
        """Join on the recording's frame interval `time_step_s`."""
        if time_step_s <= 0:
            raise ValueError("time_step_s must be positive")
        self.dt = time_step_s
        self.merge_times_s = sorted(MERGE_TIMES_S)
        self.limits = (
            LATERAL_ACCELERATION_LIMIT,
            LATERAL_JERK_LIMIT,
            YAW_RATE_LIMIT,
            LONGITUDINAL_ACCELERATION_LIMIT,
        )

    def __call__(
        self,
        poses: torch.Tensor,
        speeds: torch.Tensor,
        yaw_rates: torch.Tensor,
        live_speed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The joined labels: poses `(C, T, 4)` `[x, y, cos, sin]`, speeds and yaw rates `(C, T)`,
        and whether each is feasible `(C,)`.

        The inputs are the recorded ego's poses `(C, 1 + T, 4)`, speeds and yaw rates `(C, 1 + T)`
        at the current frame and over the future, in the live ego frames, and the live speeds
        `(C,)`.
        """
        dtype = poses.dtype
        xy = poses[..., :2].double()
        tangent = poses[..., 2:4].double()
        tangent = tangent / torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(1e-6)
        heading = cos_sin_to_yaw(tangent)
        speed = speeds.double().clamp_min(0.0)
        rate = yaw_rates.double()
        start = (speed > STANDSTILL_MPS).long().argmax(1)
        launched = live_speed.double() > STANDSTILL_MPS
        start = torch.where(launched, 0, start)
        v0 = torch.where(launched, live_speed.double(), speed.gather(1, start[:, None])[:, 0])
        path, arc = _recorded_path(xy, tangent)
        ds, dy, dtheta, bracketed = _project_origin(path)
        curvature = path.at((arc.gather(1, start[:, None]) + ds[:, None]))[4][:, 0]
        ds_rate = v0 * dtheta.cos() / (1.0 - curvature * dy) - speed.gather(1, start[:, None])[:, 0]
        dy_rate = v0 * dtheta.sin()
        px, py, tx, ty, _ = path.at(arc)
        residual_xy = xy - torch.stack((px, py), dim=-1)
        residual_heading = turn(torch.stack((tx, ty), dim=-1), tangent)
        labels, feasible = self._candidates(
            path,
            arc,
            xy,
            heading,
            speed,
            rate,
            start,
            (ds, ds_rate, dy, dy_rate, dtheta),
            residual_xy,
            residual_heading,
        )
        feasible = feasible & bracketed[:, None]
        chosen = feasible.long().argmax(1)
        label = labels[torch.arange(len(labels)), chosen, 1:].to(dtype)
        return label[..., :4], label[..., 4], label[..., 5], feasible.any(1)

    def _candidates(
        self,
        path: RecordedPath,
        arc: torch.Tensor,
        xy: torch.Tensor,
        heading: torch.Tensor,
        speed: torch.Tensor,
        rate: torch.Tensor,
        start: torch.Tensor,
        offset: tuple[torch.Tensor, ...],
        residual_xy: torch.Tensor,
        residual_heading: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every merge time's trajectory `(C, M, T, 6)` and whether it is feasible `(C, M)`."""
        ds, ds_rate, dy, dy_rate, dtheta = (value[:, None, None] for value in offset)
        count, steps = arc.shape
        merge = torch.tensor(self.merge_times_s, dtype=arc.dtype, device=arc.device)[None, :, None]
        k = torch.arange(steps, device=arc.device)[None, None]
        held = k < start[:, None, None]
        u = ((k - start[:, None, None]) * self.dt / merge).clamp(0.0, 1.0)
        f, f1, f2, f3, g, g1, g2, g3 = _quintic(u)
        s_off = torch.where(held, ds, ds * f + ds_rate * merge * g)
        s_add = torch.where(held, 0.0, ds * f1 / merge + ds_rate * g1)
        back = torch.where(held, 0.0, 1.0 - f)
        d = torch.where(held, dy, dy * f + dy_rate * merge * g)
        d1 = torch.where(held, 0.0, dy * f1 / merge + dy_rate * g1)
        d2 = torch.where(held, 0.0, dy * f2 / merge**2 + dy_rate * g2 / merge)
        d3 = torch.where(held, 0.0, dy * f3 / merge**3 + dy_rate * g3 / merge**2)
        s = arc[:, None] + s_off
        px, py, tx, ty, kappa = (v.reshape(s.shape) for v in path.at(s.flatten(1)))
        ahead = (1.0 - kappa * d) * (speed[:, None] + s_add)
        forward = ((ahead >= -1e-6) & (1.0 - kappa * d > 0.0)).all(-1)
        tangent = torch.stack((tx, ty), dim=-1)
        # The path point moved d along its left normal, plus the decaying recorded residual.
        lateral = torch.stack((torch.zeros_like(d), d), dim=-1)
        xy_out = to_world(lateral, torch.stack((px, py), dim=-1), tangent)
        xy_out = xy_out + back[..., None] * residual_xy[:, None]
        x, y = xy_out.unbind(-1)
        relative = torch.where(held, dtheta, cos_sin_to_yaw(torch.stack((ahead, d1), dim=-1)))
        theta = cos_sin_to_yaw(tangent) + relative + back * residual_heading[:, None]
        out_speed = torch.sqrt(ahead.clamp_min(0.0).square() + d1.square())
        recorded_speed = interpolate_at_arc(arc, speed, s)
        bend = interpolate_at_arc(arc, _recorded_curvature(speed, rate), s).abs()
        curve_excess = ((ahead.square() - recorded_speed.square()) * bend).amax(-1)
        added = _yaw_rate(theta, self.dt) - _yaw_rate(heading, self.dt)[:, None]
        peaks = torch.stack(
            (
                d2.abs().amax(-1),
                d3.abs().amax(-1),
                added.abs().amax(-1),
                (out_speed - speed[:, None]).diff(dim=-1).abs().amax(-1) / self.dt,
            ),
            dim=-1,
        )
        within = (peaks <= torch.tensor(self.limits, dtype=peaks.dtype, device=peaks.device)).all(
            -1
        )
        labels = torch.cat(
            (
                torch.stack((x, y), dim=-1),
                yaw_to_cos_sin(theta),
                torch.stack((out_speed, rate[:, None] + added), dim=-1),
            ),
            dim=-1,
        )
        recorded_forward = _forward(xy, heading).clamp(max=0.0)[:, None]
        backward = (_forward(torch.stack((x, y), dim=-1), theta) < recorded_forward - 0.01).any(-1)
        crossing = _crosses_itself(torch.stack((x, y), dim=-1).flatten(0, 1)).reshape(count, -1)
        joined = u[..., -1] >= 1.0 - 1e-9
        feasible = (
            forward
            & within
            & ~backward
            & ~crossing
            & (curve_excess <= CURVE_ACCELERATION_MARGIN)
            & joined
        )
        return labels, feasible


def _continue(
    xy: torch.Tensor, tangent: torch.Tensor, curvature: torch.Tensor, ds: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The points, unit tangents and curvatures of circular arcs of `curvature` `(C, 1)`.

    Each arc runs through the point `xy` `(C, 1, 2)` along its `tangent`, and is evaluated `ds`
    `(C, K)` from it.
    """
    begin = cos_sin_to_yaw(tangent)
    turn = curvature * ds
    end = begin + turn
    straight = turn.abs() < 1e-9
    safe = torch.where(straight, 1.0, curvature.expand_as(turn))
    dx = torch.where(straight, ds * tangent[..., 0], (end.sin() - begin.sin()) / safe)
    dy = torch.where(straight, ds * tangent[..., 1], (begin.cos() - end.cos()) / safe)
    return (
        xy[..., 0] + dx,
        xy[..., 1] + dy,
        end.cos(),
        end.sin(),
        curvature.expand_as(turn),
    )


def _recorded_path(xy: torch.Tensor, tangent: torch.Tensor) -> tuple[RecordedPath, torch.Tensor]:
    """The thinned recorded paths and each recorded step's monotone arc length `(C, T)` on them."""
    kept = thinning_mask(xy, PATH_SPACING_M)
    points, count = compact_rows(torch.cat((xy, tangent), dim=-1), kept, repeat_last=True)
    last = count - 1
    path_xy, path_tangent = points[..., :2], points[..., 2:]
    arc = arc_lengths(path_xy)
    slots = torch.arange(arc.shape[1], device=arc.device)[None]
    low = (slots - 1).clamp_min(0).expand_as(arc)
    high = torch.minimum(slots + 1, last[:, None])
    turned = turn(
        path_tangent.gather(1, low[..., None].expand(-1, -1, 2)),
        path_tangent.gather(1, high[..., None].expand(-1, -1, 2)),
    )
    span = arc.gather(1, high) - arc.gather(1, low)
    curvature = torch.where(span > 0, turned / span.clamp_min(1e-12), 0.0)
    path = RecordedPath(path_xy, path_tangent, arc, curvature, last)
    before = kept.long().cumsum(1) - 1
    after = torch.minimum(before + 1, last[:, None])
    start = path_xy.gather(1, before[..., None].expand(-1, -1, 2))
    segment = path_xy.gather(1, after[..., None].expand(-1, -1, 2)) - start
    fraction = (((xy - start) * segment).sum(-1) / segment.square().sum(-1).clamp_min(1e-12)).clamp(
        0.0, 1.0
    )
    low_arc = arc.gather(1, before)
    steps = low_arc + fraction * (arc.gather(1, after) - low_arc)
    return path, steps.cummax(1).values


def _project_origin(path: RecordedPath) -> tuple[torch.Tensor, ...]:
    """The foot point of the origin on each path: its arc length, the origin's lateral and heading
    offsets from it, and whether it was bracketed.

    It is found by bracketing and bisecting the origin's distance ahead along the path's tangent.
    """

    def along(s: torch.Tensor) -> torch.Tensor:
        """The signed distance of the path point at `s` `(C,)` ahead of the origin along its tangent."""
        px, py, tx, ty, _ = path.at(s[:, None])
        return (px * tx + py * ty)[:, 0]

    guess = -(path.xy[:, 0] * path.tangent[:, 0]).sum(-1)
    steps = torch.arange(BRACKET_STEPS + 1, dtype=guess.dtype, device=guess.device)
    lows, highs = guess[:, None] - 1.0 - steps, guess[:, None] + 1.0 + steps
    px, py, tx, ty, _ = path.at(torch.cat((lows, highs), dim=1))
    ahead_low, ahead_high = (px * tx + py * ty).split(BRACKET_STEPS + 1, dim=1)
    low_at, high_at = _first_or_last(~(ahead_low > 0.0)), _first_or_last(~(ahead_high < 0.0))
    low, high = lows.gather(1, low_at)[:, 0], highs.gather(1, high_at)[:, 0]
    bracketed = (ahead_low.gather(1, low_at)[:, 0] <= 0.0) & (
        ahead_high.gather(1, high_at)[:, 0] >= 0.0
    )
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        behind = along(middle) < 0.0
        low, high = torch.where(behind, middle, low), torch.where(behind, high, middle)
    s = 0.5 * (low + high)
    px, py, tx, ty, _ = (v[:, 0] for v in path.at(s[:, None]))
    # The origin pose (facing +x) in the frame of its foot point: lateral and heading offsets.
    foot = torch.stack((px, py, tx, ty), dim=-1)
    origin = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=foot.dtype, device=foot.device)
    local = pose_to_local(origin.expand_as(foot), foot)
    return s, local[:, 1], cos_sin_to_yaw(local[:, 2:4]), bracketed


def _first_or_last(found: torch.Tensor) -> torch.Tensor:
    """The index `(C, 1)` of each row's first true entry of `found` `(C, K)`.

    A row with none true gives its last index.
    """
    first = found.long().argmax(1, keepdim=True)
    return torch.where(found.any(1, keepdim=True), first, found.shape[1] - 1)


def _quintic(u: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The unit quintics at `u` in [0, 1] and their first three derivatives.

    `f` goes from (1, 0, 0) to (0, 0, 0) (value, first and second derivative) and carries an offset;
    `g` goes from (0, 1, 0) to (0, 0, 0) and carries a rate.
    """
    u2 = u * u
    u3 = u2 * u
    return (
        1.0 - 10.0 * u3 + 15.0 * u3 * u - 6.0 * u3 * u2,
        -30.0 * u2 + 60.0 * u3 - 30.0 * u2 * u2,
        -60.0 * u + 180.0 * u2 - 120.0 * u3,
        -60.0 + 360.0 * u - 360.0 * u2,
        u - 6.0 * u3 + 8.0 * u3 * u - 3.0 * u3 * u2,
        1.0 - 18.0 * u2 + 32.0 * u3 - 15.0 * u2 * u2,
        -36.0 * u + 96.0 * u2 - 60.0 * u3,
        -36.0 + 192.0 * u - 180.0 * u2,
    )


def _yaw_rate(heading: torch.Tensor, dt: float) -> torch.Tensor:
    """The yaw rate along the last axis: central differences inside, one-sided at the ends."""
    central = wrap_angle(heading[..., 2:] - heading[..., :-2]) / (2.0 * dt)
    first = wrap_angle(heading[..., 1:2] - heading[..., :1]) / dt
    last = wrap_angle(heading[..., -1:] - heading[..., -2:-1]) / dt
    return torch.cat((first, central, last), dim=-1)


def _forward(xy: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """How far each step goes the way the ego faces at its end."""
    motion = xy[..., 1:, :] - xy[..., :-1, :]
    return rotate(motion, yaw_to_cos_sin(heading[..., 1:]), inverse=True)[..., 0]


def _crosses_itself(xy: torch.Tensor) -> torch.Tensor:
    """Whether each polyline `(N, T, 2)`, thinned like the path, properly crosses itself."""
    points, count = compact_rows(xy, thinning_mask(xy, PATH_SPACING_M), repeat_last=True)
    return self_intersects(points, count, closed=False, touching=False)


def _recorded_curvature(speed: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """The recorded path curvature per step.

    It is the yaw rate averaged over `CURVATURE_SMOOTHING_STEPS`, divided by the speed floored at
    `CURVATURE_MIN_SPEED_MPS`.
    """
    half = CURVATURE_SMOOTHING_STEPS // 2
    padded = F.pad(rate[:, None], (half, half), mode="replicate")[:, 0]
    smooth = padded.unfold(-1, CURVATURE_SMOOTHING_STEPS, 1).mean(-1)
    return smooth / speed.clamp_min(CURVATURE_MIN_SPEED_MPS)
