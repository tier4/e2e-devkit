"""Ego and road-user kinematics: yaw rate, steering angle, body acceleration, speeds, and smoothing."""

from __future__ import annotations

import numpy as np
import torch

from e2e_devkit.geometry.angles import turn

STEERING_MIN_SPEED_MPS = 0.5
"""Under this speed (m/s) the steering angle atan(wheel_base * yaw_rate / speed) is noise and the last angle is held.

This is the singularity guard of the steering computation, deliberately not `STANDSTILL_MPS`.
"""
MAX_STEERING_RAD = 0.7
"""The largest steering tire angle kept, beyond what a recorded car steers except in rare noisy rows."""


def yaw_rate(previous: torch.Tensor, heading: torch.Tensor, dt: float) -> torch.Tensor:
    """Return the yaw rate `(B,)` between two headings `(B, 2)` `[cos, sin]` one step apart."""
    return turn(previous, heading) / dt


def steering_angle(
    speed: torch.Tensor,
    yaw_rate: torch.Tensor,
    wheel_base: torch.Tensor | float,
    initial: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Return the kinematic-bicycle steering tire angle `(..., T)`, atan(wheel_base * yaw_rate / speed), of ego states along their last axis.

    The angle is clamped to `MAX_STEERING_RAD`. Below `STEERING_MIN_SPEED_MPS` the last angle is
    held, and `initial` `(...)` stands before the first. `wheel_base` `(...)` broadcasts over the
    leading axes.
    """
    wheel_base = torch.as_tensor(wheel_base, dtype=speed.dtype, device=speed.device)
    initial = torch.as_tensor(initial, dtype=speed.dtype, device=speed.device)
    moving = speed > STEERING_MIN_SPEED_MPS
    angle = torch.atan(wheel_base[..., None] * yaw_rate / speed.clamp_min(1e-6))
    angle = angle.clamp(-MAX_STEERING_RAD, MAX_STEERING_RAD)
    steps = torch.arange(speed.shape[-1], device=speed.device).expand_as(speed)
    held = torch.where(moving, steps, -1).cummax(-1).values
    angle = angle.gather(-1, held.clamp_min(0))
    return torch.where(held >= 0, angle, initial[..., None].expand_as(angle))


def body_acceleration(speed: torch.Tensor, yaw_rate: torch.Tensor, dt: float) -> torch.Tensor:
    """Return the acceleration `(..., T, 2)` `[longitudinal, lateral]` in each row's body axes, from a speed and yaw-rate history `(..., T)` one `dt` apart.

    The longitudinal part is the speed's difference along the heading; the lateral part is the
    centripetal speed times yaw rate. The oldest row has no predecessor to difference against and
    repeats the next.
    """
    change = speed.diff(dim=-1) / dt
    longitudinal = torch.cat((change[..., :1], change), dim=-1)
    return torch.stack((longitudinal, speed * yaw_rate), dim=-1)


def _fitted_slopes(
    xy: torch.Tensor, valid: torch.Tensor, half_window_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fit of ``fitted_velocities``: slopes `(T, A, 2)` in metres per row, and `(T, A)` whether there is one."""
    ticks = xy.shape[0]
    xy = torch.where(valid[..., None], xy, 0.0).to(torch.float64)  # invalid rows may hold anything
    weight = valid.to(xy.dtype)
    tau = torch.arange(ticks, dtype=xy.dtype, device=xy.device)[:, None]
    rows = torch.arange(ticks, device=xy.device)
    low = (rows - half_window_rows).clamp(min=0)
    high = (rows + half_window_rows + 1).clamp(max=ticks)

    def window(values: torch.Tensor) -> torch.Tensor:
        summed = torch.cumsum(torch.cat([torch.zeros_like(values[:1]), values]), dim=0)
        return summed[high] - summed[low]

    count = window(weight)
    sum_t = window(weight * tau)
    spread = window(weight * tau * tau) - sum_t * sum_t / count.clamp(min=1.0)
    sum_x = window(weight[..., None] * xy)
    sum_tx = window((weight * tau)[..., None] * xy)
    slope = (sum_tx - sum_t[..., None] * sum_x / count.clamp(min=1.0)[..., None]) / spread.clamp(
        min=1e-12
    )[..., None]
    return slope, (count >= 2) & (spread > 1e-12)


def fitted_velocities(
    xy: torch.Tensor, valid: torch.Tensor, *, half_window_rows: int, interval_s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Velocity (m/s) of every road user at every tick, `(T, A, 2)`, and `(T, A)` whether it has one.

    The slope of the straight line fitted to its positions `(T, A, 2)` on the
    valid ticks within +-half_window_rows. With fewer than two of them there is
    no fit, and the velocity is 0. Where a track starts or ends, only its own
    side of the window has valid ticks, so the fit there is one-sided.
    """
    slope, fitted = _fitted_slopes(xy, valid, half_window_rows)
    return torch.where(fitted[..., None], slope / interval_s, 0.0), fitted


def fitted_speeds(
    xy: torch.Tensor, valid: torch.Tensor, *, half_window_rows: int, interval_s: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Speed (m/s) of every road user at every tick, `(T, A)`, and `(T, A)` whether it has one.

    The length of its ``fitted_velocities``: 0 where there is no fit.
    """
    slope, fitted = _fitted_slopes(xy, valid, half_window_rows)
    speeds = torch.where(fitted, torch.linalg.vector_norm(slope, dim=-1) / interval_s, 0.0)
    return speeds, fitted


_SAVGOL_MATRICES: dict[tuple, torch.Tensor] = {}


def _savgol_matrix(
    n_time: int,
    window_length: int,
    poly_order: int,
    deriv_order: int,
    delta: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the `(T, T)` matrix L with `L @ y == scipy.signal.savgol_filter(y)` for any signal y; cached per shape and fit."""
    key = (n_time, window_length, poly_order, deriv_order, round(delta, 12), dtype, str(device))
    cached = _SAVGOL_MATRICES.get(key)
    if cached is None:
        from scipy.signal import savgol_filter

        # Filtering the rows of the identity gives the operator's transpose: row i becomes L @ e_i.
        response = savgol_filter(
            np.eye(n_time, dtype=np.float64),
            polyorder=poly_order,
            window_length=window_length,
            deriv=deriv_order,
            delta=delta,
            axis=-1,
        )
        cached = torch.from_numpy(np.ascontiguousarray(response.T)).to(dtype=dtype, device=device)
        _SAVGOL_MATRICES[key] = cached
    return cached


def savgol(
    signal: torch.Tensor,
    window_length: int,
    poly_order: int,
    deriv_order: int = 0,
    delta: float = 1.0,
) -> torch.Tensor:
    """Return `scipy.signal.savgol_filter` of signals `(..., T)` along their last axis (`mode="interp"`).

    The window shrinks to `T` when longer. The filter is linear in the signal, edges included, so it
    runs as one matmul on the signals' device.
    """
    matrix = _savgol_matrix(
        signal.shape[-1],
        min(window_length, signal.shape[-1]),
        poly_order,
        deriv_order,
        delta,
        signal.dtype,
        signal.device,
    )
    return signal @ matrix.T


def speed_mps(xy: torch.Tensor, *, interval_s: float) -> torch.Tensor:
    """Return the speed `(..., T)` of each step of positions `(..., T, 2)` `interval_s` apart.

    The first step copies the second (zero for a single step).
    """
    step = torch.linalg.vector_norm(xy.diff(dim=-2), dim=-1) / interval_s
    if step.shape[-1] == 0:
        return xy.new_zeros(xy.shape[:-1])
    return torch.cat((step[..., :1], step), dim=-1)
