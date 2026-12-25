"""Torch port of NavSim's ``pdm_comfort_metrics`` (``ego_is_comfortable`` and the two-plan extended comfort); headings are unwrapped with
``geometry.angles.unwrap_yaws``.

Every Savitzky-Golay call in the reference is a *linear* operator on the time
axis (mode='interp' handles edges by polynomial fits, which are linear in the
data too).  ``sim.kinematics.savgol`` applies them as matrices built from
``scipy.signal.savgol_filter`` itself, so the interior and the edge handling are
scipy's; only the matmul's fp summation order differs.

The reference's quirks are preserved deliberately:

* ``_extract_ego_yaw_rate`` accepts ``window_length`` but never forwards it to
  ``_approximate_derivatives`` -- yaw rate and yaw acceleration therefore run
  at scipy's default window of 5, no matter what the caller passes;
* accelerations feeding the jerk metrics are pre-smoothed at window 8 (an
  even window -- scipy evaluates the fit at a half-sample position);
* every extracted signal is rounded to 8 decimals before thresholding.
"""

from __future__ import annotations

import torch

from e2e_devkit.sim.kinematics import savgol
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    EC_MAX_ACCEL_RMS,
    EC_MAX_JERK_RMS,
    EC_MAX_YAW_ACCEL_RMS,
    EC_MAX_YAW_RATE_RMS,
    MAX_ABS_LAT_ACCEL,
    MAX_ABS_LON_JERK,
    MAX_ABS_MAG_JERK,
    MAX_ABS_YAW_ACCEL,
    MAX_ABS_YAW_RATE,
    MAX_LON_ACCEL,
    MIN_LON_ACCEL,
)
from e2e_devkit.geometry.angles import unwrap_yaws
from e2e_devkit.sim.proposals.enums import StateIndex


def _round8(values: torch.Tensor) -> torch.Tensor:
    return torch.round(values * 1e8) / 1e8


def _within_bound(metric: torch.Tensor, min_bound: float, max_bound: float) -> torch.Tensor:
    return ((metric > min_bound) & (metric < max_bound)).all(dim=-1)


def ego_is_comfortable_torch(
    states: torch.Tensor,  # [N, T, 11] simulated ego states
    time_steps_s: torch.Tensor,  # [T]
    version: str,  # "v1" or "v2": whose filter windows apply
) -> torch.Tensor:  # [N, 6] bool, column order as the reference
    """Port of ``ego_is_comfortable`` over a tensor batch, with the filter windows of NavSim v1.1 or v2.

    v1.1 smooths the accelerations and differentiates them over all ``T`` rows, v2 over 8 and 15 rows.
    v2 also moves the accelerations to the box centre first; here both versions read the rear axle's.
    """

    # ``[-2]`` rather than ``[1]``: every helper below is written against the
    # trailing axes, so the only thing tying this kernel to a rank-3 input was
    # this line. Reading the time axis from the end lets a caller pass
    # ``[B, N, T, 11]`` -- one call for a whole batch of windows instead of one
    # per window -- with the same arithmetic on the same axes.
    n_time = states.shape[-2]
    accel_window, jerk_window = (n_time, n_time) if version == "v1" else (8, 15)
    delta = float(torch.diff(time_steps_s).double().mean())

    accel_x = states[..., StateIndex.ACCELERATION_X]
    accel_y = states[..., StateIndex.ACCELERATION_Y]
    accel_magnitude = torch.hypot(accel_x, accel_y)

    # (1) longitudinal acceleration.
    lon_accel = _round8(savgol(accel_x, accel_window, poly_order=2))
    lon_accel_ok = _within_bound(lon_accel, MIN_LON_ACCEL, MAX_LON_ACCEL)

    # (2) lateral acceleration.
    lat_accel = _round8(savgol(accel_y, accel_window, poly_order=2))
    lat_accel_ok = _within_bound(lat_accel, -MAX_ABS_LAT_ACCEL, MAX_ABS_LAT_ACCEL)

    # (3) magnitude jerk: acceleration pre-smoothed at window 8 (reference
    # default), then the first derivative.
    smoothed_magnitude = _round8(savgol(accel_magnitude, 8, poly_order=2))
    jerk = _round8(savgol(smoothed_magnitude, jerk_window, poly_order=2, deriv_order=1, delta=delta))
    jerk_ok = _within_bound(jerk, -MAX_ABS_MAG_JERK, MAX_ABS_MAG_JERK)

    # (4) longitudinal jerk.
    smoothed_x = _round8(savgol(accel_x, 8, poly_order=2))
    lon_jerk = _round8(savgol(smoothed_x, jerk_window, poly_order=2, deriv_order=1, delta=delta))
    lon_jerk_ok = _within_bound(lon_jerk, -MAX_ABS_LON_JERK, MAX_ABS_LON_JERK)

    # (5) yaw acceleration and (6) yaw rate: the reference drops the caller's
    # window_length, so both run at scipy's default window of 5.
    unwrapped = unwrap_yaws(states[..., StateIndex.HEADING])
    yaw_accel = _round8(savgol(unwrapped, 5, poly_order=3, deriv_order=2, delta=delta))
    yaw_accel_ok = _within_bound(yaw_accel, -MAX_ABS_YAW_ACCEL, MAX_ABS_YAW_ACCEL)
    yaw_rate = _round8(savgol(unwrapped, 5, poly_order=2, deriv_order=1, delta=delta))
    yaw_rate_ok = _within_bound(yaw_rate, -MAX_ABS_YAW_RATE, MAX_ABS_YAW_RATE)

    return torch.stack(
        [lon_accel_ok, lat_accel_ok, jerk_ok, lon_jerk_ok, yaw_accel_ok, yaw_rate_ok],
        dim=-1,
    )


def extended_comfort_torch(
    previous: torch.Tensor,  # [..., T, 11] simulated states of the previous plan
    current: torch.Tensor,  # [..., T, 11] simulated states of the current plan
    dt: float,
    shift: int,  # steps between the two plans' origins
) -> torch.Tensor:  # [...] 1.0 when the current plan keeps the previous plan's comfort features
    """NavSim's extended comfort (``extract_features`` and ``ego_is_two_frame_extended_comfort`` of
    ``navsim/planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py``, NavSim v2): the RMS of the per-feature differences between the previous
    plan (from step ``shift``) and the current plan over their overlap, each under its threshold.

    The features are the ones of ``ego_is_comfortable`` taken at the extractors' own windows,
    rounded to 8 decimals as there: acceleration magnitude (window 8, order 2), its jerk (window
    15), yaw rate and yaw acceleration (window 5, order 2). NaN where fewer than 3 steps overlap.
    """
    length = min(current.shape[-2], previous.shape[-2] - shift)
    if shift <= 0 or length < 3:
        return torch.full(current.shape[:-2], float("nan"), device=current.device, dtype=current.dtype)

    def features(states: torch.Tensor) -> list[torch.Tensor]:
        acceleration = _round8(
            savgol(torch.hypot(states[..., StateIndex.ACCELERATION_X], states[..., StateIndex.ACCELERATION_Y]), 8, 2)
        )
        heading = unwrap_yaws(states[..., StateIndex.HEADING])
        return [
            acceleration,
            _round8(savgol(acceleration, 15, 2, 1, dt)),
            _round8(savgol(heading, 5, 2, 1, dt)),
            _round8(savgol(heading, 5, 2, 2, dt)),
        ]

    older = features(previous[..., shift : shift + length, :])
    newer = features(current[..., :length, :])
    limits = (EC_MAX_ACCEL_RMS, EC_MAX_JERK_RMS, EC_MAX_YAW_RATE_RMS, EC_MAX_YAW_ACCEL_RMS)
    # features are (acceleration, jerk, yaw rate, yaw acceleration), limits in that order
    within = [
        (a - b).square().mean(dim=-1).sqrt() <= limit
        for (a, b), limit in zip(zip(newer, older, strict=True), limits, strict=True)
    ]
    return torch.stack(within, dim=-1).all(dim=-1).to(current.dtype)
