"""Position fits have the same scalar and vector speeds; Savitzky-Golay smoothing is scipy's; the CPU proposal rollout tracks its plan."""

import math

import numpy as np
import pytest
import torch
from scipy.signal import savgol_filter

from e2e_devkit.sim.kinematics import (
    fitted_speeds,
    fitted_velocities,
    savgol,
)
from e2e_devkit.sim.proposals.enums import StateIndex
from tests.fixtures.pdms_reference import simulate_poses


def test_fitted_velocities_are_the_same_fit_as_a_vector():
    ticks = torch.arange(20, dtype=torch.float64)
    xy = torch.zeros(20, 2, 2, dtype=torch.float64)
    xy[:, 0, 0] = 2.0 * ticks * 0.1  # 2 m/s along x
    xy[10:, 1, 1] = -4.0 * (ticks[10:] - 9) * 0.1  # stands to tick 9, then 4 m/s along -y
    valid = torch.ones(20, 2, dtype=torch.bool)
    velocity, fitted = fitted_velocities(xy, valid, half_window_rows=4, interval_s=0.1)
    assert bool(fitted.all())
    assert velocity[5, 0].tolist() == pytest.approx([2.0, 0.0])
    assert velocity[19, 1].tolist() == pytest.approx([0.0, -4.0])
    assert velocity[9, 1, 1].item() < -1.0  # the window already sees it move
    speeds, with_fit = fitted_speeds(xy, valid, half_window_rows=4, interval_s=0.1)
    lengths = torch.linalg.vector_norm(velocity, dim=-1)
    assert lengths.flatten().tolist() == pytest.approx(speeds.flatten().tolist())
    assert torch.equal(with_fit, fitted)
    # Where a track ends, the fit only has the ticks before: it still stands at tick 9.
    valid[10:, 1] = False
    velocity, fitted = fitted_velocities(xy, valid, half_window_rows=4, interval_s=0.1)
    speeds, with_fit = fitted_speeds(xy, valid, half_window_rows=4, interval_s=0.1)
    assert torch.equal(with_fit, fitted)
    assert fitted[9, 1].item() is True and velocity[9, 1].tolist() == pytest.approx([0.0, 0.0])
    # Fewer than two valid ticks in the window: no fit, and a velocity (and speed) of 0.
    assert fitted[14, 1].item() is False and velocity[14, 1].tolist() == [0.0, 0.0]
    assert speeds[14, 1].item() == 0.0
    assert fitted[13, 1].item() is False  # tick 9 alone
    assert fitted[12, 1].item() is True  # ticks 8 and 9
    # Without a fit the velocity is exactly 0, not what rounding leaves of the sums.
    curved = torch.zeros(20, 1, 2, dtype=torch.float64)
    curved[:, 0, 0] = math.sqrt(2.0) * ticks + 0.1
    curved[:, 0, 1] = math.pi * ticks * ticks * 0.01 + 0.3
    seen = torch.zeros(20, 1, dtype=torch.bool)
    seen[:8, 0] = seen[15, 0] = True
    velocity, fitted = fitted_velocities(curved, seen, half_window_rows=3, interval_s=0.1)
    assert fitted[[10, 12, 15], 0].tolist() == [False, False, False]
    assert velocity[[10, 12, 15], 0].tolist() == [[0.0, 0.0]] * 3


def test_savgol_is_scipys_filter_edges_included():
    signal = torch.randn(3, 40, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    for window, order, deriv in [(9, 3, 1), (9, 3, 2), (8, 2, 0), (60, 2, 0)]:
        expected = savgol_filter(
            signal.numpy(), min(window, 40), order, deriv=deriv, delta=0.1, axis=-1
        )
        np.testing.assert_allclose(savgol(signal, window, order, deriv, 0.1).numpy(), expected)


def test_a_constant_speed_arc_is_tracked_in_float64():
    t = np.arange(41) * 0.1
    heading = 0.05 * t
    step = 0.5 * np.stack((np.cos(heading), np.sin(heading)), axis=-1)[:-1]
    xy = np.concatenate((np.zeros((1, 2)), np.cumsum(step, axis=0)))
    plan = np.concatenate((xy, heading[:, None]), axis=-1)[None]
    states = simulate_poses(plan, np.array([5.0]), 2.7, 0.1)
    assert states.dtype == np.float64 and states.shape == (1, 41, 11)
    np.testing.assert_array_equal(states[0, 0, :3], plan[0, 0])
    assert np.abs(states[0, :, :2] - plan[0, :, :2]).max() < 0.25
    assert abs(states[0, -1, StateIndex.VELOCITY_X] - 5.0) < 0.1
