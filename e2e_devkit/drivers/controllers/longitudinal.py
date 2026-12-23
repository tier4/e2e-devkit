"""Batched reference model of the planner node, stop fixer and longitudinal feedback.

This approximates the deployed controller using the node's moving-average speeds
and zero acceleration. It requires no native binding. The simulator supplies delayed
measurements and applies the commanded acceleration between control ticks.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from e2e_devkit.geometry.polylines import segment_lengths

# The speeds below mirror parameters of the Autoware nodes this models (not `STANDSTILL_MPS`): the planner
# node's stopping threshold, the longitudinal controller's stopped-state entry and the stop point fixer's
# speed.
NODE_VELOCITY_WINDOW = 8
NODE_STOPPING_THRESHOLD_MPS = 0.3
CONTROL_CYCLES = 3
DELAY_COMPENSATION_S = 0.17
LOOKAHEAD_S = 1.0
LOOKAHEAD_BLEND = 0.5
LPF_VEL_ERROR_GAIN_PER_CYCLE = 0.9  # per 0.03 s, rescaled to the cycle length
ZERO_SPEED_MPS = 1e-3
DEPART_STOP_DIST_M = 0.5
DEPART_FROM_STOPPING_M = 1.5
STOPPING_STOP_DIST_M = 0.5
STOPPED_ENTRY_MPS = 0.01
MIN_ACC, MAX_ACC = -5.0, 3.0
MIN_JERK, MAX_JERK = -5.0, 2.0
FIXER_SPEED_MPS = 0.25
FIXER_MIN_DISTANCE_M = 1.0
FIXER_STOP_S = 0.5


def _node_trajectory(
    plan: torch.Tensor, moving: torch.Tensor, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return arc length and forward-window speeds, including the implicit ego point."""
    steps = segment_lengths(F.pad(plan[..., :2], (0, 0, 1, 0)))
    window = min(NODE_VELOCITY_WINDOW, steps.shape[1])
    speeds = (steps / dt).unfold(1, window, 1).mean(-1)
    speeds = torch.cat((speeds, speeds[:, -1:].expand(-1, window - 1)), 1)
    # A downward crossing freezes all remaining poses at the preceding one.
    crossing = (speeds[:, :-1] > NODE_STOPPING_THRESHOLD_MPS) & (
        speeds[:, 1:] < NODE_STOPPING_THRESHOLD_MPS
    )
    stopped = moving[:, None] & F.pad(crossing.long().cumsum(1) > 0, (1, 0))
    arc = F.pad(steps.masked_fill(stopped, 0.0).cumsum(1), (1, 0))
    return arc, torch.cat((speeds[:, :1], speeds.masked_fill(stopped, 0.0)), 1)


class LongitudinalPID:
    """Stateful stop/drive feedback for a batch of replay routes."""

    def __init__(self, speed: torch.Tensor) -> None:
        """Start each row in drive or stopped mode from its observed speed."""
        self.driving = speed >= STOPPED_ENTRY_MPS
        self.stopping = torch.zeros_like(self.driving)
        self.error = torch.zeros_like(speed)
        self.command = torch.zeros_like(speed)

    def restart(self, fresh: torch.Tensor, speed: torch.Tensor) -> None:
        """Reset only the rows assigned a new route or starting from a new pose."""
        self.driving = torch.where(fresh, speed >= STOPPED_ENTRY_MPS, self.driving)
        self.stopping = self.stopping & ~fresh
        self.error = self.error.masked_fill(fresh, 0.0)
        self.command = self.command.masked_fill(fresh, 0.0)

    def set_plan(self, plan: torch.Tensor, measured: torch.Tensor, dt: float) -> None:
        """Publish speeds and fix short or slow plans to a stop at a stationary ego."""
        arc, speed = _node_trajectory(plan, measured > 0.0, dt)
        early = speed[:, : round(FIXER_STOP_S / dt) + 1]
        fix = (measured <= FIXER_SPEED_MPS) & (
            (arc[:, -1] < FIXER_MIN_DISTANCE_M) | ~(early > FIXER_SPEED_MPS).any(1)
        )
        self.arc = arc.masked_fill(fix[:, None], 0.0)
        self.speed = speed.masked_fill(fix[:, None], 0.0)
        self.stop_at = torch.where(
            self.speed.abs() < ZERO_SPEED_MPS, self.arc, self.arc[:, -1:]
        ).amin(1)

    def control(
        self, measured: torch.Tensor, covered: torch.Tensor, cycle: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return jerk-limited acceleration and the brake-hold mask for one feedback tick."""
        remaining = self.stop_at - covered
        depart = ~(self.driving | self.stopping) & (remaining > DEPART_STOP_DIST_M)
        brake = self.driving & (remaining < STOPPING_STOP_DIST_M)
        stopped = self.stopping & (measured < STOPPED_ENTRY_MPS)
        resume = self.stopping & ~stopped & (remaining > DEPART_FROM_STOPPING_M)
        self.driving = (self.driving & ~brake) | depart | resume
        self.stopping = (self.stopping & ~(resume | stopped)) | brake
        hold = ~(self.driving | self.stopping)
        previous = torch.where(resume, self.command.clamp_min(0.0), self.command).masked_fill(
            depart, 0.0
        )

        ahead = measured * DELAY_COMPENSATION_S + 0.5 * previous * DELAY_COMPENSATION_S**2
        target = (
            covered
            + torch.where(ahead > 0.01, ahead, 0.0)
            + measured.abs().clamp_min(0.1) * LOOKAHEAD_S
        )
        index = torch.searchsorted(self.arc, target[:, None]).clamp_max(self.arc.shape[1] - 1)
        future = self.speed.gather(1, index)[:, 0]
        gain = LPF_VEL_ERROR_GAIN_PER_CYCLE ** (cycle / 0.03)
        error = gain * self.error.masked_fill(depart | resume, 0.0) + (1.0 - gain) * (
            future - measured
        )
        self.error = torch.where(self.driving, error, self.error)
        # Smooth stop approximates the weak, strong and overshoot modes without a time-to-stop fit.
        decel = torch.full_like(measured, -0.3).masked_fill(measured > 0.5, -0.5)
        decel = torch.where(remaining < -0.3, -0.8, decel)
        decel = torch.where(remaining < -0.5, -3.4, decel)
        raw = torch.where(self.driving, LOOKAHEAD_BLEND * self.error / LOOKAHEAD_S, decel)
        change = (raw.clamp(MIN_ACC, MAX_ACC) - previous).clamp(MIN_JERK * cycle, MAX_JERK * cycle)
        self.command = (previous + change).masked_fill(hold, 0.0)
        return self.command, hold
