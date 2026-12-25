"""A Python model of the e2e planner node's trajectory and Autoware's PID longitudinal controller behind it.

It serves `PurePursuitExecutor(longitudinal="autoware")`. `AutowareControlExecutor` does not use it:
it runs the compiled controllers on `published_plans` (speed, acceleration and wheel angle per
point) or, behind a plan optimizer, on the speeds and accelerations the optimizer solved. Those are
not the node's mean speeds and their differences modelled here, so the two executors follow
different trajectories by design.

The e2e planner node publishes each plan point at the mean speed of that and the next
``NODE_VELOCITY_WINDOW - 1`` steps and the acceleration to the next point's speed, after the ego
pose at the first point's speed and acceleration. When the node's force stop fires, the last
moving point's acceleration is thus minus its whole speed over ``dt``: -3 m/s^2 or stronger at
0.1 s steps. The controller reads it, so it affects where the ego stops. ``published_plans`` has
no force stop, so ``AutowareControlExecutor`` never gets one.

The parameters are the packages' defaults, none a vehicle's: ``autoware_diffusion_planner`` and
``autoware_trajectory_modifier`` in ``pilot_auto_planning`` (compared at commit a5340ece), and
``autoware_pid_longitudinal_controller/config`` in ``pilot_auto_control`` (at 3859277d), not the
``pid.param.yaml`` of ``autoware_trajectory_follower_node``, which differs. A vehicle whose parameters differ, for
example without velocity look-ahead feedback, is not modelled: simulate it with
``AutowareControlExecutor``, which reads its parameter files.

The longitudinal controller (``autoware_pid_longitudinal_controller``) runs
every ``dt / CONTROL_CYCLES`` seconds. It leaves STOPPED once the first zero-speed point is over
``DEPART_STOP_DIST_M`` away. In DRIVE it commands half the low-passed error to the speed at the
point ``max(v, 0.1) x LOOKAHEAD_S`` beyond its delay-compensated target plus half the trajectory's
acceleration at that point (velocity look-ahead feedback, blend 0.5), clamped and jerk-limited.
When that point stands, the acceleration is the one at the target.

Between node and controller, the trajectory modifier's stop point fixer
(``autoware_trajectory_modifier``) replaces a trajectory by a stop at the ego while the ego is no
faster than ``FIXER_SPEED_MPS``, when the trajectory's last point is under ``FIXER_MIN_DISTANCE_M``
away or none of its points up to ``FIXER_STOP_S`` is faster than ``FIXER_SPEED_MPS``. Its obstacle
and traffic-light stops are not modelled; they only add stops.

The controller reads the localization's speed, which trails the car's by `measured_lag_s`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# The speeds below mirror parameters of the Autoware nodes this models (not `STANDSTILL_MPS`): the
# planner node's stopping threshold, the longitudinal controller's stopped-state entry and the stop
# point fixer's speed.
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
STOPPED_ENTRY_MPS2 = 0.1
MIN_ACC, MAX_ACC = -5.0, 3.0
MIN_JERK, MAX_JERK = -5.0, 2.0
FIXER_SPEED_MPS = 0.25
FIXER_MIN_DISTANCE_M = 1.0
FIXER_STOP_S = 0.5


def node_trajectory(
    plan: np.ndarray, moving: bool, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(arc length, speed, acceleration)` of the trajectory the node publishes for `plan`, ego point first.

    `plan` is `[T, >= 2]` in the ego frame at `dt` steps. `moving` (the measured speed is above zero)
    arms the node's force stop: once a smoothed speed falls through ``NODE_STOPPING_THRESHOLD_MPS``
    the rest of the trajectory stands at that point.
    """
    xy = np.asarray(plan, dtype=np.float64)[:, :2]
    step = np.hypot(*np.diff(np.vstack(([0.0, 0.0], xy)), axis=0).T)
    raw = step / dt
    window, count = NODE_VELOCITY_WINDOW, len(raw)
    speed = raw.copy()
    stop = False
    for i in range(count - window + 1):
        speed[i] = raw[i : i + window].mean()
        if moving and i > 0 and speed[i - 1] > NODE_STOPPING_THRESHOLD_MPS > speed[i]:
            stop = True
        if i > 0 and stop:
            speed[i], step[i] = 0.0, 0.0  # the pose of the point before: no further length
    speed[count - window + 1 :] = 0.0 if stop else speed[count - window]
    if stop:
        step[count - window + 1 :] = 0.0
    arc = np.concatenate(([0.0], np.cumsum(step)))
    accel = np.append(np.diff(speed) / dt, 0.0)
    return arc, np.concatenate(([speed[0]], speed)), np.concatenate(([accel[0]], accel))


@dataclass
class AutowareLongitudinal:
    """One ego's longitudinal control state under Autoware's default parameters: the car moves at `speed`; every gate and the feedback read `measured()`, the speed `measured_lag_s` ago."""

    speed: float
    accel: float
    dt: float
    measured_lag_s: float = 0.0
    state: str = "stopped"
    error: float = 0.0  # the low-passed look-ahead speed error
    command: float = 0.0  # the jerk-limited acceleration command of the cycle before
    trace: list[tuple[float, float]] = field(default_factory=list)  # (time, speed), oldest first

    def __post_init__(self) -> None:
        """Start driving when the car already moves, with its acceleration as the command."""
        if self.speed >= STOPPED_ENTRY_MPS:
            self.state, self.command = "drive", self.accel
        self.trace.append((0.0, self.speed))

    def measured(self) -> float:
        """The speed the stack reads now: the car's, `measured_lag_s` ago."""
        if self.measured_lag_s <= 0.0:
            return self.speed
        times, speeds = zip(*self.trace, strict=True)
        return float(np.interp(times[-1] - self.measured_lag_s, times, speeds))

    def follow(self, plan: np.ndarray, accel_lag_s: float) -> float:
        """Drive one planning step along `plan` (`[T, >= 2]`, ego frame, `dt` steps) and return the distance covered; `speed` advances too."""
        dt = self.dt
        arc, speed, accel = node_trajectory(plan, self.measured() > 0.0, dt)
        early = speed[: round(FIXER_STOP_S / dt) + 1]
        if self.measured() <= FIXER_SPEED_MPS and (
            arc[-1] < FIXER_MIN_DISTANCE_M or not (early > FIXER_SPEED_MPS).any()
        ):
            arc, speed, accel = np.zeros((3, 3))  # the stop point fixer: a stop at the ego
        zero = np.flatnonzero(np.abs(speed) < ZERO_SPEED_MPS)
        stop_at = arc[zero[0]] if len(zero) else arc[-1]
        cycle = dt / CONTROL_CYCLES
        gain = LPF_VEL_ERROR_GAIN_PER_CYCLE ** (cycle / 0.03)
        covered = 0.0
        for _ in range(CONTROL_CYCLES):
            measured = self.measured()
            stop_dist = stop_at - covered
            if self.state == "stopped" and stop_dist > DEPART_STOP_DIST_M:
                self.state, self.error, self.command = "drive", 0.0, 0.0
            elif self.state == "drive" and stop_dist < STOPPING_STOP_DIST_M:
                self.state = "stopping"
            elif self.state == "stopping":
                if measured < STOPPED_ENTRY_MPS:
                    self.state = "stopped"
                elif stop_dist > DEPART_FROM_STOPPING_M:
                    self.state, self.error = "drive", 0.0
                    self.command = max(0.0, self.command)
            if self.state == "stopped":  # the brake holds; the controller's history resets
                self.speed = self.accel = self.command = 0.0
                self.trace.append((self.trace[-1][0] + cycle, 0.0))
                continue
            if self.state == "drive":
                ahead = (
                    measured * DELAY_COMPENSATION_S + 0.5 * self.command * DELAY_COMPENSATION_S**2
                )
                target = covered + (ahead if ahead > 0.01 else 0.0)
                look = max(abs(measured), 0.1) * LOOKAHEAD_S
                beyond = np.flatnonzero(arc >= target + look)
                point = beyond[0] if len(beyond) else -1
                future, planned = speed[point], accel[point]
                if future < STOPPED_ENTRY_MPS and planned < STOPPED_ENTRY_MPS2:
                    planned = np.interp(
                        target, arc, accel
                    )  # the stop is ahead: brake as planned here
                self.error = gain * self.error + (1.0 - gain) * (future - measured)
                raw = LOOKAHEAD_BLEND * self.error / LOOKAHEAD_S + (1.0 - LOOKAHEAD_BLEND) * planned
            # The smooth stop is reduced to its modes' accelerations (weak -0.3, strong -0.5 above
            # 0.5 m/s, -0.8 / -3.4 past the stop point); the time-to-stop and strong-acc fit are
            # not modelled.
            elif stop_dist < -0.5:
                raw = -3.4
            elif stop_dist < -0.3:
                raw = -0.8
            else:
                raw = -0.5 if measured > 0.5 else -0.3
            raw = min(max(raw, MIN_ACC), MAX_ACC)
            self.command += min(max(raw - self.command, MIN_JERK * cycle), MAX_JERK * cycle)
            if accel_lag_s > 0.0:
                self.accel += (self.command - self.accel) * (1.0 - math.exp(-cycle / accel_lag_s))
            else:
                self.accel = self.command
            moved = max(0.0, self.speed + self.accel * cycle)
            covered += 0.5 * (self.speed + moved) * cycle
            self.speed = moved
            self.trace.append((self.trace[-1][0] + cycle, self.speed))
        if self.measured_lag_s > 0.0:  # keep what the lag can still reach
            horizon = self.trace[-1][0] - self.measured_lag_s - cycle
            while len(self.trace) > 2 and self.trace[1][0] <= horizon:
                self.trace.pop(0)
        return covered
