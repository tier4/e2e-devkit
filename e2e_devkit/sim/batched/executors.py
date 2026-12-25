"""Batched ego executors that turn the active plan into the next ego state."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, NamedTuple, Protocol, Sequence

import numpy as np
import torch
import yaml

from e2e_devkit.common.errors import check_arguments
from e2e_devkit.common.extras import require_extra
from e2e_devkit.common.parallel import usable_cpus
from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.geometry.angles import cos_sin_to_yaw, turn, yaw_to_cos_sin
from e2e_devkit.geometry.transforms import pose_to_local, rotate
from e2e_devkit.sim.batched.longitudinal import AutowareLongitudinal

AUTOWARE_CONTROL_INTERFACE_VERSION = 2
"""The version of the `autoware_control` binding's interface this module is written for (`docs/driver.md`); a binding must report this one as `interface_version`."""
BINDING_STATE_WIDTH = 7
"""The columns of the state the binding's `advance` returns: `[x, y, yaw, speed, steering tire angle, acceleration, yaw rate]`."""
VEHICLE_INFO_FILE = "vehicle_info.param.yaml"


class Executed(NamedTuple):
    """One executed tick: each ego's pose `(B, 4)` and speed `(B,)`, and from an executor with a vehicle model the steering tire angle `(B,)` and yaw rate `(B,)` it reports, None from the others."""

    pose: torch.Tensor
    speed: torch.Tensor
    steering: torch.Tensor | None
    yaw_rate: torch.Tensor | None


class EgoExecutor(Protocol):
    """Turns each ego's active world plan into its next pose and speed; poses are base_link `[x, y, cos, sin]`, a tick lasts `dt` seconds."""

    concurrent: ClassVar[bool]
    """Whether a tick runs mostly in native code without the GIL, so the simulator executes it on its own thread while the observers measure the tick."""

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        """Return the new world plans `(R, N, 4)` as the executor will follow them."""
        ...

    def execute(
        self,
        pose: torch.Tensor,
        speed: torch.Tensor,
        plan: torch.Tensor,
        motion: torch.Tensor,
        plan_step: torch.Tensor,
        history: torch.Tensor,
        history_speed: torch.Tensor,
        history_steering: torch.Tensor,
        active: torch.Tensor,
        dt: float,
    ) -> Executed:
        """Return the tick executed by egos following the world plans `(B, N, 4)`, with their `[speed, acceleration, front wheel angle]` `motion` `(B, N, 3)`, at `plan_step` `(B,)`, with their realized poses `history` `(B, H, 4)`, speeds `history_speed` `(B, H)` and steering tire angles `history_steering` `(B, H)`; only the rows flagged in `active` `(B,)` still drive, and the others' outputs are discarded."""
        ...

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        """Start the rows flagged in `rows` `(B,)` over on new routes of vehicles `vehicle` `(R, 5)` (`EgoShape` order: base_link_to_front, length, width, wheel_base, base_link_to_rear_axle), in row order."""
        ...


def _at(plan: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Return each row's plan pose `(B, D)` at `step` `(B,)` of the plans `(B, N, D)`."""
    return plan.gather(1, step[:, None, None].expand(-1, 1, plan.shape[-1]))[:, 0]


def _in_front(pose: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Whether `xy` `(B, 2)` lies within 45 deg of the heading of `pose` `(B, 4)`: its forward part above its sideways part."""
    ahead = rotate(xy - pose[:, :2], pose[:, 2:4], inverse=True)
    return ahead[:, 0] > ahead[:, 1].abs()


@dataclass(frozen=True)
class PlacedTrackingExecutor:
    """Perfect tracking that places the ego on the plan's pose of every tick since the plan was made.

    The speed is that of the net forward motion over a window of `half_window` ticks either side.

    A diffusion planner's plan starts a few cm off the ego, behind or ahead, and placing the ego on
    it moves the ego by that offset on every replan: a stopped ego creeps forwards or backwards, and
    a moving one can be pulled backwards. The ego therefore never moves backwards, nor more than
    45 deg off its heading:

    - slow, when the ego moved under `slow_mps` over the tick before or the plan's mean step over
      its next second (its forward part) is under `slow_mps`: the ego moves along its own heading by
      that mean step, and turns by the plan's mean turn over that second, so the plan's offset
      neither moves nor turns it (the plan's first step alone also holds part of that offset);
    - moving, with the plan pose within 45 deg of its heading: on the plan pose;
    - moving, with the plan pose behind or beside it: by the plan's own step, when that lands within
      45 deg of its heading;
    - otherwise it stays.
    """

    concurrent: ClassVar[bool] = False

    half_window: int = 4
    slow_mps: float = 0.2
    """The speed under which the plan's offset from the ego, a few cm, outweighs the plan's own motion, so the ego follows the plan's mean step instead of its pose.

    This is a regime of this executor, not the devkit's `STANDSTILL_MPS`.
    """

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        """Return the new world plans `(R, N, 4)` unchanged."""
        return plan

    def execute(
        self,
        pose: torch.Tensor,
        speed: torch.Tensor,
        plan: torch.Tensor,
        motion: torch.Tensor,
        plan_step: torch.Tensor,
        history: torch.Tensor,
        history_speed: torch.Tensor,
        history_steering: torch.Tensor,
        active: torch.Tensor,
        dt: float,
    ) -> Executed:
        """Return the ego pose `(B, 4)` after this tick and its forward speed `(B,)`.

        The new pose is the plan pose at `plan_step` `(B,)`, or one of the outcomes of the class
        docstring. The speed is the forward motion over `2 * half_window` ticks (fewer when `history`
        is shorter), as the reproducer's placed speed. It runs from `history[:, -half_window]`,
        `half_window` ticks before the new pose because `history` `(B, H, 4)` ends with the pose this
        step starts from, to `window_end`, the plan pose `half_window` ticks after the one at
        `plan_step`. `window_end` moves with the ego off the plan, and is the ego itself when it
        stays.
        """
        last = plan.shape[1] - 1
        placed, window_end, after = (
            _at(plan, (plan_step + k).clamp(max=last)) for k in (0, self.half_window, 1)
        )
        slow_m = self.slow_mps * dt
        own = pose[:, 2:4]
        step = after[:, :2] - placed[:, :2]
        # the plan's mean step over its next second: its first step also holds part of its offset from the ego
        start = plan_step.clamp(max=last)
        end = (plan_step + round(1.0 / dt)).clamp(max=last)
        far = _at(plan, end)
        ticks = (end - start).clamp(min=1).to(pose.dtype)
        forward = (((far[:, :2] - placed[:, :2]) * own).sum(-1)) / ticks
        previous = history[:, -2] if history.shape[1] > 1 else pose
        moved = (pose[:, :2] - previous[:, :2]).square().sum(-1)
        slow = (moved < slow_m**2) | (forward < slow_m)
        on_plan = ~slow & _in_front(pose, placed[:, :2])
        # slow: along its own heading by the plan's mean step; on the plan pose; else by the plan's own step
        xy = torch.where(
            slow[:, None],
            pose[:, :2] + forward.clamp(min=0.0)[:, None] * own,
            torch.where(on_plan[:, None], placed[:, :2], pose[:, :2] + step),
        )
        # slow: its own heading turned by the plan's mean turn; else the plan's heading
        mean_turn = yaw_to_cos_sin(turn(placed[:, 2:4], far[:, 2:4]) / ticks)
        heading = torch.where(slow[:, None], rotate(own, mean_turn), placed[:, 2:4])
        # the ego stays when the mean step is not forward, or the plan's own step lands behind or beside it
        moves = torch.where(slow, forward > 0, on_plan | _in_front(pose, pose[:, :2] + step))
        shift = torch.cat((xy - placed[:, :2], torch.zeros_like(heading)), -1)
        window_end = torch.where(moves[:, None], window_end + shift, pose)
        placed = torch.where(moves[:, None], torch.cat((xy, heading), -1), pose)
        back = history[:, -min(self.half_window, history.shape[1])]
        forward = ((window_end[:, :2] - back[:, :2]) * placed[:, 2:4]).sum(-1)
        speed = forward / ((min(self.half_window, history.shape[1]) + self.half_window) * dt)
        return Executed(placed, speed.clamp(min=0.0), None, None)

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        """Nothing carries from tick to tick."""


class _RowState:
    """Per-row tracker state that restarts an active row whenever its pose is not the one this executor returned for it last (a new episode, a teleport)."""

    def __init__(self) -> None:
        self.returned: torch.Tensor | None = None

    def forget(self, rows: torch.Tensor) -> None:
        """Restart the rows flagged in `rows` `(B,)` on their next tick whatever their pose."""
        if self.returned is not None:
            self.returned = torch.where(rows[:, None], math.inf, self.returned)

    def restarted(self, pose: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Return which of the `active` `(B,)` rows start over at `pose` `(B, 4)`."""
        if self.returned is None or self.returned.shape != pose.shape:
            return active.clone()
        return active & ((pose - self.returned).abs().amax(-1) > 1e-6)

    def record(self, pose: torch.Tensor, active: torch.Tensor) -> None:
        """Remember the poses `(B, 4)` returned to the `active` `(B,)` rows."""
        if self.returned is None or self.returned.shape != pose.shape:
            self.returned = pose.clone()
        else:
            self.returned = torch.where(active[:, None], pose, self.returned)


def _rear_axle(pose: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The rear-axle poses `(B, 4)` of base_link poses `(B, 4)` whose base_link is `offset` `(B,)` ahead of the rear axle."""
    return torch.cat((pose[:, :2] - offset[:, None] * pose[:, 2:4], pose[:, 2:4]), dim=-1)


def _base_link(rear: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The base_link poses `(B, 4)` of rear-axle poses `(B, 4)`, base_link `offset` `(B,)` ahead of the rear axle."""
    return torch.cat((rear[:, :2] + offset[:, None] * rear[:, 2:4], rear[:, 2:4]), dim=-1)


def _rear_axle_plan(plan: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The rear-axle poses `(B, N, 4)` of base_link plan poses `(B, N, 4)`."""
    return torch.cat((plan[..., :2] - offset[:, None, None] * plan[..., 2:4], plan[..., 2:4]), -1)


AUTOWARE_LOOKAHEAD_RATIO, AUTOWARE_LOOKAHEAD_MIN_M, AUTOWARE_LOOKAHEAD_MAX_M = 2.4, 4.35, 15.0
"""Autoware pure pursuit's default look-ahead distance: `ld_velocity_ratio` times the speed, clamped to the minimum and maximum look-ahead distance (`pure_pursuit.param.yaml`)."""


class PurePursuitExecutor:
    """A pure-pursuit car on a kinematic bicycle, after Autoware's lateral control and, optionally, its longitudinal control.

    Each tick the ego covers a length along the plan and turns by the arc of the pure-pursuit
    curvature `2 y / (x^2 + y^2)` to a look-ahead point of the plan, in the frame of the rear axle
    (the plan and the pose are converted from base_link with the vehicle's `base_link_to_rear_axle`).
    A look-ahead point within 0.5 m keeps the curvature of the tick before. The look-ahead point is
    the plan pose `lookahead_s` ahead, or with `lookahead_s=None` the first pose Autoware's pure
    pursuit picks, at a distance of 2.4 x speed clamped to [4.35, 15] m. The commanded curvature
    reaches the wheel `steer_delay_s` late (dead time, in whole ticks) and then follows a
    first-order lag of `steer_lag_s`. A row starts with the curvature it was driving along, read
    from its last two poses.

    The length covered is, with `longitudinal="first_step"`, the plan's step to its next pose (a
    plan made earlier is followed at its own pace), reached through a first-order lag of
    `accel_lag_s` on the acceleration. With `longitudinal="autoware"` it is that of the e2e
    planner node, Autoware's stop point fixer and PID controller (`sim.batched.longitudinal`), which
    read the speed `controller_speed_lag_s` late and, with `accel_lag_s`, drive the car through a
    lagged acceleration. They have their packages' default parameters, not a vehicle's.

    The `"autoware"` longitudinal is a reference executor, not a fast one: one Python
    `AutowareLongitudinal` per row, stepped in a loop over the rows with a host copy of the followed
    plans every tick. Its per-row state (a state machine, a trace of speeds the lag interpolates,
    the node's sequential stop logic) is not a few scalars, so it is not batched; use
    `AutowareControlExecutor` for throughput.
    """

    concurrent: ClassVar[bool] = False

    def __init__(
        self,
        vehicle: torch.Tensor,
        lookahead_s: float | None = 1.0,
        steer_lag_s: float = 0.0,
        steer_delay_s: float = 0.0,
        accel_lag_s: float = 0.0,
        longitudinal: str = "first_step",
        controller_speed_lag_s: float = 0.0,
    ) -> None:
        """Start with no row running; `vehicle` `(B, 5)` holds the egos' `EgoShape` values."""
        if longitudinal not in ("first_step", "autoware"):
            raise ValueError(f"longitudinal must be first_step or autoware, got {longitudinal!r}")
        self.vehicle = vehicle.clone().to(device="cpu", dtype=torch.float64)
        self.lookahead_s, self.steer_lag_s, self.steer_delay_s = (
            lookahead_s,
            steer_lag_s,
            steer_delay_s,
        )
        self.accel_lag_s, self.longitudinal = accel_lag_s, longitudinal
        self.controller_speed_lag_s = controller_speed_lag_s
        self.rows = _RowState()
        self.kappa = torch.zeros(len(vehicle), dtype=torch.float64)
        self.accel = torch.zeros(len(vehicle), dtype=torch.float64)
        self.pipe = torch.zeros(
            len(vehicle), 0, dtype=torch.float64
        )  # the steering dead time, (B, ticks)
        self.controllers: list[AutowareLongitudinal | None] = [None] * len(vehicle)
        self.fresh = torch.ones(len(vehicle), dtype=torch.bool)

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        """Return the new world plans `(R, N, 4)` unchanged."""
        return plan

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        """Start the flagged rows over on `vehicle` `(R, 5)`: no carried curvature, steering command, acceleration or controller."""
        flagged = rows.cpu()
        self.vehicle[flagged] = vehicle.to(self.vehicle)
        self.fresh = self.fresh | flagged
        self.rows.forget(rows)

    def _start(
        self,
        fresh: torch.Tensor,
        pose: torch.Tensor,
        speed: torch.Tensor,
        history: torch.Tensor,
        dt: float,
    ) -> None:
        """Give the `fresh` rows `(B,)` their state: the curvature of their last step (zero when they stood), no acceleration, a full steering pipe and, with the Autoware longitudinal, a new controller."""
        kappa = self.kappa.to(pose)
        if bool(fresh.any()):
            step = history[:, -1, :2] - history[:, -2, :2]
            moved = torch.linalg.vector_norm(step, dim=-1)
            bend = turn(history[:, -2, 2:4], history[:, -1, 2:4])
            kappa = torch.where(
                fresh, torch.where(moved > 1e-3, bend / moved.clamp_min(1e-3), 0.0), kappa
            )
        delay = round(self.steer_delay_s / dt)
        if delay and self.pipe.shape[1] != delay:
            self.pipe = kappa[:, None].repeat(1, delay)
        elif delay:
            self.pipe = torch.where(fresh[:, None], kappa[:, None], self.pipe)
        self.kappa = kappa
        self.accel = torch.where(fresh, 0.0, self.accel.to(pose))
        if self.longitudinal == "autoware":
            for row in torch.nonzero(fresh).flatten().tolist():
                self.controllers[row] = AutowareLongitudinal(
                    float(speed[row]), 0.0, dt, self.controller_speed_lag_s
                )

    def execute(
        self,
        pose: torch.Tensor,
        speed: torch.Tensor,
        plan: torch.Tensor,
        motion: torch.Tensor,
        plan_step: torch.Tensor,
        history: torch.Tensor,
        history_speed: torch.Tensor,
        history_steering: torch.Tensor,
        active: torch.Tensor,
        dt: float,
    ) -> Executed:
        """Return the base_link pose `(B, 4)` and speed `(B,)` one tick on, following the world plans `(B, N, 4)` from `plan_step` `(B,)`."""
        offset = self.vehicle[:, 4].to(pose)
        fresh = self.fresh.to(pose.device) | self.rows.restarted(pose, active)
        rear = _rear_axle(pose, offset)
        self._start(fresh, rear, speed, history, dt)
        plan = _rear_axle_plan(plan.to(pose.dtype), offset)
        count = plan.shape[1]
        index = (plan_step[:, None] + torch.arange(count, device=pose.device)).clamp(max=count - 1)
        ahead = plan.gather(1, index[..., None].expand(-1, -1, 4))
        followed = pose_to_local(ahead, rear[:, None])
        before = _at(plan, (plan_step - 1).clamp(min=0))
        origin = torch.where((plan_step > 0)[:, None], before[:, :2], rear[:, :2])
        length = torch.linalg.vector_norm(ahead[:, 0, :2] - origin, dim=-1)
        if self.longitudinal == "autoware":
            length = self._autoware(followed, dt)
            new_speed = torch.tensor(
                [controller.speed if controller else 0.0 for controller in self.controllers],
                dtype=pose.dtype,
            ).to(pose.device)
        else:
            if self.accel_lag_s > 0.0:
                wanted = (length / dt - speed) / dt
                self.accel = self.accel + (wanted - self.accel) * (
                    1.0 - math.exp(-dt / self.accel_lag_s)
                )
                length = (speed + self.accel * dt).clamp(min=0.0) * dt
            new_speed = length / dt
        point = followed.gather(
            1, self._lookahead(followed, speed, dt)[:, None, None].expand(-1, 1, 4)
        )[:, 0, :2]
        reach = point.square().sum(-1)
        commanded = torch.where(
            reach.sqrt() > 0.5, 2.0 * point[:, 1] / reach.clamp_min(1e-12), self.kappa
        )
        if self.pipe.shape[1]:
            commanded, self.pipe = (
                self.pipe[:, 0],
                torch.cat((self.pipe[:, 1:], commanded[:, None]), 1),
            )
        if self.steer_lag_s > 0.0:
            commanded = self.kappa + (commanded - self.kappa) * (
                1.0 - math.exp(-dt / self.steer_lag_s)
            )
        self.kappa = commanded
        angle = commanded * length
        half = yaw_to_cos_sin(angle / 2)
        xy = rear[:, :2] + rotate(length[:, None] * half, rear[:, 2:4])
        heading = rotate(yaw_to_cos_sin(angle), rear[:, 2:4])
        next_pose = _base_link(torch.cat((xy, heading), -1), offset)
        self.rows.record(next_pose, active)
        self.fresh = torch.zeros_like(self.fresh)
        return Executed(next_pose, new_speed, None, None)

    def _lookahead(self, followed: torch.Tensor, speed: torch.Tensor, dt: float) -> torch.Tensor:
        """The index `(B,)` of the look-ahead point in the followed plans `(B, N, 4)` (rear-axle frame)."""
        count = followed.shape[1]
        if self.lookahead_s is not None:
            return torch.full(
                (len(followed),),
                min(max(round(self.lookahead_s / dt), 1), count) - 1,
                device=followed.device,
            )
        distance = (AUTOWARE_LOOKAHEAD_RATIO * speed).clamp(
            AUTOWARE_LOOKAHEAD_MIN_M, AUTOWARE_LOOKAHEAD_MAX_M
        )
        far = torch.linalg.vector_norm(followed[..., :2], dim=-1) >= distance[:, None]
        return torch.where(far.any(-1), far.float().argmax(-1), count - 1)

    def _autoware(self, followed: torch.Tensor, dt: float) -> torch.Tensor:
        """The distance `(B,)` each row's Autoware controller covers this tick along its plan `(B, N, 4)`."""
        plans = followed.detach().cpu().numpy()
        covered = [
            self.controllers[row].follow(plans[row], self.accel_lag_s)  # type: ignore[union-attr]
            for row in range(len(plans))
        ]
        return torch.tensor(covered, dtype=followed.dtype, device=followed.device)


class AutowareControlExecutor:
    """Autoware's trajectory follower (MPC lateral, PID longitudinal controller) driving the simple planning simulator's vehicle model, one of each per ego, through the `autoware_control` binding.

    Within each tick the vehicle model steps at its own period and the controllers at
    `ctrl_period`. A new plan reaches the controllers `planner_latency_s` after the frame it was
    planned from, with the speed, acceleration and front wheel angle columns of the published plan
    (`published_plans`). The controllers and the vehicle model run on the CPU, in Autoware's
    compiled code, on one thread per usable CPU.
    """

    concurrent: ClassVar[bool] = True

    def __init__(
        self,
        vehicle: torch.Tensor,
        params_dir: str,
        controller_files: Sequence[str],
        plant_files: Sequence[str],
        planner_latency_s: float,
        wheel_base_atol_m: float = 0.05,
    ) -> None:
        """Read the controllers' parameter files `controller_files` and the vehicle model's `plant_files`.

        The names are inside `params_dir`, which must also hold `vehicle_info.param.yaml`, the wheel
        base the routes must match within `wheel_base_atol_m`. `planner_latency_s` is the time from a
        plan's input frame to its arrival at the controller. The controllers step on one thread per
        usable CPU (the default of every `--workers`); `vehicle` `(B, 5)` holds the egos' `EgoShape`
        values.
        """
        params = Path(params_dir)
        ((_, node),) = yaml.safe_load((params / VEHICLE_INFO_FILE).read_text()).items()
        self.wheel_base = float(node["ros__parameters"]["wheel_base"])
        self.wheel_base_atol_m = wheel_base_atol_m
        self.params = params
        self._check_wheel_bases(vehicle[:, 3])
        self.latency_ns = s_to_ns(
            require_float(planner_latency_s, "planner_latency_s", minimum=0.0)
        )
        self.time_ns = 0
        binding = require_extra("autoware_control")
        _check_binding(binding)
        self.fleet = binding.Fleet(
            [str(params / name) for name in controller_files],
            [str(params / name) for name in plant_files],
            len(vehicle),
            usable_cpus(),
        )
        self.rows = _RowState()

    def _check_wheel_bases(self, wheel_bases: torch.Tensor) -> None:
        """Refuse routes whose wheel bases are not the vehicle model's."""
        wheel_bases = torch.as_tensor(wheel_bases, dtype=torch.float64).flatten()
        if (
            len(wheel_bases)
            and (wheel_bases - self.wheel_base).abs().max() > self.wheel_base_atol_m
        ):
            raise ValueError(
                f"the vehicle model of {self.params} has a wheel base of {self.wheel_base} m, but "
                f"the routes have {sorted(set(wheel_bases.tolist()))}"
            )

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        """Start the flagged rows over on new routes of vehicles `vehicle` `(R, 5)` with a new controller and vehicle on their next tick."""
        self._check_wheel_bases(vehicle[:, 3])
        self.rows.forget(rows)

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        """Return the new world plans `(R, N, 4)` unchanged."""
        return plan

    def execute(
        self,
        pose: torch.Tensor,
        speed: torch.Tensor,
        plan: torch.Tensor,
        motion: torch.Tensor,
        plan_step: torch.Tensor,
        history: torch.Tensor,
        history_speed: torch.Tensor,
        history_steering: torch.Tensor,
        active: torch.Tensor,
        dt: float,
    ) -> Executed:
        """Return each ego's pose `(B, 4)`, speed `(B,)`, steering tire angle `(B,)` and yaw rate `(B,)` one tick on, as its vehicle model reports them.

        Restarted rows get a new controller and vehicle at their pose, with the last speed and
        steering of `history_speed` `(B, H)` and `history_steering` `(B, H)` and the change of that
        speed over the last tick. A row whose plan is new this tick (`plan_step` 0) sends it with its
        `motion` to its controller, stamped now. Rows not `active` `(B,)` keep their pose and speed
        and their controllers stop.
        """
        pose, speed, plan, motion = (value.detach() for value in (pose, speed, plan, motion))
        flags = torch.stack(
            (self.rows.restarted(pose, active), (plan_step == 0) & active, active)
        ).cpu()
        restart, new, running = flags.numpy()
        if restart.any():
            rows = torch.from_numpy(restart.nonzero()[0])
            state = self._start_state(pose, history_speed, history_steering, dt)
            self.fleet.reset(
                rows.numpy(), state[rows.to(pose.device)].double().cpu().numpy(), self.time_ns
            )
        if new.any():
            rows = torch.from_numpy(new.nonzero()[0])
            on_device = rows.to(pose.device)
            trajectory = control_trajectory(plan[on_device], motion[on_device], dt)
            stamps = np.full(len(rows), self.time_ns, dtype=np.int64)
            self.fleet.receive(
                rows.numpy(), trajectory.double().cpu().numpy(), stamps, stamps + self.latency_ns
            )
        self.time_ns += s_to_ns(dt)
        rows = torch.from_numpy(running.nonzero()[0])
        state, _ = self.fleet.advance(rows.numpy(), self.time_ns)
        state = torch.as_tensor(np.asarray(state)).to(device=pose.device, dtype=pose.dtype)
        if tuple(state.shape) != (len(rows), BINDING_STATE_WIDTH):
            raise ValueError(
                f"the autoware_control binding returned a state of shape {tuple(state.shape)} for "
                f"{len(rows)} rows; its interface (docs/driver.md) is "
                f"({len(rows)}, {BINDING_STATE_WIDTH})"
            )
        on_device = rows.to(pose.device)
        driven = torch.cat((state[:, :2], yaw_to_cos_sin(state[:, 2])), dim=-1)
        next_pose = pose.index_put((on_device,), driven)
        next_speed = speed.index_put((on_device,), state[:, 3].to(speed.dtype))
        steering = torch.zeros_like(speed).index_put((on_device,), state[:, 4].to(speed.dtype))
        rate = torch.zeros_like(speed).index_put((on_device,), state[:, 6].to(speed.dtype))
        self.rows.record(next_pose, active)
        return Executed(next_pose, next_speed, steering, rate)

    @staticmethod
    def _start_state(
        pose: torch.Tensor, history_speed: torch.Tensor, history_steering: torch.Tensor, dt: float
    ) -> torch.Tensor:
        """The vehicle states `(B, 6)` `[x, y, yaw, speed, steering, acceleration]` the egos start from: their pose, their last speed and steering, and the change of their speed over the last tick."""
        acceleration = (history_speed[:, -1] - history_speed[:, -2]) / dt
        return torch.stack(
            (
                pose[:, 0],
                pose[:, 1],
                cos_sin_to_yaw(pose[:, 2:4]),
                history_speed[:, -1].to(pose.dtype),
                history_steering[:, -1].to(pose.dtype),
                acceleration.to(pose.dtype),
            ),
            dim=-1,
        )


def _check_binding(binding: Any) -> None:
    """Raise unless the binding reports `AUTOWARE_CONTROL_INTERFACE_VERSION`.

    The version is the contract, so a binding without `interface_version` or with another one fails
    here, not on a shape check later.
    """
    version = getattr(binding, "interface_version", None)
    if version != AUTOWARE_CONTROL_INTERFACE_VERSION:
        raise ValueError(
            f"the autoware_control binding has interface version {version}, this devkit needs "
            f"{AUTOWARE_CONTROL_INTERFACE_VERSION}; see docs/driver.md"
        )


def control_trajectory(plan: torch.Tensor, motion: torch.Tensor, dt: float) -> torch.Tensor:
    """The trajectories `(B, N, 7)` `[x, y, yaw, speed, acceleration, front wheel angle, time]` the controller receives for the world plans `(B, N, 4)` with their `motion` `(B, N, 3)` `[speed, acceleration, front wheel angle]`, times `dt` apart from `dt`."""
    time = dt * torch.arange(1, plan.shape[1] + 1, dtype=plan.dtype, device=plan.device)
    return torch.cat(
        (
            plan[..., :2],
            cos_sin_to_yaw(plan[..., 2:4])[..., None],
            motion.to(plan.dtype),
            time.expand(plan.shape[:2])[..., None],
        ),
        dim=-1,
    )


EXECUTORS = {
    "autoware_control": AutowareControlExecutor,
    "placed": PlacedTrackingExecutor,
    "pure_pursuit": PurePursuitExecutor,
}


#: The realized poses the simulator itself reads each tick: the current one and the one before.
SIMULATOR_HISTORY_FRAMES = 2


ExecutorFactory = Callable[[torch.Tensor], EgoExecutor]
"""Builds the ego executor of a batch from its rows' vehicles `(B, 5)` (`EgoShape` order)."""


@dataclass(frozen=True)
class ExecutorSpec:
    """An ego executor by its `EXECUTORS` name and parameters; calling it with the routes' vehicles `(B, 5)` (`EgoShape` order) builds one, handing them to an executor with a vehicle model."""

    name: str = "placed"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in EXECUTORS:
            raise ValueError(f"unknown executor {self.name!r}; expected one of {sorted(EXECUTORS)}")
        check_arguments(EXECUTORS[self.name], self._arguments(None), f"executor {self.name!r}")

    @property
    def history_frames(self) -> int:
        """The rows of realized ego history the simulator and this executor read: the previous pose, and the placed executor's `half_window` rows back."""
        back = 0
        if self.name == "placed":
            back = self.params.get("half_window", PlacedTrackingExecutor.half_window)
        return max(SIMULATOR_HISTORY_FRAMES, back)

    def __call__(self, vehicle: torch.Tensor) -> EgoExecutor:
        return EXECUTORS[self.name](**self._arguments(vehicle))

    def _arguments(self, vehicle: torch.Tensor | None) -> dict[str, Any]:
        """The executor's arguments: the parameters, and `vehicle` for one with a vehicle model."""
        takes = inspect.signature(EXECUTORS[self.name]).parameters
        return {**self.params, **({"vehicle": vehicle} if "vehicle" in takes else {})}


def executor_build(name: str) -> dict[str, str]:
    """The build of executor `name`'s native part: the pilot_auto_control commit of the `autoware_control` binding's controllers and the autoware_universe commit of its vehicle model, none for the others; a missing binding fails here."""
    if name != "autoware_control":
        return {}
    binding = require_extra("autoware_control")
    return {
        "pilot_auto_control": binding.pilot_auto_control_commit,
        "autoware_universe": binding.universe_commit,
    }
