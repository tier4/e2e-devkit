"""Batched ego executors that turn the active plan into the next ego state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pkgutil import resolve_name
from typing import Any, Callable, ClassVar, Mapping, NamedTuple, Protocol

import torch

from e2e_devkit.drivers.controllers.longitudinal import CONTROL_CYCLES, LongitudinalPID
from e2e_devkit.drivers.controllers.pure_pursuit import BatchedPurePursuit
from e2e_devkit.geometry.angles import turn, yaw_to_cos_sin
from e2e_devkit.geometry.transforms import rotate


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


class RowState:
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


class PurePursuitExecutor:
    """A pure-pursuit car on a kinematic bicycle, after the deployed stack's lateral control and, optionally, its longitudinal control.

    Each tick the ego covers a length along the plan and turns by the arc of the pure-pursuit
    curvature `2 y / (x^2 + y^2)` to a look-ahead point of the plan, in the frame of the rear axle
    (the plan and the pose are converted from base_link with the vehicle's `base_link_to_rear_axle`).
    A look-ahead point within 0.5 m keeps the curvature of the tick before. The look-ahead point is
    the plan pose `lookahead_s` ahead, or with `lookahead_s=None` the first pose Autoware's pure
    pursuit picks, at a distance of 2.4 x speed clamped to [4.35, 15] m. The commanded curvature
    reaches the wheel `steer_delay_s` late (dead time, in whole ticks) and then follows a
    first-order lag of `steer_lag_s`. A row starts with the curvature it was driving along, read
    from its last two poses.

    With `longitudinal="first_step"`, the ego covers the next scheduled step of the plan.
    With `longitudinal="pid"`, the controller reads speed `controller_speed_lag_s` late and
    the plant advances between feedback ticks. Both modes apply a first-order acceleration
    lag of `accel_lag_s` and use one tensor per quantity for the whole batch.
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
        if longitudinal not in ("first_step", "pid"):
            raise ValueError(f"longitudinal must be first_step or pid, got {longitudinal!r}")
        self.vehicle = vehicle.clone().to(dtype=torch.float64)
        self.controller = BatchedPurePursuit(lookahead_s)
        self.steer_lag_s, self.steer_delay_s = steer_lag_s, steer_delay_s
        self.accel_lag_s = accel_lag_s
        self.longitudinal = longitudinal
        self.pid: LongitudinalPID | None = None
        self.speed_trace: torch.Tensor | None = None
        self.controller_speed_lag_s = controller_speed_lag_s
        self.rows = RowState()
        self.kappa = torch.zeros(len(vehicle), dtype=torch.float64)
        self.accel = torch.zeros(len(vehicle), dtype=torch.float64)
        self.pipe = torch.zeros(
            len(vehicle), 0, dtype=torch.float64
        )  # the steering dead time, (B, ticks)
        self.fresh = torch.ones(len(vehicle), device=vehicle.device, dtype=torch.bool)

    def prepare(self, plan: torch.Tensor, dt: float) -> torch.Tensor:
        """Return the new world plans `(R, N, 4)` unchanged."""
        return plan

    def restart(self, rows: torch.Tensor, vehicle: torch.Tensor) -> None:
        """Start the flagged rows over on `vehicle` `(R, 5)`: no carried curvature, steering command, acceleration or controller."""
        flagged = rows.to(self.vehicle.device)
        self.vehicle[flagged] = vehicle.to(self.vehicle)
        self.fresh = self.fresh | flagged
        self.rows.forget(rows)

    def _start(
        self,
        fresh: torch.Tensor,
        pose: torch.Tensor,
        history: torch.Tensor,
        dt: float,
    ) -> None:
        """Give the `fresh` rows `(B,)` their state: the curvature of their last step (zero when they stood), no acceleration and a full steering delay queue."""
        kappa = self.kappa.to(pose)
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

    def _advance_pid(
        self, followed: torch.Tensor, speed: torch.Tensor, fresh: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply acceleration between PID ticks and feed back the interpolated speed measurement."""
        cycle = dt / CONTROL_CYCLES
        lag = max(0.0, self.controller_speed_lag_s) / cycle
        if self.pid is None or self.speed_trace is None:
            self.pid = LongitudinalPID(speed)
            trace = speed[:, None].expand(-1, math.ceil(lag) + 1)
        else:
            self.pid.restart(fresh, speed)
            trace = torch.where(fresh[:, None], speed[:, None], self.speed_trace)
        fraction = lag - math.floor(lag)
        response = 1.0 - math.exp(-cycle / self.accel_lag_s) if self.accel_lag_s > 0 else 1.0
        covered = torch.zeros_like(speed)
        for tick in range(CONTROL_CYCLES):
            measured = torch.lerp(trace[:, -1 - math.floor(lag)], trace[:, 0], fraction)
            if tick == 0:
                self.pid.set_plan(followed, measured, dt)
            command, hold = self.pid.control(measured, covered, cycle)
            self.accel = torch.where(hold, 0.0, self.accel + response * (command - self.accel))
            moved = torch.where(hold, 0.0, (speed + self.accel * cycle).clamp_min(0.0))
            covered = covered + torch.where(hold, 0.0, 0.5 * (speed + moved) * cycle)
            speed = moved
            trace = torch.cat((trace[:, 1:], speed[:, None]), 1)
        self.speed_trace = trace
        return covered, speed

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
        self.vehicle = self.vehicle.to(pose.device)
        offset = self.vehicle[:, 4].to(pose)
        fresh = self.fresh.to(pose.device) | self.rows.restarted(pose, active)
        rear = _rear_axle(pose, offset)
        self._start(fresh, rear, history, dt)
        plan = _rear_axle_plan(plan.to(pose.dtype), offset)
        commanded, length, followed = self.controller.track(
            rear, speed, plan, plan_step, self.kappa, dt
        )
        if self.longitudinal == "pid":
            length, new_speed = self._advance_pid(followed, speed, fresh, dt)
        else:
            if self.accel_lag_s > 0.0:
                wanted = (length / dt - speed) / dt
                self.accel = self.accel + (wanted - self.accel) * (
                    1.0 - math.exp(-dt / self.accel_lag_s)
                )
                length = (speed + self.accel * dt).clamp(min=0.0) * dt
            new_speed = length / dt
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
        self.fresh = torch.zeros_like(active)
        return Executed(next_pose, new_speed, None, None)


class ExternalExecutor(EgoExecutor, Protocol):
    """An executor supplied by the application with build metadata for the run scope."""

    def __init__(self, vehicle: torch.Tensor, **params: Any) -> None:
        """Initialize a batch from its vehicles and application parameters."""
        ...

    @staticmethod
    def build() -> dict[str, str]:
        """Check runtime dependencies and identify the build before reading any rows."""
        ...


#: The realized poses the simulator itself reads each tick: the current one and the one before.
SIMULATOR_HISTORY_FRAMES = 2


ExecutorFactory = Callable[[torch.Tensor], EgoExecutor]
"""Builds the ego executor of a batch from its rows' vehicles `(B, 5)` (`EgoShape` order)."""


@dataclass(frozen=True)
class ExecutorSpec:
    """A built-in executor or a trusted module:class implementing ExternalExecutor."""

    name: str = "placed"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in ("placed", "pure_pursuit") and ":" not in self.name:
            raise ValueError(
                f"unknown executor {self.name!r}; expected placed, pure_pursuit or module:class"
            )

    @property
    def history_frames(self) -> int:
        """External executors receive the simulator's two frames of realized history."""
        back = 0
        if self.name == "placed":
            back = self.params.get("half_window", PlacedTrackingExecutor.half_window)
        return max(SIMULATOR_HISTORY_FRAMES, back)

    def build(self) -> dict[str, str]:
        """Record a plugin's build at job setup, before rollout starts."""
        if ":" in self.name:
            return self._external().build()
        return {}

    def _external(self) -> type[ExternalExecutor]:
        """Resolve the same application class for preflight and batch construction."""
        cls = resolve_name(self.name)
        if (
            not isinstance(cls, type)
            or not isinstance(getattr(cls, "concurrent", None), bool)
            or not all(
                callable(getattr(cls, key, None))
                for key in ("build", "prepare", "execute", "restart")
            )
        ):
            raise TypeError(f"{self.name} must implement ExternalExecutor")
        return cls

    def __call__(self, vehicle: torch.Tensor) -> EgoExecutor:
        """Create a new executor for this batch of vehicles."""
        if self.name == "placed":
            return PlacedTrackingExecutor(**self.params)
        if self.name == "pure_pursuit":
            return PurePursuitExecutor(vehicle, **self.params)
        return self._external()(vehicle=vehicle, **self.params)
