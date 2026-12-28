"""Batched closed-loop replay of prepared model tensors: the ego is simulated, the recorded scene is replayed around it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from e2e_devkit.common.timestamps import NOMINAL_INTERVAL_S
from e2e_devkit.common.validation import require_float, require_int
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_frames
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world, unit_poses
from e2e_devkit.sim.batched.executors import EgoExecutor, Executed
from e2e_devkit.sim.batched.frames import (
    FrameSelectorConfig,
    PoseKeyedFrameSelector,
    TimeKeyedFrameSelector,
)
from e2e_devkit.sim.batched.metrics import ObservedTick, TickObserver
from e2e_devkit.sim.batched.plans import PLAN_WIDTH
from e2e_devkit.sim.batched.poses import (
    EGO_SPEED_INDEX,
    EGO_STEERING_INDEX,
    EGO_YAW_RATE_INDEX,
    recorded_ground_match,
    recorded_path_deviation,
)
from e2e_devkit.sim.batched.storage import FrameSource
from e2e_devkit.sim.kinematics import steering_angle, yaw_rate

RUNNING, MAX_STEPS, GOAL, DIVERGED, ENDED = range(5)
TERMINATIONS = ("running", "max_steps", "goal", "diverged", "ended")
MAX_STEPS_PER_FRAME = 3
"""The default of `SimulatorConfig.max_steps_per_frame`."""
UNRECORDED_POSE = (1e9, 1e9, 1.0, 0.0)
"""The pose `[x, y, cos, sin]`, far away and facing +x, that an episode's route poses hold past its recorded frames."""
GROUND_REACH_MPS = 100.0
"""How fast an ego's ground match may move along its recorded route (arc length per second).

Times the tick length, it is how far the match may move in one tick. It is a ceiling above any road
speed, not a tuned value: it only has to be less than the arc length between two passes of one place.
"""
EPISODE_STATE: tuple[tuple[str, int | float | bool, torch.dtype | None], ...] = (
    ("ticks", 0, torch.long),
    ("termination", RUNNING, torch.long),
    ("diverging", 0, torch.long),
    ("deviation_ticks", 0, torch.long),
    ("deviation_measured", 0, torch.long),
    ("normal_steps", 0, torch.long),
    ("repeat_steps", 0, torch.long),
    ("expands", 0, torch.long),
    ("stuck", 0, torch.long),
    ("teleports", 0, torch.long),
    ("declined", False, torch.bool),
    ("time_s", 0.0, None),
    ("deviation_sum", 0.0, None),
)
"""Each row's per-episode counters and flags with the value an episode starts from and their dtype (None: the poses' float dtype); `reset` creates them."""


@dataclass(frozen=True)
class Episode:
    """Recorded frames of `B` episodes.

    - `frames`: the frame source serving each frame in that frame's recorded ego frame.
    - `route_poses` `(B, F, 4)` `[x, y, cos, sin]`, `route_speeds` `(B, F)` and `route_turns`
      `(B, F)`: the recorded ego pose, speed and turn indicator of every frame (`UNRECORDED_POSE`
      and zeros past an episode's frames).
    - `frame_counts` and `max_steps` `(B,)`: each episode's recorded frame count and step limit.
    - `frame_times_s` `(B, F)`: the recorded frame times in seconds since each episode's first frame.
    - `vehicle` `(B, 5)` `[base_link_to_front, length, width, wheel_base, base_link_to_rear_axle]`.

    An episode's goal is its last recorded frame.
    """

    frames: FrameSource
    route_poses: torch.Tensor
    route_speeds: torch.Tensor
    route_turns: torch.Tensor
    frame_counts: torch.Tensor
    max_steps: torch.Tensor
    frame_times_s: torch.Tensor
    vehicle: torch.Tensor

    @property
    def goal_index(self) -> torch.Tensor:
        """The goal frame `(B,)` of each episode: its last recorded frame."""
        return self.frame_counts - 1


def build_episodes(
    poses: Sequence[torch.Tensor | np.ndarray],
    speeds: Sequence[torch.Tensor | np.ndarray],
    turns: Sequence[torch.Tensor | np.ndarray],
    times_s: Sequence[torch.Tensor | np.ndarray],
    vehicle: torch.Tensor,
    config: SimulatorConfig,
    device: torch.device,
    frames: FrameSource,
) -> Episode:
    """Return the episodes of the recorded `poses` `(F_i, 4)`, `speeds`, turn indicator codes `turns` and frame times `times_s`, padded to the longest and on `device`.

    `speeds`, `turns` and `times_s` (seconds from each episode's first frame) are each `(F_i,)`;
    `vehicle` is `(B, 5)`. An episode may run `config.max_steps_per_frame` ticks per recorded frame,
    or per frame tick of the recorded span under `config.frames_on_clock`, which serves each frame at
    its recorded time, so a gap in the recording needs ticks for its duration.
    """
    lengths = [len(pose) for pose in poses]
    longest = max(lengths)
    count = len(lengths)
    padded_poses = torch.tensor(UNRECORDED_POSE, dtype=torch.float64).repeat(count, longest, 1)
    padded_speeds = torch.zeros(count, longest, dtype=torch.float64)
    padded_turns = torch.zeros(count, longest, dtype=torch.long)
    padded_times = torch.zeros(count, longest, dtype=torch.float64)
    for row, size in enumerate(lengths):
        padded_poses[row, :size] = torch.as_tensor(poses[row])
        padded_speeds[row, :size] = torch.as_tensor(speeds[row])
        padded_turns[row, :size] = torch.as_tensor(turns[row])
        padded_times[row, :size] = torch.as_tensor(times_s[row])
    counts = torch.as_tensor(lengths, device=device)
    if config.frames_on_clock:
        last_s = padded_times[torch.arange(count), torch.as_tensor(lengths) - 1]
        frame_ticks = (last_s / config.dt).round().long().to(device) + config.ticks_per_frame
    else:
        frame_ticks = config.ticks_per_frame * counts
    return Episode(
        frames,
        padded_poses.to(device),
        padded_speeds.to(device),
        padded_turns.to(device),
        counts,
        config.max_steps_per_frame * frame_ticks,
        padded_times.to(device),
        vehicle.to(device),
    )


EGO_HISTORY_RECORD = {
    "ego_history": "history",
    "ego_history_speed": "history_speed",
    "ego_history_yaw_rate": "history_yaw_rate",
    "ego_history_steering": "history_steering",
    "ego_history_turns": "turns",
    "ego_history_ground": "history_ground",
    "ego_history_rows": "known_history_rows",
}
"""The per-tick records `(B, K, H, ...)` of the ego history a driver is shown, oldest row first, and the simulator field each is.

They are the world poses `[x, y, cos, sin]`, speeds, yaw rates, tire steering angles, turn
indicators and ground matches (in recorded frames), and `(B, K)` how many of its newest rows the
driver knows (`known_history_rows`).
"""


@dataclass(frozen=True)
class SimulatorConfig:
    """Tick length, plan length, re-plan period, frame choice and the end-of-episode rules (a `None` rule is off)."""

    dt: float = NOMINAL_INTERVAL_S
    replan_steps: int = 1
    frames_on_clock: bool = False
    """Replay every recorded frame on the simulation clock whatever the ego's pose (as the perception replayer does) instead of choosing it by the ego's pose (as the perception reproducer does)."""
    max_steps_per_frame: int = MAX_STEPS_PER_FRAME
    """Ticks an episode may run per recorded frame (per tick-length of its recording) before it ends as out of steps."""
    goal_reach_m: float = 5.0
    goal_on_arrival: bool = False
    """With frames on the clock, end a route at its goal as soon as the ego arrives there, its ground match within `goal_reach_m` of the recorded route's end, instead of once the goal frame is served (the scene then plays to its end); for whole routes, whose recording often waits at the destination."""
    diverge_m: float | None = None
    diverge_after: int = 30
    deviation_window: int = 150
    standstill_mps: float = STANDSTILL_MPS
    unstick_after: int = 0
    unstick_radius_mult: float = 3.0
    unstick_teleport_after: int = 50
    unstick_advance_m: float = 1.5
    frames: FrameSelectorConfig = field(default_factory=FrameSelectorConfig)
    record_ego_history: bool = False
    """Record every tick's ego history as the driver is shown it (`EGO_HISTORY_RECORD`), for the label repair of closed-loop mining."""

    def __post_init__(self) -> None:
        """Reject a tick that is not a positive finite time, a re-plan period or step limit below one, and frames on the clock with an unstick."""
        require_float(self.dt, "dt", minimum=0.0, inclusive=False)
        if self.frames_on_clock and self.unstick_after > 0:
            raise ValueError("frames on the clock take no unstick")
        if self.goal_on_arrival and not self.frames_on_clock:
            raise ValueError(
                "goal_on_arrival needs frames on the clock; pose-keyed frames end on arrival"
            )
        require_int(self.replan_steps, "replan_steps", minimum=1)
        require_int(self.max_steps_per_frame, "max_steps_per_frame", minimum=1)

    @property
    def ticks_per_frame(self) -> int:
        """Ticks per recorded frame: one unless the recording is sparser than the tick."""
        return max(round(self.frames.frame_interval_s / self.dt), 1)


CLOSED_LOOP = SimulatorConfig(
    diverge_m=50.0,
    unstick_after=50,
    frames=FrameSelectorConfig(search_radius_m=1.5, heading_gate_rad=math.pi / 2),
)
"""The closed-loop evaluation's simulator: frames chosen by the ego's pose, a plan every tick, an ego that strays 50 m from its recording ends, an ego held still for 50 ticks is unstuck."""
PERCEPTION = {
    "reproducer": CLOSED_LOOP,
    "replayer": replace(CLOSED_LOOP, frames_on_clock=True, unstick_after=0),
}
"""The simulator of each perception mode: the reproducer serves the recording by the ego's pose, as Autoware's perception reproducer does; the replayer plays it on the simulation clock, so the ego is never unstuck."""
PERCEPTION_MODES = tuple(PERCEPTION)
"""How a route replays its recording: frames chosen by the ego's pose (Autoware's perception reproducer, the default, the first mode) or played on the simulation clock (its perception replayer)."""


@dataclass(frozen=True)
class SimulatorStep:
    """One tick: the model inputs `scene` centred on each ego, which the caller reads but must not modify in place, the rows that need a new plan, and the rows still running."""

    scene: dict[str, torch.Tensor]
    replan: torch.Tensor
    active: torch.Tensor


class BatchedReplaySimulator:
    """Closed-loop replay of `B` episodes at once: frame selection, agent replay, re-centring, ego history, execution, events and termination, all as `(B, ...)` tensors."""

    replan_rows: torch.Tensor
    ticks: torch.Tensor
    termination: torch.Tensor
    diverging: torch.Tensor
    deviation_ticks: torch.Tensor
    deviation_measured: torch.Tensor
    normal_steps: torch.Tensor
    repeat_steps: torch.Tensor
    expands: torch.Tensor
    stuck: torch.Tensor
    teleports: torch.Tensor
    declined: torch.Tensor
    time_s: torch.Tensor
    deviation_sum: torch.Tensor

    def __init__(
        self,
        episodes: Episode,
        executor: EgoExecutor,
        config: SimulatorConfig,
        observers: Sequence[TickObserver] = (),
        start_lateral_m: torch.Tensor | None = None,
        *,
        first_recorded_rows: torch.Tensor | None = None,
    ) -> None:
        """Bind the episodes, the ego executor, the configuration and the observers that measure every tick.

        A `concurrent` executor advances each tick on its own thread while the observers measure it.
        `reset` starts the episodes, each ego `start_lateral_m` `(B,)` metres to the left of its first
        recorded pose, its history moved with it (none by default).
        """
        self.start_lateral_m = start_lateral_m
        self.first_recorded_rows = first_recorded_rows
        self.ego_history_rows: torch.Tensor | None = None
        self.episodes = episodes
        self.executor = executor
        # a thread only for an executor that runs without the GIL; `results` shuts it down
        self.executing = (
            ThreadPoolExecutor(1, thread_name_prefix="ego_executor")
            if executor.concurrent
            else None
        )
        self.config = config
        self.observers = tuple(observers)
        self.scene: dict[str, torch.Tensor] = {}

    @property
    def known_history_rows(self) -> torch.Tensor:
        """How many of its newest ego history rows `(B,)` each driver knows.

        Every row, unless its episode starts within its history (`first_recorded_rows`), where the
        older rows are masked from it.
        """
        if self.ego_history_rows is None:
            return torch.full_like(self.ticks, self.history.shape[1])
        return self.ego_history_rows

    def reset(self) -> SimulatorStep:
        """Place every ego on its first recorded frame and return the first tick's model inputs.

        A simulator and its observers run once, so a second reset raises.
        """
        if hasattr(self, "rows"):
            raise RuntimeError(
                "this simulator already ran; build a new one, with new observers, for another rollout"
            )
        return self._reset()

    def step(
        self,
        plans: torch.Tensor | None,
        turns: torch.Tensor | None,
        adopt: torch.Tensor | None = None,
    ) -> SimulatorStep:
        """Adopt the new local plans, record the tick, advance every running row by one tick, and return the next tick.

        `plans` `(R, P, PLAN_WIDTH)` (`published_plans`) are for the `R` rows that asked for one, on
        the tick grid; every plan of a rollout is as long as the first. `turns` `(R,)` sets their
        commanded turn indicators (the report codes of the turn-indicator logit classes, -1 keeps a
        row's current one). Rows cleared in `adopt` `(R,)` keep executing the plan they have and ask
        again next tick, while their turn indicators still follow `turns`, as in the reproducer,
        where the node publishes the indicator even when the optimizer rejects the plan.
        """
        return self._step(plans, turns, adopt)

    def _reset(self) -> SimulatorStep:
        """Initialise the per-episode state and observe the first tick."""
        episodes, frames = self.episodes, self.episodes.frames
        size = episodes.route_speeds.shape[0]
        device = episodes.route_speeds.device
        self.rows = torch.arange(size, device=device)
        self.selector: PoseKeyedFrameSelector | TimeKeyedFrameSelector
        if self.config.frames_on_clock:
            self.selector = TimeKeyedFrameSelector(
                episodes.frame_times_s, episodes.frame_counts, self.config.dt
            )
        else:
            self.selector = PoseKeyedFrameSelector(
                episodes.route_poses,
                episodes.route_speeds,
                episodes.frame_counts,
                self.config.frames,
            )
        dtype = episodes.route_poses.dtype
        first = torch.zeros_like(self.rows)
        frames.check(self.rows, first)
        history_steps, turn_steps = frames.seed(self.rows, first)
        steps = history_steps.shape[1]
        self.pose = torch.zeros(size, 4, dtype=dtype, device=device)
        self.speed = torch.zeros(size, dtype=dtype, device=device)
        self.history = torch.zeros(size, steps, 4, dtype=dtype, device=device)
        self.history_speed = torch.zeros(size, steps, dtype=dtype, device=device)
        self.history_yaw_rate = torch.zeros(size, steps, dtype=dtype, device=device)
        self.history_steering = torch.zeros(size, steps, dtype=dtype, device=device)
        self.wheel_base = torch.zeros(size, dtype=dtype, device=device)
        self.turns = turn_steps.clone()
        self.turn = self.turns[:, -1].clone()
        self.plan: torch.Tensor | None = None
        self.motion: torch.Tensor | None = None
        self.has_plan = torch.zeros(size, dtype=torch.bool, device=device)
        self.plan_step = torch.zeros(size, dtype=torch.long, device=device)
        self.arc = arc_lengths(episodes.route_poses[..., :2])
        self.ground_frame = torch.zeros_like(self.rows)
        self.ground_along = torch.zeros(size, dtype=dtype, device=device)
        self.history_ground = torch.zeros(size, steps, dtype=dtype, device=device)
        self._seed(
            torch.ones(size, dtype=torch.bool, device=device),
            torch.zeros(size, dtype=torch.long, device=device),
            self.start_lateral_m,
        )
        for name, value, kind in EPISODE_STATE:
            setattr(self, name, torch.full((size,), value, dtype=kind or dtype, device=device))
        self.record: dict[str, list[torch.Tensor]] = {}
        self._match_ground(self.termination == RUNNING)
        self._terminate()
        return self._observe()

    def _step(
        self,
        plans: torch.Tensor | None,
        turns: torch.Tensor | None,
        adopt: torch.Tensor | None,
    ) -> SimulatorStep:
        """Adopt the new plans, record the tick, advance and observe the next tick."""
        predicted = self._take_plans(plans, turns, adopt)
        active = self.termination == RUNNING
        # no row has asked for a plan yet: every episode ended at its start
        if self.plan is None:
            self._record(active, predicted)
            executed = Executed(self.pose, self.speed, None, None)
        else:
            state = (
                self.pose,
                self.speed,
                self.plan,
                self.motion,
                self.plan_step,
                self.history,
                self.history_speed,
                self.history_steering,
                active,
                self.config.dt,
            )
            executed = self._execute(state, predicted)
        pose, speed, reported_steering, reported_rate = executed
        self._apply_executed(active, pose, speed, reported_steering, reported_rate)
        self.plan_step = self.plan_step + active.long()
        if self.ego_history_rows is not None:
            self.ego_history_rows = (self.ego_history_rows + active.long()).clamp_max(
                self.history.shape[1]
            )
        self.ticks = self.ticks + active.long()
        self.time_s = self.time_s + active.to(self.time_s.dtype) * self.config.dt
        teleport = torch.zeros_like(active)
        if self.config.unstick_after > 0:
            teleport = self._unstick(active)
        self.record.setdefault("teleported", []).append(teleport)
        self._match_ground(self.termination == RUNNING)
        self._terminate()
        return self._observe()

    def _take_plans(
        self,
        plans: torch.Tensor | None,
        turns: torch.Tensor | None,
        adopt: torch.Tensor | None,
    ) -> torch.Tensor:
        """Adopt the new plans and turn signals of the rows asking for them; return which rows predicted a turn."""
        rows = self.rows[self.replan_rows]
        if len(rows) and (
            plans is None or (len(plans), *plans.shape[2:]) != (len(rows), PLAN_WIDTH)
        ):
            raise ValueError(
                f"{len(rows)} rows asked for a plan of {PLAN_WIDTH} columns; got "
                f"{None if plans is None else tuple(plans.shape)}"
            )
        predicted = torch.zeros_like(self.has_plan)
        if plans is not None and len(rows):
            self._adopt(
                rows, plans, torch.ones_like(rows, dtype=torch.bool) if adopt is None else adopt
            )
            if turns is not None:
                known = turns >= 0
                self.turn[rows[known]] = turns[known].to(self.turn.dtype)
                predicted[rows[known]] = True
        return predicted

    def _apply_executed(
        self,
        active: torch.Tensor,
        pose: torch.Tensor,
        speed: torch.Tensor,
        reported_steering: torch.Tensor | None,
        reported_rate: torch.Tensor | None,
    ) -> None:
        """Roll the histories, pose and speed of the `active` episodes onto the executed tick."""
        rate = (
            yaw_rate(self.pose[:, 2:4], pose[:, 2:4], self.config.dt)
            if reported_rate is None
            else reported_rate
        )
        self.history = torch.where(
            active[:, None, None], torch.cat((self.history[:, 1:], pose[:, None]), 1), self.history
        )
        self.history_speed = torch.where(
            active[:, None],
            torch.cat((self.history_speed[:, 1:], speed[:, None].to(self.history_speed.dtype)), 1),
            self.history_speed,
        )
        self.history_yaw_rate = torch.where(
            active[:, None],
            torch.cat(
                (self.history_yaw_rate[:, 1:], rate[:, None].to(self.history_yaw_rate.dtype)), 1
            ),
            self.history_yaw_rate,
        )
        steering = (
            steering_angle(
                speed[:, None].to(self.history_steering.dtype),
                rate[:, None].to(self.history_steering.dtype),
                self.wheel_base,
                self.history_steering[:, -1],
            )
            if reported_steering is None
            else reported_steering[:, None].to(self.history_steering.dtype)
        )
        self.history_steering = torch.where(
            active[:, None],
            torch.cat((self.history_steering[:, 1:], steering), 1),
            self.history_steering,
        )
        self.turns = torch.where(
            active[:, None], torch.cat((self.turns[:, 1:], self.turn[:, None]), 1), self.turns
        )
        # The new row starts at the previous row's ground; `_match_ground` moves it under the new pose.
        self.history_ground = torch.where(
            active[:, None],
            torch.cat((self.history_ground[:, 1:], self.history_ground[:, -1:]), 1),
            self.history_ground,
        )
        self.pose = torch.where(active[:, None], pose, self.pose)
        self.speed = torch.where(active, speed, self.speed)

    def _execute(self, state: tuple, predicted: torch.Tensor) -> Executed:
        """Record the tick and run the executor on `state`.

        A concurrent executor runs on its own thread while the tick is recorded; its native step has
        finished before an exception of the recording leaves.
        """
        active = state[-2]
        if self.executing is None:
            self._record(active, predicted)
            return self.executor.execute(*state)
        future = self.executing.submit(self.executor.execute, *state)
        try:
            self._record(active, predicted)
        finally:
            executed = future.result()
        return executed

    def _adopt(self, rows: torch.Tensor, plans: torch.Tensor, adopt: torch.Tensor) -> None:
        """Put the plans of the `rows` flagged in `adopt` in place.

        The rows that declined ask again until they adopt one; a row may decline only while it has a
        plan to keep.
        """
        if not bool(self.has_plan[rows[~adopt]].all()):
            raise ValueError("a row without a plan must adopt the one it asked for")
        self.declined[rows] = ~adopt
        taking = rows[adopt]
        local = unit_poses(plans[adopt][..., :4].to(self.pose.dtype))
        world = self.executor.prepare(
            pose_to_world(local, self.pose[taking][:, None]), self.config.dt
        )
        if self.plan is None or self.motion is None:
            self.plan = torch.zeros(
                len(self.rows), world.shape[1], 4, dtype=self.pose.dtype, device=self.pose.device
            )
            self.motion = torch.zeros(
                len(self.rows),
                world.shape[1],
                PLAN_WIDTH - 4,
                dtype=self.pose.dtype,
                device=self.pose.device,
            )
        elif world.shape[1] != self.plan.shape[1]:
            raise ValueError(
                f"plans of {world.shape[1]} steps after plans of {self.plan.shape[1]}: every plan "
                "of a rollout is as long as the first"
            )
        self.plan = self.plan.index_put((taking,), world)
        self.motion = self.motion.index_put((taking,), plans[adopt][..., 4:].to(self.motion.dtype))
        self.has_plan[taking] = True
        self.plan_step[taking] = 0

    def lag_m(self) -> torch.Tensor:
        """How far `(B,)` each ego's ground match lies behind the frame it is served, in arc length along its recorded route."""
        arc = self._route_arc(
            torch.stack(
                (self.index.to(self.arc.dtype), self.ground_frame + self.ground_along), dim=1
            )
        )
        return arc[:, 0] - arc[:, 1]

    def _route_arc(self, places: torch.Tensor) -> torch.Tensor:
        """The arc length `(B, H)` along each recorded route at places `(B, H)` in frames."""
        arc = interpolate_at_frames(self.arc[..., None], places, self.episodes.frame_counts)
        return arc[..., 0]

    def end(self, rows: torch.Tensor) -> SimulatorStep:
        """End the running rows flagged in `rows` `(B,)` before the next tick, for a caller that has measured all it needs of them, and return the current tick without them."""
        self.termination = torch.where(
            rows & (self.termination == RUNNING), ENDED, self.termination
        )
        active = self.termination == RUNNING
        self.replan_rows = self.replan_rows & active
        return SimulatorStep(scene=self.scene, replan=self.replan_rows, active=active)

    def results(self) -> dict[str, torch.Tensor]:
        """Return the recorded per-tick state and the observers' measurements `(B, K, ...)` and the `finals` of every row."""
        if self.executing is not None:
            self.executing.shutdown()
        if not self.record.get("pose"):
            raise ValueError("no tick was simulated: every episode ended when it was reset")
        out = {key: torch.stack(values, dim=1) for key, values in self.record.items()}
        for observer in self.observers:
            out.update(observer.results())
        out.update(self.finals(self.rows))
        return out

    def finals(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the final state of each row of `rows` `(R,)`.

        That is the termination code, tick, teleport, expand, new-frame and repeated-frame counts,
        the furthest served frame, the final pose and speed, the summed recorded-path deviation over
        its measured ticks, its running and measured tick counts, its last measured deviation
        (infinite when no recorded segment measured it), its recorded frame count, step limit and
        frame interval, its recorded speeds `(R, F)`, turn indicators `(R, F)` and poses `(R, F, 4)`
        `[x, y, cos, sin]`, and its vehicle `(R, 5)`.
        """
        return {
            "termination": self.termination[rows],
            "ticks": self.ticks[rows],
            "teleports": self.teleports[rows],
            "expands": self.expands[rows],
            "normal_steps": self.normal_steps[rows],
            "repeat_steps": self.repeat_steps[rows],
            "reached": self.selector.reached[rows],
            "final_pose": self.pose[rows],
            "final_speed": self.speed[rows],
            "deviation_sum": self.deviation_sum[rows],
            "deviation_ticks": self.deviation_ticks[rows],
            "deviation_measured": self.deviation_measured[rows],
            "final_deviation": self.deviation[rows],
            "frame_counts": self.episodes.frame_counts[rows],
            "max_steps": self.episodes.max_steps[rows],
            "frame_interval_s": torch.full_like(
                self.speed[rows], self.config.dt * self.config.ticks_per_frame
            ),
            "route_speeds": self.episodes.route_speeds[rows],
            "route_turns": self.episodes.route_turns[rows],
            "route_poses": self.episodes.route_poses[rows],
            "vehicle": self.episodes.vehicle[rows],
        }

    def _seed(
        self, rows: torch.Tensor, index: torch.Tensor, lateral_m: torch.Tensor | None = None
    ) -> None:
        """Place the egos flagged in `rows` `(B,)` on recorded frame `index` `(B,)`, and drop their plans.

        Each ego takes that frame's recorded history, speed, steering, turn indicators and wheel
        base, and its ground match starts there, each history row on the recorded frame it is
        (`history_ground`, frames before the episode's first negative). With `lateral_m` `(B,)` each
        is that far to the left of the frame's pose, its history moved with it.
        """
        past, turns = self.episodes.frames.seed(self.rows, index)
        if self.first_recorded_rows is not None:
            known = (self.first_recorded_rows + index + 1).clamp_max(past.shape[1])
            self.ego_history_rows = (
                known
                if self.ego_history_rows is None
                else torch.where(rows, known, self.ego_history_rows)
            )
        past = past.to(self.pose.dtype)
        pose = self.episodes.route_poses[self.rows, index]
        history = pose_to_world(unit_poses(past[..., :4]), pose[:, None])
        if lateral_m is not None:
            left = torch.stack((-pose[:, 3], pose[:, 2]), -1) * lateral_m.to(pose)[:, None]
            pose = torch.cat((pose[:, :2] + left, pose[:, 2:]), -1)
            history = torch.cat((history[..., :2] + left[:, None], history[..., 2:]), -1)
        flag = rows[:, None]
        self.pose = torch.where(flag, pose, self.pose)
        self.speed = torch.where(rows, past[:, -1, EGO_SPEED_INDEX], self.speed)
        self.history = torch.where(flag[..., None], history, self.history)
        self.history_speed = torch.where(flag, past[..., EGO_SPEED_INDEX], self.history_speed)
        self.history_steering = torch.where(
            flag, past[..., EGO_STEERING_INDEX], self.history_steering
        )
        self.history_yaw_rate = torch.where(
            flag, past[..., EGO_YAW_RATE_INDEX], self.history_yaw_rate
        )
        wheel_base = self.episodes.vehicle[:, 3].to(self.wheel_base.dtype)
        self.wheel_base = torch.where(rows, wheel_base, self.wheel_base)
        turns = turns.to(self.turns.dtype)
        self.turns = torch.where(flag, turns, self.turns)
        self.turn = torch.where(rows, turns[:, -1], self.turn)
        self.ground_frame = torch.where(rows, index, self.ground_frame)
        self.ground_along = torch.where(rows, 0.0, self.ground_along)
        steps = self.history_ground.shape[1]
        recorded = index[:, None] + torch.arange(1 - steps, 1, device=index.device)
        self.history_ground = torch.where(
            flag, recorded.to(self.history_ground.dtype), self.history_ground
        )
        self.has_plan = self.has_plan & ~rows
        self.plan_step = torch.where(rows, 0, self.plan_step)

    def _unstick(self, active: torch.Tensor) -> torch.Tensor:
        """Count the ticks each ego stands still while its frame is re-served, and return the rows `(B,)` that teleported.

        The frame search widens when the count reaches `unstick_after`. The ego is placed on the
        recorded path `unstick_advance_m` ahead when it reaches the teleport point.
        """
        config = self.config
        selector = self.selector
        if not isinstance(selector, PoseKeyedFrameSelector):
            raise TypeError("only an ego served frames by its pose is unstuck")
        moving = self.speed > config.standstill_mps
        held = active & ~moving & selector.repeated
        self.stuck = torch.where(held, self.stuck + 1, torch.where(active, 0, self.stuck))
        selector.scale_radius(active & moving, 1.0)
        widening = config.unstick_radius_mult > 1.0
        if widening:
            widen = active & (self.stuck == config.unstick_after)
            selector.scale_radius(widen, config.unstick_radius_mult)
            self.expands = self.expands + widen.long()
        teleport = active & (
            self.stuck >= config.unstick_after + (config.unstick_teleport_after if widening else 0)
        )
        if not bool(teleport.any()):
            return teleport
        start = selector.reached
        index = selector.index
        ahead = (
            (index > start[:, None])
            & selector.recorded
            & (self.arc - self.arc.gather(1, start[:, None]) >= config.unstick_advance_m)
        )
        target = torch.minimum(
            torch.where(ahead, index, index.shape[-1]).amin(-1), self.episodes.goal_index
        )
        target = torch.maximum(target, torch.minimum(start + 1, self.episodes.goal_index))
        target = torch.where(teleport, torch.maximum(target, start), self.index)
        self._seed(teleport, target)
        selector.restart(teleport, target)
        self.stuck = torch.where(teleport, 0, self.stuck)
        self.teleports = self.teleports + teleport.long()
        return teleport

    def _terminate(self) -> None:
        """End running rows on the step limit and the goal.

        With frames on the clock, a row reaches its goal once the goal frame is served or, with
        `goal_on_arrival`, once the ego's ground match is within reach of its recorded route's end.
        A row that reaches its goal on its last allowed tick ends on the goal. Divergence is judged in
        `_measure_deviation`.
        """
        config = self.config
        running = self.termination == RUNNING
        goal = self.episodes.route_poses[self.rows, self.episodes.goal_index, :2]
        distance = torch.linalg.vector_norm(goal - self.pose[:, :2], dim=-1)
        code = torch.full_like(self.termination, RUNNING)
        reached_goal = distance < config.goal_reach_m
        if config.frames_on_clock:
            served = self.selector.reached >= self.episodes.goal_index
            if config.goal_on_arrival:
                arc = self._route_arc(
                    torch.stack(
                        (
                            self.ground_frame + self.ground_along,
                            self.episodes.goal_index.to(self.arc.dtype),
                        ),
                        dim=1,
                    )
                )
                served = served | (arc[:, 1] - arc[:, 0] < config.goal_reach_m)
            reached_goal = reached_goal & served
        code = torch.where(self.ticks >= self.episodes.max_steps, MAX_STEPS, code)
        code = torch.where(reached_goal, GOAL, code)
        self.termination = torch.where(running, code, self.termination)

    def _observe(self) -> SimulatorStep:
        """Select each running row's frame, measure its deviation from the recorded path, replay its agents, centre it on the ego, insert the ego history, and flag the rows that need a plan."""
        config = self.config
        active = self.termination == RUNNING
        # Frames on the clock read the time from the tick count, as the time accumulated in the
        # pose precision drifts and would serve a frame a tick late.
        time_s = self.ticks.double() * config.dt if config.frames_on_clock else self.time_s
        index = self.selector.step(self.pose.detach(), self.speed.detach(), time_s, active)
        self.index = index
        self.repeat_steps = self.repeat_steps + (active & self.selector.repeated).long()
        self.normal_steps = self.normal_steps + (active & ~self.selector.repeated).long()
        self._measure_deviation(active)
        active = self.termination == RUNNING
        scene = self.episodes.frames.gather(self.rows, index)
        relative = pose_to_local(self.pose, self.episodes.route_poses[self.rows, index])
        ego_history = torch.cat(
            (
                pose_to_local(self.history, self.pose[:, None]),
                self.history_speed[..., None],
                self.history_steering[..., None],
                self.history_yaw_rate[..., None],
            ),
            dim=-1,
        )
        self.recorded_turn = self.episodes.frames.serve(
            scene, relative, ego_history, self.turns
        ).to(self.turn.dtype)
        replan = active & (~self.has_plan | self.declined | (self.plan_step >= config.replan_steps))
        self.replan_rows = replan
        self.scene = scene
        return SimulatorStep(scene=scene, replan=replan, active=active)

    def _measure_deviation(self, active: torch.Tensor) -> None:
        """Measure each running ego's distance to its recorded path around the served frame (over the whole recording with frames on the clock).

        The distance is added to the episode's sum where the recording is still served (before its
        last frame) and a recorded segment measured it. Rows that stayed farther than `diverge_m`
        for `diverge_after` ticks end as diverged.
        """
        config = self.config
        episodes = self.episodes
        # A frame served on the clock says nothing about where the ego is: an ego waiting far
        # behind the recording is still on its path, so the whole path is searched.
        window = (
            episodes.route_poses.shape[1] if config.frames_on_clock else config.deviation_window
        )
        self.deviation, self.deviation_frame = recorded_path_deviation(
            self.pose.detach(),
            episodes.route_poses,
            episodes.frame_counts,
            self.index,
            window,
        )
        # Past its last recorded frame the recording is no longer served: the ego is on no recorded path, so the deviation there is unmeasured, as a tick without a recorded segment is.
        served = self.index < episodes.frame_counts - 1
        measured = active & served & torch.isfinite(self.deviation)
        self.deviation_sum = self.deviation_sum + torch.where(measured, self.deviation, 0.0)
        self.deviation_ticks = self.deviation_ticks + active.long()
        self.deviation_measured = self.deviation_measured + measured.long()
        if config.diverge_m is not None:
            far = active & (self.deviation > config.diverge_m)
            self.diverging = torch.where(
                far, self.diverging + 1, torch.where(active, 0, self.diverging)
            )
            ended = self.diverging >= config.diverge_after
            self.termination = torch.where(active & ended, DIVERGED, self.termination)

    def _match_ground(self, active: torch.Tensor) -> None:
        """Move each running ego's ground match, where on its recorded route it drives.

        The match is `ground_frame`, the first frame of a recorded segment, and `ground_along`, its
        foot on that segment from 0 to 1. It moves to the ego's nearest recorded segment within
        `GROUND_REACH_MPS` times the tick length of arc length of its previous match, whatever way
        the ego faces; an episode of a single recorded frame, which has no segment, keeps that frame.
        The match is the ground of the ego's newest history row (`history_ground` `(B, H)`, each
        row's place on the recorded route in frames, `ground_frame + ground_along`).
        """
        # The ego moves continuously, so a search from its previous match stays on the pass it drives on where
        # a route passes the same place twice on different levels, and a stalled ego keeps its match.
        frame, along = recorded_ground_match(
            self.pose.detach(),
            self.episodes.route_poses,
            self.episodes.frame_counts,
            self.arc,
            self.ground_frame,
            GROUND_REACH_MPS * self.config.dt,
        )
        moved = active & (frame >= 0)
        self.ground_frame = torch.where(moved, frame, self.ground_frame)
        self.ground_along = torch.where(moved, along.to(self.ground_along.dtype), self.ground_along)
        self.history_ground = torch.cat(
            (self.history_ground[:, :-1], (self.ground_frame + self.ground_along)[:, None]), 1
        )

    def _record(self, active: torch.Tensor, predicted: torch.Tensor) -> None:
        """Record this tick's state and pass the tick to the observers.

        The record holds the ego state, its recorded-path deviation and nearest recorded segment, the
        frame selector's furthest and repeated frame, the unstick counter and the expands so far, the
        recorded turn indicator of its served frame, its turn indicator and whether the model
        predicted it this tick (`predicted` `(B,)`).
        """
        self.record.setdefault("deviation_frame", []).append(self.deviation_frame)
        self.record.setdefault("ground", []).append(self.ground_frame + self.ground_along)
        self.record.setdefault("reached_so_far", []).append(self.selector.reached)
        self.record.setdefault("repeated", []).append(self.selector.repeated)
        self.record.setdefault("stuck", []).append(self.stuck)
        self.record.setdefault("expands_so_far", []).append(self.expands)
        self.record.setdefault("recorded_turn", []).append(self.recorded_turn)
        self.record.setdefault("turn", []).append(self.turn.clone())
        self.record.setdefault("turn_predicted", []).append(predicted & active)
        tick = ObservedTick(
            scene=self.scene,
            pose=self.pose,
            previous_pose=self.history[:, -2],
            speed=self.speed,
            frame=self.index,
            active=active,
        )
        for key in ("active", "pose", "speed", "frame"):
            self.record.setdefault(key, []).append(getattr(tick, key))
        if self.config.record_ego_history:
            for key, field_name in EGO_HISTORY_RECORD.items():
                self.record.setdefault(key, []).append(getattr(self, field_name))
        self.record.setdefault("deviation_m", []).append(self.deviation)
        for observer in self.observers:
            observer.observe(tick)
