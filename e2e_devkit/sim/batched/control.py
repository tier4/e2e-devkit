"""Drive a batched vehicle model from independent control clocks or an equivalent native loop."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from t4scene import ControlOutput, SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoStatus, planar_pose_3d

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.drivers.contract import Closes, ControllerFactory
from e2e_devkit.drivers.controllers.contract import (
    Controller,
    ControlReference,
    controls_at_tick,
)
from e2e_devkit.geometry.angles import cos_sin_to_yaw, yaw_to_cos_sin
from e2e_devkit.sim.batched.tracking import Executed, RowState


@runtime_checkable
class VehicleModel(Protocol):
    """Stateful batch of plants. Row IDs are stable, and times are nanoseconds since rollout start."""

    def reset(self, rows: np.ndarray, states: np.ndarray, time_ns: int) -> None:
        """Initialize selected rows with (R, 6) world x, y, yaw, speed, tire angle and acceleration."""
        ...

    def step(
        self, rows: np.ndarray, commands: Sequence[ControlOutput | None], until_ns: int
    ) -> np.ndarray:
        """Hold commands (None until first decision). Return (R, 7) reset columns plus yaw rate."""
        ...


FusedAdvance = Callable[
    [np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, float, int, int, int],
    np.ndarray,
]
"""Advance active rows with new plan rows, world poses, motion, dt and publish, arrival and end times."""


@runtime_checkable
class SupportsFusion(Protocol):
    """An optional optimization of a specific controller and plant pair."""

    def fuse(self, controller: Controller) -> FusedAdvance | None:
        """Return a native advance function for a compatible pair or decline fusion."""
        ...


class BatchedControl:
    """Own the plan delivery queue and drive each plant with the latest available command."""

    def __init__(
        self,
        model: VehicleModel,
        controller: ControllerFactory,
        size: int,
        latency_ns: int,
        *,
        stepped: bool = False,
        commands: list[list[ControlOutput]] | None = None,
    ):
        """Select one implementation for this batch, retaining commands on the stepped path."""
        if (
            not isinstance(model, VehicleModel)
            or not callable(model.reset)
            or not callable(model.step)
        ):
            raise TypeError("simulator.vehicle_model must implement VehicleModel.reset and step")
        self.model = model
        self.factory = controller
        self.time_ns = 0
        self.latency_ns = latency_ns
        self.rows = RowState()
        self.commands = commands
        self.controllers: dict[int, Controller] = {}
        self.fused = None
        self.ready: Controller | None = None
        if not stepped and isinstance(model, SupportsFusion):
            try:
                self.ready = controller()
                self.fused = model.fuse(self.ready)
            except BaseException:
                self.close()
                raise
        self.concurrent = self.fused is not None
        if self.fused is None:
            self.next_ns = np.zeros(size, dtype=np.int64)
            self.pending: list[deque[ControlReference]] = [deque() for _ in range(size)]
            self.current: dict[int, ControlReference] = {}
            self.held: list[ControlOutput | None] = [None] * size
            self.anchors: dict[int, tuple] = {}

    def close(self):
        """Release any session-owned controller components."""
        from e2e_devkit.drivers.contract import driver_cleanup

        with driver_cleanup() as on_exit:
            if isinstance(self.ready, Closes):
                on_exit(self.ready.close)
            self.ready = None
            for controller in self.controllers.values():
                if isinstance(controller, Closes):
                    on_exit(controller.close)
            self.controllers.clear()
            if isinstance(self.model, Closes):
                on_exit(self.model.close)

    def publish(self, row, scene, plan):
        """Queue the exact host plan and anchor, independent of subsequent planner buffers."""
        reference = ControlReference.from_scene(scene, plan)
        self.anchors[row] = (
            scene.scene_metadata.scene_id,
            scene.ego.shape,
            plan.timestamp_ns - self.time_ns,
        )
        self.pending[row].append(reference)

    def _restart(self, row):
        """A teleport starts a fresh controller and drops the former route's pending plans."""
        previous = self.controllers.pop(row, None)
        if isinstance(previous, Closes):
            previous.close()
        self.controllers[row] = self.ready if self.ready is not None else self.factory()
        self.ready = None
        self.next_ns[row] = self.time_ns
        self.current.pop(row, None)
        self.held[row] = None
        queue = self.pending[row]
        while queue and queue[0].plan.timestamp_ns < self.time_ns + self.anchors[row][2]:
            queue.popleft()

    def _feedback(self, row, values, stamp):
        """Expose current measured ego feedback in a one-frame T4Scene on the episode clock."""
        scene_id, shape, _ = self.anchors[row]
        x, y, yaw, speed, steer, accel, rate = values
        ego = EgoStatus.from_planar(
            ego_pose=np.zeros(3),
            ego_shape=shape,
            ego_velocity=np.array([speed, 0.0]),
            ego_acceleration=np.array([accel, 0.0]),
            angular_velocity_3d=np.array([0.0, 0.0, rate]),
            tire_steering_angle=steer,
            tire_steering_timestamp_ns=stamp,
            odometry_timestamp_ns=stamp,
            acceleration_timestamp_ns=stamp,
        )
        frame = T4Frame(
            0,
            stamp,
            ego_status=ego,
            global_origin_3d=planar_pose_3d(np.array([x, y, yaw])).filled(0.0),
        )
        return T4Scene.from_frames(SceneMetadata(scene_id), [frame])

    def _step(self, rows, until_ns, dt_ns):
        """Integrate up to each decision boundary, then sample the resulting feedback."""
        while True:
            tick = min(int(self.next_ns[rows].min()), until_ns)
            states = self.model.step(rows, [self.held[i] for i in rows], tick)
            if states.shape != (len(rows), 7) or not np.isfinite(states).all():
                raise ValueError("VehicleModel.step must return finite (R, 7) feedback")
            if tick == until_ns:
                return states
            requests = []
            due = []
            for row, state in zip(rows, states, strict=True):
                if self.next_ns[row] != tick:
                    continue
                controller = self.controllers[row]
                self.next_ns[row] += controller.period_ns or dt_ns
                stamp = tick + self.anchors[row][2]
                queue = self.pending[row]
                while queue and queue[0].plan.timestamp_ns + self.latency_ns <= stamp:
                    self.current[row] = queue.popleft()
                if row in self.current:
                    requests.append(
                        (controller, self._feedback(row, state, stamp), self.current[row])
                    )
                    due.append(row)
            for row, command in zip(due, controls_at_tick(requests), strict=True):
                self.held[row] = command
                if self.commands is not None:
                    self.commands[row].append(replace(command))

    def advance(
        self,
        pose,
        speed,
        plan,
        motion,
        plan_step,
        history,
        history_speed,
        history_steering,
        active,
        dt,
    ):
        """Return one observation tick with no per-command transfers on a fused pair."""
        pose, speed, plan, motion = (value.detach() for value in (pose, speed, plan, motion))
        restart, new, rows = (
            np.flatnonzero(flags)
            for flags in torch.stack(
                (self.rows.restarted(pose, active), (plan_step == 0) & active, active)
            )
            .cpu()
            .numpy()
        )
        if len(restart):
            initial = torch.stack(
                (
                    pose[:, 0],
                    pose[:, 1],
                    cos_sin_to_yaw(pose[:, 2:4]),
                    history_speed[:, -1].to(pose.dtype),
                    history_steering[:, -1].to(pose.dtype),
                    ((history_speed[:, -1] - history_speed[:, -2]) / dt).to(pose.dtype),
                ),
                dim=-1,
            )
            selected = torch.as_tensor(restart, device=pose.device)
            if self.fused is None:
                for i in restart:
                    self._restart(i)
            self.model.reset(restart, initial[selected].double().cpu().numpy(), self.time_ns)
        dt_ns = s_to_ns(dt)
        end = self.time_ns + dt_ns
        if not len(rows):
            values = np.empty((0, 7))
        elif self.fused is None:
            values = self._step(rows, end, dt_ns)
        else:
            values = self.fused(
                rows, new, plan, motion, dt, self.time_ns, self.time_ns + self.latency_ns, end
            )
        self.time_ns = end
        if self.fused is not None and (
            values.shape != (len(rows), 7) or not np.isfinite(values).all()
        ):
            raise ValueError(
                f"vehicle model returned a state of shape {values.shape}, expected ({len(rows)}, 7) finite values"
            )
        state = torch.as_tensor(values, device=pose.device, dtype=pose.dtype)
        indices = torch.as_tensor(rows, device=pose.device)
        driven = torch.cat((state[:, :2], yaw_to_cos_sin(state[:, 2])), dim=-1)
        next_pose = pose.index_put((indices,), driven)
        next_speed = speed.index_put((indices,), state[:, 3].to(speed.dtype))
        steering = torch.zeros_like(speed).index_put((indices,), state[:, 4].to(speed.dtype))
        rate = torch.zeros_like(speed).index_put((indices,), state[:, 6].to(speed.dtype))
        self.rows.record(next_pose, active)
        return Executed(next_pose, next_speed, steering, rate)
