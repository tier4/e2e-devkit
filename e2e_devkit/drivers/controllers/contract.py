"""A configurable trajectory follower returning a control decision on the Scene clock."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import torch
from t4scene import ControlOutput, PlanningOutput, T4Scene
from t4scene.data.array_ops import array_mask, to_numpy
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.plans import plan_horizon_ns
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import pose_to_world


def _control_pose(values) -> torch.Tensor:
    """Read one planar pose on the CPU alongside the detached controller plan."""
    if isinstance(values, torch.Tensor):
        return values.detach().to(device="cpu", dtype=torch.float64)
    if array_mask(values).any():
        raise ValueError("control requires known ego and world poses")
    return float64(values)


def world_ego_pose(scene: T4Scene) -> torch.Tensor:
    """Return the current ego's world [x, y, cos(yaw), sin(yaw)] as a CPU snapshot."""
    ego = scene.ego.at(scene.current_index) if scene.ego is not None else None
    pose = None if ego is None else ego.ego_pose
    origin = scene.global_origin
    if pose is None or origin is None:
        raise ValueError("control requires the Scene world origin and ego pose")
    world = pose_to_world(
        xy_yaw_to_xy_cos_sin(_control_pose(pose)), xy_yaw_to_xy_cos_sin(_control_pose(origin))
    )
    if not world.isfinite().all():
        raise ValueError("control requires finite ego and world poses")
    return world


@dataclass(frozen=True, eq=False)
class ControlReference:
    """A validated plan and the world pose of its frame, shared across control ticks."""

    plan: PlanningOutput
    world_from_ego: torch.Tensor

    @classmethod
    def from_scene(cls, scene: T4Scene, plan: PlanningOutput) -> ControlReference:
        """Detach a CPU snapshot once per plan so the planner can safely reuse its buffers."""
        if plan.timestamp_ns != int(scene.timestamps_ns[scene.current_index]):
            raise ValueError("control reference timestamp must match its source Scene anchor")
        return cls(to_numpy(plan, detach=True, copy_arrays=True), world_ego_pose(scene))


@runtime_checkable
class Controller(Protocol):
    """One instance per named session. A retry creates a new instance."""

    name: str
    requirements: SceneRequirements
    period_ns: int | None

    def control(self, scene: T4Scene, reference: ControlReference) -> ControlOutput:
        """Track the fixed reference using the live ego state."""
        ...


@runtime_checkable
class GroupsControl(Protocol):
    """Optional execution over independent sessions supplied by a single drive_batch call."""

    @staticmethod
    def control_batch(
        controllers: Sequence[Controller],
        scenes: Sequence[T4Scene],
        references: Sequence[ControlReference],
    ) -> Sequence[ControlOutput]:
        """Advance each controller on its own Scene clock and return commands in request order."""
        ...


def controls_at_tick(
    requests: Sequence[tuple[Controller, T4Scene, ControlReference]],
) -> Sequence[ControlOutput]:
    """Validate each decision and dispatch compatible sessions together when supported."""
    if not requests:
        return []
    controllers, scenes, references = [], [], []
    for controller, scene, reference in requests:
        if isinstance(scene.timestamps_ns, torch.Tensor) and not scene.timestamps_ns.is_cpu:
            scene = replace(scene, timestamps_ns=scene.timestamps_ns.cpu())
        controller.requirements.validate(scene)
        now = int(scene.timestamps_ns[scene.current_index])
        if not 0 <= now - reference.plan.timestamp_ns <= plan_horizon_ns(reference.plan):
            raise ValueError("the control tick falls outside the reference trajectory")
        controllers.append(controller)
        scenes.append(scene)
        references.append(reference)
    first = controllers[0]
    if (
        len(controllers) > 1
        and isinstance(first, GroupsControl)
        and all(type(c) is type(first) for c in controllers)
    ):
        outputs = first.control_batch(controllers, scenes, references)
    else:
        outputs = [
            c.control(scene, ref)
            for c, scene, ref in zip(controllers, scenes, references, strict=True)
        ]
    if len(outputs) != len(requests):
        raise ValueError("control_batch must return one ControlOutput per requested Scene")
    for output, scene in zip(outputs, scenes, strict=True):
        validate_command(output, int(scene.timestamps_ns[scene.current_index]))
    return outputs


def validate_command(output: ControlOutput, anchor_ns: int) -> None:
    """Require a valid command for the live Scene, including custom Driver replies."""
    if not isinstance(output, ControlOutput):
        raise TypeError("controller must return one T4Scene ControlOutput per command")
    output.validate()
    if output.timestamp_ns != anchor_ns:
        raise ValueError("control output timestamp must match the current Scene anchor")
