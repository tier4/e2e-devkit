"""The constant-velocity baseline, a Planner every job can build from a factory spec.

It is the floor a PDM score is read against: it extrapolates the current velocity,
uses no map and no sensors. A learned model that does not clear it has learned nothing
about the scene. It is also the cheapest check that the Driver contract holds end to end.

    driver:
      factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver
      kwargs: {num_poses: 40}
"""

from collections.abc import Sequence

import numpy as np
import torch
from t4scene import PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import (
    ControllerFactory,
    ModelBatch,
    ModelDriver,
    ModelInput,
    Planner,
    PlannerDataAdapter,
)

__all__ = ["ConstantVelocityAdapter", "ConstantVelocityPlanner", "constant_velocity_driver"]


class ConstantVelocityAdapter(PlannerDataAdapter):
    """Reads the ego velocity at the anchor and returns one straight-line plan per Scene.

    The plan's poses are one Scene step apart.
    """

    def __init__(self, num_poses: int = 40) -> None:
        self.num_poses = num_poses

    @property
    def requirements(self) -> SceneRequirements:
        return SceneRequirements(fields=frozenset({"ego"}))

    def _build_input(self, scene: T4Scene) -> ModelInput:
        ego = scene.ego
        if (
            ego is None
            or ego.velocities is None
            or ego.available is not None
            and not np.asarray(ego.available)[scene.current_index]
        ):
            raise ValueError("the constant-velocity baseline needs the ego velocity at the anchor")
        return {
            "velocity": np.asarray(ego.velocities[scene.current_index], dtype=np.float32)[:2],
            "key": plan_key(scene),
            "interval_ns": scene_step_ns(scene),
        }

    def collate_inputs(self, inputs: Sequence[ModelInput]) -> ModelBatch:
        (interval_ns,) = {item["interval_ns"] for item in inputs}
        return {
            "velocity": np.stack([item["velocity"] for item in inputs]),
            "keys": [item["key"] for item in inputs],
            "num_poses": self.num_poses,
            "interval_ns": interval_ns,
        }

    def convert_output(self, model_output: np.ndarray, batch: ModelBatch) -> list[PlanningOutput]:
        return [
            PlanningOutput(timestamp_ns, batch["interval_ns"], poses[None])
            for poses, (_, timestamp_ns) in zip(model_output, batch["keys"], strict=True)
        ]


class ConstantVelocityPlanner(Planner):
    """Extrapolates the velocity, in the anchor's axes, along a heading of zero."""

    runs_torch = False

    def plan_batch(self, batch: ModelBatch) -> np.ndarray:
        count = batch["num_poses"]
        times = np.arange(1, count + 1) * ns_to_s(batch["interval_ns"])
        poses = np.zeros((len(batch["velocity"]), count, 3))
        poses[..., :2] = batch["velocity"][:, None, :] * times[None, :, None]
        return poses


def constant_velocity_driver(
    num_poses: int = 40,
    device: str | torch.device | None = None,
    *,
    controller_factory: ControllerFactory | None = None,
) -> ModelDriver:
    """A Driver factory for ``driver:`` configurations; ``device`` is not used."""
    return ModelDriver(
        ConstantVelocityPlanner(),
        ConstantVelocityAdapter(num_poses),
        "constant_velocity",
        controller_factory=controller_factory,
    )
