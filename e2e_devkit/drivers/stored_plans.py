"""Replay stored ego plans (``data.t4.plan_files``) as a Driver."""

from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from t4scene import PlanningOutput, PlanningOutputs, T4Scene

from e2e_devkit.data.t4.plan_files import by_scene, plan_index, read_ego_plans
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import DriverSession, SessionDriver

__all__ = ["EgoPlansDriver"]


class EgoPlansDriver(SessionDriver):
    """Return stored ego plans for the Scenes they were made from.

    It lets the open-loop tools score any planner that writes ``PlanningOutputs``, without
    running the planner. A Scene without a stored plan is an error, never a default.
    """

    def __init__(self, batches: Iterable[PlanningOutputs], name: str | None = None) -> None:
        super().__init__()
        batches = list(by_scene(batches).values())
        producers = {batch.meta.producer.name for batch in batches if batch.meta.producer}
        self.name = name or (producers.pop() if len(producers) == 1 else None) or "ego-plans"
        self._plans = plan_index(batches)

    @classmethod
    def from_directory(
        cls, path: str | Path, *, name: str | None = None, device: str | torch.device | None = None
    ) -> "EgoPlansDriver":
        """A Driver factory for ``driver:`` configurations; ``device`` is not used."""
        return cls(read_ego_plans(path), name)

    def _plan(self, scene: T4Scene) -> PlanningOutput:
        window, anchor = plan_key(scene)
        plan = self._plans.get(window, {}).get(anchor)
        if plan is None:
            raise ValueError(f"no stored ego plan for Scene {window!r} at {anchor} ns")
        return plan

    def plan_batch(
        self,
        scenes: Sequence[T4Scene],
        sessions: Sequence[DriverSession],
        *,
        model_batch: object | None = None,
    ) -> list[PlanningOutput]:
        """The stored plan of each Scene; it keeps no session."""
        return [self._plan(scene) for scene in scenes]
