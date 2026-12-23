"""Observed contacts with tracked road users over a complete execution."""

from dataclasses import replace

import torch
from t4scene.data.map import MapData

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.contact import episode_contacts
from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M

from .aggregation import macro_average


class RoadUserContactEvaluator(EpisodeEvaluator):
    """Count distinct contacted road users and at-fault contacts per drive.

    Pass when no tracked road user touched the ego. Only observed road-user boxes
    and cylinders count. Static scenery and simulator collision events are outside
    this scope. No events or diagnostics. Aggregate counts as sum/count/mean over
    drives with evidence, with an empty mapping for no drives.
    """

    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "annotations", "map"}))
    )

    def __init__(self, *, device: str | torch.device = "auto") -> None:
        """Select the device for the contact kernel."""
        self.device = resolve_device(device)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Score each track's first contact, refusing gaps in observation coverage."""
        scene = inputs.executed_scene
        if (
            scene is None
            or not isinstance(scene.map, MapData)
            or scene.ego is None
            or scene.annotations is None
        ):
            raise ValueError(
                "road_user_contact needs an executed Scene with ego, resolved map and annotations"
            )
        ego_times_ns = scene.ego.odometry_timestamps_ns
        annotation_times_ns = scene.annotations.timestamps_ns
        available = scene.annotations.available
        if isinstance(available, torch.Tensor) and not available.is_cpu:
            # The packed box reader also needs the flags on the host.
            available = available.cpu()
            scene = replace(scene, annotations=replace(scene.annotations, available=available))
        if available.shape != (len(scene.timestamps_ns),) or not available.all():
            raise ValueError("incomplete annotation coverage")
        require_grid_times(scene, ego_times_ns, name="executed ego poses")
        require_grid_times(scene, annotation_times_ns, name="executed annotations")
        ego = scene_ego(scene, self.device)
        road = scene_road_users(scene, min_side_m=MIN_BOX_SIDE_M, device=self.device)
        contacts = episode_contacts(scene, ego, road, interval_s=scene_step_s(scene))
        count, at_fault = torch.stack((contacts.contact.sum(), contacts.at_fault.sum())).tolist()
        return EvaluatorResult(
            metrics={"contacts": count, "at_fault_contacts": at_fault},
            passed=count == 0,
        )
