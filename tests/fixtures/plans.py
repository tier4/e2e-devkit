"""Ego plans for tests that have poses but no model."""

import dataclasses

import numpy as np
import torch
from t4scene import PlanningOutput

from e2e_devkit.common.timestamps import interval_to_ns
from e2e_devkit.data.plans import future_plan, plan_horizon_ns, resample_poses
from e2e_devkit.geometry.arrays import float64

#: The decision time of a plan a test makes without a Scene.
UNANCHORED = 0


def plan_of(poses, interval_s: float = 0.1) -> PlanningOutput:
    """The one candidate `poses` `(N, 3)`, `interval_s` apart, anchored at ``UNANCHORED``."""
    poses = poses if torch.is_tensor(poses) else np.asarray(poses, dtype=np.float64)
    return PlanningOutput(UNANCHORED, interval_to_ns(interval_s), poses[None])


def anchored(plan: PlanningOutput, timestamp_ns: int, *, turn_indicator=None) -> PlanningOutput:
    """`plan` made for the decision time `timestamp_ns`."""
    return dataclasses.replace(plan, timestamp_ns=timestamp_ns, turn_indicator=turn_indicator)


def ego_plan(plan, scene=None, *, timestamp_ns=None, turn_indicator=None) -> PlanningOutput:
    """`plan` as the plan of ``scene`` at its anchor, or at ``UNANCHORED`` without a scene.

    `plan` is a ``PlanningOutput``, or poses `(N, 3)` 0.1 s apart.
    """
    if not isinstance(plan, PlanningOutput):
        plan = plan_of(plan)
    anchor = UNANCHORED
    if scene is not None:
        anchor = int(scene.timestamps_ns[scene.current_index])
    return anchored(
        plan, anchor if timestamp_ns is None else timestamp_ns, turn_indicator=turn_indicator
    )


def recorded_future(scene, count: int, interval_s: float = 0.1, **options) -> np.ndarray:
    """The recorded future poses `(count, 3)` of `scene`, `interval_s` apart after its anchor."""
    return future_plan(scene, count, interval_to_ns(interval_s), **options).poses[0]


def one_by_one(plan, count, interval_ns, *, extrapolate=False):
    """Resample one plan on its own, the reference the batched resampling is compared with."""
    if count * interval_ns > plan_horizon_ns(plan) and not extrapolate:
        raise ValueError(
            "cannot resample a plan beyond its horizon: "
            f"source={plan_horizon_ns(plan) * 1e-9:g}s, target={count * interval_ns * 1e-9:g}s"
        )
    if plan.interval_ns == interval_ns and plan.poses.shape[1] == count:
        return plan
    tensor = torch.is_tensor(plan.poses)
    source = plan.poses if isinstance(plan.poses, torch.Tensor) else float64(plan.poses)
    poses = resample_poses(
        source, int(plan.interval_ns), count, interval_ns, extrapolate=extrapolate
    )
    return PlanningOutput(
        plan.timestamp_ns,
        interval_ns,
        poses if tensor else poses.numpy(),
        plan.scores,
        plan.turn_indicator,
    )
