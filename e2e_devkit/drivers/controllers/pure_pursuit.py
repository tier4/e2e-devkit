"""Pure pursuit on a live Scene clock or a batch of fixed-step replay plans."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan

import torch
from t4scene import ControlOutput, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import require_float
from e2e_devkit.drivers.controllers.contract import Controller, ControlReference, world_ego_pose
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polylines import poses_at_times
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world


class _PurePursuitController:
    """Follow an ego-frame plan with pure pursuit steering and proportional speed feedback."""

    name = "pure_pursuit"
    device = "cpu"  # Live control follows one detached ControlReference on the host.
    period_ns: int | None = None
    requirements = SceneRequirements(fields={"ego"})

    def __init__(self, lookahead_s: float, speed_gain: float):
        """Set the plan lookahead time and longitudinal proportional gain."""
        self.lookahead_s = require_float(lookahead_s, "lookahead_s", minimum=0.0, inclusive=False)
        self.speed_gain = require_float(speed_gain, "speed_gain", minimum=0.0, inclusive=False)

    def control(self, scene: T4Scene, reference: ControlReference) -> ControlOutput:
        """Use the first plan candidate, calculating curvature about the rear axle."""
        ego = scene.ego.at(scene.current_index) if scene.ego is not None else None
        if ego is None or ego.ego_shape is None:
            raise ValueError("pure pursuit requires the current ego state and vehicle shape")
        wheel_base = require_float(
            ego.ego_shape.wheel_base, "ego wheel_base", minimum=0.0, inclusive=False
        )
        offset = require_float(ego.ego_shape.base_link_to_rear_axle, "ego base_link_to_rear_axle")
        # Project velocity on the CPU so masked NumPy components can mix with tensor poses.
        if torch.is_tensor(ego.ego_pose_3d) or torch.is_tensor(ego.ego_velocity_3d):
            ego = to_numpy(ego, detach=True, copy_arrays=False)
        speed = require_float(ego.longitudinal_speed, "ego longitudinal speed")
        plan = reference.plan
        interval_s = ns_to_s(plan.interval_ns)
        stamp = int(scene.timestamps_ns[scene.current_index])
        age_ns = stamp - plan.timestamp_ns
        poses = float64(plan.poses[0])
        target = poses_at_times(
            poses.unsqueeze(0), interval_s, poses.new_tensor([ns_to_s(age_ns) + self.lookahead_s])
        )[0, 0]
        world = pose_to_world(xy_yaw_to_xy_cos_sin(target), reference.world_from_ego)
        target_local = pose_to_local(world, world_ego_pose(scene))
        # Measure signed speed along the current segment, including the implicit origin.
        segment = min(age_ns // plan.interval_ns, len(poses) - 1)
        start = poses[segment - 1] if segment else poses.new_zeros(3)
        advance = pose_to_local(xy_yaw_to_xy_cos_sin(poses[segment]), xy_yaw_to_xy_cos_sin(start))
        # A live plan has no simulated steering state to hold at standstill.
        point = target_local[:2] + offset * (target_local.new_tensor([1.0, 0.0]) - target_local[2:])
        targets = torch.stack((advance[0] / interval_s, _curvature(point, point.new_zeros(()))))
        desired_speed, curvature = targets.tolist()
        return ControlOutput(
            timestamp_ns=stamp,
            steering_tire_angle_rad=atan(wheel_base * curvature),
            velocity_mps=desired_speed,
            acceleration_mps2=self.speed_gain * (desired_speed - speed),
        )


def pure_pursuit_controller(
    lookahead_s: float = 1.0, speed_gain: float = 1.0, device=None
) -> Controller:
    """Build the live CPU controller regardless of the planner device supplied by the job."""
    del device  # The factory receives the planner device, even for CPU controllers.
    return _PurePursuitController(lookahead_s, speed_gain)


def _curvature(point: torch.Tensor, hold: torch.Tensor) -> torch.Tensor:
    """Curvature to a target in the rear-axle frame, holding the supplied curvature within 0.5 m."""
    reach = point.square().sum(-1)
    return torch.where(reach > 0.25, 2.0 * point[..., 1] / reach.clamp_min(1e-12), hold)


LOOKAHEAD_RATIO, LOOKAHEAD_MIN_M, LOOKAHEAD_MAX_M = 2.4, 4.35, 15.0
"""Autoware pure pursuit's default look-ahead distance: `ld_velocity_ratio` times the speed, clamped to the minimum and maximum look-ahead distance (`pure_pursuit.param.yaml`)."""


@dataclass(frozen=True)
class BatchedPurePursuit:
    """Pick the pursuit target and the planned travel distance on the replay time grid."""

    lookahead_s: float | None

    def track(
        self,
        rear: torch.Tensor,
        speed: torch.Tensor,
        plan: torch.Tensor,
        plan_step: torch.Tensor,
        curvature: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return commanded curvature, next step length and remaining rear-axle plan in local coordinates."""
        count = plan.shape[1]
        index = (plan_step[:, None] + torch.arange(count, device=rear.device)).clamp(max=count - 1)
        ahead = plan.gather(1, index[..., None].expand(-1, -1, 4))
        followed = pose_to_local(ahead, rear[:, None])
        before = plan.gather(1, (plan_step - 1).clamp(min=0)[:, None, None].expand(-1, 1, 2))[:, 0]
        origin = torch.where((plan_step > 0)[:, None], before[:, :2], rear[:, :2])
        length = torch.linalg.vector_norm(ahead[:, 0, :2] - origin, dim=-1)
        point = followed.gather(
            1, self._lookahead(followed, speed, dt)[:, None, None].expand(-1, 1, 4)
        )[:, 0, :2]
        return _curvature(point, curvature), length, followed

    def _lookahead(self, followed: torch.Tensor, speed: torch.Tensor, dt: float) -> torch.Tensor:
        """The index `(B,)` of the look-ahead point in the followed plans `(B, N, 4)` (rear-axle frame)."""
        count = followed.shape[1]
        if self.lookahead_s is not None:
            return torch.full(
                (len(followed),),
                min(max(round(self.lookahead_s / dt), 1), count) - 1,
                device=followed.device,
            )
        distance = (LOOKAHEAD_RATIO * speed).clamp(LOOKAHEAD_MIN_M, LOOKAHEAD_MAX_M)
        far = torch.linalg.vector_norm(followed[..., :2], dim=-1) >= distance[:, None]
        return torch.where(far.any(-1), far.float().argmax(-1), count - 1)
