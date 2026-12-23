"""Run native MPC/PID with feedback from an external simulator."""

import numpy as np
import torch
from t4scene import ControlOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.parallel import usable_cpus
from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.plans import published_predictions
from e2e_devkit.drivers.controllers.contract import ControlReference, world_ego_pose
from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw
from e2e_devkit.geometry.transforms import pose_to_world

from .native_fleet import binding, control_trajectory, parameter_files


class FleetController:
    """One persistent native follower per session, grouped only for the current tick."""

    name = "autoware_fleet"
    requirements = SceneRequirements(fields={"ego"})

    def __init__(self, params_dir, controller_files, *, wheel_base_atol_m=0.05, device=None):
        """Load the control period and geometry from the native controller parameters."""
        del device
        self.paths, params = parameter_files(params_dir, controller_files)
        self.period_ns = s_to_ns(require_float(params["ctrl_period"], "ctrl_period", minimum=1e-9))
        self.wheel_base = require_float(
            params["wheel_base"], "wheel_base", minimum=0, inclusive=False
        )
        self.tolerance = require_float(wheel_base_atol_m, "wheel_base_atol_m", minimum=0)
        self.fleet = None
        self.reference = None
        self.start = None

    def _feedback(self, scene, now):
        """Read the current world pose and vehicle-frame measurements."""
        ego = scene.ego.at(scene.current_index)
        if (
            ego.ego_shape is None
            or abs(require_float(ego.ego_shape.wheel_base, "wheel_base") - self.wheel_base)
            > self.tolerance
        ):
            raise ValueError("controller and simulated vehicle wheel bases differ")
        if ego.odometry_timestamp_ns != now or ego.tire_steering_timestamp_ns != now:
            raise ValueError("FleetController needs current odometry and steering")
        return [
            *xy_cos_sin_to_xy_yaw(world_ego_pose(scene)).tolist(),
            ego.longitudinal_speed,
            ego.tire_steering_angle,
            ego.longitudinal_acceleration,
            ego.yaw_rate,
        ]

    def control(self, scene: T4Scene, reference: ControlReference) -> ControlOutput:
        """Drive one SessionDriver session through the same native batch call."""
        return self.control_batch([self], [scene], [reference])[0]

    @staticmethod
    def control_batch(controllers, scenes, references):
        """Group active sessions without assigning persistent state to a batch position."""
        if not scenes or len(scenes) != len(references) or len(scenes) != len(controllers):
            raise ValueError("expected one controller and reference per active scene")
        if len({id(c) for c in controllers}) != len(controllers):
            raise ValueError("a controller may advance only once per batch")
        times = [int(scene.timestamps_ns[scene.current_index]) for scene in scenes]
        feedback = np.asarray(
            [
                c._feedback(scene, now)
                for c, scene, now in zip(controllers, scenes, times, strict=True)
            ],
            dtype=np.float64,
        )
        if not np.isfinite(feedback).all():
            raise ValueError("missing or nonfinite vehicle feedback")
        native = binding()
        row = np.zeros(1, dtype=np.int64)
        ticks = []
        updated = {}
        for i, (controller, ref, now) in enumerate(
            zip(controllers, references, times, strict=True)
        ):
            if controller.fleet is None:
                controller.fleet = native.Fleet(controller.paths, [], 1, usable_cpus())
                controller.start = ref.plan.timestamp_ns
                controller.fleet.reset(row, feedback[i : i + 1, :6].copy(), now - controller.start)
            ticks.append(now - controller.start)
            if ref is not controller.reference:
                if ref.plan.timestamp_ns > now:
                    raise ValueError("cannot track a future plan")
                grid = ref.plan.interval_ns, ref.plan.poses.shape[1]
                updated.setdefault(grid, []).append(i)

        for (interval, _), indices in updated.items():
            plans = [references[i].plan for i in indices]
            points = published_predictions(plans, interval, torch.device("cpu"))
            origins = torch.stack([references[i].world_from_ego for i in indices])
            poses = pose_to_world(points[:, :, :4], origins[:, None])
            trajectory = (
                control_trajectory(poses, points[:, :, 4:], interval / 1e9).double().numpy()
            )
            for j, i in enumerate(indices):
                controller = controllers[i]
                stamp = plans[j].timestamp_ns - controller.start
                controller.fleet.receive(
                    row,
                    trajectory[j : j + 1],
                    np.array([stamp], dtype=np.int64),
                    np.array([ticks[i]], dtype=np.int64),
                )
                controller.reference = references[i]

        commands = native.Fleet.control_sessions([c.fleet for c in controllers], feedback, ticks)
        return [
            ControlOutput(
                timestamp_ns=now,
                steering_tire_angle_rad=float(steer),
                acceleration_mps2=float(accel),
                velocity_mps=float(speed),
            )
            for now, (steer, accel, speed) in zip(times, commands, strict=True)
        ]
