"""Run the Autoware trajectory follower component on the simulation control clock."""

from __future__ import annotations

import math
from uuid import uuid4

import torch
from t4scene import ControlOutput, PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.validation import require_float
from e2e_devkit.data.plans import published_plans, published_predictions
from e2e_devkit.drivers.controllers.contract import ControlReference, world_ego_pose
from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw
from e2e_devkit.geometry.transforms import to_local

from .native_fleet import parameter_files


def _reference_trajectory(reference: ControlReference, backtrack_tolerance_m: float):
    """Anchor the first candidate in the world and supply motion at the implicit time-zero pose."""
    from t4scene_ros import to_trajectory

    plan = reference.plan
    points = published_predictions([plan], plan.interval_ns, torch.device("cpu"))[0]
    preceding = torch.cat((points.new_tensor([[0.0, 0.0, 1.0, 0.0]]), points[:-1, :4]), dim=0)
    advances = to_local(points[:, :2], preceding[:, :2], preceding[:, 2:])[:, 0]
    # The anchor is measured, whereas adjacent predictions share the planner's frame.
    # Allow centimetres at the first knot only, then just solver roundoff.
    speed = points[:, 4]
    if (
        advances[0] < -backtrack_tolerance_m
        or (advances[1:] < -1e-5).any()
        or (speed < -1e-8).any()
    ):
        raise ValueError("LockstepController only supports forward trajectories")
    # The distance-based fallback would turn backward jitter into forward speed.
    jitter = advances < 0 if plan.longitudinal_velocity_mps is None else speed < 0
    if jitter.any():
        points = published_plans(
            points[None, :, :4],
            plan.interval_ns / 1e9,
            speed=speed.masked_fill(jitter, 0)[None],
            acceleration=points[None, :, 5] if plan.acceleration_mps2 is not None else None,
            front_wheel_angle=points[None, :, 6],
        )[0]
    motion = points[None, :, 4:].numpy()
    target = PlanningOutput(
        plan.timestamp_ns,
        plan.interval_ns,
        plan.poses[:1],
        turn_indicator=plan.turn_indicator,
        longitudinal_velocity_mps=motion[..., 0],
        acceleration_mps2=motion[..., 1],
        front_wheel_angle_rad=motion[..., 2],
    )
    return to_trajectory(
        target,
        xy_cos_sin_to_xy_yaw(reference.world_from_ego),
        initial_motion=tuple(motion[0, 0]),
    )


def _configuration(paths, period_s, domain_id):
    """Use private component topics and keep the simulated clock off the global /clock."""
    from autoware_adapi_v1_msgs.msg import OperationModeState
    from autoware_control_msgs.msg import Control
    from autoware_testing.planning import ComponentConfig, PlannerConfig, TopicSpec
    from autoware_vehicle_msgs.msg import SteeringReport

    namespace = f"/devkit/run_{uuid4().hex}"
    root = namespace + "/controller"
    clock = namespace + "/clock"
    component = ComponentConfig(
        package="autoware_trajectory_follower_node",
        plugin="autoware::motion::control::trajectory_follower_node::Controller",
        name="controller",
        namespace=namespace,
        executor="control",
        parameter_files=paths,
        parameters={
            "ctrl_period": period_s,
            "enable_slope_compensation": False,
            "lateral_controller_mode": "mpc",
            "longitudinal_controller_mode": "pid",
        },
        remappings={"/clock": clock},
        use_intra_process_comms=False,
    )
    return PlannerConfig(
        components=[component],
        execution_order=["control"],
        domain_id=domain_id,
        clock_topic=clock,
        inputs={
            "odometry": root + "/input/current_odometry",
            "acceleration": root + "/input/current_accel",
            "trajectory": root + "/input/reference_trajectory",
        },
        extra_inputs={
            "steering": TopicSpec(root + "/input/current_steering", SteeringReport),
            "mode": TopicSpec(
                root + "/input/current_operation_mode", OperationModeState, transient_local=True
            ),
        },
        extra_outputs={
            "command": TopicSpec(root + "/output/control_cmd", Control, transient_local=True)
        },
    )


class LockstepController:
    """One component and one default rclcpp context per active rollout process."""

    name = "autoware_controller_node"
    requirements = SceneRequirements(fields={"ego"})

    def __init__(
        self,
        params_dir,
        controller_files,
        *,
        control_period_s=None,
        wheel_base_atol_m=0.05,
        backtrack_tolerance_m=0.03,
        domain_id=None,
        device=None,
    ):
        from autoware_testing.planning import PlannerAdapter

        del device
        self._tolerance = require_float(wheel_base_atol_m, "wheel_base_atol_m", minimum=0.0)
        self._backtrack_tolerance_m = require_float(
            backtrack_tolerance_m, "backtrack_tolerance_m", minimum=0.0
        )
        paths, params = parameter_files(params_dir, controller_files)
        if control_period_s is None:
            period = require_float(params.get("ctrl_period"), "ctrl_period", minimum=1e-9)
        else:
            period = require_float(control_period_s, "control_period_s", minimum=1e-9)
        self.period_ns = round(period * 1e9)
        self._wheel_base = require_float(
            params.get("wheel_base"), "wheel_base", minimum=0.0, inclusive=False
        )
        self._ros_offset_ns = 0
        self._previous_ns = None
        self._reference = None
        self._adapter = PlannerAdapter(_configuration(paths, self.period_ns / 1e9, domain_id))
        try:
            self._adapter.start()
        except BaseException:
            self.close()
            raise

    def close(self):
        """Unload the component before closing the ROS context."""
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
            self._reference = None

    def _feedback(self, scene: T4Scene, now: int):
        """Check the control period and wheel base before converting current ego measurements."""
        from t4scene_ros import to_ego_feedback

        if self._previous_ns is not None and now - self._previous_ns != self.period_ns:
            raise ValueError(
                f"LockstepController expected a {self.period_ns} ns control tick, "
                f"got {now - self._previous_ns} ns"
            )
        ego = None if scene.ego is None else scene.ego.at(scene.current_index)
        if ego is None or ego.ego_shape is None or ego.ego_shape.wheel_base is None:
            raise ValueError("LockstepController needs the simulated ego's wheel base")
        wheel_base = ego.ego_shape.wheel_base
        if not math.isfinite(wheel_base) or abs(wheel_base - self._wheel_base) > self._tolerance:
            raise ValueError(
                f"LockstepController parameters have wheel base {self._wheel_base} m, "
                f"but the simulated ego has {wheel_base} m"
            )
        return to_ego_feedback(ego, xy_cos_sin_to_xy_yaw(world_ego_pose(scene)), now)

    def control(self, scene: T4Scene, reference: ControlReference) -> ControlOutput:
        """Publish each plan once and accept only this timer tick's command."""
        from autoware_adapi_v1_msgs.msg import OperationModeState
        from autoware_testing.planning import PlanningInput
        from t4scene_ros import from_control
        from t4scene_ros import stamp as ros_time

        if self._adapter is None:
            raise RuntimeError("LockstepController is closed")
        now = int(scene.timestamps_ns[scene.current_index])
        odom, steering, accel = self._feedback(scene, now)
        # The ROS timer first fires one period after clock zero. Keep one
        # translation for the whole session, including every plan's origin.
        if self._previous_ns is None:
            self._ros_offset_ns = max(0, self.period_ns - now)
        stamp = ros_time(now + self._ros_offset_ns)
        odom.header.stamp = steering.stamp = accel.header.stamp = stamp
        inputs = PlanningInput(
            stamp=stamp, odometry=odom, acceleration=accel, extra={"steering": steering}
        )
        if self._previous_ns is None:
            # Humble may fire the timer twice on a jump of several periods.
            # Drain overdue callbacks before the component sees any vehicle input.
            if now > self.period_ns:
                warmup = self._adapter.tick(PlanningInput(stamp=ros_time(now - self.period_ns)))
                if warmup.updated("command"):
                    raise RuntimeError("Controller published before receiving its first input")
            inputs.extra["mode"] = OperationModeState(
                stamp=stamp, mode=OperationModeState.AUTONOMOUS, is_autoware_control_enabled=True
            )
        if reference is not self._reference:
            inputs.trajectory = _reference_trajectory(reference, self._backtrack_tolerance_m)
            inputs.trajectory.header.stamp = ros_time(
                int(reference.plan.timestamp_ns) + self._ros_offset_ns
            )
        result = self._adapter.tick(inputs)
        if not result.updated("command"):
            raise RuntimeError(f"Controller node published no command at {now} ns")
        command = result.get("command")
        if command.stamp != stamp:
            raise RuntimeError(f"Controller node returned a stale command at {now} ns")
        # The pinned PID writes acceleration but omits its presence flag. Keep this
        # producer-specific policy out of the shared ROS conversion.
        output = from_control(command)
        output.timestamp_ns -= self._ros_offset_ns
        if output.acceleration_mps2 is None:
            output.acceleration_mps2 = command.longitudinal.acceleration
            output.validate()
        self._previous_ns, self._reference = now, reference
        return output
