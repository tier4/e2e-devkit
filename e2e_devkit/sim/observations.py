"""Public replay observations in the simulated ego frame."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import torch
from t4scene import Array, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.ego import EgoSequence
from t4scene.data.lidar import Lidar

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.data.ego_conversion import global_to_ego
from e2e_devkit.data.scene_pose import scene_center_poses
from e2e_devkit.drivers.contract import observation
from e2e_devkit.geometry.angles import (
    xy_cos_sin_to_xy_yaw,
    xy_yaw_to_xy_cos_sin,
    yaw_to_cos_sin,
)
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import (
    on_ground,
    pose_to_local,
    rotate,
    to_world,
    unit_poses,
    yaw_matrix,
)
from e2e_devkit.sim.kinematics import body_acceleration


@dataclass(frozen=True)
class LiveEgo:
    """The simulated egos' histories, one per observed Scene `(N, ...)`, oldest row first, one entry per observation row, `dt` seconds apart.

    As the egos truly drove them, they are: world poses `pose` `(N, H, 4)` `[x, y, cos, sin]` at
    base_link, `speed` `(N, H)`, `yaw_rate` `(N, H)`, tire `steering` angle `(N, H)` and the turn
    indicator codes they commanded `turns` `(N, H)`.

    The ground under each row is at its ground match, where on its recorded route the simulator
    follows it: `height` `(N, H)`, the recorded ego height there in the stored Scene axes, and `up`
    `(N, H, 3)`, the recorded ego's up axis there in the world frame (NaN where none is known).

    What each observation reports is read through a sensor, like the localization and the steering
    sensor of a car: the speed `speed_lag_s` `(N,)` late, the acceleration (derived from the true
    speed and yaw rate) `accel_lag_s` `(N,)` late, and the steering angle `steering_bias_rad` `(N,)`
    off (rows before the history's first repeat it).
    """

    pose: np.ndarray
    speed: np.ndarray
    yaw_rate: np.ndarray
    steering: np.ndarray
    turns: np.ndarray
    dt: float
    speed_lag_s: np.ndarray
    accel_lag_s: np.ndarray
    steering_bias_rad: np.ndarray
    height: np.ndarray
    up: np.ndarray


def lagged(values: torch.Tensor, lag_s: torch.Tensor, dt: float) -> torch.Tensor:
    """Return the series `values` `(N, T, ...)` each read its `lag_s` `(N,)` seconds late.

    Row `j` of series `n` is the linear interpolation of its values at row `j - lag_s[n] / dt`, held
    at the first row where that is before the start. A series with no positive lag is returned as it
    is.
    """
    lag = torch.as_tensor(lag_s, dtype=torch.float64)
    late = lag > 0.0
    if not bool(late.any()):
        return values
    steps = values.shape[1]
    back = torch.arange(steps, dtype=torch.float64) - lag.clamp(min=0.0)[:, None] / dt
    low = back.floor().clamp(0, steps - 1).long()
    high = (low + 1).clamp(max=steps - 1)
    weight = (back - low).clamp(0.0, 1.0).to(values.dtype)
    weight = weight.reshape(*weight.shape, *[1] * (values.ndim - 2))
    series = torch.arange(len(values))[:, None]
    read = values[series, low] * (1 - weight) + values[series, high] * weight
    return torch.where(late.reshape(-1, *[1] * (values.ndim - 1)), read, values)


def is_planar_registration(registration: np.ndarray) -> bool:
    """Return whether rotating around Scene Z also rotates around world Z."""
    return bool(np.allclose(registration[2, :3], (0, 0, 1), rtol=0.0))


def _pad_history(scene: T4Scene, missing: int, step_ns: int) -> T4Scene:
    """Prepend unavailable rows without dropping packed blocks whose current rows are all unknown."""

    def prefix(value: Array | None, fill: float | None = None) -> Any:
        """`value` with the missing rows before it; None stays None."""
        if value is None:
            return None
        array = to_numpy(value, detach=True, copy_arrays=False)
        shape = (missing, *array.shape[1:])
        if fill is None:
            return np.ma.concatenate((np.ma.masked_all(shape, dtype=array.dtype), array))
        return np.concatenate((np.full(shape, fill, dtype=array.dtype), array))

    ego = scene.ego
    if ego is not None:
        # observation() already checked that every recorded ego row is available.
        ego = replace(
            ego,
            available=prefix(np.ones(len(scene.timestamps_ns), dtype=bool), False),
            **{
                field.name: prefix(getattr(ego, field.name))
                for field in fields(ego)
                if field.name not in {"shape", "available"}
            },
        )
    objects = scene.annotations
    if objects is not None:
        objects = replace(
            objects,
            available=prefix(objects.available, False),
            timestamps_ns=prefix(objects.timestamps_ns),
            box_offsets=prefix(objects.box_offsets, 0),
            cylinder_offsets=prefix(objects.cylinder_offsets, 0),
            polygon_offsets=prefix(objects.polygon_offsets, 0),
        )
    signals = scene.traffic_lights
    if signals is not None:
        signals = replace(
            signals,
            available=prefix(signals.available, False),
            timestamps_ns=prefix(signals.timestamps_ns),
            group_offsets=prefix(signals.group_offsets, 0),
        )
    times = to_numpy(scene.timestamps_ns, detach=True, copy_arrays=False)
    return replace(
        scene,
        timestamps_ns=np.concatenate((times[0] + np.arange(-missing, 0) * step_ns, times)),
        current_index=scene.current_index + missing,
        frame_indices=None,
        ego=ego,
        annotations=objects,
        traffic_lights=signals,
        routes=replace(scene.routes, indices=prefix(scene.routes.indices, -1))
        if scene.routes
        else None,
        cameras=[None] * missing + list(scene.cameras) if scene.cameras is not None else None,
        lidar=[None] * missing + list(scene.lidar) if scene.lidar is not None else None,
        goal_poses_3d=prefix(scene.goal_poses_3d),
        start_poses_3d=prefix(scene.start_poses_3d),
    )


def live_scenes(
    scenes: Sequence[T4Scene],
    live: LiveEgo,
    *,
    known_ego_rows: Sequence[int] | None = None,
    decision_times_ns: Sequence[int] | None = None,
) -> list[T4Scene]:
    """Place each Scene's recorded observations in its simulated ego's frame and replace its ego history by its row of `live`.

    Every LiDAR sweep is re-expressed rigidly from the recorded base_link of its row to the
    simulated one, so a Driver sees the world where it is and not shifted by how far the simulated
    ego is from the recording. The poses and motion of every Scene are computed together; each Scene
    is reanchored without its recorded ego, which the live ego replaces, and its ego record is built
    one Scene at a time.

    During startup, `known_ego_rows` counts, per Scene, the recorded or simulated ego states at the
    end of the numerical history. Earlier rows are unavailable to the driver. Recorded
    perception is masked independently when the served recording window starts late.
    This helper accepts a tilted registration at the recorded ego pose. The
    Driver replay runner requires a planar registration in its first Scene.
    Camera images keep their recorded calibration. When the served frame and the
    decision tick differ (`decision_times_ns`, per Scene), express every observation time on the
    decision clock, preserving its age relative to its recorded grid row.
    The Scenes are windows as `SceneEpisode.rows` cuts them, or as a `StoredScene` reads them:
    numpy arrays, their moved geometry (ego, annotations, goal and start poses) detached.
    """
    if len(scenes) != len(live.pose):
        raise ValueError(f"{len(scenes)} Scenes but {len(live.pose)} live ego histories")
    history = live.pose.shape[1]
    observed: list[T4Scene] = []
    for scene in scenes:
        rows = scene.current_index + 1
        ego = scene.ego
        if ego is None or (
            ego.available is not None and not np.asarray(ego.available)[:rows].all()
        ):
            raise ValueError("a driver's observation needs the ego on every history row")
        scene = observation(scene)
        if known_ego_rows is not None and history > len(scene.timestamps_ns):
            # The selected recording frame and the realized ego can advance at different rates.
            # Leave every unrecorded sensor, object, route and signal observation unavailable.
            scene = _pad_history(scene, history - len(scene.timestamps_ns), s_to_ns(live.dt))
        observed.append(scene)
        if scene.current_index + 1 != history:
            raise ValueError(
                f"live ego history has {history} rows but the observation has "
                f"{scene.current_index + 1}"
            )
    scenes_out = []
    for i, (anchored, ego) in enumerate(_around_live_egos(observed, live, history - 1)):
        if known_ego_rows is not None and known_ego_rows[i] < history:
            first_known = history - known_ego_rows[i]
            ego = EgoSequence.from_statuses(
                [None] * first_known + [ego.at(k) for k in range(first_known, history)]
            )
        result = replace(anchored, ego=ego)
        if decision_times_ns is not None:
            offset = decision_times_ns[i] - int(result.timestamps_ns[result.current_index])
            if offset:
                result = _shift_clock(result, offset)
        scenes_out.append(result)
    return scenes_out


def executed_scene(
    reference: T4Scene, served: np.ndarray, live: LiveEgo, teleported: np.ndarray
) -> T4Scene:
    """Represent the ticks actually observed, including skipped and repeated source frames.

    Served objects occupy their sampled positions at the simulator tick. The input
    snapshots retain the original measurement ages. The terminal state has no
    corresponding observed frame and stays in the simulator facts. The actual sensor
    windows, including any perturbations, belong to the individual planning decisions.
    """
    if not len(served):
        raise ValueError("no observed execution ticks")
    start = int(reference.timestamps_ns[0])
    period = s_to_ns(live.dt)
    frames = []
    for index, source in enumerate(served):
        frame = reference.frame_at(int(source))
        stamp = start + index * period
        offset = stamp - frame.timestamp_ns
        frames.append(
            replace(
                frame,
                timestamp_ns=stamp,
                frame_index=index,
                annotations=None
                if frame.annotations is None
                else replace(frame.annotations, timestamp_ns=stamp),
                traffic_lights=_retime(frame.traffic_lights, offset),
                route=_retime(frame.route, offset),
                lidar=None,
                cameras=None,
                model_data=None,
            )
        )
    timeline = T4Scene.from_frames(reference.scene_metadata, frames[:1], frames[1:])
    ((anchored, ego),) = _around_live_egos([timeline], live, 0)
    # A jump back to the recorded pose is not an acceleration.
    unknown = np.r_[True, teleported[:-1]]
    accelerations = np.ma.array(
        ego.accelerations_3d, mask=np.broadcast_to(unknown[:, None], (len(served), 3))
    )
    return replace(
        anchored,
        ego=replace(
            ego,
            accelerations_3d=accelerations,
            turn_indicator_timestamps_ns=timeline.timestamps_ns,
        ),
    )


def _retime(value, offset):
    """Keep a sample's age when its source frame is served at another tick."""
    if not offset or value is None or value.timestamp_ns is None:
        return value
    return replace(value, timestamp_ns=value.timestamp_ns + offset)


def labelled_scenes(scenes: Sequence[T4Scene], live: LiveEgo) -> list[T4Scene]:
    """Place each Scene's recorded rows, its history and its future, in the frame of its row of `live` at the Scene's current row, and replace its ego by that row of `live`.

    `live` has one entry per row of the Scene: the simulated ego's history up to the current row,
    read through its sensors as a Driver is shown it, and its label after it, as driven. LiDAR
    sweeps are re-expressed as `live_scenes` does, the times stay the recording's, and every Scene
    has the same current row.
    """
    rows = live.pose.shape[1]
    currents = {scene.current_index for scene in scenes}
    if len(scenes) != len(live.pose) or len(currents) != 1:
        raise ValueError(
            f"{len(scenes)} Scenes of current rows {sorted(currents)} but {len(live.pose)} live egos"
        )
    for scene in scenes:
        if len(scene.timestamps_ns) != rows:
            raise ValueError(
                f"a labelled Scene needs {rows} rows, one per live ego row; "
                f"it has {len(scene.timestamps_ns)}"
            )
    return [
        replace(anchored, ego=ego)
        for anchored, ego in _around_live_egos(scenes, live, currents.pop())
    ]


def _around_live_egos(
    scenes: Sequence[T4Scene], live: LiveEgo, current: int
) -> list[tuple[T4Scene, EgoSequence]]:
    """Return each of `scenes` in the frame of its ego of `live` at row `current`, with its ego of `live` over its rows.

    The Scene is without its model data, and its LiDAR sweeps are re-expressed from the recorded
    base_link to the live one. A Scene with a tilted registration keeps its recorded ego pose at
    `current`.
    """
    ego_pose = unit_poses(float64(live.pose[:, current]))
    local_egos = xy_cos_sin_to_xy_yaw(
        pose_to_local(ego_pose, float64(scene_center_poses(scenes)))
    ).numpy()
    registrations = [
        to_numpy(scene.global_origin_3d, detach=True, copy_arrays=False) for scene in scenes
    ]
    for registration, local_ego in zip(registrations, local_egos, strict=True):
        if not is_planar_registration(registration) and not np.allclose(local_ego, 0):
            raise ValueError("planar replay cannot move the ego in a tilted Scene")
    poses, poses_3d, velocities, accelerations, angular = _live_motion(live, current)
    placed = []
    for i, scene in enumerate(scenes):
        if scene.ego is None:
            raise ValueError("a live observation needs the recorded ego")
        # The live ego replaces the recorded one, so only the rest of the Scene is moved.
        anchored = replace(scene, global_origin_3d=registrations[i], ego=None).reanchor(
            local_egos[i]
        )
        lidar = _rebased_lidar(scene, local_egos[i], poses[i])
        ego = _live_ego(
            scene.ego,
            scene,
            live,
            i,
            current,
            poses_3d[i],
            velocities[i],
            accelerations[i],
            angular[i],
        )
        placed.append((replace(anchored, lidar=lidar, model_data=None), ego))
    return placed


def _shift_clock(scene: T4Scene, offset: int) -> T4Scene:
    """Move the grid and its measurements by the same offset; keep payloads and masks."""

    def shifted(block: Any, **children: Any) -> Any:
        if block is None:
            return None
        changes = {
            field.name: value + offset
            for field in fields(block)
            if field.name.endswith(("timestamp_ns", "timestamps_ns"))
            and (value := getattr(block, field.name)) is not None
        }
        return replace(block, **changes, **children) if changes or children else block

    cameras = scene.cameras
    if cameras is not None:
        cameras = [
            replace(
                row,
                cameras={
                    name: shifted(camera, annotations=shifted(camera.annotations))
                    for name, camera in row.cameras.items()
                },
            )
            if row is not None
            else None
            for row in cameras
        ]
    signals = scene.traffic_lights
    routes = scene.routes
    return shifted(
        scene,
        ego=shifted(scene.ego),
        annotations=shifted(scene.annotations),
        traffic_lights=shifted(signals, values=shifted(signals.values)) if signals else None,
        routes=replace(routes, rows=[shifted(route) for route in routes.rows]) if routes else None,
        cameras=cameras,
        lidar=[shifted(sweep) for sweep in scene.lidar] if scene.lidar is not None else None,
    )


def _live_motion(
    live: LiveEgo, current: int
) -> tuple[np.ndarray, np.ma.MaskedArray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each simulated ego's rows in the axes of its row `current`.

    The result is the planar poses `(N, H, 3)` `[x, y, yaw]`, the poses `(N, H, 4, 4)` on the ground
    under them, and the velocities, accelerations and angular velocities `(N, H, 3)` of a body on
    that ground. The velocity is the speed along the heading. The acceleration is the speed's change
    along the heading plus speed times yaw rate across it. Both are read through each ego's sensor
    lags for the rows up to `current` and as driven after it. The angular velocity is the yaw rate
    about the up axis.
    """
    poses = global_to_ego(live.pose, live.pose[:, current])
    heading = yaw_to_cos_sin(float64(poses[..., 2]))
    speed, rate = torch.as_tensor(live.speed), torch.as_tensor(live.yaw_rate)
    sensed = torch.arange(speed.shape[1]) <= current
    driven = (
        body_acceleration(speed, rate, live.dt)
        if speed.shape[1] > 1
        else speed.new_zeros((*speed.shape, 2))
    )
    acceleration = torch.where(
        sensed[:, None], lagged(driven, torch.as_tensor(live.accel_lag_s), live.dt), driven
    )
    velocity = (
        torch.where(sensed, lagged(speed, torch.as_tensor(live.speed_lag_s), live.dt), speed)[
            ..., None
        ]
        * heading
    )
    # The simulator drives in the plane, and models read the ego and query the map around it in 3D. Every row stands
    # on the recorded ground under it, the height and up axis of its own ground match: the served rows can be far
    # ahead of or behind an ego that keeps a different pace on a slope. A row with no known ground has an unknown
    # height and is level. A row's forward axis lies on its ground along the simulated yaw seen from above (the yaw
    # of a recorded pose), and what moves in the plane moves along the ground.
    ground = float64(np.concatenate((live.height[..., None], live.up), -1))
    known = torch.isfinite(ground).all(-1)
    if not bool(known[:, current].all()):
        raise ValueError("no recorded ground is known under the simulated ego to drive at")
    up = torch.where(known[..., None], ground[..., 1:], float64([0.0, 0.0, 1.0]))
    axes = unit_poses(float64(live.pose[:, current]))[:, None, 2:4]
    up = torch.cat((rotate(up[..., :2], axes, inverse=True), up[..., 2:]), -1)
    matrices = yaw_matrix(float64(poses), torch.where(known, ground[..., 0], 0.0), up)
    up = matrices[..., :3, 2]
    mask = np.zeros(matrices.shape, dtype=bool)
    mask[..., 2, 3] = ~known.numpy()
    return (
        poses,
        np.ma.array(matrices.numpy(), mask=mask),
        on_ground(velocity, up).numpy().astype(np.float32),
        on_ground(rotate(acceleration, heading), up).numpy().astype(np.float32),
        (rate[..., None] * up).numpy(),
    )


def _live_ego(
    logged: EgoSequence,
    observed: T4Scene,
    live: LiveEgo,
    i: int,
    current: int,
    poses_3d: np.ma.MaskedArray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    angular: np.ndarray,
) -> EgoSequence:
    """Ego `i` of `live` over the observation's rows, in its own axes, with the shape of the recorded ego `logged`: its history poses `(H, 4, 4)`, velocities, accelerations and angular velocities `(H, 3)` (`_live_motion`) and steering, read through its steering bias on the rows up to `current`."""
    times = to_numpy(observed.timestamps_ns[: len(poses_3d)])
    return EgoSequence(
        poses_3d=poses_3d,
        velocities_3d=velocity,
        accelerations_3d=acceleration,
        angular_velocities_3d=angular,
        shape=logged.shape,
        turn_indicators=np.asarray(live.turns[i]),
        tire_steering_angles=np.asarray(live.steering[i])
        + np.where(np.arange(len(live.steering[i])) <= current, live.steering_bias_rad[i], 0.0),
        odometry_timestamps_ns=times,
        acceleration_timestamps_ns=times,
        tire_steering_timestamps_ns=times,
        turn_indicator_timestamps_ns=logged.turn_indicator_timestamps_ns,
    )


def _rebased_lidar(
    scene: T4Scene, origin: np.ndarray, simulated: np.ndarray
) -> list[Lidar | None] | None:
    """Return the sweeps of `scene` re-expressed row by row from the recorded ego's base_link to the simulated one.

    `simulated` `(H, 3)` `[x, y, yaw]` is the simulated ego, in the axes at `origin` `(3,)`
    `[x, y, yaw]` (in the Scene's own axes, where its recorded ego is). Heights are untouched; rows
    already there keep their sweep as it is.
    """
    if scene.lidar is None:
        return None
    if scene.ego is None or scene.ego.poses is None:
        raise ValueError("a LiDAR observation needs the recorded ego poses")
    recorded = xy_cos_sin_to_xy_yaw(
        pose_to_local(
            xy_yaw_to_xy_cos_sin(float64(np.ma.filled(to_numpy(scene.ego.poses), np.nan))),
            xy_yaw_to_xy_cos_sin(float64(origin)),
        )
    ).numpy()
    out: list[Lidar | None] = []
    for row, sweep in enumerate(scene.lidar):
        if sweep is None or sweep.lidar_pc is None:
            out.append(sweep)
            continue
        if not np.isfinite(recorded[row]).all():
            raise ValueError(f"row {row} has a LiDAR sweep but its recorded ego pose is unknown")
        # the sweep is in the recorded base_link; the simulated one sees it at the recorded pose in its own frame
        moved = pose_to_local(
            xy_yaw_to_xy_cos_sin(float64(recorded[row])),
            xy_yaw_to_xy_cos_sin(float64(simulated[row])),
        )
        if (moved - float64([0.0, 0.0, 1.0, 0.0])).abs().max() < 1e-9:
            out.append(sweep)
            continue
        data = np.ma.getdata(sweep.lidar_pc).copy()
        data[:, :2] = to_world(float64(data[:, :2]), moved[:2], moved[2:]).numpy()
        points = np.ma.array(data, mask=np.ma.getmask(sweep.lidar_pc))
        out.append(Lidar(points, sweep.timestamp_ns))
    return out
