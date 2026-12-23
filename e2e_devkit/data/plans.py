"""Ego plans on a time grid, and the recorded ego future of a Scene as one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from t4scene import PlanningOutput
from t4scene.data.array_ops import array_mask, to_numpy

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.geometry.angles import unwrap_yaws, xy_cos_sin_to_xy_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.polylines import (
    interpolate_at_frames,
    interpolate_between,
    interpolate_poses,
    poses_at_times,
    segment_lengths,
)
from e2e_devkit.geometry.transforms import pose_to_local

if TYPE_CHECKING:
    from t4scene import T4Scene


def plan_horizon_ns(plan: PlanningOutput) -> int:
    """The time of the last pose of `plan` after its anchor."""
    return int(plan.poses.shape[1]) * int(plan.interval_ns)


def resample_poses(
    poses: torch.Tensor,
    interval_ns: int,
    count: int,
    target_interval_ns: int,
    *,
    extrapolate: bool = False,
) -> torch.Tensor:
    """The poses `(B, N, 3)` `[x, y, yaw]` on the grid of `count` poses `target_interval_ns` apart.

    The input poses are `interval_ns` apart after the anchor. The result is `(B, count, 3)`, by
    `geometry.polylines.poses_at_times`: positions are linear, yaws are unwrapped from the anchor,
    and the anchor is a known knot at time zero. A grid reaching beyond the poses holds the last
    pose unless `extrapolate`.
    """
    # Keep both relative grids in ns. Rounding to seconds can flip low-speed decisions.
    times = (
        torch.arange(1, count + 1, dtype=torch.float64, device=poses.device) * target_interval_ns
    )
    return poses_at_times(poses, interval_ns, times, extrapolate=extrapolate)


def _require_horizon(plan: PlanningOutput, count: int, interval_ns: int, extrapolate: bool) -> None:
    if count * interval_ns > plan_horizon_ns(plan) and not extrapolate:
        raise ValueError(
            "cannot resample a plan beyond its horizon: "
            f"source={ns_to_s(plan_horizon_ns(plan)):g}s, target={ns_to_s(count * interval_ns):g}s"
        )


def resample_plan(
    plan: PlanningOutput, count: int, interval_ns: int, *, extrapolate: bool = False
) -> PlanningOutput:
    """`plan` with every candidate on the grid of `count` poses `interval_ns` apart.

    The candidates are resampled as `resample_poses` does.

    A grid reaching beyond the plan is refused unless `extrapolate`, which would change what the
    plan means.
    """
    return resample_plans([plan], count, interval_ns, extrapolate=extrapolate)[0]


def resample_plans(
    plans: Sequence[PlanningOutput], count: int, interval_ns: int, *, extrapolate: bool = False
) -> list[PlanningOutput]:
    """`resample_plan` of each plan.

    Plans of one source grid, pose count, type and device are resampled in one call. The first plan
    reaching beyond the grid is refused before any is resampled.
    """
    for plan in plans:
        _require_horizon(plan, count, interval_ns, extrapolate)
    resampled = list(plans)
    groups: dict[tuple, list[tuple[int, torch.Tensor]]] = {}
    for index, plan in enumerate(plans):
        if plan.interval_ns == interval_ns and plan.poses.shape[1] == count:
            continue
        # A tensor plan keeps its dtype, device and graph; an array one is resampled in float64.
        tensor = isinstance(plan.poses, torch.Tensor)
        poses = plan.poses if isinstance(plan.poses, torch.Tensor) else float64(plan.poses)
        key = (tensor, int(plan.interval_ns), *poses.shape[1:], poses.dtype, poses.device)
        groups.setdefault(key, []).append((index, poses))
    for (tensor, source_ns, *_), members in groups.items():
        poses = resample_poses(
            torch.cat([source for _, source in members]),
            source_ns,
            count,
            interval_ns,
            extrapolate=extrapolate,
        )
        motion = _resample_motion(plans, members, source_ns, count, interval_ns)
        for (index, _), own in zip(
            members, poses.split([len(source) for _, source in members]), strict=True
        ):
            plan = plans[index]
            resampled[index] = PlanningOutput(
                plan.timestamp_ns,
                interval_ns,
                own if tensor else own.numpy(),
                plan.scores,
                plan.turn_indicator,
                **motion.get(index, {}),
            )
    return resampled


def _resample_motion(plans, members, source_ns, count, interval_ns):
    """Batch optional scalar targets by array type. Hold the first and last knot outside the grid."""
    columns = {}
    for index, _ in members:
        plan = plans[index]
        for name in ("longitudinal_velocity_mps", "acceleration_mps2", "front_wheel_angle_rad"):
            values = getattr(plan, name)
            if values is None:
                continue
            tensor = isinstance(values, torch.Tensor)
            column = values if tensor else float64(values)
            columns.setdefault((tensor, column.device, column.dtype), []).append(
                (index, name, column)
            )
    targets = {}
    for (tensor, device, _), group in columns.items():
        values = torch.cat([v for _, _, v in group])
        places = (
            torch.arange(1, count + 1, device=device, dtype=torch.float64) * interval_ns / source_ns
            - 1
        )
        lengths = torch.full((len(values),), values.shape[1], device=device)
        sampled = interpolate_at_frames(values[..., None], places.expand(len(values), -1), lengths)[
            ..., 0
        ]
        for (index, name, _), rows in zip(
            group, sampled.split([len(v) for _, _, v in group]), strict=True
        ):
            targets.setdefault(index, {})[name] = rows if tensor else rows.numpy()
    return targets


def _checked_poses(values: np.ndarray | torch.Tensor | None) -> np.ndarray | torch.Tensor:
    if values is None:
        raise ValueError("ego poses are required for trajectory evaluation")
    if torch.is_tensor(values):
        if not values.isfinite().all():
            raise ValueError("trajectory evaluation requires finite ego poses")
        return values
    if array_mask(values).any() or not np.isfinite(values).all():
        raise ValueError("trajectory evaluation requires finite, unmasked ego poses")
    return np.asarray(values, dtype=np.float64)


def history_poses(scene: T4Scene) -> np.ndarray | torch.Tensor:
    selection = slice(None, scene.current_index + 1)
    if scene.ego is None or not _ego_available(scene, selection):
        return _checked_poses(None)
    poses = scene.ego.poses
    return _checked_poses(None if poses is None else poses[selection])


def _ego_available(scene: T4Scene, selection: slice) -> bool:
    return scene.ego is not None and (
        scene.ego.available is None or bool(scene.ego.available[selection].all())
    )


def _ego_groups(scenes: Sequence[T4Scene]) -> list[list[int]]:
    """The indices of `scenes` grouped by ego row count and pose type.

    The Scenes of a group are the ones `_ego_samples` reads together.
    """
    groups: dict[tuple, list[int]] = {}
    for index, scene in enumerate(scenes):
        if scene.ego is None or scene.ego.poses_3d is None:
            raise ValueError("ego poses are required for trajectory evaluation")
        matrices = scene.ego.poses_3d
        groups.setdefault((len(matrices), str(matrices.dtype)), []).append(index)
    return list(groups.values())


def _distinct_known(seconds: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Which rows `(N, T)` of `_ego_samples` are known observations at a new time.

    A row repeating the time of the row before is not.
    """
    keep = np.arange(seconds.shape[1]) < count[:, None]
    keep[:, 1:] &= seconds[:, 1:] != seconds[:, :-1]
    return keep


def _ego_interpolation_samples(scene: T4Scene) -> tuple[np.ndarray, np.ndarray]:
    """Available ego observations on their own clock, relative to the Scene anchor."""
    if scene.ego is None or scene.ego.poses_3d is None:
        raise ValueError("ego poses are required for trajectory evaluation")
    seconds, poses, count = _ego_samples([scene])
    keep = _distinct_known(seconds, count)[0]
    return seconds[0, keep], poses[0, keep]


def _ego_samples(scenes: list[T4Scene]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ego observations of Scenes of one row count T and pose type, read together.

    Returns the seconds `(N, T)` of each observation on its own clock relative to its Scene's
    anchor, the planar poses `(N, T, 3)` with the yaw unwrapped, and the count `(N,)` of each
    Scene's known observations. The known ones come first, in time order; the rows after them are
    filler. One planar conversion and one yaw unwrap serve all the Scenes.
    """
    from t4scene.data.ego import planar_pose

    matrices: list[np.ma.MaskedArray] = [
        np.ma.asarray(to_numpy(scene.ego.poses_3d, detach=True, copy_arrays=False))  # type: ignore[union-attr]
        for scene in scenes
    ]
    masked = any(np.ma.is_masked(value) for value in matrices)
    stacked = np.ma.stack(matrices) if masked else np.stack([value.data for value in matrices])
    values = np.ma.asarray(planar_pose(stacked))
    valid = ~array_mask(values).any(axis=-1) & np.isfinite(values.data).all(axis=-1)
    times = np.empty(valid.shape, dtype=np.int64)
    for row, scene in enumerate(scenes):
        ego = scene.ego
        if ego is None:
            raise ValueError("ego poses are required for trajectory evaluation")
        if ego.available is not None:
            valid[row] &= to_numpy(ego.available, copy_arrays=False)
        component_times = to_numpy(ego.odometry_timestamps_ns, copy_arrays=False)
        if component_times is None or array_mask(component_times).all():
            # Prepared Scenes may supply only their exported row axis. This is an
            # evaluation convention; no component timestamp is populated from it.
            times[row] = to_numpy(scene.timestamps_ns, copy_arrays=False)
        else:
            valid[row] &= ~array_mask(component_times)
            source_times = np.asarray(component_times)
            if source_times.dtype.kind != "i":
                raise ValueError("ego timestamps must contain signed integer nanoseconds")
            times[row] = source_times
    count = valid.sum(axis=1)
    if not count.all():
        raise ValueError("trajectory evaluation requires known ego poses and times")
    last = np.iinfo(np.int64).max
    order = np.argsort(np.where(valid, times, last), axis=1, kind="stable")
    times = np.take_along_axis(times, order, axis=1)
    poses = np.take_along_axis(np.asarray(values.data, dtype=np.float64), order[..., None], axis=1)
    known = np.arange(valid.shape[1]) < count[:, None]
    repeated = (times[:, 1:] == times[:, :-1]) & known[:, 1:]
    if np.any(repeated & np.any(poses[:, 1:] != poses[:, :-1], axis=-1)):
        raise ValueError("conflicting ego poses share the same timestamp")
    anchors = np.array(
        [int(scene.timestamps_ns[scene.current_index]) for scene in scenes], dtype=np.int64
    )
    # Integer subtraction before float conversion preserves epoch-sized ns offsets.
    seconds = ns_to_s(times - anchors[:, None])
    poses[~known] = 0.0
    poses[..., 2] = unwrap_yaws(float64(poses[..., 2])).numpy()
    return seconds, poses, count


def _interpolated_anchor(seconds: np.ndarray, poses: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The poses `(N, 3)` at time zero of observations `(N, T, 3)` at `seconds` `(N, T)`.

    The first `count` `(N,)` observations of each row are known and in time order with continuous
    yaws (`_ego_samples`). The pose is linear between the last one not after zero and the next, by
    `geometry.polylines.interpolate_between`.
    """
    rows = np.arange(len(count))[:, None]
    if np.any(seconds[:, 0] > 0) or np.any(seconds[rows[:, 0], count - 1] < 0):
        raise ValueError("ego observations do not support the Scene anchor time")
    known = np.arange(seconds.shape[1]) < count[:, None]
    left = (known & (seconds <= 0)).sum(axis=1, keepdims=True) - 1
    pair = np.minimum(left + np.arange(2), count[:, None] - 1)
    times = torch.from_numpy(seconds[rows, pair])
    knots = torch.from_numpy(poses[rows, pair])
    return interpolate_between(times[:, :1], times[:, 1:], knots[:, 0], knots[:, 1], 0.0).numpy()


def _kept_rows(seconds: np.ndarray, poses: np.ndarray, keep: np.ndarray) -> tuple:
    """The times `(N, T)` and poses `(N, T, 3)` of the rows `keep` `(N, T)` marks.

    Both are float64 tensors.

    The kept rows come first and in order; each row's remainder repeats its last kept one.
    """
    slots = np.minimum(np.arange(keep.shape[1]), keep.sum(axis=1)[:, None] - 1)
    order = np.take_along_axis(np.argsort(~keep, axis=1, kind="stable"), slots, axis=1)
    return (
        float64(np.take_along_axis(seconds, order, axis=1)),
        float64(np.take_along_axis(poses, order[..., None], axis=1)),
    )


def anchor_ego_poses(scenes: list[T4Scene]) -> np.ndarray:
    """The ego pose `[x, y, yaw]` `(N, 3)` at each Scene's anchor.

    The pose is interpolated without changing observed data.

    The Scenes of one row count and pose type are read together.
    """
    out = np.empty((len(scenes), 3))
    for indices in _ego_groups(scenes):
        out[indices] = _interpolated_anchor(*_ego_samples([scenes[index] for index in indices]))
    return out


def anchor_ego_pose(scene: T4Scene) -> np.ndarray:
    """Interpolate the ego pose at the Scene anchor without changing observed data."""
    return anchor_ego_poses([scene])[0]


def past_record(seconds: np.ndarray | float, last: np.ndarray | float) -> np.ndarray:
    """Whether each time is after the ``last`` recorded one, both in seconds from the anchor.

    Equivalent decimal seconds can differ by one float ULP after multiplication, which is allowed.
    """
    return np.asarray(seconds > np.nextafter(last, np.inf))


def recorded_future_horizon(scene: T4Scene) -> float:
    """Seconds of supported ego observations after the Scene anchor."""
    times, poses = _ego_interpolation_samples(scene)
    _interpolated_anchor(times[None], poses[None], np.array([len(times)]))
    return float(times[-1])


def validate_scene_sampling(scene: T4Scene, interval_ns: int | None = None) -> float:
    """Return the Scene interval in seconds, optionally checking a prediction uses that grid.

    The axis must contain at least two rows, which may both be history/current
    rows. A prediction may extend beyond recorded future rows; this check neither
    requires future ground truth nor resamples the prediction.
    """
    scene_ns = scene_step_ns(scene)
    if interval_ns is not None and interval_ns != scene_ns:
        raise ValueError("prediction sampling interval must match the Scene time grid")
    return ns_to_s(scene_ns)


def future_plan(
    scene: T4Scene,
    count: int,
    interval_ns: int | None = None,
    *,
    current_ego_local: bool = False,
) -> PlanningOutput:
    """The recorded ego future of a Scene as one candidate plan of `count` poses.

    The poses are `interval_ns` apart after the anchor (default the Scene's interval).

    Ego odometry timestamps locate the observations; the current Scene timestamp is prediction
    time zero. Unknown observation rows are omitted without substituting Scene timestamps. If all
    ego times are absent, the prepared Scene axis is used. No requested time may extend beyond the
    available observations. An explicit grid can query other ground-truth times, such as a single
    FDE horizon; this is not model-output adaptation. ``current_ego_local`` expresses the poses in
    the interpolated ego pose at the Scene anchor.
    """
    if interval_ns is None:
        interval_ns = scene_step_ns(scene)
    return future_plans([scene], count, interval_ns, current_ego_local=current_ego_local)[0]


def future_plans(
    scenes: Sequence[T4Scene],
    count: int,
    interval_ns: int,
    *,
    current_ego_local: bool = False,
) -> list[PlanningOutput]:
    """The `future_plan` of each Scene, their recorded futures read together (`future_poses`)."""
    poses = future_poses(scenes, count, interval_ns, current_ego_local=current_ego_local)
    return [
        PlanningOutput(int(scene.timestamps_ns[scene.current_index]), interval_ns, future[None])
        for scene, future in zip(scenes, poses, strict=True)
    ]


def future_poses(
    scenes: Sequence[T4Scene],
    count: int,
    interval_ns: int,
    *,
    current_ego_local: bool = False,
) -> np.ndarray:
    """The recorded future `(B, count, 3)` of each Scene.

    It holds `count` poses `interval_ns` apart after the anchor.

    It is what `future_plan` returns per Scene. The Scenes of one `_ego_groups` group are read and
    moved to their anchors together.
    """

    for scene in scenes:
        validate_scene_sampling(scene)
    target_times = np.arange(1, count + 1, dtype=np.float64) * ns_to_s(interval_ns)
    out = np.empty((len(scenes), count, 3), dtype=np.float64)
    for indices in _ego_groups(scenes):
        seconds, poses, known = _ego_samples([scenes[index] for index in indices])
        origins = _interpolated_anchor(seconds, poses, known)
        last = seconds[np.arange(len(known)), known - 1]
        if past_record(target_times[-1], last).any():
            raise ValueError("ego observations do not support the requested future times")
        if current_ego_local:
            poses = xy_cos_sin_to_xy_yaw(
                pose_to_local(
                    xy_yaw_to_xy_cos_sin(float64(poses)),
                    xy_yaw_to_xy_cos_sin(float64(origins))[:, None],
                )
            ).numpy()
        times, kept = _kept_rows(seconds, poses, _distinct_known(seconds, known))
        out[indices] = interpolate_poses(
            times, kept, float64(target_times).expand(len(times), -1)
        ).numpy()
    return out


PLAN_WIDTH = 7
"""The columns of a published plan: `[x, y, cos, sin, speed, acceleration, front wheel angle]`."""


def published_predictions(
    outputs: Sequence[PlanningOutput], tick_ns: int, device: torch.device
) -> torch.Tensor:
    """Publish each selected candidate on a common tick grid, batched by grid and available fields."""
    if not outputs:
        raise ValueError("publishing requires a nonempty batch of plans")
    steps = plan_horizon_ns(outputs[0]) // tick_ns
    if not steps:
        raise ValueError("a replay plan must cover at least one tick")
    groups: dict[tuple, list[int]] = {}
    for row, plan in enumerate(outputs):
        if plan_horizon_ns(plan) // tick_ns != steps:
            raise ValueError("every replay plan in a batch must cover the same number of ticks")
        # Optional columns may use different backends even for matching poses.
        fields = (
            plan.poses,
            plan.longitudinal_velocity_mps,
            plan.acceleration_mps2,
            plan.front_wheel_angle_rad,
        )
        sources = tuple(
            None if v is None else (v.device if isinstance(v, torch.Tensor) else type(v), v.dtype)
            for v in fields
        )
        key = (plan.interval_ns, plan.poses.shape[1], sources)
        groups.setdefault(key, []).append(row)
    ordered, batches = [], []
    for (interval, *_), rows in groups.items():
        # Resampling is local to each candidate. Stack the selected candidates
        # on a relative clock so no absolute timestamps enter floating point.
        selected = PlanningOutput(
            0,
            interval,
            # The placed executor thresholds metre-scale differences after interpolation.
            # Preserve the original replay grid's float64 pose arithmetic.
            _selected([outputs[i].poses for i in rows], device, dtype=torch.float64),
            longitudinal_velocity_mps=_selected(
                [outputs[i].longitudinal_velocity_mps for i in rows], device
            ),
            acceleration_mps2=_selected([outputs[i].acceleration_mps2 for i in rows], device),
            front_wheel_angle_rad=_selected(
                [outputs[i].front_wheel_angle_rad for i in rows], device
            ),
        )
        sampled = resample_plan(selected, steps, tick_ns)
        published = published_plans(
            xy_yaw_to_xy_cos_sin(cast(torch.Tensor, sampled.poses)),
            ns_to_s(tick_ns),
            speed=cast(torch.Tensor | None, sampled.longitudinal_velocity_mps),
            acceleration=cast(torch.Tensor | None, sampled.acceleration_mps2),
            front_wheel_angle=cast(torch.Tensor | None, sampled.front_wheel_angle_rad),
        )
        if len(groups) == 1:
            return published
        ordered.extend(rows)
        batches.append(published)
    return torch.cat(batches).index_select(0, torch.as_tensor(ordered, device=device).argsort())


def _selected(values, device, *, dtype=None):
    """Collect candidate zero of each input on the simulator device, with one transfer per column."""
    if values[0] is None:
        return None
    selected = [value[0] for value in values]
    if torch.is_tensor(selected[0]):
        batch = torch.stack(selected)
    else:
        batch = torch.from_numpy(np.stack(selected))
    return batch.to(device=device, dtype=dtype or torch.promote_types(batch.dtype, torch.float32))


def published_plans(
    plans: torch.Tensor,
    dt: float,
    *,
    speed: torch.Tensor | None = None,
    acceleration: torch.Tensor | None = None,
    front_wheel_angle: torch.Tensor | None = None,
) -> torch.Tensor:
    """Publish local poses (B,T,4) and optional motion (B,T) as [x,y,cos,sin,speed,acceleration,front wheel angle].

    Absent speed uses segment distance from the preceding pose (the origin
    for the first). Absent acceleration uses the resulting speed's forward
    difference and zero at the end. Absent front wheel angle defaults to zero.
    """
    if speed is None:
        points = torch.nn.functional.pad(plans[..., :2], (0, 0, 1, 0))
        speed = segment_lengths(points) / dt
    if acceleration is None:
        acceleration = torch.cat(
            ((speed[:, 1:] - speed[:, :-1]) / dt, torch.zeros_like(speed[:, :1])), dim=1
        )
    if front_wheel_angle is None:
        front_wheel_angle = torch.zeros_like(speed)
    return torch.cat(
        (plans[..., :4], torch.stack((speed, acceleration, front_wheel_angle), dim=-1)),
        dim=-1,
    )
