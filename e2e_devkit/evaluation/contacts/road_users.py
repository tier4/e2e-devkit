"""The ego and road users of a Scene as tensors, shared by closed-loop evaluators.

``scene_ego`` reads the ego: poses, box corners, speeds and the ``StateIndex``
state rows the collision kernels take (``scene_ego_poses``: only its poses and
shape, with the same checks); ``scene_window_rows`` checks a recording's episode
rows. ``scene_road_users`` reads the road users by track ID through
``data.scene_boxes.sequence_row_boxes`` and lays them out once as padded tensors in the layout
of ``contacts.collisions.TrackTensors``, on the evaluator's device. A road
user's ``TrackedObjectType`` comes from ``object_kinds.ROAD_USER_TYPES``.
``RoadUsers.counted`` keeps the road users an evaluator judges: those not
ignored and seen on enough rows.

Ticks index the Scene's rows; coordinates are Scene axes.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.ego import EgoShape

from e2e_devkit.common.validation import require_int
from e2e_devkit.data.scene_boxes import row_values, sequence_row_boxes, track_id_codes
from e2e_devkit.data.scene_times import scene_step_s
from e2e_devkit.evaluation.contacts.collisions import TrackTensors
from e2e_devkit.evaluation.object_kinds import ROAD_USER_TYPES, track_kinds
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import box_corners, ego_box_params, ego_shape_corners
from e2e_devkit.sim.kinematics import speed_mps
from e2e_devkit.sim.proposals.enums import StateIndex


def _check_shapes(owner: str, shapes: Mapping[str, tuple[torch.Tensor, tuple[int, ...]]]) -> None:
    """Raise ValueError naming every field whose shape differs from the expected one."""
    wrong = [
        f"{name} {tuple(value.shape)} (expected {expected})"
        for name, (value, expected) in shapes.items()
        if tuple(value.shape) != expected
    ]
    if wrong:
        raise ValueError(f"{owner} has fields of the wrong shape: " + ", ".join(wrong))


@dataclass(frozen=True)
class EgoTensors:
    """The ego of a Scene, float64 on one device.

    poses `(T, 3)`: x, y and yaw of the pose reference (the rear axle). corners
    `(T, 4, 2)`: the box, front-left, rear-left, rear-right, front-right. speeds
    `(T,)`: m/s. states `(T, 11)`: ``StateIndex`` rows (position, heading and the
    planar velocity; the rest zero). rear_bumper_m: the rear bumper's signed
    offset ahead of the pose. Fields of other shapes raise ValueError.
    """

    poses: torch.Tensor
    corners: torch.Tensor
    speeds: torch.Tensor
    states: torch.Tensor
    rear_bumper_m: float

    def __post_init__(self) -> None:
        ticks = self.poses.shape[0]
        shapes = {
            "poses": (self.poses, (ticks, 3)),
            "corners": (self.corners, (ticks, 4, 2)),
            "speeds": (self.speeds, (ticks,)),
            "states": (self.states, (ticks, StateIndex.size())),
        }
        _check_shapes("EgoTensors", shapes)


@dataclass(frozen=True)
class RoadUsers:
    """Road users in the padded layout of ``contacts.collisions.TrackTensors``.

    track_ids: one per column. types `(A,)`: ``int(TrackedObjectType)``. xy `(T, A, 2)`
    box centres, yaw `(T, A)`, corners `(T, A, 4, 2)` and valid `(T, A)`, a bool mask;
    a column is zero where it is not valid. Fields of other shapes raise ValueError.
    """

    track_ids: tuple[str, ...]
    types: torch.Tensor
    xy: torch.Tensor
    yaw: torch.Tensor
    corners: torch.Tensor
    valid: torch.Tensor

    def __post_init__(self) -> None:
        if self.valid.dtype != torch.bool or self.valid.ndim != 2:
            raise ValueError(
                "RoadUsers.valid must be a bool (T, A) mask,"
                f" got {self.valid.dtype} {tuple(self.valid.shape)}"
            )
        ticks, roads = self.valid.shape
        if len(self.track_ids) != roads:
            raise ValueError(f"RoadUsers has {len(self.track_ids)} track_ids for {roads} columns")
        shapes = {
            "types": (self.types, (roads,)),
            "xy": (self.xy, (ticks, roads, 2)),
            "yaw": (self.yaw, (ticks, roads)),
            "corners": (self.corners, (ticks, roads, 4, 2)),
        }
        _check_shapes("RoadUsers", shapes)

    def columns(self, indices: Sequence[int]) -> RoadUsers:
        """The road users at `indices`, in that order."""
        index = torch.as_tensor(list(indices), dtype=torch.long, device=self.valid.device)
        return RoadUsers(
            track_ids=tuple(self.track_ids[i] for i in indices),
            types=self.types[index],
            xy=self.xy[:, index],
            yaw=self.yaw[:, index],
            corners=self.corners[:, index],
            valid=self.valid[:, index],
        )

    def counted(self, ignored_track_ids: Collection[str], min_rows: int) -> RoadUsers:
        """Return the road users not in `ignored_track_ids` and seen on at least `min_rows` rows, in column order."""
        ignored = set(ignored_track_ids)
        # Compared on the host: a `min_rows` beyond int64 would overflow a tensor comparison.
        seen = self.valid.sum(dim=0).tolist()
        return self.columns(
            [
                column
                for column, track_id in enumerate(self.track_ids)
                if track_id not in ignored and seen[column] >= min_rows
            ]
        )

    def track_tensors(self) -> TrackTensors:
        """As collision-kernel tracks: every road user an agent (its speed is passed per tick)."""
        count = len(self.track_ids)
        device = self.valid.device
        return TrackTensors(
            corners=self.corners,
            valid=self.valid,
            is_agent_instance=torch.ones(count, dtype=torch.bool, device=device),
            velocity=torch.zeros(count, dtype=self.xy.dtype, device=device),
            is_agent_type=torch.ones(count, dtype=torch.bool, device=device),
        )


def _corners(
    xy: torch.Tensor,
    yaw: torch.Tensor,
    offset: float | torch.Tensor,
    length: float | torch.Tensor,
    width: float | torch.Tensor,
) -> torch.Tensor:
    """``geometry.boxes.box_corners`` for centre / pose positions `(..., 2)` and yaws `(...)`."""
    pose = torch.cat((xy, yaw_to_cos_sin(yaw)), dim=-1)
    sizes = [
        torch.as_tensor(value, dtype=xy.dtype, device=xy.device)
        for value in (offset, length, width)
    ]
    shape = pose.shape[:-1]
    flat = box_corners(pose.reshape(-1, 4), *(size.expand(shape).reshape(-1) for size in sizes))
    return flat.reshape(*shape, 4, 2)


def scene_ego_poses(scene: T4Scene) -> tuple[np.ndarray, EgoShape | None]:
    """The ego's poses `(T, 3)` (x, y, yaw), checked known on every row of the Scene, and its shape."""
    if scene.ego is None or scene.ego.poses is None:
        raise ValueError("the Scene has no ego poses")
    poses, missing = row_values(scene.ego.poses)
    if poses.shape != (len(scene.timestamps_ns), 3) or missing.any():
        raise ValueError("the Scene needs a known ego pose on every row")
    if scene.ego.available is not None and not np.asarray(scene.ego.available, dtype=bool).all():
        raise ValueError("the Scene needs a known ego pose on every row")
    return poses, scene.ego.shape


def scene_window_rows(window_rows: int | None, rows: int) -> int:
    """The scene window's rows of a recording of `rows` rows: every row by default, else from 2 to `rows`."""
    window = rows if window_rows is None else require_int(window_rows, "window_rows")
    if not 2 <= window <= rows:
        raise ValueError("window_rows must hold at least two and at most the recorded rows")
    return window


def scene_ego(scene: T4Scene, device: torch.device) -> EgoTensors:
    """The ego, with its speed from the Scene's velocities when every row has one.

    Without them the speed comes from the position steps
    (``sim.kinematics.speed_mps``).
    """
    poses, shape = scene_ego_poses(scene)
    offset, length, _ = ego_box_params(shape)
    velocities = getattr(scene.ego, "velocities", None)
    speeds = None
    if velocities is not None:
        values, unknown = row_values(velocities)
        if values.ndim == 2 and values.shape[0] == len(poses) and not unknown.any():
            speeds = np.hypot(values[:, 0], values[:, 1])
    if speeds is None:
        speeds = speed_mps(float64(poses[:, :2]), interval_s=scene_step_s(scene)).numpy()
    pose = torch.from_numpy(poses).to(device)
    speed = torch.from_numpy(np.asarray(speeds, dtype=np.float64)).to(device)
    states = torch.zeros(len(poses), 11, dtype=torch.float64, device=device)
    states[:, StateIndex.X] = pose[:, 0]
    states[:, StateIndex.Y] = pose[:, 1]
    states[:, StateIndex.HEADING] = pose[:, 2]
    states[:, StateIndex.VELOCITY_X : StateIndex.VELOCITY_Y + 1] = speed[:, None] * yaw_to_cos_sin(
        pose[:, 2]
    )
    return EgoTensors(
        poses=pose,
        corners=ego_shape_corners(pose, shape),
        speeds=speed,
        states=states,
        rear_bumper_m=offset - length / 2,
    )


def scene_road_users(
    scene: T4Scene,
    *,
    min_side_m: float,
    device: torch.device,
) -> RoadUsers:
    """Road users of a Scene by track ID, one column each in order of first appearance.

    Each row is read as ``data.scene_boxes.row_boxes`` does, the closed loop's reader too: boxes and
    cylinders contribute footprints, polygons are left out, and a track ID seen twice on one row
    is refused. A road user is a box with a track ID whose category is a road user's
    (`ROAD_USER_TYPES`); a row with any unavailable value or no category is skipped.
    A road user's type is its most frequent one (``object_kinds.track_kinds``); box sides
    are clamped to `min_side_m`.
    """
    if scene.annotations is None:
        raise ValueError("road users need annotations")
    ticks = len(scene.timestamps_ns)
    found, tick = sequence_row_boxes(scene.annotations)
    seen = found.label >= 0
    names, codes = track_id_codes(
        [i for i, keep in zip(found.track_ids, seen, strict=True) if keep]
    )
    tick, label = tick[seen], found.label[seen]
    # One column per track with a road user's category, in order of its first row.
    _, first, owner = np.unique(codes, return_index=True, return_inverse=True)
    categories = np.array(sorted(ROAD_USER_TYPES))
    road = np.isin(label, categories)
    kept = np.bincount(owner, weights=road, minlength=len(names)) > 0
    columns = np.flatnonzero(kept)[np.argsort(first[kept], kind="stable")]
    column_of = np.full(len(names), -1, dtype=np.int64)
    column_of[columns] = np.arange(len(columns))
    count = len(columns)
    column = column_of[owner]
    take = column >= 0
    tick, column, label = tick[take], column[take], label[take]
    xy = np.zeros((ticks, count, 2))
    yaw = np.zeros((ticks, count))
    length = np.zeros((ticks, count))
    width = np.zeros((ticks, count))
    valid = np.zeros((ticks, count), dtype=bool)
    xy[tick, column] = found.xy[seen][take]
    yaw[tick, column] = found.heading[seen][take]
    length[tick, column] = np.maximum(found.length[seen][take], min_side_m)
    width[tick, column] = np.maximum(found.width[seen][take], min_side_m)
    valid[tick, column] = True
    kinds_chosen = track_kinds(column, label, count)
    centres = torch.from_numpy(xy).to(device)
    yaws = torch.from_numpy(yaw).to(device)
    observed_valid = torch.from_numpy(valid).to(device)
    corners = _corners(
        centres,
        yaws,
        0.0,
        torch.from_numpy(length).to(device),
        torch.from_numpy(width).to(device),
    )
    return RoadUsers(
        track_ids=tuple(names[column] for column in columns.tolist()),
        types=torch.as_tensor(kinds_chosen, dtype=torch.long, device=device),
        xy=centres,
        yaw=yaws,
        corners=torch.where(observed_valid[..., None, None], corners, 0.0),
        valid=observed_valid,
    )
