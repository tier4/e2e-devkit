"""Re-centring of prepared model tensors onto a new ego pose, distance to the recorded path, and the ego state layout `[x, y, cos, sin, speed, steering, yaw_rate]`."""

from __future__ import annotations

import math

import torch

from e2e_devkit.geometry.angles import turn
from e2e_devkit.geometry.segments import nearest_segment
from e2e_devkit.geometry.transforms import columns_to_local

POSE_KEYS = (
    "ego_agent_past",
    "ego_agent_future",
    "neighbor_agents_past",
    "neighbor_agents_future",
    "goal_pose",
)
LANE_KEYS = ("lanes", "route_lanes")
POINT_KEYS = ("intersection_area", "stop_lines", "road_borders")
EGO_SPEED_INDEX = 4
EGO_STEERING_INDEX = 5
EGO_YAW_RATE_INDEX = 6
EGO_STATE_CHANNELS = 7
LANE_CHANNELS = 6
"""Channels of model-input lanes: the centre point and the offsets from it to the left and right boundaries."""


def recorded_path_deviation(
    pose: torch.Tensor,
    route_poses: torch.Tensor,
    frame_counts: torch.Tensor,
    index: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the distance `(B,)` from each ego `(B, 4)` to its recorded path `(B, F, 4)` (poses `[x, y, cos, sin]`), and the first frame `(B,)` of the nearest segment.

    Only frames within `window` of frame `index` `(B,)` count, over path segments heading within 90
    degrees of the ego (a segment the recording did not move along takes its recorded heading).
    Without such a segment the distance is infinite and the frame -1.
    """
    offsets = torch.arange(-window, window + 1, device=index.device)
    frames = index[:, None] + offsets
    recorded = (frames >= 0) & (frames < frame_counts[:, None])
    index = frames.clamp(0, route_poses.shape[1] - 1)[..., None]
    points = route_poses.gather(1, index.expand(-1, -1, route_poses.shape[-1]))
    starts, ends = points[:, :-1, :2], points[:, 1:, :2]
    steps = ends - starts
    moving = (steps.square().sum(-1) > 1e-12)[..., None]
    heading = torch.where(moving, steps, points[:, :-1, 2:4])
    facing = turn(pose[:, None, 2:4], heading).abs() <= math.pi / 2.0
    nearest, _, distance = nearest_segment(
        pose[:, None, :2], starts, ends, valid=recorded[:, :-1] & recorded[:, 1:] & facing
    )
    distance = distance[:, 0]
    frame = torch.where(torch.isfinite(distance), frames.gather(1, nearest)[:, 0], -1)
    return distance, frame


def recorded_ground_match(
    pose: torch.Tensor,
    route_poses: torch.Tensor,
    frame_counts: torch.Tensor,
    arc: torch.Tensor,
    match: torch.Tensor,
    reach_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return, for each ego `(B, 4)` on its recorded path `(B, F, 4)`, the first frame `(B,)` of its nearest segment, and where its foot falls along it `(B,)`.

    The segments searched are those within `reach_m` of arc length `arc` `(B, F)` from the previous
    match, frame `match` `(B,)`, whatever the ego's heading. The foot goes from 0 at that frame to 1
    at the next. The previous match's own segment is always among them in an episode of two or more
    recorded frames; without one, the frame is -1.
    """
    frames = torch.arange(route_poses.shape[1], device=match.device).expand(len(match), -1)
    recorded = frames < frame_counts[:, None]
    center = arc.gather(1, match[:, None])
    within = (arc[:, 1:] >= center - reach_m) & (arc[:, :-1] <= center + reach_m)
    nearest, along, distance = nearest_segment(
        pose[:, None, :2],
        route_poses[:, :-1, :2],
        route_poses[:, 1:, :2],
        valid=recorded[:, :-1] & recorded[:, 1:] & within,
    )
    frame = torch.where(torch.isfinite(distance[:, 0]), nearest[:, 0], -1)
    return frame, along[:, 0].clamp(0.0, 1.0)


def recenter(batch: dict[str, torch.Tensor], position: torch.Tensor, heading: torch.Tensor) -> None:
    """Replace every spatial tensor of `batch` by its re-expression about the new origins `(B, 2)` facing `(B, 2)` `[cos, sin]`.

    All-zero pose rows and all-zero polylines stay zero. Every point of a polyline with any data
    moves, a point at the origin included.
    """
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def moved(
        values: torch.Tensor, points: tuple[int, ...], vectors: tuple[int, ...]
    ) -> torch.Tensor:
        return columns_to_local(
            values, _expand(position, values), _expand(heading, values), points, vectors
        )

    for key in POSE_KEYS:
        if key in batch:
            values = batch[key]
            valid = (torch.count_nonzero(values[..., :4], dim=-1) > 0)[..., None]
            batch[key] = moved(values, (0,), (2,)).masked_fill_(~valid, 0)
    for key in LANE_KEYS:
        if key in batch:
            values = batch[key]
            valid = (torch.count_nonzero(values, dim=(-2, -1)) > 0)[..., None, None]
            batch[key] = moved(values, (0,), (2, 4)).masked_fill_(~valid, 0)
    for key in POINT_KEYS:
        if key in batch:
            values = batch[key]
            valid = (torch.count_nonzero(values, dim=(-2, -1)) > 0)[..., None, None]
            batch[key] = moved(values, (0,), ()).masked_fill_(~valid, 0)


def check_schema(frame: dict[str, torch.Tensor]) -> None:
    """Reject prepared tensors that are not model-input tensors: a full 7-channel ego history, `[x, y, cos, sin, ...]` poses and 6-channel lanes."""
    past = frame["ego_agent_past"]
    if past.shape[-1] != EGO_STATE_CHANNELS or past.shape[-2] < 2:
        raise ValueError(
            f"ego_agent_past is {tuple(past.shape[-2:])}; the simulator needs at least 2 samples "
            f"of {EGO_STATE_CHANNELS} channels ([x, y, cos, sin, speed, steering, yaw_rate])"
        )
    if bool((torch.count_nonzero(past[..., :4], dim=-1) == 0).any()):
        raise ValueError("an episode starts from an ego history with missing (all-zero) samples")
    for key in LANE_KEYS:
        if key in frame and frame[key].shape[-1] != LANE_CHANNELS:
            raise ValueError(
                f"{key} has {frame[key].shape[-1]} channels; the simulator replays model-input "
                "lanes [cx, cy, left_dx, left_dy, right_dx, right_dy]"
            )
    for key in POSE_KEYS:
        if key in frame and frame[key].shape[-1] < 4:
            raise ValueError(
                f"{key} has {frame[key].shape[-1]} channels; the simulator replays model-input "
                "poses [x, y, cos, sin, ...]"
            )


class ModelFrames:
    """What a frame source of model-input tensors (keyed `ego_agent_past`, `turn_indicators`, lanes ...) gives the simulator, on top of its `gather(rows, index)`.

    These are the schema check, the recorded ego and turn history of a frame, and the frame served
    centred on a simulated ego with that ego's history and commanded turns.
    """

    def gather(self, rows: torch.Tensor, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Frame `index` `(B,)` of the episodes `rows` `(B,)` as dense tensors."""
        raise NotImplementedError

    def check(self, rows: torch.Tensor, index: torch.Tensor) -> None:
        """Reject frames that are not model-input tensors."""
        check_schema(self.gather(rows, index))

    def seed(self, rows: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The recorded ego history `(B, H, 7)` `[x, y, cos, sin, speed, steering, yaw_rate]` and turn-indicator history `(B, H)` of frame `index`."""
        frame = self.gather(rows, index)
        return frame["ego_agent_past"], frame["turn_indicators"]

    def serve(
        self,
        scene: dict[str, torch.Tensor],
        relative: torch.Tensor,
        ego_history: torch.Tensor,
        turns: torch.Tensor,
    ) -> torch.Tensor:
        """Centre the gathered `scene` on the ego at `relative` `(B, 4)` in its recorded ego frame, and return the recorded current turn indicator `(B,)`.

        The simulated `ego_history` `(B, H, 7)` and commanded `turns` `(B, H)` replace the recorded
        ones, and the recorded futures nothing reads are dropped.
        """
        scene.pop("neighbor_agents_future", None)
        recenter(scene, relative[:, :2], relative[:, 2:4])
        past = scene["ego_agent_past"]
        recorded = scene["turn_indicators"][:, -1]
        scene["ego_agent_past"] = ego_history.to(past.dtype)
        scene["turn_indicators"] = turns.to(scene["turn_indicators"].dtype)
        return recorded


def _expand(vector: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Return the `(B, 2)` vectors shaped to broadcast against `(B, ..., 2)`."""
    return vector.reshape(vector.shape[0], *([1] * (like.ndim - 2)), 2).to(like.dtype)
