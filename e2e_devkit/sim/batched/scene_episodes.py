"""Recorded T4 Scenes as the episodes of the batched replay simulator.

An episode holds the ego's recorded poses, speeds, turn indicators and times, its vehicle, the agents
of every frame in that frame's ego frame, and the road borders of the Scene's map.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from t4scene import Array, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.ego import EgoShape, TurnIndicator
from t4scene.data.map import MapData
from t4scene.data.timestamps import scene_interval_ns

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.data.scene_boxes import sequence_row_boxes
from e2e_devkit.data.scene_pose import scene_center_pose
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.data.t4.stored import WindowError
from e2e_devkit.data.window_id import parse_window_id, window_id
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin, yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import pose_to_local, pose_to_world, rotate
from e2e_devkit.maps.borders import border_heights, border_segments
from e2e_devkit.sim.batched.simulator import Episode, SimulatorConfig, build_episodes
from e2e_devkit.sim.batched.storage import FrameStore
from e2e_devkit.sim.kinematics import steering_angle
from e2e_devkit.sim.kinematics import yaw_rate as yaw_rate_of
from e2e_devkit.sim.observations import is_planar_registration

AGENT_CHANNELS = 6
"""Per agent `[x, y, cos, sin, vx, vy]`: its pose in the ego frame of its frame and its velocity in the world frame."""


@dataclass(frozen=True)
class SceneEpisode:
    """One stored Scene replayed from row `start_row` for `frames` rows (which are consecutive LiDAR frames), read once on the host.

    With `F` frames, `H` history rows and `N` agent slots, per frame unless noted:

    - `poses` `(F, 4)` `[x, y, cos, sin]`: the recorded ego in the world frame; `speeds` `(F,)`.
    - `ground` `(H - 1 + F, 4)` `[height, up_x, up_y, up_z]`: the ground the ego drove on, from
      `H - 1` rows before the first frame (the rows of that frame's history). The height is in the
      stored Scene axes, the up axis in the world frame; NaN where unknown or before the recording.
    - `turns` `(F,)`: turn indicator codes; `times_ns` `(F,)`: frame times.
    - `history` `(F, H, 7)` `[x, y, cos, sin, speed, steering, yaw_rate]` in that frame's ego frame,
      and `turn_history` `(F, H)`.
    - `agents` `(F, N, 6)` with their `agent_shape` `(F, N, 2)` `[width, length]`, `agent_id`
      `(F, N)` (one positive number per track of the episode, 0 for an empty slot),
      `agent_category` `(F, N)` (the object's category, `PerceptionLabelV1` + 1, 0 for an empty slot)
      and `agent_height` `(F, N, 2)` `[z, height]` (the height of the box centre in the stored Scene
      axes and of the box, NaN where the recording states none).
    - `track_ids`: the Scene track id of each track number, number `n` being `track_ids[n - 1]`.
    - `ego_shape` `[base_link_to_front, length, width, wheel_base, base_link_to_rear_axle]`.
    - `borders` `(S, 2, 2)`: the road borders in the world frame, none without a map; `border_heights`
      `(S,)`: the height of the middle of each, in the stored Scene axes.
    - `origin` `(4,)`: the pose of the Scene's axes in the world frame.
    - `scene`: every public field of the rows from the first frame's history to the last frame,
      decoded once.
    - `map_sha256`: the digest its map resource is stored under (None without a map).
    """

    recording_anchor: tuple[str, int, str] | None
    first_row: int
    scene: T4Scene
    poses: torch.Tensor
    speeds: torch.Tensor
    ground: np.ndarray
    turns: torch.Tensor
    times_ns: np.ndarray
    history: torch.Tensor
    turn_history: torch.Tensor
    agents: torch.Tensor
    agent_shape: torch.Tensor
    agent_id: torch.Tensor
    agent_category: torch.Tensor
    agent_height: torch.Tensor
    track_ids: tuple[str, ...]
    ego_shape: torch.Tensor
    borders: torch.Tensor
    border_heights: torch.Tensor
    origin: torch.Tensor
    planar: bool
    map_sha256: str | None

    @property
    def frames(self) -> int:
        return len(self.poses)

    def rows(self, frame: int, history: int, future: int = 0) -> T4Scene:
        """Return the `history` rows up to and including the episode's frame `frame` (fewer where the recording starts later) and its `future` frames after it.

        The window is cut from `scene`, in its axes, when those are `planar`. When they are tilted it
        is reanchored with the SDK to the recorded ego at that frame, since a planar move of the axes
        does not reach that ego.
        """
        current = frame + len(self.scene.timestamps_ns) - self.frames
        if (
            not 0 < history <= self.history.shape[1]
            or frame < 0
            or not 0 <= future < self.frames - frame
        ):
            raise WindowError(
                f"{self.scene.scene_metadata.scene_id}: frame {frame} with {history} history rows and "
                f"{future} future frames is not within the episode's {self.frames} frames of "
                f"{self.history.shape[1]} history rows"
            )
        window = replace(self.scene, current_index=current).slice_time(
            max(0, current - history + 1), current + future + 1
        )
        if not self.planar:
            window = window.reanchor()
        if self.recording_anchor is None:
            return window
        recording, first_frame, version = self.recording_anchor
        return replace(
            window,
            scene_metadata=replace(
                window.scene_metadata, scene_id=window_id(recording, first_frame + frame, version)
            ),
        )


def build_scene_episode(
    scene: T4Scene, row: int, history_frames: int, *, is_recording: bool, map_sha256: str | None
) -> SceneEpisode:
    """Build simulator tensors from a continuous Scene starting at its current row, its map stored under `map_sha256` (the stored Scene's `map_sha256`)."""
    recorded_history = scene.current_index
    frames = len(scene.timestamps_ns) - recorded_history
    if frames < 2 or not 0 <= recorded_history < history_frames:
        raise ValueError("invalid range history or frame count")
    ego = scene.ego
    if (
        ego is None
        or ego.poses is None
        or ego.poses_3d is None
        or ego.velocities is None
        or ego.shape is None
    ):
        raise ValueError(
            f"{scene.scene_metadata.scene_id}: replay needs the recorded ego, its 3D poses, velocity and shape"
        )
    origin = float64(scene_center_pose(scene))
    recorded = np.ma.asarray(ego.poses_3d, dtype=np.float64)
    local = xy_yaw_to_xy_cos_sin(float64(np.ma.filled(ego.poses, np.nan)))
    speeds = float64(np.linalg.norm(np.ma.filled(ego.velocities, np.nan), axis=1))
    if not bool(torch.isfinite(local).all() & torch.isfinite(speeds).all()):
        raise ValueError(
            f"{scene.scene_metadata.scene_id}: the recorded ego has missing poses or velocities"
        )
    shape = ego.shape
    wheel_base = _replay_wheel_base(scene, shape)
    step_s = ns_to_s(scene_step_ns(scene))
    # The measured yaw rate and steering angle where the recording has them, else those of the poses and speeds.
    rate = torch.cat(
        (torch.zeros(1, dtype=local.dtype), yaw_rate_of(local[:-1, 2:4], local[1:, 2:4], step_s))
    )
    # At recording start the next pose is still in the future.
    if row > 0:
        rate[0] = rate[1]
    yaw_rate = _measured(ego.yaw_rates, rate)
    steering = _measured(ego.tire_steering_angles, steering_angle(speeds, yaw_rate, wheel_base))
    turns = _turn_codes(ego.turn_indicators, len(local))
    own = torch.arange(frames) + recorded_history
    # The executor needs a numeric initial state. The driver sees a mask on these
    # unrecorded rows until realized ego history replaces them.
    rows = (own[:, None] + torch.arange(1 - history_frames, 1)[None]).clamp_min(0)
    history = torch.cat(
        (
            pose_to_local(local[rows], local[own][:, None]),
            speeds[rows][..., None],
            steering[rows][..., None],
            yaw_rate[rows][..., None],
        ),
        dim=-1,
    )
    turn_history = turns[rows]
    agents, shapes, ids, road, heights, track_ids = _agents(
        scene, recorded_history, frames, local, origin
    )
    vehicle = float64(
        [
            shape.base_link_to_front,
            shape.length,
            shape.width,
            shape.wheel_base,
            shape.base_link_to_rear_axle,
        ]
    )
    # Recording ranges have consecutive LiDAR frames. Standalone Scenes keep their original ID.
    return SceneEpisode(
        parse_window_id(scene.scene_metadata.scene_id) if is_recording else None,
        row,
        scene,
        pose_to_world(local[own], origin),
        speeds[own],
        _ground(recorded, origin, history_frames - 1 - recorded_history),
        turns[own],
        np.asarray(scene.timestamps_ns[own.numpy()]),
        history,
        turn_history,
        agents,
        shapes,
        ids,
        road,
        heights,
        track_ids,
        vehicle,
        *_border_inputs(scene),
        origin,
        is_planar_registration(to_numpy(scene.global_origin_3d, detach=True, copy_arrays=False)),
        map_sha256,
    )


def _axes_height(scene: T4Scene) -> float:
    """The height of the Scene's axes in the world frame (0 for a Scene registered in the plane)."""
    if scene.global_origin_3d is None:
        return 0.0
    return float(np.asarray(scene.global_origin_3d, dtype=np.float64)[2, 3])


def _replay_wheel_base(scene: T4Scene, shape: EgoShape) -> float:
    """Return the wheel base of the ego `shape`, after checking it gives every length the replay needs."""
    if (
        shape.base_link_to_front is None
        or shape.length is None
        or shape.width is None
        or shape.wheel_base is None
        or shape.base_link_to_rear_axle is None
    ):
        raise ValueError(
            f"{scene.scene_metadata.scene_id}: replay needs the ego's length, width, wheel base and "
            "base_link_to_rear_axle"
        )
    return shape.wheel_base


def _border_inputs(scene: T4Scene) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the road-border segments `(S, 2, 2)` of the Scene's map and the height `(S,)` of each in the Scene axes (empty without a loaded map)."""
    if not isinstance(scene.map, MapData):
        return float64(np.zeros((0, 2, 2))), float64(np.zeros(0))
    return border_segments(scene.map), border_heights(scene.map) - _axes_height(scene)


def _turn_codes(values: Array | None, length: int) -> torch.Tensor:
    """Return the recorded turn-indicator codes of every row: left and right as recorded, anything else (off, unknown, hazard, missing) as disabled."""
    if values is None:
        return torch.full((length,), TurnIndicator.DISABLED, dtype=torch.long)
    codes = torch.as_tensor(
        np.array(np.ma.filled(np.ma.asarray(values), TurnIndicator.DISABLED)), dtype=torch.long
    )
    return torch.where(
        (codes == TurnIndicator.LEFT) | (codes == TurnIndicator.RIGHT),
        codes,
        TurnIndicator.DISABLED,
    )


def _measured(values: Array | None, fallback: torch.Tensor) -> torch.Tensor:
    """Return the measurements `values` of every row, `fallback` where the recording has none."""
    if values is None:
        return fallback
    measured = float64(np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan))
    return torch.where(torch.isnan(measured), fallback, measured)


def _ground(poses_3d: np.ma.MaskedArray, origin: torch.Tensor, missing: int) -> np.ndarray:
    """Return the ground `(missing + R, 4)` `[height, up_x, up_y, up_z]` under the poses `(R, 4, 4)` in the Scene axes at `origin` `[x, y, cos, sin]`.

    Each row is the pose's height there and its up axis in the world frame, after `missing` unknown
    rows (NaN where unknown).
    """
    height = float64(np.ma.filled(poses_3d[:, 2, 3], np.nan))
    up = float64(np.ma.filled(poses_3d[:, :3, 2], np.nan))
    known = torch.cat((height[:, None], rotate(up[:, :2], origin[None, 2:4]), up[:, 2:]), dim=-1)
    return torch.cat((known.new_full((missing, 4), torch.nan), known)).numpy()


def _agents(
    scene: T4Scene, first: int, frames: int, local: torch.Tensor, origin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[str, ...]]:
    """Return the placeable boxes of rows `[first, first + frames)`, padded to the widest frame, as `(agents, shapes, ids, categories, heights, track_ids)`.

    The boxes are read by `data.scene_boxes.sequence_row_boxes`, as the evaluators' road users are.
    `agents` is `(F, N, 6)` in the frame of the ego at that row of `local`, `shapes` `(F, N, 2)`
    `[width, length]`, `ids` `(F, N)` the track numbers (the track ids of the episode numbered from 1
    by first appearance, 0 for an empty slot), `categories` `(F, N)` (`PerceptionLabelV1` + 1, 0
    when unknown), `heights` `(F, N, 2)` `[z, height]` (the height of the box centre in the Scene
    axes and of the box, NaN where unknown) and `track_ids` the track id of each number, in number
    order.
    """
    found, rows = sequence_row_boxes(scene.annotations, first, first + frames)
    frame = torch.as_tensor(rows - first, dtype=torch.long)
    counts = torch.bincount(frame, minlength=frames)
    slot = torch.arange(len(frame)) - (counts.cumsum(0) - counts)[frame]
    width = max(1, int(counts.max()))
    agents = torch.zeros(frames, width, AGENT_CHANNELS, dtype=torch.float64)
    shapes = torch.zeros(frames, width, 2, dtype=torch.float64)
    ids = torch.zeros(frames, width, dtype=torch.long)
    road = torch.zeros(frames, width, dtype=torch.long)
    heights = torch.zeros(frames, width, 2, dtype=torch.float64)
    tracks = track_numbering(found.track_ids)
    if len(found):
        poses = torch.cat((float64(found.xy), yaw_to_cos_sin(float64(found.heading))), -1)
        number_of = {track_id: number for number, track_id in enumerate(tracks, start=1)}
        numbers = [number_of[track_id] for track_id in found.track_ids]
        agents[frame, slot] = torch.cat(
            (
                pose_to_local(poses, local[torch.as_tensor(rows)]),
                rotate(float64(found.velocity), origin[None, 2:4]),
            ),
            dim=-1,
        )
        shapes[frame, slot] = float64(np.stack((found.width, found.length), axis=-1))
        ids[frame, slot] = torch.tensor(numbers, dtype=torch.long)
        road[frame, slot] = torch.as_tensor(found.label + 1, dtype=torch.long)
        heights[frame, slot] = float64(np.stack((found.z, found.height), axis=-1))
    return agents, shapes, ids, road, heights, tracks


def track_numbering(track_ids: Sequence[str]) -> tuple[str, ...]:
    """The distinct track ids of an episode's boxes in order of first appearance: track number `n` (`SceneEpisode.agent_id`) is element `n - 1`."""
    return tuple(dict.fromkeys(track_ids))


def scene_dt(episodes: Sequence[SceneEpisode]) -> float:
    """The tick, in seconds, of a batch of `episodes`: the interval of their Scenes' frames, the same for all."""
    steps = {scene_interval_ns(episode.times_ns) for episode in episodes}
    step = next(iter(steps), None)
    if len(steps) != 1 or step is None:
        raise ValueError(f"the episodes of one batch must share a frame interval; got {steps}")
    return ns_to_s(step)


def scene_episodes(
    episodes: Sequence[SceneEpisode], config: SimulatorConfig, device: torch.device
) -> tuple[Episode, FrameStore]:
    """Return the simulator's episodes (`build_episodes`) of `episodes` under `config` on `device`, and the frames its observers read.

    The frames are the ego shape, the ego and turn-indicator history and the agents of every frame.
    """
    longest = max(episode.frames for episode in episodes)
    count = len(episodes)
    history = episodes[0].history.shape[1]
    width = max(episode.agents.shape[1] for episode in episodes)
    past = torch.zeros(count, longest, history, 7, dtype=torch.float64)
    turn_past = torch.zeros(count, longest, history, dtype=torch.long)
    agents = torch.zeros(count, longest, width, 1, AGENT_CHANNELS, dtype=torch.float64)
    shapes = torch.zeros(count, longest, width, 2, dtype=torch.float64)
    ids = torch.zeros(count, longest, width, dtype=torch.long)
    road = torch.zeros(count, longest, width, dtype=torch.long)
    for index, episode in enumerate(episodes):
        frames, slots = episode.frames, episode.agents.shape[1]
        past[index, :frames] = episode.history
        turn_past[index, :frames] = episode.turn_history
        agents[index, :frames, :slots, 0] = episode.agents
        shapes[index, :frames, :slots] = episode.agent_shape
        ids[index, :frames, :slots] = episode.agent_id
        road[index, :frames, :slots] = episode.agent_category
    vehicle = torch.stack([episode.ego_shape for episode in episodes])
    store = FrameStore(
        {
            "ego_agent_past": past,
            "ego_shape": vehicle[:, None, :4].expand(-1, longest, -1),
            "turn_indicators": turn_past,
            "neighbor_agents_past": agents,
            "agent_shape": shapes,
            "agent_id": ids,
            "agent_category": road,
        },
        slot_groups={"neighbor_agents_past": ("agent_shape", "agent_id", "agent_category")},
    ).to(device)
    replay = build_episodes(
        [episode.poses for episode in episodes],
        [episode.speeds for episode in episodes],
        [episode.turns for episode in episodes],
        [torch.as_tensor(ns_to_s(episode.times_ns - episode.times_ns[0])) for episode in episodes],
        vehicle,
        config,
        device,
        store,
    )
    return replay, store
