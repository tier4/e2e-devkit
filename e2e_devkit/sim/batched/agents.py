"""Agents a model drives in place of their recording: the controller a closed-loop job may name, the agents it drives each tick, and those agents served in a recorded frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.objects import BoxObjects

from e2e_devkit.data.annotations import with_track_boxes
from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw, yaw_to_quaternion
from e2e_devkit.geometry.transforms import pose_to_local, rotate

if TYPE_CHECKING:
    from e2e_devkit.sim.batched.scene_episodes import SceneEpisode

AGENT_SLOT_KEYS = ("neighbor_agents_past", "agent_shape", "agent_id", "agent_category")
"""The slot tensors of a served Scene frame that hold its agents."""
CONTROLLED_RECORD = ("pose", "velocity", "size", "z", "track", "category")
"""The fields of the `ControlledAgents` served each tick that a rollout's results hold as `controlled_<field>` `(B, K, M, ...)`, when a controller drives agents."""


@dataclass(frozen=True)
class ControlledAgents:
    """The agents a controller drives at one tick, `M` slots per episode, in the world frame: poses `pose` `(B, M, 4)` `[x, y, cos, sin]` of the box centres, velocities `velocity` `(B, M, 2)`, box sizes `size` `(B, M, 3)` `[width, length, height]`, the height `z` `(B, M)` of the box centres in the stored Scene axes, the episode's track number `track` `(B, M)` (`SceneEpisode.agent_id`; 0 for an empty slot) and the object's category `category` `(B, M)` (`PerceptionLabelV1` + 1)."""

    pose: torch.Tensor
    velocity: torch.Tensor
    size: torch.Tensor
    z: torch.Tensor
    track: torch.Tensor
    category: torch.Tensor


class AgentRollout(Protocol):
    """The agents of one batch of episodes under a controller, ticking with the simulator."""

    def reset(self) -> ControlledAgents:
        """The agents at the episodes' first tick."""
        ...

    def step(
        self, ego_pose: torch.Tensor, ego_speed: torch.Tensor, active: torch.Tensor
    ) -> ControlledAgents:
        """The agents one tick later, having driven it while the egos were at `ego_pose` `(B, 4)` `[x, y, cos, sin]` at base_link in the world frame with speed `ego_speed` `(B,)`; rows not `active` `(B,)` have ended."""
        ...

    def close(self) -> None:
        """Release what the rollout holds."""
        ...


class AgentController(Protocol):
    """What a closed-loop job's `agents:` factory returns: it starts the agents of every batch of episodes, served on the simulation clock."""

    def start(
        self, episodes: Sequence[SceneEpisode], dt: float, device: torch.device
    ) -> AgentRollout:
        """The agents of `episodes`, ticking every `dt` seconds, on `device`."""
        ...


def controlled_boxes(
    pose: np.ndarray,
    velocity: np.ndarray,
    size: np.ndarray,
    z: np.ndarray,
    category: np.ndarray,
    track_ids: Sequence[str],
    origin: np.ndarray,
) -> BoxObjects:
    """The Scene boxes of controlled agents in the axes of a Scene posed at `origin` `(4,)` `[x, y, cos, sin]` in the world frame (`scene_center_pose`): their world centre poses `(K, 4)` `[x, y, cos, sin]` and velocities `(K, 2)`, sizes `(K, 3)` `[width, length, height]`, centre heights `z` `(K,)`, categories (`PerceptionLabelV1` + 1) and Scene track ids; each carries both its heading and its orientation quaternion, as a Driver may read either."""
    axes = torch.as_tensor(origin, dtype=torch.float64)
    local = xy_cos_sin_to_xy_yaw(pose_to_local(torch.as_tensor(pose, dtype=torch.float64), axes))
    return BoxObjects(
        positions=np.column_stack((local[:, :2].numpy(), z)),
        headings=local[:, 2].numpy(),
        orientations=yaw_to_quaternion(local[:, 2]).numpy(),
        velocities=rotate(
            torch.as_tensor(velocity, dtype=torch.float64), axes[None, 2:4], inverse=True
        ).numpy(),
        dimensions=size,
        labels=np.asarray(category, dtype=np.int64) - 1,
        track_ids=tuple(track_ids),
    )


def with_controlled(
    windows: Sequence[T4Scene],
    controlled: Mapping[str, torch.Tensor],
    tick_of_row: torch.Tensor,
    origins: torch.Tensor,
    track_ids: Sequence[Sequence[str]],
) -> list[T4Scene]:
    """Each of `windows` with the boxes of the tracks a controller drove in place of their recorded ones on every row whose tick `tick_of_row` `(K, R)` (aligned to the window's last rows, -1 where none was driven) is known: the agents `controlled` (its `controlled_<field>` of `CONTROLLED_RECORD`, `(K, T, M, ...)`) at that tick, in the window's Scene axes at `origins` `(K, 4)`, each track number `n` named `track_ids[k][n - 1]`; a window without annotations is left as it is, as its Driver reads no objects."""
    device = controlled["controlled_pose"].device
    ticks = tick_of_row.to(device)
    windows_at = torch.arange(len(windows), device=device)[:, None]
    at = {
        name: controlled[f"controlled_{name}"][windows_at, ticks.clamp(min=0)]
        for name in CONTROLLED_RECORD
    }
    host = {name: value.cpu().numpy() for name, value in at.items()}
    axes = origins.cpu().numpy()
    known_ticks = ticks.cpu().numpy() >= 0
    out = []
    for k, window in enumerate(windows):
        if window.annotations is None:
            out.append(window)
            continue
        count = len(window.timestamps_ns)
        offset = known_ticks.shape[1] - count
        window_row = np.flatnonzero(known_ticks[k, offset:])
        slot = offset + window_row
        present = host["track"][k, slot] > 0
        at_row = np.broadcast_to(window_row[:, None], present.shape)[present]
        names = track_ids[k]
        boxes = controlled_boxes(
            host["pose"][k, slot][present],
            host["velocity"][k, slot][present],
            host["size"][k, slot][present],
            host["z"][k, slot][present],
            host["category"][k, slot][present],
            [names[n - 1] for n in host["track"][k, slot][present].tolist()],
            axes[k],
        )
        out.append(replace(window, annotations=with_track_boxes(window.annotations, boxes, at_row)))
    return out


def serve_controlled(
    scene: dict[str, torch.Tensor], controlled: ControlledAgents, recorded_pose: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The gathered recorded frames `scene` with the slots of every track `controlled` drives emptied and its agents appended, in each frame's recorded ego frame at `recorded_pose` `(B, 4)` `[x, y, cos, sin]` as the frame's own agents are (velocities stay in the world frame)."""
    missing = [key for key in AGENT_SLOT_KEYS if key not in scene]
    if missing:
        raise ValueError(f"controlled agents need the frames' {missing}")
    recorded = scene["neighbor_agents_past"]
    if recorded.shape[2] != 1:
        raise ValueError(
            f"controlled agents replace agents served with their current state only; these have {recorded.shape[2]} steps"
        )
    present = controlled.track > 0
    replaced = (
        (scene["agent_id"][:, :, None] == controlled.track[:, None, :]) & present[:, None, :]
    ).any(-1)
    local = pose_to_local(
        controlled.pose.to(recorded.dtype), recorded_pose[:, None].to(recorded.dtype)
    )
    added = torch.cat((local, controlled.velocity.to(recorded.dtype)), -1)[:, :, None]
    keep = ~replaced
    return {
        **scene,
        "neighbor_agents_past": torch.cat(
            (recorded * keep[..., None, None], added * present[..., None, None]), 1
        ),
        "agent_shape": torch.cat(
            (
                scene["agent_shape"] * keep[..., None],
                controlled.size[..., :2].to(scene["agent_shape"].dtype) * present[..., None],
            ),
            1,
        ),
        "agent_id": torch.cat((scene["agent_id"] * keep, controlled.track * present), 1),
        "agent_category": torch.cat(
            (scene["agent_category"] * keep, controlled.category * present), 1
        ),
    }
