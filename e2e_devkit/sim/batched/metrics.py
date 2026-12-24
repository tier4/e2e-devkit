"""Per-tick observers of the batched replay simulator that measure each ego against the scene it was served."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch

from e2e_devkit.geometry.boxes import (
    MIN_BOX_SIDE_M,
    box_border_distance,
    box_clearance,
    box_corners,
    ego_box,
    ego_box_reach,
)
from e2e_devkit.geometry.transforms import pose_to_world

if TYPE_CHECKING:
    from e2e_devkit.maps.batch_borders import BatchBorders

NEAR_MISS_M = 0.5
"""The clearance, in metres, under which an ego passes an agent or a road border as a near miss."""


@dataclass(frozen=True)
class ObservedTick:
    """One tick before the egos move.

    `scene` holds the model inputs centred on each ego. `pose` `(B, 4)` `[x, y, cos, sin]` is the
    world pose and `previous_pose` `(B, 4)` the realized pose one tick earlier. `speed` `(B,)`,
    `frame` `(B,)` (the served frame) and `active` `(B,)` (the running rows) complete it.
    """

    scene: dict[str, torch.Tensor]
    pose: torch.Tensor
    previous_pose: torch.Tensor
    speed: torch.Tensor
    frame: torch.Tensor
    active: torch.Tensor


class TickObserver(Protocol):
    """Records what it measures on every tick and returns it per tick as `(B, K, ...)` tensors."""

    def observe(self, tick: ObservedTick) -> None:
        """Measure one tick."""
        ...

    def results(self) -> dict[str, torch.Tensor]:
        """Return every recorded tick's measurements `(B, K, ...)`."""
        ...


class EgoBox(NamedTuple):
    """The ego box in its own frame.

    `shape` `(B, 3+)` has its sides widened; `pose` `(B, 1, 4)` is the origin; `offset`, `length` and
    `width` are `(B, 1)`; `corners` are `(B, 1, 4, 2)`.
    """

    shape: torch.Tensor
    pose: torch.Tensor
    offset: torch.Tensor
    length: torch.Tensor
    width: torch.Tensor
    corners: torch.Tensor


def ego_frame_box(shape: torch.Tensor) -> EgoBox:
    """Return the ego box of the `ego_shape` `(B, 3+)` `[base_link_to_front, length, width, ...]` at the origin facing +x, its sides widened to `MIN_BOX_SIDE_M`."""
    shape = torch.cat((shape[:, :1], shape[:, 1:3].clamp_min(MIN_BOX_SIDE_M)), -1)
    offset, length, width = (value[:, None] for value in ego_box(shape))
    pose = shape.new_zeros(len(shape), 1, 4)
    pose[..., 2] = 1.0
    return EgoBox(shape, pose, offset, length, width, box_corners(pose, offset, length, width))


def border_box_width(width: torch.Tensor, ego_body_width_m: float | None) -> torch.Tensor:
    """Return the widths of the ego boxes whose border distance is measured: `ego_body_width_m`, or the box `width` without one."""
    return width if ego_body_width_m is None else torch.full_like(width, ego_body_width_m)


def agent_boxes(agents: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Return the corners `(B, N, 4, 2)` of the agent boxes posed `(B, N, 4)` `[x, y, cos, sin]` with `sizes` `(B, N, 2)` `[width, length]`.

    Boxes are centred on their poses; their sides are widened to `MIN_BOX_SIDE_M`.
    """
    return box_corners(
        agents,
        torch.zeros_like(sizes[..., 0]),
        sizes[..., 1].clamp_min(MIN_BOX_SIDE_M),
        sizes[..., 0].clamp_min(MIN_BOX_SIDE_M),
    )


class Clearances:
    """Per tick, the signed clearance from each ego footprint to the nearest replayed agent box, and the signed distance to the nearest road border or curbstone of the map.

    Border distances are `geometry.boxes.box_border_distance`. Box sides shorter than
    `MIN_BOX_SIDE_M` are widened to it. The borders are the `borders` nearest each ego; it raises when
    a border past that cutoff could be within `border_margin_m`, the largest border distance its
    caller judges.

    Agent clearances are measured from the whole ego box, side mirrors included. With
    `ego_body_width_m`, border distances are measured from a box of that width instead: the mirrors
    pass above a kerb.
    """

    def __init__(
        self,
        borders: BatchBorders,
        border_margin_m: float,
        ego_body_width_m: float | None = None,
    ) -> None:
        """Start with no ticks recorded."""
        self.ego_body_width_m = ego_body_width_m
        self.borders = borders
        self.border_margin_m = border_margin_m
        self.record: dict[str, list[torch.Tensor]] = {
            "clearance_m": [],
            "border_m": [],
        }

    def observe(self, tick: ObservedTick) -> None:
        """Record the measurement of `tick`."""
        for key, value in self.measure(tick).items():
            self.record[key].append(value)

    def measure(self, tick: ObservedTick) -> dict[str, torch.Tensor]:
        """Measure the egos of `tick` in their own frame, where the ego sits at the origin facing +x.

        The ego box is from the `ego_shape` `[base_link_to_front, length, width]` the simulator replays
        (not the wheelbase-first `EgoShape` of the feature builder) and the agents from `agent_shape`
        `[width, length]`. Returns `clearance_m` and `border_m` `(B,)`, infinite for the rows not active.
        """
        scene = tick.scene
        shape, origin, offset, length, width, ego = ego_frame_box(scene["ego_shape"])
        agents = scene["neighbor_agents_past"][:, :, -1, :4]
        boxes = agent_boxes(agents, scene["agent_shape"])
        clearance = box_clearance(ego.expand_as(boxes), boxes)
        absent = agents.abs().sum(-1) == 0
        ended = ~tick.active
        nearest = clearance.masked_fill(absent, math.inf).amin(-1).masked_fill(ended, math.inf)
        border = torch.full_like(shape[:, 0], math.inf)
        rows = torch.arange(len(shape), device=shape.device)[tick.active]
        if len(rows):
            reach = ego_box_reach(shape[rows]) + self.border_margin_m
            borders, polylines = self.borders.near(rows, tick.pose[rows], reach=reach)
            border[rows] = box_border_distance(
                origin[rows],
                offset[rows],
                length[rows],
                border_box_width(width[rows], self.ego_body_width_m),
                borders.to(shape.dtype),
                polylines,
            )[:, 0]
        return {
            "clearance_m": nearest,
            "border_m": border.masked_fill(ended, math.inf),
        }

    def results(self) -> dict[str, torch.Tensor]:
        """Return the clearances `(B, K)` of every recorded tick, infinite on the ticks after an episode ended."""
        return {key: torch.stack(values, dim=1) for key, values in self.record.items()}


class ServedAgents:
    """Per tick, the agents each ego was served, for judging a finished rollout as an episode.

    The results, with `K` ticks and `N` slots, are:

    - `agent_pose` `(B, K, N, 4)` `[x, y, cos, sin]` in the world frame;
    - `agent_size` `(B, K, N, 2)` `[width, length]`;
    - `agent_velocity` `(B, K, N, 2)`, a plain copy of the served velocity channels, which hold world
      velocities (where the agents have a velocity);
    - `agent_id` `(B, K, N)`, the track number, and `agent_category`, the object's category
      (`PerceptionLabelV1` + 1), where the frame source has them (Scenes; without them every agent
      is a road user);
    - `agent_present`, whether the slot holds an agent.

    An empty slot has a zero `agent_id` or, without track numbers, a zero pose in the ego frame.
    """

    def __init__(self) -> None:
        """Start with no ticks recorded."""
        self.record: dict[str, list[torch.Tensor]] = {}

    def observe(self, tick: ObservedTick) -> None:
        """Record the agents of `tick`'s scene in the world frame."""
        scene = tick.scene
        agents = scene["neighbor_agents_past"][:, :, -1]
        present = agents[..., :4].abs().sum(-1) > 0
        world = pose_to_world(agents[..., :4], tick.pose[:, None].to(agents.dtype))
        zero = torch.zeros_like(present, dtype=torch.long)
        values = {
            "agent_pose": world.masked_fill(~present[..., None], 0.0),
            "agent_size": scene["agent_shape"],
            "agent_present": present,
            "agent_id": scene.get("agent_id", zero),
        }
        if "agent_category" in scene:
            values["agent_category"] = scene["agent_category"]
        if agents.shape[-1] >= 6:
            # Channels 4:6 are world velocities as served: `recenter` leaves them as they are.
            values["agent_velocity"] = agents[..., 4:6].masked_fill(~present[..., None], 0.0)
        for key, value in values.items():
            self.record.setdefault(key, []).append(value)

    def results(self) -> dict[str, torch.Tensor]:
        """Return the agents `(B, K, N, ...)` of every recorded tick, slots padded to the widest tick, empty past an episode's end."""
        width = max(value.shape[1] for value in self.record["agent_present"])
        out = {}
        for key, values in self.record.items():
            padded = [
                torch.nn.functional.pad(
                    value, (0, 0) * (value.ndim - 2) + (0, width - value.shape[1])
                )
                for value in values
            ]
            out[key] = torch.stack(padded, dim=1)
        return out
