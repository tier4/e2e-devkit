"""Judging a finished closed-loop rollout as an episode, with the PDM definitions.

The engine records what each ego executed and the agents it was served on every tick
(``sim.batched.metrics.ServedAgents``). After the rollout, each row becomes the episode
tensors of the evaluators (``contacts.road_users.EgoTensors``, ``RoadUsers``) and is judged once:

- contacts: ``contacts.contact.episode_contacts``, PDM's NC rule (``first_contacts_torch``) on
  each track's first contact: whose fault it is, a side contact decided by the area flags of
  the map's lane layout (``contacts.lane_layout.LaneLayout``). A road user's speed is the speed of
  its served box; a generic object is a static obstacle (always the ego's fault when it
  moves). Without a map (a row without a Scene) a side contact is the ego's fault.
- time to collision: PDM's ``ttc_torch`` on the executed ego against the boxes served on the
  following ticks. PDM's rear-axle-in-intersection flag is not read (the area flags are).
- red light: ``maps.queries.MapQueries.red_light_crossings`` on the front centre of
  consecutive ticks with the signals of the served frame; a stop line that is not on the
  road level of the ego's front (``geometry.segments.same_level`` at the recorded height of
  its ground match) is not crossed; a row without a map has none.

The ego is the box at its base_link pose (``ego_box``); the PDM kernels' rear axle is read as
that pose.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from t4scene import T4Scene

from e2e_devkit.evaluation.contacts.collisions import (
    TTC_STANDSTILL_MPS,
    ContactKind,
    ttc_projection_steps,
    ttc_torch,
)
from e2e_devkit.evaluation.contacts.contact import EpisodeContacts, episode_contacts
from e2e_devkit.evaluation.contacts.lane_layout import LaneLayout
from e2e_devkit.evaluation.contacts.road_users import EgoTensors, RoadUsers
from e2e_devkit.evaluation.object_kinds import track_kinds
from e2e_devkit.geometry.angles import cos_sin_to_yaw
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M, box_corners, boxes_near, ego_box
from e2e_devkit.geometry.polylines import interpolate_at_frames
from e2e_devkit.geometry.transforms import matrix_points, pose_to_local, to_world
from e2e_devkit.maps.batch_borders import SAME_LEVEL_GRADE, SAME_LEVEL_M
from e2e_devkit.sim.proposals.enums import StateIndex
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

TRACK_CELLS_PER_BATCH = 250_000
"""Bound dense track histories before projection expands each cell into several box tests."""

TTC_AREA_REACH_M = 30.0
"""Only ticks with a served box this near the ego need the map's area flags for the TTC."""


@dataclass(frozen=True)
class RowScene:
    """The recorded Scene a row is judged against, and where it sits in the engine's world frame.

    ``scene`` is the recorded window anchored at its first frame, with its map and traffic lights.
    ``origin`` `(4,)` is the pose of the window's axes in the engine's world frame.
    """

    scene: T4Scene
    origin: torch.Tensor


def _ego(pose: torch.Tensor, speed: torch.Tensor, vehicle: torch.Tensor) -> EgoTensors:
    """The ego of a row from poses `(n, 4)` `[x, y, cos, sin]`, speeds `(n,)` and vehicle `(5,)`."""
    front, length, width = (float(value) for value in vehicle[:3])
    offset = float(ego_box(vehicle[None, :3])[0][0])
    count = len(pose)
    corners = box_corners(
        pose,
        pose.new_full((count,), offset),
        pose.new_full((count,), max(length, MIN_BOX_SIDE_M)),
        pose.new_full((count,), max(width, MIN_BOX_SIDE_M)),
    )
    yaw = cos_sin_to_yaw(pose[:, 2:4])
    states = torch.zeros(count, StateIndex.size(), dtype=pose.dtype)
    states[:, StateIndex.X : StateIndex.Y + 1] = pose[:, :2]
    states[:, StateIndex.HEADING] = yaw
    states[:, StateIndex.VELOCITY_X : StateIndex.VELOCITY_Y + 1] = speed[:, None] * pose[:, 2:4]
    return EgoTensors(
        poses=torch.cat((pose[:, :2], yaw[:, None]), -1),
        corners=corners,
        speeds=speed,
        states=states,
        rear_bumper_m=front - length,
    )


def _track_batches(
    ego: EgoTensors,
    agents: dict[str, torch.Tensor],
    dt: float,
    layout: LaneLayout | None,
) -> Iterator[tuple[RoadUsers, torch.Tensor | None, torch.Tensor, torch.Tensor]]:
    """Yield complete candidate tracks in ID order, their speeds, road-user mask and shared TTC area flags."""
    present = agents["present"]
    tick, slot = torch.nonzero(present, as_tuple=True)
    labels = agents["id"]
    ident = labels[tick, slot] if (labels != 0).any() else slot + 1
    pose = agents["pose"][tick, slot]
    sides = agents["size"][tick, slot].clamp_min(MIN_BOX_SIDE_M)
    corners = box_corners(pose, pose.new_zeros(len(tick)), sides[:, 1], sides[:, 0])
    # A projected ego can travel at most speed * horizon. Keep touching pairs too,
    # including the equality case of the strict circle test.
    possible = torch.zeros_like(tick, dtype=torch.bool)
    near = torch.zeros_like(ego.speeds, dtype=torch.bool)
    for step in ttc_projection_steps(dt):
        if step >= len(near):
            break
        earlier = (tick - step).clamp_min(0)
        reach = ego.speeds[earlier].abs() * (step * dt) + MIN_BOX_SIDE_M
        possible |= (tick >= step) & boxes_near(ego.corners[earlier], corners, reach)
        distance = torch.linalg.vector_norm(pose[:, :2] - ego.poses[earlier, :2], dim=-1)
        near[earlier[(tick >= step) & (distance < TTC_AREA_REACH_M)]] = True
    if not possible.any():
        return
    if layout is not None and bool(near.any()):
        rows = torch.nonzero(near).flatten()
        flags = layout.flags(ego.corners[rows].numpy())
        near[rows] = torch.from_numpy(flags[0] | flags[1])
    # Keep the full history of every candidate, even when it changes slots.
    ids, inverse = torch.unique(ident, return_inverse=True)
    keep = torch.zeros(len(ids), dtype=torch.bool)
    keep[inverse[possible]] = True
    ids = ids[keep]
    column = (keep.cumsum(0) - 1).masked_fill(~keep, -1)[inverse]
    width = max(1, TRACK_CELLS_PER_BATCH // len(present))
    for start in range(0, len(ids), width):
        part = (column >= start) & (column < start + width)
        road, speeds, users = _tracks(
            agents,
            tick[part],
            slot[part],
            corners[part],
            ids[start : start + width],
            column[part] - start,
        )
        yield road, speeds, users, near


def _tracks(
    agents: dict[str, torch.Tensor],
    tick: torch.Tensor,
    slot: torch.Tensor,
    corners: torch.Tensor,
    unique: torch.Tensor,
    column: torch.Tensor,
) -> tuple[RoadUsers, torch.Tensor | None, torch.Tensor]:
    """Align one batch of complete histories, retaining every observation for speeds and category votes."""
    ticks, count = len(agents["present"]), len(unique)
    pose = agents["pose"][tick, slot]
    xy = pose.new_zeros(ticks, count, 2)
    yaw = pose.new_zeros(ticks, count)
    quads = pose.new_zeros(ticks, count, 4, 2)
    valid = torch.zeros(ticks, count, dtype=torch.bool)
    xy[tick, column] = pose[:, :2]
    yaw[tick, column] = cos_sin_to_yaw(pose[:, 2:4])
    quads[tick, column] = corners
    valid[tick, column] = True
    speed = None
    if "velocity" in agents:
        speed = pose.new_zeros(ticks, count)
        speed[tick, column] = torch.linalg.vector_norm(agents["velocity"][tick, slot], dim=-1)
    kinds = torch.full((count,), int(TrackedObjectType.GENERIC_OBJECT), dtype=torch.long)
    # Without category data all tracks count as road users. Otherwise exclude generic objects.
    users = torch.ones(count, dtype=torch.bool)
    if "category" in agents:
        kinds = torch.from_numpy(
            track_kinds(column.numpy(), (agents["category"][tick, slot] - 1).numpy(), count)
        )
        users = kinds != int(TrackedObjectType.GENERIC_OBJECT)
    return (
        RoadUsers(
            track_ids=tuple(map(str, unique.tolist())),
            types=kinds,
            xy=xy,
            yaw=yaw,
            corners=quads,
            valid=valid,
        ),
        speed,
        users,
    )


def _record_contacts(
    ticks: torch.Tensor,
    tracks: torch.Tensor,
    found: EpisodeContacts,
    kinds: torch.Tensor,
    faults: torch.Tensor,
) -> None:
    """Keep the lowest track ID at the highest priority across ascending batches."""
    count = len(found.contact)
    priority = tracks + (~found.at_fault[tracks]).long() * count
    best = torch.full_like(kinds, 2 * count)
    best.scatter_reduce_(0, ticks, priority, "amin")
    take = (best < 2 * count) & ((kinds == ContactKind.NONE) | (~faults & (best < count)))
    pick = best[take] % count
    kinds[take] = found.kind[pick].long()
    faults[take] = found.at_fault[pick]


def _red_lights(
    row: RowScene,
    layout: LaneLayout,
    pose: torch.Tensor,
    frame: torch.Tensor,
    ground: torch.Tensor,
    front: float,
) -> torch.Tensor:
    """`(n,)` the ticks on which the ego's front centre crossed a red stop line since the last tick.

    The stop line must be of the ego's road level, and the signals are those of the served frame.
    ``ground`` `(n,)` is each tick's ground match, its place on the recorded route in frames; the
    recorded height there is the ego's. Where that height is unknown, a stop line of any level
    counts.
    """
    lights = row.scene.traffic_lights
    out = torch.zeros(len(pose), dtype=torch.bool)
    if lights is None:
        return out
    ahead = pose.new_tensor([front, 0.0]).expand(len(pose), 2)
    centre = to_world(ahead, pose[:, :2], pose[:, 2:4])
    points = layout.native_points(centre)
    heights = _map_heights(row, layout, centre, ground)
    crossed = layout.queries.red_light_crossings(
        points[:-1],
        points[1:],
        frame[1 : len(points)].tolist(),
        lights.at,
        heights=heights[1:],
        level=(SAME_LEVEL_M, SAME_LEVEL_GRADE),
    )
    out[1:] = torch.tensor([crossing is True for crossing in crossed], dtype=torch.bool)
    return out


def _map_heights(
    row: RowScene, layout: LaneLayout, points: torch.Tensor, ground: torch.Tensor
) -> np.ndarray:
    """The heights `(n,)` in the map's axes of the Scene points `(n, 2)`; NaN where unknown.

    A point's height is the recorded ego height at its ground match in ``ground`` `(n,)` (places
    on the recorded route in frames, interpolated).
    """
    ego = row.scene.ego
    if ego is None or ego.poses_3d is None:
        return np.full(len(points), np.nan)
    recorded = float64(np.ma.filled(np.ma.asarray(ego.poses_3d, dtype=np.float64)[:, 2, 3], np.nan))
    height = interpolate_at_frames(
        recorded[None, :, None], ground[None].to(recorded.dtype), torch.tensor([len(recorded)])
    )[0]
    placed = torch.cat((points.to(recorded.dtype), height), dim=-1)
    return matrix_points(placed, float64(layout.to_map))[:, 2].numpy()


def judge_rollout(
    results: dict[str, torch.Tensor], dt: float, rows: Sequence[RowScene | None]
) -> dict[str, torch.Tensor]:
    """Judge every row of a rollout's ``results`` and return the verdict tensors, all on the CPU.

    ``results`` is the simulator's, with the ``ServedAgents`` observer attached. ``rows`` gives each
    row's Scene, None for a row without a map. The returned keys are:

    - ``contact`` and ``at_fault`` `(B, K)`: true on the tick of a track's first contact, and where
      that contact is the ego's fault.
    - ``contact_kind`` `(B, K)`: the ``ContactKind`` of one first contact on that tick, ``NONE``
      elsewhere, so the kinds of a row count its contact ticks. When several tracks first touch the
      ego on the same tick, an at-fault contact comes before the others, then the lowest track.
    - ``overlap_kind`` and ``overlap_at_fault`` `(B, K)`: on every tick the ego overlaps a track,
      the kind and fault of that track's first contact, chosen the same way among several tracks
      (``NONE`` and False on a tick without an overlap).
    - ``ttc_violation`` `(B,)`.
    - ``red_light_violation`` `(B, K)`: set on rows with a map.
    """

    def host(value: torch.Tensor) -> torch.Tensor:
        """The tensor on the CPU, floats in float64."""
        value = value.cpu()
        return value.double() if value.is_floating_point() else value

    agent_values = {key: host(value) for key, value in results.items() if key.startswith("agent_")}
    active = results["active"].cpu()
    pose, speed, frame = host(results["pose"]), host(results["speed"]), results["frame"].cpu()
    vehicle = host(results["vehicle"])
    count, ticks_max = active.shape
    pad = max(ttc_projection_steps(dt)) + 1
    contact = torch.zeros(count, ticks_max, dtype=torch.bool)
    at_fault = torch.zeros_like(contact)
    kind = torch.zeros(count, ticks_max, dtype=torch.long)
    overlap_kind = torch.zeros_like(kind)
    overlap_fault = torch.zeros_like(contact)
    violation = torch.zeros(count, dtype=torch.bool)
    red = torch.zeros_like(contact)
    for index, row in enumerate(rows):
        n = int(active[index].sum())
        if n == 0:
            continue
        mine = pose[index, :n]
        layout = None if row is None or row.scene.map is None else LaneLayout(row.scene)
        if row is not None:
            mine = pose_to_local(mine, row.origin)
        ego = _ego(mine, speed[index, :n], vehicle[index])
        if row is not None and layout is not None:
            red[index, :n] = _red_lights(
                row,
                layout,
                mine,
                frame[index, :n],
                host(results["ground"][index, :n]),
                float(vehicle[index, 0]),
            )
        agents = {key[len("agent_") :]: value[index, :n] for key, value in agent_values.items()}
        if row is not None:
            agents["pose"] = pose_to_local(agents["pose"], row.origin).masked_fill(
                ~agents["present"][..., None], 0.0
            )
        if not bool(agents["present"].any()):
            continue
        for road, speeds, users, area_fault in _track_batches(ego, agents, dt, layout):
            found = episode_contacts(
                None if row is None or layout is None else row.scene,
                ego,
                road,
                interval_s=dt,
                speeds=speeds,
                obstacles=~users,
                layout=layout,
            )
            hit = torch.nonzero(found.contact).flatten()
            _record_contacts(found.tick[hit], hit, found, kind[index, :n], at_fault[index, :n])
            times, touching = torch.nonzero(found.touching & found.contact, as_tuple=True)
            _record_contacts(
                times, touching, found, overlap_kind[index, :n], overlap_fault[index, :n]
            )
            if not violation[index]:
                violation[index] = _ttc(ego, road, users, area_fault, dt, pad)
        contact[index] = kind[index] != ContactKind.NONE
    return {
        "contact": contact,
        "at_fault": at_fault,
        "contact_kind": kind,
        "overlap_kind": overlap_kind,
        "overlap_at_fault": overlap_fault,
        "ttc_violation": violation,
        "red_light_violation": red,
    }


def _ttc(
    ego: EgoTensors,
    road: RoadUsers,
    users: torch.Tensor,
    area_fault: torch.Tensor,
    dt: float,
    pad: int,
) -> bool:
    """Whether PDM's time to collision is violated anywhere along the executed ego."""
    speed = torch.hypot(ego.states[:, StateIndex.VELOCITY_X], ego.states[:, StateIndex.VELOCITY_Y])
    if not bool((speed >= TTC_STANDSTILL_MPS).any()):
        return False
    tracks = replace(
        road.track_tensors(),
        corners=torch.nn.functional.pad(road.corners, (0, 0, 0, 0, 0, 0, 0, pad)),
        valid=torch.nn.functional.pad(road.valid, (0, 0, 0, pad)),
        is_agent_instance=users,
    )
    score = ttc_torch(
        ego.corners[None],
        ego.states[None],
        area_fault[None],
        torch.zeros_like(area_fault)[None],
        tracks,
        dt,
    )
    return bool(score[0] == 0.0)
