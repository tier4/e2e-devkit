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

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from t4scene import T4Scene

from e2e_devkit.evaluation.contacts.collisions import ttc_projection_steps, ttc_torch
from e2e_devkit.evaluation.contacts.contact import episode_contacts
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

TTC_AREA_REACH_M = 30.0
"""Only ticks with a served box this near the ego need the map's area flags for the TTC."""
TOUCH_SLACK_M = 0.01
"""Added to the distance within which boxes may touch, well above the rounding of map coordinates."""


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


def _tracks(
    pose: torch.Tensor,
    size: torch.Tensor,
    velocity: torch.Tensor | None,
    ident: torch.Tensor,
    category: torch.Tensor | None,
    present: torch.Tensor,
    pad: int,
) -> tuple[RoadUsers, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """The served boxes of a row `(n, N, ...)` as one column per track, or None without any box.

    Returns the road users, their speeds `(n, A)`, which columns are road users `(A,)`, and the
    validity padded by ``pad`` empty ticks. Without track numbers every slot is a track. A track's
    type is its kind as the evaluators read it (``object_kinds.track_kinds``): a generic object when
    the boxes carry no category.
    """
    ticks, slots = present.shape
    if not bool(present.any()):
        return None
    if not bool((ident != 0).any()):
        ident = torch.arange(1, slots + 1).expand(ticks, slots)
    ident = ident.masked_fill(~present, 0)
    unique, column = torch.unique(ident[present], return_inverse=True)
    tick, slot = torch.nonzero(present, as_tuple=True)
    count = len(unique)
    xy = pose.new_zeros(ticks, count, 2)
    heading = pose.new_zeros(ticks, count, 2)
    sides = pose.new_zeros(ticks, count, 2)
    speed = pose.new_zeros(ticks, count)
    valid = torch.zeros(ticks, count, dtype=torch.bool)
    users = torch.zeros(count, dtype=torch.bool)
    kinds = torch.full((count,), int(TrackedObjectType.GENERIC_OBJECT), dtype=torch.long)
    xy[tick, column] = pose[tick, slot, :2]
    heading[tick, column] = pose[tick, slot, 2:4]
    sides[tick, column] = size[tick, slot].clamp_min(MIN_BOX_SIDE_M)
    if velocity is not None:
        speed[tick, column] = torch.linalg.vector_norm(velocity[tick, slot], dim=-1)
    valid[tick, column] = True
    # A road user is a track with a road user category in any of its observations, as the evaluators
    # read road users (`scene_road_users`): a kind other than a generic object.
    users[column] = category is None
    if category is not None:
        kinds = torch.from_numpy(
            track_kinds(column.numpy(), (category[tick, slot] - 1).numpy(), count)
        )
        users = kinds != int(TrackedObjectType.GENERIC_OBJECT)
    corners = box_corners(
        torch.cat((xy, heading), -1).flatten(0, 1),
        torch.zeros(ticks * count, dtype=pose.dtype),
        sides[..., 1].flatten(),
        sides[..., 0].flatten(),
    ).reshape(ticks, count, 4, 2)
    corners = torch.where(valid[..., None, None], corners, 0.0)
    users_at = RoadUsers(
        track_ids=tuple(str(int(i)) for i in unique),
        types=kinds,
        xy=xy,
        yaw=cos_sin_to_yaw(heading),
        corners=corners,
        valid=valid,
    )
    return users_at, speed, users, torch.nn.functional.pad(valid, (0, 0, 0, pad))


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
        built = _tracks(
            agents["pose"],
            agents["size"],
            agents.get("velocity"),
            agents["id"],
            agents.get("category"),
            agents["present"],
            pad,
        )
        if built is None:
            continue
        road, speeds, users, valid = built
        reached = _within_reach(ego, road, dt)
        if not reached:
            continue
        found = episode_contacts(
            None if row is None or layout is None else row.scene,
            ego,
            road.columns(reached),
            interval_s=dt,
            speeds=speeds[:, reached] if "velocity" in agents else None,
            obstacles=~users[reached],
            layout=layout,
        )
        hit = torch.nonzero(found.contact).flatten()
        contact[index, found.tick[hit]] = True
        at_fault[index, found.tick[hit[found.at_fault[hit]]]] = True
        # One contact per tick names the tick's kind: an at-fault one first, then the lowest track.
        ticks = found.tick[hit]
        order = torch.argsort(ticks * 2 + (~found.at_fault[hit]).long(), stable=True)
        first = torch.ones(len(order), dtype=torch.bool)
        first[1:] = ticks[order][1:] != ticks[order][:-1]
        chosen = hit[order[first]]
        kind[index, found.tick[chosen]] = found.kind[chosen].long()
        # Each tick's overlap is named the same way, by the first contacts of the tracks touching
        # then.
        on = found.touching & found.contact
        tracks = on.shape[1]
        rank = torch.where(on, (~found.at_fault).long() * tracks + torch.arange(tracks), 2 * tracks)
        pick, overlapping = rank.argmin(1), on.any(1)
        overlap_kind[index, :n] = torch.where(overlapping, found.kind[pick].long(), 0)
        overlap_fault[index, :n] = overlapping & found.at_fault[pick]
        violation[index] = _ttc(ego, road, users, valid, dt, pad, layout, reached)
    return {
        "contact": contact,
        "at_fault": at_fault,
        "contact_kind": kind,
        "overlap_kind": overlap_kind,
        "overlap_at_fault": overlap_fault,
        "ttc_violation": violation,
        "red_light_violation": red,
    }


def _within_reach(ego: EgoTensors, road: RoadUsers, dt: float) -> list[int]:
    """The columns of ``road`` that may touch the ego, on a tick or along its TTC projection.

    The others have no contact and no TTC hit: they stay farther than the ego's speed takes it.
    """
    fastest = float(ego.speeds.abs().max())
    if not math.isfinite(fastest):
        raise ValueError(f"the ego's executed speed must be finite, got {fastest}")
    near = torch.zeros(road.valid.shape[1], dtype=torch.bool)
    for step in ttc_projection_steps(dt):
        now = ego.corners[: max(len(ego.corners) - step, 0), None]
        travelled = fastest * step * dt
        close = boxes_near(now, road.corners[step:], travelled + TOUCH_SLACK_M)
        near |= (close & road.valid[step:]).any(0)
    return torch.nonzero(near).flatten().tolist()


def _ttc(
    ego: EgoTensors,
    road: RoadUsers,
    users: torch.Tensor,
    valid: torch.Tensor,
    dt: float,
    pad: int,
    layout: LaneLayout | None,
    reached: Sequence[int],
) -> bool:
    """Whether PDM's time to collision is violated anywhere along the executed ego, by the `reached` columns of ``road``: the others cannot be hit."""
    ticks = len(ego.speeds)
    # An area fault is read only where a served box can be hit within the lookahead.
    near = torch.zeros(ticks, dtype=torch.bool)
    for step in ttc_projection_steps(dt):
        if step >= ticks:
            continue
        end = ticks - step
        distance = torch.linalg.vector_norm(road.xy[step:] - ego.poses[:end, None, :2], dim=-1)
        near[:end] |= ((distance < TTC_AREA_REACH_M) & road.valid[step:]).any(-1)
    road, users, valid = road.columns(reached), users[reached], valid[:, reached]
    corners = torch.nn.functional.pad(road.corners, (0, 0, 0, 0, 0, 0, 0, pad))
    tracks = road.track_tensors()
    tracks = type(tracks)(
        corners=corners,
        valid=valid,
        is_agent_instance=users,
        velocity=tracks.velocity,
        is_agent_type=tracks.is_agent_type,
    )
    area_fault = near.clone()
    if layout is not None and bool(near.any()):
        rows = torch.nonzero(near).flatten()
        flags = layout.flags(ego.corners[rows].numpy())
        area_fault[rows] = torch.from_numpy(flags[0] | flags[1])
    score = ttc_torch(
        ego.corners[None],
        ego.states[None],
        area_fault[None],
        torch.zeros_like(area_fault)[None],
        tracks,
        dt,
    )
    return bool(score[0] == 0.0)
