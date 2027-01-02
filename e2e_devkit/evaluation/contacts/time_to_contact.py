"""Time to contact with each road user, per tick of an execution, if the ego kept its speed.

Hayward's time to collision: the time until the ego would touch a road user if it kept
its present speed on its own path. The ego's path is where it actually drove, continued
straight along its last heading past its end, so an ego that braked to a stop behind a
vehicle still meets that vehicle. Road users move as they were observed, the way the
NavSim time-to-collision moves them. A road user centred behind the ego's rear bumper and
heading its way (``contact.from_behind``) and every tick where the ego stands still have
no contact: the ego does not drive into them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.contacts.contact import REAR_HEADING_DEG, from_behind
from e2e_devkit.evaluation.contacts.road_users import (
    EgoTensors,
    RoadUsers,
    scene_ego,
    scene_road_users,
)
from e2e_devkit.geometry.angles import unwrap_yaws, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M, boxes_intersect
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_arc
from e2e_devkit.geometry.transforms import to_local, to_world


@dataclass(frozen=True)
class PathContacts:
    """The ego's first contact with each road user on every tick, if it kept its speed.

    seconds `(T, A)`: the time to it, 0 when they touch on that tick, `inf` without one.
    ego_heading `(T, A, 2)`: the unit heading of the ego's box at it, `[cos, sin]`, zero
    without one.
    """

    seconds: torch.Tensor
    ego_heading: torch.Tensor


def observed_drive(
    scene: Any, name: str, device: torch.device
) -> tuple[float, list[float], EgoTensors, RoadUsers]:
    """The tick, each row's seconds from the first, ego and road users of a fully observed Scene.

    `name` is the evaluator's, for the errors.
    """
    if scene is None or scene.ego is None or scene.annotations is None:
        raise ValueError(f"{name} needs an executed Scene with ego and annotations")
    if len(scene.timestamps_ns) < 2:
        raise ValueError(f"{name} needs an execution of at least two rows")
    require_grid_times(scene, scene.ego.odometry_timestamps_ns, name="executed ego poses")
    require_grid_times(scene, scene.annotations.timestamps_ns, name="executed annotations")
    available = scene.annotations.available
    if isinstance(available, torch.Tensor) and not available.is_cpu:
        # The packed box reader also needs the flags on the host.
        available = available.cpu()
        scene = replace(scene, annotations=replace(scene.annotations, available=available))
    if available.shape != (len(scene.timestamps_ns),) or not available.all():
        raise ValueError("incomplete annotation coverage")
    road = scene_road_users(scene, min_side_m=MIN_BOX_SIDE_M, device=device)
    times_ns = np.asarray(scene.timestamps_ns, dtype=np.int64)
    time_s = ns_to_s(times_ns - times_ns[0]).tolist()
    return scene_step_s(scene), time_s, scene_ego(scene, device), road


def path_contacts(
    ego: EgoTensors,
    road: RoadUsers,
    *,
    interval_s: float,
    horizon_steps: int,
    standstill_mps: float,
) -> PathContacts:
    """The first contact of the ego with each road user on every tick: when the ego's box, at its speed of that tick along its own path, first touches the road user's observed box within `horizon_steps` ticks of `interval_s` seconds; none while the ego is not faster than `standstill_mps`."""
    if horizon_steps < 0:
        raise ValueError(f"horizon_steps must not be negative, got {horizon_steps}")
    ticks, count = road.valid.shape
    device, dtype = ego.poses.device, ego.poses.dtype
    steps = torch.arange(horizon_steps + 1, device=device)
    # Where the ego would be: its speed of each tick held along the path it drove.
    arc = arc_lengths(ego.poses[:, :2])
    reach = arc[:, None] + ego.speeds[:, None] * (steps.to(dtype) * interval_s)
    knots = torch.cat((ego.poses[:, :2], unwrap_yaws(ego.poses[:, 2])[:, None]), dim=-1)
    along = interpolate_at_arc(arc[None], knots[None], reach[None])[0]  # (T, S, 3)
    past_end = (reach - arc[-1]).clamp_min(0.0)[..., None]
    end_heading = yaw_to_cos_sin(knots[-1, 2])
    ahead = along[..., :2] + past_end * end_heading
    heading = torch.where(past_end > 0, end_heading, yaw_to_cos_sin(along[..., 2]))
    box = to_local(ego.corners[0], ego.poses[0, :2], yaw_to_cos_sin(ego.poses[0, 2]))
    ego_corners = to_world(box, ahead[..., None, :], heading[..., None, :])  # (T, S, 4, 2)

    # The road users as observed on the tick each projected box stands for.
    when = torch.arange(ticks, device=device)[:, None] + steps  # (T, S)
    seen = when < ticks
    when = when.clamp(max=ticks - 1)
    possible = (
        road.valid[when]
        & seen[..., None]
        & ~from_behind(ego, road, rear_heading_deg=REAR_HEADING_DEG)[:, None, :]
        & (ego.speeds > standstill_mps)[:, None, None]
    )  # (T, S, A)
    # Only the pairs whose circumscribed circles meet can touch.
    ego_centre = ego_corners.mean(-2)
    ego_radius = torch.linalg.vector_norm(box - box.mean(-2), dim=-1).amax()
    road_centre = road.xy[when]
    road_radius = torch.linalg.vector_norm(
        road.corners - road.corners.mean(-2, keepdim=True), dim=-1
    ).amax(-1)[when]
    gap = torch.linalg.vector_norm(ego_centre[:, :, None] - road_centre, dim=-1)
    tick, step, column = torch.nonzero(possible & (gap <= ego_radius + road_radius), as_tuple=True)
    hit = torch.zeros((ticks, horizon_steps + 1, count), dtype=torch.bool, device=device)
    hit[tick, step, column] = boxes_intersect(
        ego_corners[tick, step], road.corners[when[tick, step], column]
    )
    touched = hit.any(dim=1)
    first = hit.to(torch.int8).argmax(dim=1)  # (T, A)
    at_contact = heading.gather(1, first[..., None].expand(-1, -1, 2))
    return PathContacts(
        seconds=torch.where(touched, first.to(dtype) * interval_s, math.inf),
        ego_heading=torch.where(touched[..., None], at_contact, 0.0),
    )
