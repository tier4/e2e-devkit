"""Avoidance: which road users count, and when.

Roles, read on the recorded (human) drive, of candidate road users (counted, as in
every rule, only on the rows on which their box touches a road lanelet):

- avoided object: a vehicle whose median speed is below ``standing_mps``,
  whatever way it faces (perception can flip a parked vehicle's heading);
- oncoming: a moving vehicle (median speed at least ``standing_mps``) heading
  more than ``oncoming_heading_deg`` off the recorded ego's way while within
  ``oncoming_range_m`` of it (the median over those rows);
- oncoming VRU: a pedestrian or bicycle heading that way and moving at least
  ``oncoming_min_mps`` (90th percentile), with a line of its own;
- in a scene with a trailing vehicle (``MarginReference.trailing_vehicle``),
  every other road user counts as in a lane change (``Role.ROAD_USER``); else
  the others do not count.

So without a trailing vehicle, an avoidance judges the distance to standing
vehicles and oncoming traffic only. A standing pedestrian or bicycle, or a road
user moving the ego's way (a cyclist or a slow vehicle the ego passes), is judged
only by the contact rule: a collision the ego causes with it still fails, but its
distance is not in the result.

The roles are read on the rows of the scene window only (``Episode.in_window``),
so what a road user does after the window does not decide which line its distances
inside it are held to; only the speeds of the window's last rows read past it, by
the speed fit's half window (``speed_half_window_s``). A row without a fitted
speed (seen on no other row within ``speed_half_window_s``) has no speed
(``Episode.speeds``): the median and the 90th percentile leave it out, and an
oncoming vehicle does not stand on it. A road user with no fitted speed on any row
of the window neither stands nor moves: it counts as the other road users do.

Rows: like a lane change, distances count while the ego is not wholly inside the
lane it starts in; an oncoming road user counts only while the ego is also out of
a lane running the ego's way (``Episode.same_way``: across lanes, in the oncoming
lane, or on no lanelet). On a row on which an oncoming vehicle stands (below
``standing_mps``), it is held to the avoided object's line, but it keeps the
oncoming rows: it counts only while the ego is out of a lane running the ego's
way, whereas an avoided object (median speed below ``standing_mps``) counts
whenever the ego is out of its start lane. Such a vehicle can count in both roles,
and then has a record for each (the evaluator's ``road_users``). A collision the
ego causes counts until the run ends; every line is 0 m for now, so only a
collision the ego causes fails.
"""

from __future__ import annotations

import math

import torch

from e2e_devkit.geometry.angles import wrap_angle
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .episode import Episode, Role


def avoidance(episode: Episode) -> torch.Tensor:
    """The role `(T, A)` in which each road user's distance counts on each row (``Role`` codes)."""
    if episode.same_way is None:
        raise ValueError("avoidance needs Episode.same_way (MEASURES_SAME_WAY)")
    road, speeds = episode.road, episode.speeds
    rows = episode.recorded_poses.shape[0]
    valid = road.valid
    if not valid.shape[1]:
        return torch.zeros_like(valid, dtype=torch.long)
    seen = valid & episode.in_window[:, None]  # the roles are read on the window's rows
    vehicle = road.types == int(TrackedObjectType.VEHICLE)
    nan = torch.full_like(speeds, math.nan)
    # A row without a fitted speed is NaN in speeds, so these leave it out like an unseen row.
    # quantile(0.5), not median: of an even number of values, median takes the lower middle one.
    median_speed = torch.where(seen, speeds, nan).nanquantile(0.5, dim=0)
    fast_speed = torch.where(seen, speeds, nan).nanquantile(0.9, dim=0)
    # How far each road user heads off the recorded ego, while near it (else on every row).
    turn = road.yaw[:rows] - episode.recorded_poses[:, None, 2]
    off_deg = torch.rad2deg(wrap_angle(turn).abs())
    near = seen[:rows] & (
        torch.linalg.vector_norm(road.xy[:rows] - episode.recorded_poses[:, None, :2], dim=-1)
        <= episode.oncoming_range_m
    )
    near = torch.where(near.any(dim=0), near, seen[:rows])
    heading_off = torch.where(near, off_deg, torch.full_like(off_deg, math.nan)).nanquantile(
        0.5, dim=0
    )
    against = heading_off > episode.oncoming_heading_deg
    standing = vehicle & (median_speed < episode.standing_mps)
    moving = vehicle & (median_speed >= episode.standing_mps)  # neither without a fitted speed
    other = int(Role.ROAD_USER if episode.trailing_vehicle else Role.NOT_COUNTED)
    roles = torch.full_like(road.types, other)
    roles = torch.where(
        ~vehicle & against & (fast_speed >= episode.oncoming_min_mps), int(Role.ONCOMING_VRU), roles
    )
    roles = torch.where(moving & against, int(Role.ONCOMING), roles)
    roles = torch.where(standing, int(Role.AVOIDED_OBJECT), roles)
    roles = torch.where(episode.candidate, roles, int(Role.NOT_COUNTED))
    # Rows: out of the start lane; oncoming roles also out of a lane running the ego's way.
    across = ~episode.same_way
    oncoming = (roles == int(Role.ONCOMING)) | (roles == int(Role.ONCOMING_VRU))
    per_row = torch.where(
        episode.out_of_lane[:, None] & (~oncoming[None] | across[:, None]),
        roles[None].expand_as(valid),
        int(Role.NOT_COUNTED),
    )
    stands = (per_row == int(Role.ONCOMING)) & (speeds < episode.standing_mps)
    return torch.where(stands, int(Role.AVOIDED_OBJECT), per_row)
