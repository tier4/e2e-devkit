"""Contacts between the ego and road users, and whose fault they are, for closed-loop evaluators.

The rule is PDM scoring's NC rule, ``contacts.collisions.first_contacts_torch``
(nuPlan/NAVSIM's ``get_collision_type`` order), at each road user's first contact:

  the ego stopped (<= 0.05 m/s)                      -> not at fault
  the road user stopped (<= 0.05 m/s)                -> at fault
  the road user's centre behind the ego (> 150 deg
  off its heading, seen from the ego pose)           -> not at fault
  the ego's front bumper on it                       -> at fault
  any other contact (side)                           -> at fault only when the ego
                                                        straddles lanes or is off
                                                        the road at that tick

``episode_contacts`` applies it to one executed episode: every road user's
first contact and its fault, in one ``first_contacts_torch`` call. The
closed-loop evaluators give that rule three inputs of their own:

- areas (``LaneLayout``): a lane is a lanelet together with up to ``CHAIN_DEPTH``
  lanelets before and after it, linked through the bound end points they share,
  so crossing the seam between consecutive lanelets of one lane is not
  straddling; only side-by-side lanes count. NAVSIM's lane areas put each
  lanelet in exactly one lane, but Lanelet2 lanes fork and merge, and a lane
  change into the oncoming lane must count too, which same-direction neighbours
  (``maps.lanes.lane_neighbors``) leave out. Off the road is NAVSIM's corner
  test (``proposal_score.kernels.areas.ego_areas_torch``): a box corner outside the map's
  drivable area (``maps.queries.MapQueries.drivable``). It is the test of the
  rule being ported, and can differ from ``MapQueries.covered`` on the same
  footprint: that asks whether the whole footprint is covered, this only where
  its corners are;
- speeds (``sim.kinematics.fitted_speeds``): replayed tracks carry no reliable velocity, so a
  road user's speed at a tick is the straight-line fit of its positions within
  half a window either side, read at its contact.
  ``sim.kinematics.fitted_velocities`` gives the same fit as a vector, for
  every user of a road user's velocity;
- two exceptions, each a contact that is not the ego's fault
  (``ContactKind.EXEMPT``): ``from_behind``, a road user centred behind the ego's
  rear bumper and heading within ``rear_heading_deg`` of the ego drove into it; and
  the oncoming-in-lane exception, a vehicle the ego meets head on in the ego's lane
  (``oncoming_vehicles`` and the lanes on the row of its first contact): it heads and
  moves (its fitted velocity) more than ``defaults.ONCOMING_HEADING_DEG`` off the ego
  (the evaluators' oncoming test) and is not wholly in a lane running its own way, while
  the ego lies wholly in a lane running its way and reaches into no lane running the
  vehicle's way (``LaneLayout.same_way``, ``LaneLayout.enters_way``, both within
  ``defaults.LANE_TOLERANCE_M``). It moves at least ``defaults.ONCOMING_MIN_MPS``, by the
  speeds the rule reads and by its fitted velocity, so a parked car whose box jitters is
  not excused; nor is a vehicle without a fitted velocity on that row, a pedestrian or a
  bicycle.

An evaluator may also excuse straddling lanes on some ticks
(``episode_contacts(excused=...)``), e.g. while the ego follows the recorded
drive's path: straddling there is no fault, while being off the road still is.

The defaults below (``REAR_HEADING_DEG``, ``SPEED_HALF_WINDOW_S``) are the values of this rule's
inputs that the closed-loop evaluators' configurations start from; ``defaults`` holds the ones the
evaluators also apply, among them the oncoming-in-lane exception's ``ONCOMING_HEADING_DEG``,
``ONCOMING_MIN_MPS`` and ``LANE_TOLERANCE_M``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch

from e2e_devkit.evaluation.contacts.collisions import (
    ContactKind,
    first_contacts_torch,
)
from e2e_devkit.evaluation.contacts.road_users import EgoTensors, RoadUsers
from e2e_devkit.evaluation.defaults import (
    LANE_TOLERANCE_M,
    ONCOMING_HEADING_DEG,
    ONCOMING_MIN_MPS,
)
from e2e_devkit.geometry.angles import wrap_angle, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import boxes_intersect
from e2e_devkit.geometry.transforms import to_local
from e2e_devkit.sim.kinematics import fitted_speeds, fitted_velocities
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

from .lane_layout import LaneLayout

# ``from_behind``: the largest heading difference of a road user driving into the rear.
REAR_HEADING_DEG = 45.0
# ``fitted_speeds``: half window of a road user's speed fit.
SPEED_HALF_WINDOW_S = 0.5


def contact_text(
    kind: ContactKind,
    *,
    straddles: bool,
    off_road: bool,
    excused: bool = False,
    oncoming: bool = False,
) -> str:
    """A contact kind in words; a side contact says where the ego was.

    Every wording a report can hold is here. A side contact straddling lanes or off
    the road is the ego's fault, in its lane it is not. On an excused row
    (``episode_contacts``' `excused`) straddling lanes is no fault: a side contact
    there is "off the road" if it was, "straddling lanes on the recorded path" if it
    straddled, and otherwise "in its lane". An exempt contact names its exception:
    "oncoming, the ego in its lane" (`oncoming`, the oncoming-in-lane exception) or
    "from behind" (``from_behind``).
    """
    if kind == ContactKind.EXEMPT and oncoming:
        return "oncoming, the ego in its lane"
    if kind == ContactKind.LATERAL:
        if straddles and not excused:
            return "side, straddling lanes"
        if off_road:
            return "side, off the road"
        return "side, straddling lanes on the recorded path" if straddles else "side, in its lane"
    return {
        ContactKind.EGO_STOPPED: "ego stopped",
        ContactKind.TRACK_STOPPED: "road user stopped",
        ContactKind.REAR: "from behind",
        ContactKind.FRONT: "front",
        ContactKind.EXEMPT: "from behind",
    }[kind]


def from_behind(ego: EgoTensors, road: RoadUsers, *, rear_heading_deg: float) -> torch.Tensor:
    """`(T, A)` a road user centred behind the ego's rear bumper, heading within rear_heading_deg of it."""
    heading = ego.poses[:, None, 2]
    ahead = to_local(road.xy, ego.poses[:, None, :2], yaw_to_cos_sin(heading))[..., 0]
    turn = wrap_angle(road.yaw - heading).abs()
    return road.valid & (ahead < ego.rear_bumper_m) & (turn < math.radians(rear_heading_deg))


def oncoming_vehicles(
    ego: EgoTensors,
    road: RoadUsers,
    speeds: torch.Tensor,
    velocities: torch.Tensor,
    fitted: torch.Tensor,
    *,
    oncoming_heading_deg: float,
    min_mps: float,
) -> torch.Tensor:
    """`(T, A)` a vehicle that heads and moves more than oncoming_heading_deg off the ego, at
    min_mps or faster: `speeds` `(T, A)` are the road users' speeds the NC rule reads, `velocities`
    `(T, A, 2)` and `fitted` `(T, A)` their fitted velocities and the rows that have one; both
    speeds count, as the direction of a fit slower than min_mps is the detection's jitter."""
    heading = ego.poses[:, None, 2]
    limit = math.radians(oncoming_heading_deg)
    facing = wrap_angle(road.yaw - heading).abs() > limit
    fast = (speeds >= min_mps) & (torch.linalg.vector_norm(velocities, dim=-1) >= min_mps)
    moving = torch.atan2(velocities[..., 1], velocities[..., 0])
    coming = fitted & fast & (wrap_angle(moving - heading).abs() > limit)
    return road.valid & (road.types == int(TrackedObjectType.VEHICLE))[None] & facing & coming


@dataclass(frozen=True)
class EpisodeContacts:
    """Every road user's first contact with the ego in one episode, `(A,)` over the columns of `road`.

    Every field is a tensor on the episode's device. contact: it touched the ego.
    tick: the row of its first contact, -1 without one. kind: ``ContactKind`` codes
    (``NONE`` without a contact). at_fault: the ego's fault (the NC rule above).
    straddles, off_road `(T,)`: the area flags, read on the rows on which some road
    user touches the ego (False elsewhere). excused `(T,)`: the caller's mask as
    passed (all False without one). speeds `(T, A)`: the road users' fitted speeds
    the rule used (``sim.kinematics.fitted_speeds``), for a caller that needs the
    same ones: 0 on a row without a fit, which the rule reads as stopped. fitted
    `(T, A)`: the rows with a fit (at least two valid rows within the half window).
    touching `(T, A)`: the road users whose box overlaps the ego's on each row.
    oncoming `(T, A)`: the oncoming-in-lane exception, read on each road user's first row
    touching the ego, the only row the rule reads (False on every other one and for obstacles).
    """

    contact: torch.Tensor
    tick: torch.Tensor
    kind: torch.Tensor
    at_fault: torch.Tensor
    straddles: torch.Tensor
    off_road: torch.Tensor
    excused: torch.Tensor
    speeds: torch.Tensor
    fitted: torch.Tensor
    touching: torch.Tensor
    oncoming: torch.Tensor

    def text(self, column: int) -> str:
        """The first contact of road user `column` in words: ``contact_text`` on its row.

        Raises IndexError for a column outside `contact` and ValueError for a road
        user without a contact (tick -1).
        """
        if not 0 <= column < len(self.contact):
            raise IndexError(f"no road user column {column} among {len(self.contact)}")
        if not bool(self.contact[column]):
            raise ValueError(f"road user {column} has no contact")
        tick = int(self.tick[column])
        return contact_text(
            ContactKind(int(self.kind[column])),
            straddles=bool(self.straddles[tick]),
            off_road=bool(self.off_road[tick]),
            excused=bool(self.excused[tick]),
            oncoming=bool(self.oncoming[tick, column]),
        )


def _oncoming_in_lane(
    ego: EgoTensors,
    road: RoadUsers,
    touching: torch.Tensor,
    candidate: torch.Tensor,
    lanes: LaneLayout | None,
) -> torch.Tensor:
    """`(T, A)` the oncoming-in-lane exception on each candidate's first row touching the ego (where
    ``first_contacts_torch``, with the same box test, decides its fault): the ego wholly in a lane
    running its way and reaching into no lane running the vehicle's way, the vehicle not wholly in
    a lane running its own; nothing without a map."""
    oncoming = torch.zeros_like(touching)
    first = touching.int().argmax(dim=0)
    columns = torch.arange(touching.shape[1], device=touching.device)
    user = torch.nonzero(touching.any(dim=0) & candidate[first, columns]).flatten()
    if lanes is None or not len(user):
        return oncoming
    row = first[user]
    ego_corners = ego.corners[row].cpu().numpy()
    yaw = road.yaw[row, user].cpu().numpy()
    ego_way = lanes.same_way(
        ego_corners, ego.poses[row, 2].cpu().numpy(), tolerance_m=LANE_TOLERANCE_M
    )
    into_theirs = lanes.enters_way(ego_corners, yaw, tolerance_m=LANE_TOLERANCE_M)
    their_way = lanes.same_way(
        road.corners[row, user].cpu().numpy(), yaw, tolerance_m=LANE_TOLERANCE_M
    )
    oncoming[row, user] = torch.from_numpy(ego_way & ~into_theirs & ~their_way).to(touching.device)
    return oncoming


def episode_contacts(
    scene: Any,
    ego: EgoTensors,
    road: RoadUsers,
    *,
    interval_s: float,
    speed_half_window_s: float = SPEED_HALF_WINDOW_S,
    rear_heading_deg: float = REAR_HEADING_DEG,
    excused: torch.Tensor | None = None,
    speeds: torch.Tensor | None = None,
    obstacles: torch.Tensor | None = None,
    layout: LaneLayout | None = None,
) -> EpisodeContacts:
    """Each road user's first contact with the ego and whose fault it is, in one call.

    scene carries the map and the global origins that register it (``LaneLayout``);
    ego and road are its tensors (``contacts.road_users``), on one device. The map is
    read only on the rows some road user touches the ego. excused `(T,)`: a bool
    mask of the rows on which straddling lanes is not the ego's fault (default:
    none). Road users with other rows than the ego, or an excused mask of another
    shape or type, raise ValueError instead of broadcasting; ``EgoTensors`` and
    ``RoadUsers`` check their own fields when built.

    A caller that knows the road users' speeds `(T, A)` passes them instead of the fit;
    `obstacles` `(A,)` marks the columns that are static objects (an at-fault contact
    whenever the ego moves, never excused); `layout` is the scene's ``LaneLayout`` when the
    caller has one. Without a scene (`None`) there is no map: a contact then reads as off
    the road, so a side contact counts as the ego's fault, and nothing is excused by the
    oncoming-in-lane exception.
    """
    half_window = round(speed_half_window_s / interval_s)
    if half_window < 1:
        raise ValueError("speed_half_window_s must cover at least one Scene row either side")
    device = ego.corners.device
    ticks = ego.corners.shape[0]
    if road.valid.shape[0] != ticks:
        raise ValueError(f"road users must have the ego's {ticks} rows, got {road.valid.shape[0]}")
    if excused is not None and (
        not isinstance(excused, torch.Tensor)
        or excused.dtype != torch.bool
        or tuple(excused.shape) != (ticks,)
    ):
        raise ValueError(
            f"excused must be a bool mask of shape ({ticks},) in a torch tensor, got"
            f" {type(excused).__name__} {getattr(excused, 'dtype', '')}"
            f" {tuple(getattr(excused, 'shape', ()))}"
        )
    touching = boxes_intersect(ego.corners[:, None], road.corners) & road.valid
    touched = touching.any(dim=1)
    straddles = torch.zeros(ticks, dtype=torch.bool, device=device)
    off_road = torch.zeros(ticks, dtype=torch.bool, device=device)
    lanes = None
    if bool(touched.any()):
        rows = torch.nonzero(touched).flatten()
        if scene is None and layout is None:
            off_road[rows] = True
        else:
            lanes = layout or LaneLayout(scene)
            flags = lanes.flags(ego.corners[rows].cpu().numpy())
            straddles[rows] = torch.from_numpy(flags[0]).to(device)
            off_road[rows] = torch.from_numpy(flags[1]).to(device)
    # A copy: the stored mask must not change with the caller's tensor after the call.
    free = torch.zeros_like(straddles) if excused is None else excused.to(device, copy=True)
    area_fault = (straddles & ~free) | off_road
    if speeds is None:
        speeds, fitted = fitted_speeds(
            road.xy, road.valid, half_window_rows=half_window, interval_s=interval_s
        )
    else:
        fitted = road.valid
    tracks = road.track_tensors()
    velocities, moving = fitted_velocities(
        road.xy, road.valid, half_window_rows=half_window, interval_s=interval_s
    )
    candidate = oncoming_vehicles(
        ego,
        road,
        speeds,
        velocities,
        moving,
        oncoming_heading_deg=ONCOMING_HEADING_DEG,
        min_mps=ONCOMING_MIN_MPS,
    )
    if obstacles is not None:
        candidate = candidate & ~obstacles
    oncoming = _oncoming_in_lane(ego, road, touching, candidate, lanes)
    exempt = from_behind(ego, road, rear_heading_deg=rear_heading_deg) | oncoming
    if obstacles is not None:
        tracks = replace(tracks, is_agent_instance=~obstacles)
        exempt = exempt & ~obstacles
    first = first_contacts_torch(
        ego.corners[None],
        ego.states[None],
        area_fault[None],
        tracks,
        track_speeds=speeds,
        exempt=exempt[None],
    )
    return EpisodeContacts(
        contact=first.contact[0],
        # first_contacts_torch leaves the last row as the tick of a road user without a contact.
        tick=first.tick[0].masked_fill(~first.contact[0], -1),
        kind=first.kind[0],
        at_fault=first.at_fault[0],
        straddles=straddles,
        off_road=off_road,
        excused=free,
        speeds=speeds,
        fitted=fitted,
        touching=touching,
        oncoming=oncoming,
    )
