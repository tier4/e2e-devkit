"""Torch port of the at-fault-collision (NC) and time-to-collision (TTC) metrics.

Geometry is convex-quad SAT instead of shapely's STRtree: ego footprints and
T4 track boxes are oriented rectangles, and SAT with inclusive bounds matches
``intersects`` (touching counts) up to fp boundary cases.

Sequencing is the subtle part.  The CPU loops time forward and *excludes* a
track for a proposal after its first not-at-fault contact, so classification
happens at the first qualifying contact only:

* NC: red-light tokens never qualify; every other (proposal, track) pair is
  classified at its first decidable intersecting timestep -- if that contact is not at
  fault the pair never scores, and if it is, later contacts cannot change the
  outcome (min() with the same penalty).
* TTC: contacts at timesteps where ego is slower than the *config* threshold
  (5e-3, not get_collision_type's 5e-2) are skipped WITHOUT excluding the
  track, so the deciding contact is the first one in (time, projection-step)
  lexicographic order whose ego speed passes and whose fault can be decided.

With partial map coverage, lateral contacts whose fault depends on missing
geometry are skipped without settling the track. Map-independent violations
remain decidable.

Red lights therefore never enter these tensors at all; the track snapshot
quirks are kept: ``is_track_stopped`` and the penalty class read the unique
per-token snapshot (first appearance), not the per-timestep state, unless a
caller of ``first_contacts_torch`` passes per-timestep ``track_speeds``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch

from e2e_devkit.geometry.angles import turn, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import boxes_intersect
from e2e_devkit.geometry.polygons import segments_intersect_rings


def ttc_projection_steps(interval_s: float) -> range:
    """One-second TTC lookahead, sampled approximately every 0.3 seconds."""
    return range(0, math.ceil(1.0 / interval_s), max(1, round(0.3 / interval_s)))


@dataclass
class TrackTensors:
    """Per-window track set for the collision metrics (red lights excluded).

    corners: [T_obs, A, 4, 2] oriented-box corners per observation timestep
    valid:   [T_obs, A] track exists at that timestep
    is_agent_instance: [A] nuPlan ``Agent`` (has velocity) vs static object
    velocity: [A] unique-snapshot speed magnitude
    is_agent_type: [A] tracked_object_type in AGENT_TYPES (0.0 vs 0.5 penalty)
    """

    corners: torch.Tensor
    valid: torch.Tensor
    is_agent_instance: torch.Tensor
    velocity: torch.Tensor
    is_agent_type: torch.Tensor
    # [A, 4] = (min_x, min_y, max_x, max_y) over the track's valid frames;
    # SAT intersection implies bbox overlap, so tracks whose bbox misses the
    # ego's (TTC-extended) reach bbox are droppable with no effect.
    bboxes: torch.Tensor | None = None

    def restricted_to(self, keep: torch.Tensor) -> "TrackTensors":
        kept = keep.nonzero(as_tuple=False).squeeze(-1)
        return TrackTensors(
            corners=self.corners[:, kept],
            valid=self.valid[:, kept],
            is_agent_instance=self.is_agent_instance[kept],
            velocity=self.velocity[kept],
            is_agent_type=self.is_agent_type[kept],
            bboxes=None if self.bboxes is None else self.bboxes[kept],
        )


def _relative_angle(
    ego_xy: torch.Tensor,  # [..., 2]
    ego_heading: torch.Tensor,  # [...]
    agent_xy: torch.Tensor,  # [..., 2]
) -> torch.Tensor:
    """``get_agent_relative_angle``: the unsigned turn in ``[0, pi]`` from the ego heading to the agent; an agent exactly on the ego gets ``pi / 2`` (neither ahead nor behind), the ``arccos(0)`` of the original formula."""

    offset = agent_xy - ego_xy
    angle = turn(yaw_to_cos_sin(ego_heading), offset).abs()
    return torch.where((offset == 0).all(-1), math.pi / 2, angle)


# The PDM score is a published metric and keeps its own constants (nuPlan's and NavSim's), not the devkit's
# `STANDSTILL_MPS`: the speed under which the ego or a track stands in a collision, and the one under which the
# ego's projected box does not count for time-to-collision.
NC_STANDSTILL_MPS = 5e-2
TTC_STANDSTILL_MPS = 5e-3
_AHEAD_RAD = math.radians(30.0)
_BEHIND_RAD = math.radians(150.0)


class ContactKind(IntEnum):
    """A track's first decidable contact with the ego, in the order nuPlan's ``get_collision_type`` decides it."""

    NONE = 0  # no decidable contact
    EGO_STOPPED = 1  # the ego at or below the stopped speed: not its fault
    TRACK_STOPPED = 2  # a static object, or a track at or below the stopped speed: the ego's fault
    REAR = 3  # the track's centre more than 150 deg off the ego's heading: not its fault
    FRONT = 4  # the ego's front bumper on the track: the ego's fault
    LATERAL = 5  # any other contact: the ego's fault only with an area fault at that timestep
    EXEMPT = 6  # the ego's fault by the rule, excused by the caller's ``exempt`` mask


@dataclass(frozen=True)
class FirstContacts:
    """Every track's first decidable contact with every proposal; fields are ``[..., N, A]``.

    contact: a decidable contact happened. tick: its timestep (meaningless without
    one). at_fault: the ego's fault. kind: ``ContactKind`` values. known ``[..., N]``:
    some timestep was decidable (always True without ``area_known``).
    """

    contact: torch.Tensor
    tick: torch.Tensor
    at_fault: torch.Tensor
    kind: torch.Tensor
    known: torch.Tensor


def first_contacts_torch(
    ego_corners: torch.Tensor,  # [N, T, 4, 2] FL/RL/RR/FR
    ego_states: torch.Tensor,  # [N, T, 11]
    ego_area_fault: torch.Tensor,  # [N, T] multiple-lanes OR non-drivable
    tracks: TrackTensors,
    standstill_mps: float = NC_STANDSTILL_MPS,
    area_known: torch.Tensor | None = None,  # [..., N, T]; unknown lateral hits are undecidable
    *,
    track_speeds: torch.Tensor | None = None,  # [..., T_obs, A] per-timestep speeds
    exempt: torch.Tensor
    | None = None,  # [..., N or 1, T, A] contacts that are never the ego's fault
) -> FirstContacts:
    """The NC rule (``no_at_fault_collision_torch``) per track: each track's first decidable contact.

    The ego is at fault unless it was stopped; when it was moving, for a stopped
    track, for its front bumper on a track not behind it, and for a lateral
    contact with ``ego_area_fault`` at that timestep. Callers that deviate from
    the NC inputs say so through two optional arguments: ``track_speeds`` replaces
    each track's snapshot ``velocity`` by its speed at the contact, and ``exempt``
    excuses an at-fault contact (``ContactKind.EXEMPT``).
    """
    from e2e_devkit.sim.proposals.enums import StateIndex

    # Every axis is addressed from the end, and the "state at the first hit"
    # lookups go through ``torch.gather`` rather than ``ego_states[rows, first_t]``.
    # Positional advanced indexing is what tied this kernel to a rank-3 input;
    # gather expresses the same take-along-the-time-axis for any number of leading
    # batch axes. So ``[N, T, ...]`` still works unchanged and ``[B, N, T, ...]``
    # scores a whole batch of windows in one call, with the tracks broadcast per
    # window instead of shared. Pad columns are neutralised by ``valid``, which is
    # already anded into ``hits`` below -- a padded track can never hit, so it
    # cannot reach ``at_fault`` and cannot lower the ``amin``.
    n_time = ego_corners.shape[-3]
    num_tracks = tracks.corners.shape[-3]
    track_quads = tracks.corners[..., :n_time, :, :, :]  # [..., T, A, 4, 2]
    track_valid = tracks.valid[..., :n_time, :]

    hits = (
        boxes_intersect(ego_corners[..., None, :, :], track_quads[..., None, :, :, :, :])
        & track_valid[..., None, :, :]
    )  # [..., N, T, A]

    if track_speeds is None:
        track_stopped = (~tracks.is_agent_instance) | (
            tracks.velocity <= standstill_mps
        )  # [..., A]
        stopped_track = track_stopped[..., None, None, :]
    else:
        track_stopped = (~tracks.is_agent_instance)[..., None, :] | (
            track_speeds[..., :n_time, :] <= standstill_mps
        )  # [..., T, A]
        stopped_track = track_stopped[..., None, :, :]
    known = torch.ones(ego_corners.shape[:-3], dtype=torch.bool, device=ego_corners.device)
    if area_known is not None:
        angle = _relative_angle(
            ego_states[..., :2].unsqueeze(-2),
            ego_states[..., StateIndex.HEADING].unsqueeze(-1),
            track_quads.mean(dim=-2).unsqueeze(-4),
        )
        front = segments_intersect_rings(
            ego_corners[..., 0, :].unsqueeze(-2),
            ego_corners[..., 3, :].unsqueeze(-2),
            track_quads.unsqueeze(-5),
        )
        stopped = (
            torch.hypot(
                ego_states[..., StateIndex.VELOCITY_X], ego_states[..., StateIndex.VELOCITY_Y]
            )
            <= standstill_mps
        )
        # Only a decidable first contact can settle a track.
        no_contact = ~hits.any(dim=-1)
        hits &= (
            area_known.unsqueeze(-1)
            | stopped.unsqueeze(-1)
            | stopped_track
            | (angle > _BEHIND_RAD)
            | front
        )
        known = (no_contact | hits.any(dim=-1)).any(dim=-1)
        ego_area_fault = ego_area_fault & area_known

    any_hit = hits.any(dim=-2)  # [..., N, A]
    time_index = torch.arange(n_time, device=hits.device)[:, None]  # [T, 1]
    first_t = (
        torch.where(hits, time_index, torch.full_like(time_index, n_time))
        .amin(dim=-2)
        .clamp(max=n_time - 1)
    )  # [..., N, A]; guaranteed-first, sentinel clamped for the no-hit rows

    ego_at_hit = torch.gather(
        ego_states, -2, first_t[..., None].expand(*first_t.shape, ego_states.shape[-1])
    )  # [..., N, A, 11]
    ego_speed = torch.hypot(
        ego_at_hit[..., StateIndex.VELOCITY_X], ego_at_hit[..., StateIndex.VELOCITY_Y]
    )
    ego_stopped = ego_speed <= standstill_mps

    if track_speeds is None:
        track_stopped_at_hit = track_stopped[..., None, :]  # [..., 1, A]
    else:
        track_stopped_at_hit = torch.gather(
            track_stopped[..., None, :, :].expand(*first_t.shape[:-1], n_time, num_tracks),
            -2,
            first_t[..., None, :],
        ).squeeze(-2)  # [..., N, A]

    # Take each track's quad at its own first-hit timestep. gather cannot drop a
    # rank, so the proposal axis is carried through as a singleton and squeezed.
    track_at_hit = torch.gather(
        track_quads[..., None, :, :, :, :].expand(*first_t.shape[:-1], n_time, num_tracks, 4, 2),
        -4,
        first_t[..., None, :, None, None].expand(*first_t.shape[:-1], 1, num_tracks, 4, 2),
    ).squeeze(-4)  # [..., N, A, 4, 2]
    centroid = track_at_hit.mean(dim=-2)  # rectangle centroid == corner mean
    angle = _relative_angle(ego_at_hit[..., :2], ego_at_hit[..., StateIndex.HEADING], centroid)
    behind = angle > _BEHIND_RAD

    ego_at_hit_corners = torch.gather(
        ego_corners, -3, first_t[..., None, None].expand(*first_t.shape, 4, 2)
    )  # [..., N, A, 4, 2]
    front_hit = segments_intersect_rings(
        ego_at_hit_corners[..., 0, :], ego_at_hit_corners[..., 3, :], track_at_hit
    )

    fault_area = torch.gather(ego_area_fault, -1, first_t)  # [..., N, A]

    at_fault = (~ego_stopped) & (
        track_stopped_at_hit | ((~behind) & front_hit) | ((~behind) & (~front_hit) & fault_area)
    )
    at_fault = at_fault & any_hit

    kind = torch.full_like(first_t, int(ContactKind.LATERAL))
    kind = torch.where(~behind & front_hit, int(ContactKind.FRONT), kind)
    kind = torch.where(behind, int(ContactKind.REAR), kind)
    kind = torch.where(track_stopped_at_hit, int(ContactKind.TRACK_STOPPED), kind)
    kind = torch.where(ego_stopped, int(ContactKind.EGO_STOPPED), kind)
    if exempt is not None:
        excusable = exempt[..., :n_time, :].expand(*first_t.shape[:-1], n_time, num_tracks)
        excused = at_fault & torch.gather(excusable, -2, first_t[..., None, :]).squeeze(-2)
        kind = torch.where(excused, int(ContactKind.EXEMPT), kind)
        at_fault = at_fault & ~excused
    kind = torch.where(any_hit, kind, int(ContactKind.NONE))
    return FirstContacts(contact=any_hit, tick=first_t, at_fault=at_fault, kind=kind, known=known)


def no_at_fault_collision_torch(
    ego_corners: torch.Tensor,  # [N, T, 4, 2] FL/RL/RR/FR
    ego_states: torch.Tensor,  # [N, T, 11]
    ego_area_fault: torch.Tensor,  # [N, T] multiple-lanes OR non-drivable
    tracks: TrackTensors,
    standstill_mps: float = NC_STANDSTILL_MPS,
    area_known: torch.Tensor | None = None,  # [..., N, T]; unknown lateral hits are undecidable
) -> torch.Tensor:  # [N] NC score in {1.0, 0.5, 0.0}, NaN if no observation is decidable
    """The NC score: the lowest penalty over every track's first contact (``first_contacts_torch``)."""
    contacts = first_contacts_torch(
        ego_corners, ego_states, ego_area_fault, tracks, standstill_mps, area_known
    )
    if tracks.corners.shape[-3] == 0:
        return torch.ones(ego_states.shape[:-2], dtype=ego_states.dtype, device=ego_corners.device)
    zero = torch.zeros((), dtype=ego_states.dtype, device=ego_corners.device)
    penalty = torch.where(tracks.is_agent_type[..., None, :], zero, zero + 0.5)
    scores = torch.where(contacts.at_fault, penalty, torch.ones_like(penalty))
    result = scores.amin(dim=-1)
    if area_known is not None:
        result = torch.where(contacts.known | (result < 1.0), result, float("nan"))
    return result


def ttc_torch(
    ego_corners: torch.Tensor,  # [N, T, 4, 2]
    ego_states: torch.Tensor,  # [N, T, 11]
    ego_area_fault: torch.Tensor,  # [N, T]
    rear_axle_in_intersection: torch.Tensor,  # [N, T]
    tracks: TrackTensors,
    interval_s: float,
    standstill_mps: float = TTC_STANDSTILL_MPS,
    area_known: torch.Tensor | None = None,  # [..., N, T]
) -> torch.Tensor:  # [N] TTC score in {1.0, 0.0}, NaN if no projection is decidable
    from e2e_devkit.sim.proposals.enums import StateIndex

    # Rank-generic for the same reason as ``no_at_fault_collision_torch``: axes
    # addressed from the end, and the first-hit lookups through ``gather`` /
    # ``index_select`` instead of positional advanced indexing. ``[B, N, T, ...]``
    # therefore scores a batch of windows in one call.
    n_time = ego_corners.shape[-3]
    num_tracks = tracks.corners.shape[-3]
    offsets = ttc_projection_steps(interval_s)
    future_steps = torch.arange(
        offsets.start, offsets.stop, offsets.step, device=ego_corners.device
    )
    n_steps = future_steps.shape[0]

    speeds = torch.hypot(
        ego_states[..., StateIndex.VELOCITY_X], ego_states[..., StateIndex.VELOCITY_Y]
    )  # [N, T]
    direction = yaw_to_cos_sin(ego_states[..., StateIndex.HEADING]) * speeds[..., None]  # [N, T, 2]

    delta_t = future_steps.to(ego_corners.dtype) * interval_s  # [S]
    projected = (
        ego_corners[..., None, :, :] + (direction[..., None, :] * delta_t[:, None])[..., None, :]
    )  # [..., N, T, S, 4, 2]

    obs_index = torch.arange(n_time, device=ego_corners.device)[:, None] + future_steps[None]
    # [T, S] observation timestep per pair. ``index_select`` on the observation
    # axis, then split it back into (T, S) -- ``corners[obs_index]`` would only
    # index axis 0, which forecloses a batch axis in front of it.
    flat_obs = obs_index.reshape(-1)
    track_quads = tracks.corners.index_select(-4, flat_obs).unflatten(
        -4, (n_time, n_steps)
    )  # [..., T, S, A, 4, 2]
    track_valid = tracks.valid.index_select(-2, flat_obs).unflatten(
        -2, (n_time, n_steps)
    )  # [..., T, S, A]

    hits = (
        boxes_intersect(projected[..., None, :, :], track_quads[..., None, :, :, :, :, :])
        & track_valid[..., None, :, :, :]
    )  # [..., N, T, S, A]

    # The deciding pair: first (t, s) lexicographically whose ego speed at t
    # passes the config threshold.
    speed_ok = speeds >= standstill_mps  # [N, T]
    qualifying = hits & speed_ok[..., None, None]
    if area_known is not None:
        no_contact = ~qualifying.any(dim=-1)
        angle = _relative_angle(
            ego_states[..., :2][..., None, None, :],
            ego_states[..., StateIndex.HEADING][..., None, None],
            track_quads.mean(dim=-2).unsqueeze(-5),
        )
        qualifying &= area_known[..., None, None] | (angle < _AHEAD_RAD) | (angle > _BEHIND_RAD)
        has_known = (no_contact | qualifying.any(dim=-1)).any(dim=(-2, -1))
        ego_area_fault = ego_area_fault & area_known
        rear_axle_in_intersection = rear_axle_in_intersection & area_known
    n_pairs = n_time * n_steps
    flat = qualifying.flatten(-3, -2)  # [..., N, TS, A]
    any_hit = flat.any(dim=-2)
    pair_index = torch.arange(n_pairs, device=hits.device)[:, None]  # [TS, 1]
    first_pair = (
        torch.where(flat, pair_index, torch.full_like(pair_index, n_pairs))
        .amin(dim=-2)
        .clamp(max=n_pairs - 1)
    )  # [..., N, A]; lexicographic-first by construction
    first_t = first_pair // n_steps

    ego_at = torch.gather(
        ego_states, -2, first_t[..., None].expand(*first_t.shape, ego_states.shape[-1])
    )  # [..., N, A, 11]

    # The (T, S) pair axes are already flattened in ``first_pair``, so flatten
    # them in the quads too and take along that single axis -- same element as
    # ``track_quads[first_t, first_s, cols]``, without positional indexing.
    track_at = torch.gather(
        track_quads.flatten(-5, -4)[..., None, :, :, :, :].expand(
            *first_pair.shape[:-1], n_pairs, num_tracks, 4, 2
        ),
        -4,
        first_pair[..., None, :, None, None].expand(*first_pair.shape[:-1], 1, num_tracks, 4, 2),
    ).squeeze(-4)  # [..., N, A, 4, 2]
    centroid = track_at.mean(dim=-2)
    angle = _relative_angle(ego_at[..., :2], ego_at[..., StateIndex.HEADING], centroid)
    ahead = angle < _AHEAD_RAD
    behind = angle > _BEHIND_RAD

    area_fault = torch.gather(ego_area_fault, -1, first_t) | torch.gather(
        rear_axle_in_intersection, -1, first_t
    )
    triggers = ahead | (area_fault & (~behind))
    triggers = triggers & any_hit

    result = torch.where(
        triggers.any(dim=-1),
        torch.zeros((), dtype=torch.float64, device=hits.device),
        torch.ones((), dtype=torch.float64, device=hits.device),
    )
    if area_known is not None:
        result = torch.where(has_known | (result < 1.0), result, float("nan"))
    return result
