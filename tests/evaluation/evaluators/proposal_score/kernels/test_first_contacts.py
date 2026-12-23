"""first_contacts_torch: the NC rule per track, and the inputs closed-loop evaluators add to it."""

import math

import pytest
import torch

from e2e_devkit.evaluation.contacts.collisions import (
    ContactKind,
    TrackTensors,
    first_contacts_torch,
    no_at_fault_collision_torch,
)
from e2e_devkit.geometry.boxes import box_corners
from e2e_devkit.sim.proposals.enums import StateIndex

TICKS = 10


def boxes(x, y, yaw, length, width, offset=0.0):
    """Corners `(T, 4, 2)` of one box per tick posed at x/y (tensors `(T,)` or floats)."""
    x = torch.as_tensor(x, dtype=torch.float64).expand(TICKS)
    y = torch.as_tensor(y, dtype=torch.float64).expand(TICKS)
    yaw = torch.full((TICKS,), float(yaw), dtype=torch.float64)
    pose = torch.stack([x, y, torch.cos(yaw), torch.sin(yaw)], -1)
    one = torch.ones(TICKS, dtype=torch.float64)
    return box_corners(pose, offset * one, length * one, width * one)


def ego(speed=5.0, y=0.0):
    """A 4 m x 2 m ego posed at its rear axle (1 m behind the centre) at x = 0, heading +x."""
    corners = boxes(0.0, y, 0.0, 4.0, 2.0, offset=1.0)
    states = torch.zeros(TICKS, 11, dtype=torch.float64)
    states[:, StateIndex.Y] = y
    states[:, StateIndex.VELOCITY_X] = speed
    return corners, states


def tracks(*columns, speed=5.0):
    """Tracks `(corners (T, 4, 2), valid (T,))`, agents with one snapshot speed."""
    count = len(columns)
    return TrackTensors(
        corners=torch.stack([c for c, _ in columns], 1),
        valid=torch.stack([v for _, v in columns], 1),
        is_agent_instance=torch.ones(count, dtype=torch.bool),
        velocity=torch.full((count,), speed, dtype=torch.float64),
        is_agent_type=torch.ones(count, dtype=torch.bool),
    )


def from_tick(tick):
    valid = torch.zeros(TICKS, dtype=torch.bool)
    valid[tick:] = True
    return valid


def contacts(ego_track, track_set, area=False, **options):
    corners, states = ego_track
    fault = torch.full((1, TICKS), area, dtype=torch.bool)
    return first_contacts_torch(corners[None], states[None], fault, track_set, **options)


def one(result, field):
    return getattr(result, field)[0, 0].item()


# The ego's box spans x -1..3 and y -1..1.
AHEAD = boxes(3.4, 0.0, math.pi / 2, 1.0, 1.0), from_tick(3)  # across the front bumper
BEHIND = boxes(-3.2, 0.0, 0.0, 4.5, 1.8), from_tick(3)  # on the rear bumper
BESIDE = boxes(0.0, 1.85, 0.0, 4.5, 1.8), from_tick(3)  # along the left side


def test_kinds_follow_the_nc_rule_at_the_first_contact():
    front = contacts(ego(), tracks(AHEAD))
    assert one(front, "contact") and one(front, "tick") == 3
    assert (one(front, "kind"), one(front, "at_fault")) == (ContactKind.FRONT, True)
    stopped_ego = contacts(ego(speed=0.0), tracks(AHEAD))
    assert (one(stopped_ego, "kind"), one(stopped_ego, "at_fault")) == (
        ContactKind.EGO_STOPPED,
        False,
    )
    stopped_track = contacts(ego(), tracks(BEHIND, speed=0.0))
    assert (one(stopped_track, "kind"), one(stopped_track, "at_fault")) == (
        ContactKind.TRACK_STOPPED,
        True,
    )
    rear = contacts(ego(), tracks(BEHIND))
    assert (one(rear, "kind"), one(rear, "at_fault")) == (ContactKind.REAR, False)


def test_a_lateral_contact_is_the_ego_fault_only_with_an_area_fault():
    side = contacts(ego(), tracks(BESIDE))
    assert (one(side, "kind"), one(side, "at_fault")) == (ContactKind.LATERAL, False)
    straddling = contacts(ego(), tracks(BESIDE), area=True)
    assert (one(straddling, "kind"), one(straddling, "at_fault")) == (ContactKind.LATERAL, True)


def test_no_contact_is_kind_none():
    far = boxes(40.0, 0.0, 0.0, 4.5, 1.8), from_tick(0)
    result = contacts(ego(), tracks(far))
    assert not one(result, "contact") and one(result, "kind") == ContactKind.NONE
    assert not one(result, "at_fault") and bool(result.known.all())


def test_per_tick_speeds_replace_the_snapshot_at_the_contact():
    moving_until_contact = torch.full((TICKS, 1), 5.0, dtype=torch.float64)
    moving_until_contact[3:] = 0.0  # standing from the contact tick on
    result = contacts(ego(), tracks(BEHIND), track_speeds=moving_until_contact)
    assert (one(result, "kind"), one(result, "at_fault")) == (ContactKind.TRACK_STOPPED, True)
    moving = torch.full((TICKS, 1), 5.0, dtype=torch.float64)
    result = contacts(ego(), tracks(BEHIND, speed=0.0), track_speeds=moving)
    assert (one(result, "kind"), one(result, "at_fault")) == (ContactKind.REAR, False)


def test_exempt_excuses_only_at_fault_contacts_at_their_tick():
    exempt = torch.zeros(1, TICKS, 1, dtype=torch.bool)
    exempt[0, 3] = True
    excused = contacts(ego(), tracks(BESIDE), area=True, exempt=exempt)
    assert (one(excused, "kind"), one(excused, "at_fault")) == (ContactKind.EXEMPT, False)
    later = torch.zeros(1, TICKS, 1, dtype=torch.bool)
    later[0, 4:] = True
    kept = contacts(ego(), tracks(BESIDE), area=True, exempt=later)
    assert (one(kept, "kind"), one(kept, "at_fault")) == (ContactKind.LATERAL, True)
    not_at_fault = contacts(ego(), tracks(BEHIND), exempt=exempt)
    assert one(not_at_fault, "kind") == ContactKind.REAR


def test_the_nc_score_is_the_lowest_penalty_over_the_first_contacts():
    corners, states = ego()
    track_set = tracks(AHEAD, BESIDE, BEHIND)
    track_set.is_agent_type[1] = False  # a static-object penalty class
    fault = torch.ones(1, TICKS, dtype=torch.bool)
    result = first_contacts_torch(corners[None], states[None], fault, track_set)
    assert result.at_fault[0].tolist() == [True, True, False]
    score = no_at_fault_collision_torch(corners[None], states[None], fault, track_set)
    assert score.tolist() == [0.0]
    track_set.is_agent_type[0] = False
    score = no_at_fault_collision_torch(corners[None], states[None], fault, track_set)
    assert score.tolist() == [pytest.approx(0.5)]


def test_a_batch_of_windows_and_proposals_equals_its_single_calls():
    egos = [ego(), ego(speed=0.0)]  # two proposals per window
    windows = [tracks(AHEAD, BEHIND), tracks(BESIDE, AHEAD)]
    corners = torch.stack([torch.stack([c for c, _ in egos])] * 2)  # [B=2, N=2, T, 4, 2]
    states = torch.stack([torch.stack([s for _, s in egos])] * 2)
    fault = torch.zeros(2, 2, TICKS, dtype=torch.bool)
    fault[1] = True
    exempt = torch.zeros(2, 1, TICKS, 2, dtype=torch.bool)  # one mask for both proposals
    exempt[1, 0, 3, 0] = True
    batched_tracks = TrackTensors(
        **{
            name: torch.stack([getattr(w, name) for w in windows])
            for name in ("corners", "valid", "is_agent_instance", "velocity", "is_agent_type")
        }
    )
    batched = first_contacts_torch(corners, states, fault, batched_tracks, exempt=exempt)
    for b, window in enumerate(windows):
        single = first_contacts_torch(corners[b], states[b], fault[b], window, exempt=exempt[b])
        for name in ("contact", "tick", "at_fault", "kind"):
            assert torch.equal(getattr(batched, name)[b], getattr(single, name)), (b, name)
    assert batched.kind[1, 0, 0].item() == ContactKind.EXEMPT
