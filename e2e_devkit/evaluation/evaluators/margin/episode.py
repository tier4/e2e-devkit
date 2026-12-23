"""What the margin evaluator's manoeuvre rules read, and the roles they assign.

``Episode`` holds the measurements of one executed episode that a rule reads;
a field is added when a rule needs it. A rule (``Rule``) returns the role
`(T, A)` in which each road user's distance counts on each row (``Role``
codes). The evaluator (``evaluator``) builds the Episode and runs the rule of
the reference's manoeuvre (``evaluator.MANOEUVRES``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import torch

from e2e_devkit.evaluation.contacts.road_users import RoadUsers


class Role(IntEnum):
    """Why a road user's distance counts (``line_m`` keys are the lower-case names)."""

    NOT_COUNTED = 0  # not a candidate, or a row on which its distance does not count
    ROAD_USER = 1  # any road user (lane change, pull-out; others of a trailing-vehicle avoidance)
    AVOIDED_OBJECT = 2  # avoidance: a standing vehicle (also an oncoming one, while it stands)
    ONCOMING = 3  # avoidance: a moving vehicle heading against the ego
    ONCOMING_VRU = 4  # avoidance: a moving pedestrian or bicycle heading against the ego


@dataclass(frozen=True)
class Episode:
    """The measurements of one executed episode that a manoeuvre's rule reads, on the evaluator's device.

    candidate `(A,)`: the road user comes near the executed or the recorded ego
    inside the window. out_of_lane `(T,)`: the executed ego is not wholly inside
    the lane it starts in, along the recorded drive
    (``contacts.lane_layout.PathLaneLayout.start_lanes``; always, when it starts in none).

    The easy-scene rule (``every_road_user``) reads only candidate and road's shape
    `(T, A)` (``road.valid``). Avoidance (``avoidance``) also reads: in_window `(T,)`, the
    rows of the scene window (cut to the executed rows), the only ones it reads the
    roles on; road, the road users that can count (seen rows, types, positions and
    headings);
    speeds `(T, A)`, their fitted speeds, the contact rule's
    (``contacts.contact.EpisodeContacts.speeds``) except NaN on a row without a fit
    (an unknown speed, not a standstill); recorded_poses `(R, 3)`, the recorded
    drive's poses on its first R <= T rows; same_way `(T,)`, the executed ego lies
    wholly in one lane that runs its way, widened by ``lane_tolerance_m`` like the
    start lane (``contacts.lane_layout.LaneLayout.same_way``; measured only for the
    manoeuvres in ``evaluator.MEASURES_SAME_WAY``, None for the others);
    trailing_vehicle (``MarginReference.trailing_vehicle``); and its thresholds
    standing_mps, oncoming_heading_deg, oncoming_range_m and oncoming_min_mps
    (``MarginConfig``).
    """

    candidate: torch.Tensor
    out_of_lane: torch.Tensor
    in_window: torch.Tensor
    road: RoadUsers
    speeds: torch.Tensor
    recorded_poses: torch.Tensor
    same_way: torch.Tensor | None
    trailing_vehicle: bool
    standing_mps: float
    oncoming_heading_deg: float
    oncoming_range_m: float
    oncoming_min_mps: float


Rule = Callable[[Episode], torch.Tensor]
