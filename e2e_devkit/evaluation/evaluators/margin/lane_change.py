"""Lane change: which road users count, and when.

A pull-out is judged by this rule too (``evaluator.MANOEUVRES``).

- Every candidate road user counts (``Role.ROAD_USER``). Like every rule's, its
  distance counts only on the rows on which its box touches a road lanelet (the
  evaluator's rows): one off the map never counts for a distance (a collision with
  it still counts).
- Distances count while the ego is not wholly inside the lane it starts in (its
  four corners in that lane, ``contacts.lane_layout.PathLaneLayout.start_lanes``), inside
  the scene window. Before it starts leaving its lane, nothing is measured.
- A collision the ego causes counts until the run ends, the window's tail
  included. After a contact that is not the ego's fault, nothing later is
  judged when that road user then drives well into the ego: a replayed road user
  cannot react (see ``evaluator``).
- The line of every road user is 0 m for now: only a collision the ego causes
  fails.
"""

from __future__ import annotations

import torch

from .episode import Episode, Role


def lane_change(episode: Episode) -> torch.Tensor:
    """The role `(T, A)` in which each road user's distance counts on each row (``Role`` codes)."""
    return torch.where(
        episode.out_of_lane[:, None] & episode.candidate[None],
        int(Role.ROAD_USER),
        int(Role.NOT_COUNTED),
    )
