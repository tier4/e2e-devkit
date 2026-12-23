"""Easy scenes: every road user counts, whatever the manoeuvre.

An easy scene (``MarginReference.every_road_user``) has no road user that interacts
with the ego, so there is no role to read: instead of the manoeuvre's rule
(``evaluator.MANOEUVRES``), every candidate road user counts as ``Role.ROAD_USER``
on every row, held to ``line_m["road_user"]``. The rows the evaluator counts on are
left as in every scene: inside the window, while the ego moves, while the road user's
box touches a road lanelet, before the judging stops, and never for a road user whose
contact was not the ego's fault. So one whose box never touches a road lanelet is
off the map and never counts, as in every rule.

A collision the ego causes fails an easy scene as it fails any other: contacts are
judged for every road user the evaluator keeps, counted or not.
"""

from __future__ import annotations

import torch

from .episode import Episode, Role


def every_road_user(episode: Episode) -> torch.Tensor:
    """The role `(T, A)`: ``Role.ROAD_USER`` on every row for each candidate road user."""
    return torch.where(
        episode.candidate[None].expand_as(episode.road.valid),
        int(Role.ROAD_USER),
        int(Role.NOT_COUNTED),
    )
