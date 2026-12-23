"""The plans the batched simulator follows: their layout and the conversion of a model's plans to it."""

from __future__ import annotations

import torch

from e2e_devkit.geometry.polylines import segment_lengths

PLAN_WIDTH = 7
"""The columns of a published plan: `[x, y, cos, sin, speed, acceleration, front wheel angle]`."""


def published_plans(plans: torch.Tensor, dt: float) -> torch.Tensor:
    """Return the plans `(B, T, 7)` `[x, y, cos, sin, speed, acceleration, front wheel angle]` a planner node publishes for the model plans `(B, T, 4)`.

    The model plans are in each ego's frame, `dt` apart. A point's speed is its distance from the
    point before (the ego, at the origin, for the first) over `dt`. Its acceleration is the forward
    difference of the speeds (zero for the last). The wheel angle is zero.
    """
    points = torch.nn.functional.pad(plans[..., :2], (0, 0, 1, 0))
    speed = segment_lengths(points) / dt
    acceleration = torch.cat(
        ((speed[:, 1:] - speed[:, :-1]) / dt, torch.zeros_like(speed[:, :1])), dim=1
    )
    return torch.cat(
        (plans[..., :4], torch.stack((speed, acceleration, torch.zeros_like(speed)), dim=-1)),
        dim=-1,
    )
