"""Does the ego stay near the recorded (human) path? Shared by closed-loop evaluators.

Each ego position is projected onto the recorded path
(``proposal_score.kernels.geometry.TorchPolyline``, exact arc length). The path runs
alongside the ego until ``end_margin_m`` before its end; past that the ego may
go its own way. A row is off the route when it is farther than ``deviation_m``
from the path while the path runs alongside. ``path_progress`` reads how far along
the path each row is (``lane_goal``: how far a run's rear bumper or box centre is).
"""

from __future__ import annotations

import torch

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.geometry import TorchPolyline


def _project(ego_xy: torch.Tensor, path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Each row's distance to the path and arc length along it `(T,)`, and the path's length."""
    line = TorchPolyline(path.to(ego_xy.dtype))
    if float(line.length) <= 0.0:
        raise ValueError("the recorded path must have a positive length")
    along = torch.cat([line.project(rows) for rows in ego_xy.split(256)])  # bounded memory
    nearest = line.interpolate(along)[:, :2]
    return torch.linalg.vector_norm(ego_xy - nearest, dim=-1), along, float(line.length)


def distance_to_path(ego_xy: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
    """Each row's distance (m) to the recorded path `(T,)`.

    ``ego_xy`` is `(T, 2)` and ``path`` `(R, 2)`.

    The distance is ``route_check``'s projection without its end margin: past the end of the
    path the distance runs to its last point, before the start to its first point
    (within 1e-5 m, the smallest arc length ``TorchPolyline`` reads). A path without
    length raises ValueError, so a recorded drive that stood still needs its own
    distance. The margin evaluator reads it to tell when the ego follows the
    recorded drive; it stays here, beside ``route_check``, so that the two share
    one projection (``_project``).
    """
    return _project(ego_xy, path)[0]


def path_progress(ego_xy: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
    """Each row's progress (m) along the recorded path `(T,)`: the arc length of its nearest point.

    ego_xy `(T, 2)` and path `(R, 2)` as ``distance_to_path``, through the same
    projection: 0 before the path's start, its length past its end. A path without
    length raises ValueError.
    """
    return _project(ego_xy, path)[1]


def route_check(
    ego_xy: torch.Tensor,
    path: torch.Tensor,
    *,
    deviation_m: float,
    end_margin_m: float,
) -> tuple[int | None, float]:
    """The first row off the route (None when none) and the largest deviation while alongside, in m.

    ego_xy `(T, 2)` and path `(R, 2)` on one device, in the same axes.
    """
    lateral, along, length = _project(ego_xy, path)
    alongside = along < length - end_margin_m
    off = torch.nonzero(alongside & (lateral > deviation_m)).flatten()
    deviation = float(lateral[alongside].max()) if bool(alongside.any()) else 0.0
    return (int(off[0]) if len(off) else None), deviation
