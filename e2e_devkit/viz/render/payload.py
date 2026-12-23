"""The picklable description of one rendered frame in world coordinates around the live ego."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from t4scene.data.ego import TurnIndicator

from e2e_devkit.viz.render.style import VIEW_HALF_M


@dataclass(frozen=True)
class EgoReadout:
    """The pose the payload is centred on and the state shown in the header."""

    x: float
    y: float
    cos: float
    sin: float
    speed: float
    yaw_rate: float = 0.0
    turn_indicator: int = 0
    accel: float | None = None


@dataclass(frozen=True)
class LaneSet:
    """Lane centres and boundaries `(L, P, 2)`.

    `valid` `(L,)` marks the rows and `point_valid` `(L, P)` the points that hold geometry.
    `light` `(L,)` is the current light state per lane, -1 for a lane without one.
    """

    center: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    valid: torch.Tensor
    point_valid: torch.Tensor
    light: torch.Tensor | None = None


@dataclass(frozen=True)
class PolySet:
    """Padded polylines or rings `(K, P, 2)` with their valid rows `(K,)` and points `(K, P)`."""

    points: torch.Tensor
    valid: torch.Tensor
    point_valid: torch.Tensor


@dataclass(frozen=True)
class AgentSet:
    """The agents inside the viewport, `N` of them.

    `slots` `(N,)` is the tensor slot, `history` `(N, T, 4)` the poses ending now and `step_valid`
    `(N, T)` the valid steps. `length`, `width` and `label` (the class) are `(N,)`, and `colors`
    holds one colour per agent. `round` `(N,)` marks cylinders, whose `length` is their diameter.
    `oriented` `(N,)` marks agents with a known heading. When absent, none is round and all are
    oriented.
    """

    slots: torch.Tensor
    history: torch.Tensor
    step_valid: torch.Tensor
    length: torch.Tensor
    width: torch.Tensor
    label: torch.Tensor
    colors: list[str]
    round: torch.Tensor | None = None
    oriented: torch.Tensor | None = None

    @property
    def current(self) -> torch.Tensor:
        """The current poses `(N, 4)`."""
        return self.history[:, -1]


def no_polys() -> PolySet:
    """An empty polyline set."""
    return PolySet(
        torch.zeros(0, 2, 2, dtype=torch.float64),
        torch.zeros(0, dtype=torch.bool),
        torch.zeros(0, 2, dtype=torch.bool),
    )


@dataclass(frozen=True)
class FramePayload:
    """Everything the layers draw, in world coordinates as CPU float64 tensors.

    `ego_plan` and `recorded_future` are `(T, 4)`, `goal` and `recorded_ego` are `(4,)`, and each
    distance line runs from a point `(2,)` to a point `(2,)`. Crosswalks, object footprints and
    notes come from a T4Scene only.
    """

    ego: EgoReadout
    ego_shape: tuple[float, float, float] | None
    lanes: LaneSet
    route: LaneSet
    road_borders: PolySet
    stop_lines: PolySet
    intersection_areas: PolySet
    agents: AgentSet
    ego_plan: torch.Tensor | None = None
    recorded_future: torch.Tensor | None = None
    goal: torch.Tensor | None = None
    recorded_ego: torch.Tensor | None = None
    distance_lines: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    title: str = ""
    view_half_m: float = VIEW_HALF_M
    crosswalks: PolySet = field(default_factory=no_polys)
    object_polygons: PolySet = field(default_factory=no_polys)
    notes: tuple[str, ...] = ()
    lane_boundaries: PolySet | None = None


def valid_steps(poses: torch.Tensor) -> torch.Tensor:
    """The steps of poses `(..., T, 4)` that hold a pose."""
    return poses[..., 2] ** 2 + poses[..., 3] ** 2 > 0.5


def stride_steps(count: int, stride: int) -> list[int]:
    """Every `stride`-th index of `count` plus the last one; empty when disabled."""
    if stride <= 0 or count == 0:
        return []
    steps = list(range(stride - 1, count, stride))
    if not steps or steps[-1] != count - 1:
        steps.append(count - 1)
    return steps


def readout_line(ego: EgoReadout, goal: torch.Tensor | None) -> str:
    """The ego state line under the title; the acceleration only when known."""
    accel = "" if ego.accel is None else f"a={ego.accel:+.2f} m/s²  "
    text = (
        f"ego  v={ego.speed:.1f} m/s ({ego.speed * 3.6:.0f} km/h)  "
        f"{accel}"
        f"yawrate={math.degrees(ego.yaw_rate):+.1f}°/s  "
        f"turn={TurnIndicator(ego.turn_indicator).name}"
    )
    if goal is not None:
        text += f"  goal_d={float(torch.hypot(goal[0] - ego.x, goal[1] - ego.y)):.1f} m"
    return text
