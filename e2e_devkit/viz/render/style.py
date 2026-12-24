"""Drawing styles, render options and the colours of the rendered frames."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

VIEW_HALF_M = 50.0
OPEN_LOOP_VIEW_HALF_M = 60.0
BACKGROUND = "#e6edf5"
AXES = "#f4f8fc"
GRID = "#c3d0e0"
LANE_CENTER = "#a9bdd6"
LANE_BORDER = "#5d7fa6"
ROAD_BORDER = "#d62728"
STOP_LINE = "#e8562a"
ROUTE = "#00acc1"
EGO = "#1a3d8f"
GHOST_EGO = "#e65100"
EGO_PLAN = "#0d2461"
GOAL = "#ffc107"
RECORDED_EGO = "#37474f"
INTERSECTION = "#7e57c2"
CROSSWALK = "#78909c"
OBJECT = "#8d6e63"
HISTORY = "#78909c"
LIDAR = "#7b8794"
#: One colour per compared model, in order: a plan in a picture of several models.
SERIES = ("#d95926", "#3987e5", "#56bd6a", "#c484e0")
NOTES_EDGE = "#90a4ae"
#: Secondary text: chart notes and footnotes.
MUTED_TEXT = "#5f6b7a"
DISTANCE_LINE = "#263238"
NEIGHBOR_LINE = "#c62828"
PEDESTRIAN = "#7e57c2"
BICYCLE = "#26c6da"
VEHICLES = (
    "#4a90d9",
    "#5c6bc0",
    "#3949ab",
    "#7986cb",
    "#42a5f5",
    "#607d8b",
    "#8e9bd6",
    "#2e86ab",
)
VEHICLE_CLASS, PEDESTRIAN_CLASS, BICYCLE_CLASS = range(3)
GREEN_LIGHT, AMBER_LIGHT, RED_LIGHT, UNKNOWN_LIGHT = range(4)
TRAFFIC_LIGHT = {
    GREEN_LIGHT: "#2e7d32",
    AMBER_LIGHT: "#f9a825",
    RED_LIGHT: "#d50000",
    UNKNOWN_LIGHT: "#6b7280",
}


@dataclass(frozen=True)
class Pen:
    """Line style; `dash` is None, `"dash"` or `"dot"`."""

    color: str
    width: float = 1.0
    alpha: float = 1.0
    dash: str | None = None


@dataclass(frozen=True)
class Fill:
    """Area style."""

    color: str
    alpha: float = 1.0


@dataclass(frozen=True)
class Marker:
    """Point style: `size` is the radius in pixels.

    `symbol` is `circle`, `square`, `diamond`, `star`, `triangle-up` or `triangle-right`, one or one
    per point. The edge, drawn inside, is `edge_width` pixels wide (times the supersampling, rounded
    down).
    """

    size: float
    color: str
    symbol: str | Sequence[str] = "circle"
    edge: str | None = None
    edge_width: float = 0.5


@dataclass(frozen=True)
class Font:
    """Text style; `boxed` outlines a rounded box of that colour behind the text."""

    size: int
    color: str
    boxed: str | None = None


@dataclass(frozen=True)
class RenderOptions:
    """The square viewport half width around the ego, the grid step and whether to draw the axes."""

    view_half_m: float = VIEW_HALF_M
    grid_m: float = 20.0
    axes: bool = True


def agent_color(label: int, key: str) -> str:
    """The class colour of a pedestrian or bicycle, else a vehicle colour chosen by a CRC of `key`."""
    if label == PEDESTRIAN_CLASS:
        return PEDESTRIAN
    if label == BICYCLE_CLASS:
        return BICYCLE
    return VEHICLES[zlib.crc32(key.encode()) % len(VEHICLES)]
