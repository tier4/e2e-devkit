"""Crosswalk and area outlines of a native map, as arrays in its coordinates."""

from __future__ import annotations

import numpy as np
from t4scene.data.map import MapData

from .native import (
    AREA_SUBTYPES,
    CROSSWALK_SUBTYPE,
    TRAFFIC_LIGHT_SUBTYPE,
    attribute,
    points,
)


def crosswalk_rings(data: MapData) -> list[np.ndarray]:
    """The outline `(V, 3)` of every crosswalk lanelet, in map order."""
    return [
        points(lane.polygon3d())
        for lane in data.lanelet_map.laneletLayer
        if attribute(lane, "subtype") == CROSSWALK_SUBTYPE
    ]


def area_rings(data: MapData) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """The outer ring `(P, 3)` and the hole rings of every drivable area, in map order."""
    return [
        (points(area.outerBoundPolygon()), [points(hole) for hole in area.innerBoundPolygons()])
        for area in data.lanelet_map.areaLayer
        if attribute(area, "subtype") in AREA_SUBTYPES
    ]


def unsignalled_stop_lines(data: MapData) -> list[np.ndarray]:
    """The points `(V, 3)` of every `stop_line` line string no traffic light refers to, in ID order."""
    signalled = {
        line.id
        for element in data.lanelet_map.regulatoryElementLayer
        if attribute(element, "subtype") == TRAFFIC_LIGHT_SUBTYPE
        and "ref_line" in element.parameters
        for line in element.parameters["ref_line"]
    }
    return [
        points(line)
        for line in sorted(data.lanelet_map.lineStringLayer, key=lambda line: line.id)
        if attribute(line, "type") == "stop_line" and line.id not in signalled and len(line) >= 2
    ]
