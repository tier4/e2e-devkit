"""Crosswalk and area outlines of a native map, as arrays in its coordinates."""

from __future__ import annotations

import numpy as np
from t4scene.data.map import MapData

from .native import AREA_SUBTYPES, CROSSWALK_SUBTYPE, attribute, points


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
