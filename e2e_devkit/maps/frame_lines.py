"""The map's lines near a frame, in its planar ego axes.

Lines are selected by type and by the frame's window from `EvaluationMapGeometry`'s spatial index,
projected, and padded into arrays.
"""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from t4scene import T4Frame
from t4scene.data.map import MapData

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import frame_square_bounds

from .borders import border_set
from .frames import project_points
from .lane_index import EvaluationMapGeometry, within_window
from .native import CROSSWALK_SUBTYPE, attribute, points


def pack(lines: Sequence[np.ndarray], width: int, *, repeat_last: bool = True) -> np.ndarray:
    """Return `lines` (each `(P, width)`, at least one point) as one array `(L, P_max, width)`.

    Past its end a line repeats its last point, or is 0 without `repeat_last`.
    """
    if not lines:
        return np.empty((0, 2, width))
    count = max(len(line) for line in lines)
    out = np.empty((len(lines), count, width))
    for i, line in enumerate(lines):
        out[i, : len(line)] = line
        out[i, len(line) :] = line[-1] if repeat_last else 0
    return out


def _loaded_map(frame: T4Frame) -> MapData:
    """The map of `frame`; a reference to a map that is not loaded, or no map, is refused."""
    if not isinstance(frame.map, MapData):
        raise ValueError("map lines need the loaded Lanelet2 map")
    return frame.map


def _project_lines(
    frame: T4Frame, geometry: EvaluationMapGeometry, lines: Sequence[Any], transform: np.ndarray
) -> tuple[list[Any], list[np.ndarray]]:
    """Return the `lines` of at least two points, in order, and their points `(P, 2)` in the anchor's planar ego axes.

    All are projected in one call, on the CPU, where the Lanelet2 map gives the points.
    """
    kept = [line for line in lines if len(line) >= 2]
    if not kept:
        return [], []
    xy = project_points(
        np.concatenate([geometry.line(line) for line in kept]),
        transform,
        has_elevation=_loaded_map(frame).has_elevation,
    )
    return kept, np.split(xy, np.cumsum([len(geometry.line(line)) for line in kept])[:-1])


def _windowed(parts: list[np.ndarray], map_range_m: float | None) -> list[np.ndarray]:
    """The `parts` meeting the window, window-tested in one call."""
    inside = within_window(parts, map_range_m) if parts else []
    return [part for part, keep in zip(parts, inside, strict=True) if keep]


def _typed_lines(
    geometry: EvaluationMapGeometry,
    layer: Any,
    kinds: Collection[str],
    transform: np.ndarray,
    map_range_m: float | None,
) -> list[Any]:
    """The line strings or polygons of `layer` whose `type` is one of `kinds` near the anchor, in ID order."""
    nearby = sorted(geometry.nearby(layer, transform, map_range_m), key=lambda line: line.id)
    return [line for line in nearby if attribute(line, "type") in kinds]


def _stop_lines(
    frame: T4Frame,
    geometry: EvaluationMapGeometry,
    transform: np.ndarray,
    map_range_m: float | None,
    lane_ids: Mapping[int, int],
) -> tuple[list[tuple[Any, bool, list[int]]], list[np.ndarray]]:
    """Return `(entries, parts)`: the stop lines near the anchor, by ID order, of at least two points, and their points in its planar ego axes.

    An entry is `(line, is_stop_line, owners)`. The line is a `stop_line` line string (then
    `is_stop_line`) or a `ref_line` of the regulatory elements of the lanelets `lane_ids` (a mapping
    of position to lanelet ID). `owners` are the positions of the lanelets that refer to it.
    """
    native = _loaded_map(frame).lanelet_map
    selected: dict[int, tuple[Any, bool, list[int]]] = {
        int(line.id): (line, True, [])
        for line in _typed_lines(
            geometry, native.lineStringLayer, {"stop_line"}, transform, map_range_m
        )
    }
    for position, identity in lane_ids.items():
        for reg in native.laneletLayer[int(identity)].regulatoryElements:
            if "ref_line" not in reg.parameters:
                continue
            for line in reg.parameters["ref_line"]:
                known = selected.get(int(line.id))
                owners = known[2] if known else []
                selected[int(line.id)] = (line, bool(known and known[1]), owners)
                owners.append(position)
    entries = [entry for _, entry in sorted(selected.items()) if len(entry[0]) >= 2]
    _, parts = _project_lines(frame, geometry, [line for line, _, _ in entries], transform)
    return entries, parts


def _border_window(
    frame: T4Frame, transform: np.ndarray, map_range_m: float | None
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return `(lines, bounds)`: the road borders of `borders.border_set` whose map-frame bounds meet the anchor's square, in ID order.

    Without a range, or for a tilted anchor, every border is returned, as
    `EvaluationMapGeometry.nearby` does for line strings.
    """
    found = border_set(frame.map)
    order = np.argsort(found.ids, kind="stable")
    if map_range_m is not None and not np.any(transform[:2, 2] != 0):
        lower, upper = (
            bound[0].numpy() for bound in frame_square_bounds(float64(transform)[None], map_range_m)
        )
        box = found.bounds
        meets = (
            (box[:, 0] <= upper[0])
            & (box[:, 2] >= lower[0])
            & (box[:, 1] <= upper[1])
            & (box[:, 3] >= lower[1])
        )
        order = order[meets[order]]
    return [found.lines[i] for i in order], [found.bounds[i] for i in order]


def _projected(
    frame: T4Frame, lines: Sequence[np.ndarray], transform: np.ndarray
) -> list[np.ndarray]:
    """The points `(P, 3)` of `lines`, in order, in the anchor's planar ego axes, all projected in one call."""
    if not lines:
        return []
    xy = project_points(
        np.concatenate(lines), transform, has_elevation=_loaded_map(frame).has_elevation
    )
    return np.split(xy, np.cumsum([len(line) for line in lines])[:-1])


def road_border_parts(
    frame: T4Frame, transform: np.ndarray, map_range_m: float | None
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return `(parts, bounds)`: the road borders near the anchor (`_border_window`, curbs included) in its planar ego axes, and their map-frame bounds `[min x, min y, max x, max y]`."""
    lines, bounds = _border_window(frame, transform, map_range_m)
    return _projected(frame, lines, transform), bounds


def route_stop_lines(
    frame: T4Frame,
    geometry: EvaluationMapGeometry,
    transform: np.ndarray,
    map_range_m: float | None,
    lane_ids: Mapping[int, int],
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool], list[list[int]]]:
    """Return `(parts, bounds, is_stop_line, owners)` of the stop lines near the anchor.

    `parts` are the lines in its planar ego axes and `bounds` their map-frame bounds.
    `is_stop_line` says whether each is a `stop_line` (not only a `ref_line`), and `owners` are the
    positions of the lanelets `lane_ids` (a mapping of position to lanelet ID) that refer to it.
    """
    entries, parts = _stop_lines(frame, geometry, transform, map_range_m, lane_ids)
    return (
        parts,
        [geometry.bounds(line) for line, _, _ in entries],
        [is_stop for _, is_stop, _ in entries],
        [owners for _, _, owners in entries],
    )


def road_borders(
    frame: T4Frame, transform: np.ndarray, map_range_m: float | None
) -> list[np.ndarray]:
    """The map's road borders near the anchor (`_border_window`: curbs included), in its planar ego axes."""
    lines, _ = _border_window(frame, transform, map_range_m)
    return _windowed(_projected(frame, lines, transform), map_range_m)


def stop_lines(
    frame: T4Frame,
    geometry: EvaluationMapGeometry,
    transform: np.ndarray,
    map_range_m: float | None,
    lane_ids: Sequence[int],
) -> list[np.ndarray]:
    """The stop lines near the anchor in its planar ego axes: the `stop_line` line strings and the `ref_line`s of the regulatory elements of the lanelets `lane_ids`."""
    _, parts = _stop_lines(frame, geometry, transform, map_range_m, dict(enumerate(lane_ids)))
    return _windowed(parts, map_range_m)


def intersection_areas(
    frame: T4Frame,
    geometry: EvaluationMapGeometry,
    transform: np.ndarray,
    map_range_m: float | None,
) -> list[np.ndarray]:
    """The map's `intersection_area` polygons near the anchor, in its planar ego axes."""
    layer = _loaded_map(frame).lanelet_map.polygonLayer
    lines = _typed_lines(geometry, layer, {"intersection_area"}, transform, map_range_m)
    return _windowed(_project_lines(frame, geometry, lines, transform)[1], map_range_m)


def crosswalk_outlines(
    frame: T4Frame,
    geometry: EvaluationMapGeometry,
    transform: np.ndarray,
    map_range_m: float | None,
) -> list[np.ndarray]:
    """The outlines `(P, 2)` of the crosswalk lanelets near the anchor, by ID order, in its planar ego axes."""
    layer = _loaded_map(frame).lanelet_map.laneletLayer
    return [
        project_points(
            points(lane.polygon3d()), transform, has_elevation=_loaded_map(frame).has_elevation
        )
        for lane in sorted(geometry.nearby(layer, transform, map_range_m), key=lambda lane: lane.id)
        if attribute(lane, "subtype") == CROSSWALK_SUBTYPE
    ]
