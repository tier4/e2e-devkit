"""The road borders of a Scene's Lanelet map: native lines, and segments in the Scene's world frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from t4scene.data.map import MapData

from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import matrix_points

from .frames import origin_matrix, project_points
from .native import BORDER_TYPES, attribute, per_map, points


@dataclass(frozen=True)
class BorderSet:
    """The map's road borders, in map order.

    `ids` `(L,)` are the line-string IDs, `lines` the lines, each `(P, 3)` in map coordinates, and
    `bounds` `(L, 4)` their map-frame `[min x, min y, max x, max y]`.
    """

    ids: np.ndarray
    lines: list[np.ndarray]
    bounds: np.ndarray


@per_map
def border_set(data: MapData) -> BorderSet:
    """The road-border and curbstone lines (`BORDER_TYPES`) of at least two points; the one native read of them, shared read-only per map."""
    found = [
        (line.id, points(line))
        for line in data.lanelet_map.lineStringLayer
        if attribute(line, "type") in BORDER_TYPES and len(line) > 1
    ]
    lines = [line for _, line in found]
    for line in lines:
        line.flags.writeable = False
    bounds = np.array(
        [np.concatenate((line[:, :2].min(axis=0), line[:, :2].max(axis=0))) for line in lines]
    ).reshape(-1, 4)
    ids = np.array([identity for identity, _ in found], dtype=np.int64)
    for value in (bounds, ids):
        value.flags.writeable = False
    return BorderSet(ids, lines, bounds)


def border_lines(data: MapData) -> list[np.ndarray]:
    """The road-border and curbstone lines of `border_set`, each `(P, 3)` in map coordinates, in map order."""
    return border_set(data).lines


@per_map
def _native_segments(data: MapData) -> np.ndarray:
    """Every two-point segment `(S, 2, 2)` of `border_lines`, in map coordinates; shared read-only per map."""
    lines = [line[:, :2] for line in border_lines(data)]
    segments = (
        np.concatenate([np.stack((line[:-1], line[1:]), 1) for line in lines])
        if lines
        else np.zeros((0, 2, 2))
    )
    segments.flags.writeable = False
    return segments


@per_map
def _native_flat(data: MapData) -> np.ndarray:
    """Every end of `_native_segments` as a native point `(2S, 3)` on the ground (z = 0); shared read-only per map."""
    native = _native_segments(data)
    flat = np.concatenate((native.reshape(-1, 2), np.zeros((native.shape[0] * 2, 1))), 1)
    flat.flags.writeable = False
    return flat


@per_map
def _native_middles(data: MapData) -> np.ndarray:
    """The middle `(S, 3)` of every segment of `_native_segments`, in map coordinates; shared read-only per map."""
    lines = border_lines(data)
    middles = np.concatenate([(line[:-1] + line[1:]) / 2 for line in lines])
    middles.flags.writeable = False
    return middles


def border_segments(data: MapData) -> torch.Tensor:
    """Every two-point segment `(S, 2, 2)` of the road-border and curbstone lines of `data`.

    The segments are in the world frame of the Scene the map is registered to. Empty without borders.
    """
    if not len(_native_segments(data)):
        return float64(np.zeros((0, 2, 2)))
    return float64(
        project_points(float64(_native_flat(data)), float64(origin_matrix(data)))
    ).reshape(-1, 2, 2)


def border_heights(data: MapData) -> torch.Tensor:
    """The height `(S,)` of the middle of every segment of `border_segments(data)`, in that frame."""
    if not border_lines(data):
        return float64(np.zeros(0))
    return matrix_points(float64(_native_middles(data)), float64(origin_matrix(data)))[:, 2]
