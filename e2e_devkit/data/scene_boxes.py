"""The boxes of Scene rows that consumers read, and the one rule they all follow.

A box here is a box or a cylinder of a row's annotations
(``annotations_to_boxes(..., polygon_policy="filter")``: polygons are left out). A consumer that
must not pass through a polygon agent, the ego shift's agent check, also reads polygons as their
enclosing boxes (``polygon_policy="enclose"``). A polygon without its footprint is left out: there
is no box to place.

Every reader refuses a box whose position, heading or size is unknown (`known_box_geometry`). A box
that cannot be placed is a data error, never dropped or read as NaN.

Consumers read boxes in three ways:

- The open-loop evidence and EPDMS read a window's boxes at once (``data.annotations.window_boxes``)
  and need no track id, because their collision checks are per row. The evidence checks the
  window's boxes here. EPDMS refuses a footprint it cannot build in its own kernel
  (``NavSimScoringError``), where it also takes a cylinder of unknown heading as its enclosing
  square.
- Consumers that follow road users by track id read them here, a row at a time (`row_boxes`) or a
  run of rows at once (`sequence_row_boxes`): the closed loop's agents and the closed-loop judges'
  road users. A box without its track id, or a track id naming two boxes of a row, is refused.
- The ego shift's agent check reads a run of rows with ``sequence_row_boxes(...,
  track_ids="unused")`` and places the boxes row by row, so a box without its track id is kept.

Which categories a consumer uses is its own policy: the closed loop hands the planner every
category, the evaluators score road users. The reader keeps all categories and leaves an unknown
one as -1. Coordinates are the Scene's axes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
from t4scene import Array
from t4scene.data.array_ops import array_mask, is_tensor
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from e2e_devkit.data.annotations import annotations_to_boxes, window_boxes


def row_values(array: Array) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Float64 values and a per-row mask `(N,)` of rows with an unavailable component.

    A component is unavailable when it is masked or not finite, for a tensor as for an array.
    """
    if is_tensor(array):
        values = array.detach().cpu().numpy().astype(np.float64)
        mask = np.zeros(values.shape, dtype=bool)
    else:
        values = np.asarray(np.ma.getdata(array), dtype=np.float64)
        mask = np.asarray(array_mask(array), dtype=bool)
    if not len(values):
        return values, np.zeros(0, dtype=bool)
    finite = np.isfinite(values.reshape(len(values), -1)).all(axis=1)
    return values, np.asarray(mask.reshape(len(values), -1).any(axis=1) | ~finite, dtype=bool)


def known_box_geometry(
    boxes: BoxObjects,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The planar positions `(K, 2)`, headings `(K,)` and sizes `(K, 2)` (width, length) of `boxes`.

    Raises when any is unknown (missing, masked or not finite): the rule every reader of boxes
    follows.
    """
    if boxes.headings is None or boxes.dimensions is None:
        raise ValueError("objects state no heading or no size")
    values = []
    for name, value in (
        ("positions", boxes.positions[:, :2]),
        ("headings", boxes.headings),
        ("width/length", boxes.dimensions[:, :2]),
    ):
        known, unknown = row_values(value)
        if unknown.any():
            raise ValueError(f"missing, masked or nonfinite object {name}")
        values.append(known)
    return values[0], values[1], values[2]


@dataclass(frozen=True)
class RowBoxes:
    """The placeable boxes of one row, in the order of the annotations.

    Fields: `track_ids`, centres `xy` `(N, 2)`, `heading` `(N,)`, `width` and `length` `(N,)`,
    planar `velocity` `(N, 2)` (zero where the row has none), `label` `(N,)`, the public
    category (-1 when unknown), and the height of the centre `z` and the box `height` `(N,)`
    (NaN where the row does not state them).
    """

    track_ids: tuple[str, ...]
    xy: npt.NDArray[np.float64]
    heading: npt.NDArray[np.float64]
    width: npt.NDArray[np.float64]
    length: npt.NDArray[np.float64]
    velocity: npt.NDArray[np.float64]
    label: npt.NDArray[np.int64]
    z: npt.NDArray[np.float64]
    height: npt.NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.track_ids)


_ARRAYS = ("xy", "heading", "width", "length", "velocity", "label", "z", "height")


def _empty() -> RowBoxes:
    zeros = np.zeros(0)
    return RowBoxes(
        (),
        np.zeros((0, 2)),
        zeros,
        zeros,
        zeros,
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
        zeros,
        zeros,
    )


def _stated(column) -> npt.NDArray[np.float64]:
    """The values of a box column `(N,)`, NaN where a row does not state one."""
    values, unknown = row_values(column)
    return np.where(unknown, np.nan, values)


def _placed(found: BoxObjects, track_ids: Literal["required", "unused"] = "required") -> RowBoxes:
    """`RowBoxes` of the converted boxes `found` (at least one).

    An unplaceable box is refused. With `track_ids="required"` a missing or empty track id is
    refused too; two boxes of one row with one id are `row_boxes`'s to refuse. With `"unused"` a box
    without its id is kept, its id read as empty.
    """
    positions, headings, sizes = known_box_geometry(found)  # sizes: width, length
    ids = found.track_ids
    # An empty id is anonymous, as None is (proposal_score's association reads it so too).
    anonymous = not ids or any(track_id is None or track_id == "" for track_id in ids)
    if anonymous and track_ids == "required":
        raise ValueError("a road user followed by track id needs its track id on every box")
    if not ids:
        ids = ("",) * len(found)
    velocity: npt.NDArray[np.float64]
    label: npt.NDArray[np.int64]
    if found.velocities is None:
        velocity = np.zeros((len(found), 2))
    else:
        velocity, unknown = row_values(found.velocities[:, :2])
        velocity = np.asarray(np.where(unknown[:, None], 0.0, velocity), dtype=np.float64)
    if found.labels is None:
        label = np.full(len(found), -1, dtype=np.int64)
    else:
        values, unknown = row_values(found.labels)
        label = np.asarray(np.where(unknown, -1, values), dtype=np.int64)
    return RowBoxes(
        tuple("" if track_id is None else str(track_id) for track_id in ids),
        positions,
        headings,
        sizes[:, 0],
        sizes[:, 1],
        velocity,
        label,
        _stated(found.positions[:, 2]),
        # `known_box_geometry` refuses boxes without dimensions.
        _stated(cast(np.ndarray, found.dimensions)[:, 2]),
    )


def track_id_codes(track_ids: Sequence[str]) -> tuple[list[str], npt.NDArray[np.int64]]:
    """The distinct `track_ids`, sorted, and the index of each id into them `(N,)`.

    It works on the exact Python strings: a NumPy string array drops trailing NULs, so `"car"` and
    `"car\\x00"` would read as one id.
    """
    names = sorted(set(track_ids))
    index = {name: code for code, name in enumerate(names)}
    return names, np.fromiter((index[i] for i in track_ids), dtype=np.int64, count=len(track_ids))


def row_boxes(
    annotations: Objects | None, polygon_policy: Literal["filter", "enclose"] = "filter"
) -> RowBoxes:
    """The boxes of a row's `annotations` (none when the row has none), each with its track id.

    Polygons are left out or, with `"enclose"`, read as their enclosing boxes.
    """
    if annotations is None:
        return _empty()
    found = annotations_to_boxes(annotations, polygon_policy=polygon_policy)
    if not len(found):
        return _empty()
    placed = _placed(found)
    if len(set(placed.track_ids)) != len(placed.track_ids):
        raise ValueError("a track id names two boxes of one row")
    return placed


def sequence_row_boxes(
    sequence: ObjectSequence | None,
    start: int = 0,
    stop: int | None = None,
    polygon_policy: Literal["filter", "enclose"] = "filter",
    track_ids: Literal["required", "unused"] = "required",
) -> tuple[RowBoxes, np.ndarray]:
    """The boxes of rows `[start, stop)` of `sequence`, and the row of each `(K,)`.

    The rows are every row by default; a None `sequence` holds none. Each row's boxes are read as
    `row_boxes(..., polygon_policy)` reads them.

    The boxes are in row order, a row's boxes in the order of `row_boxes(sequence.at(row))`; a row
    without annotations holds none. A box `row_boxes` would refuse is refused with its error, the
    first row's first. A caller that does not follow boxes by track id (`track_ids="unused"`, the
    ego shift's agent check) gets every placeable box: a box without its id, or two boxes of a row
    with one id, are not refused, and a missing id reads as empty.
    """
    if sequence is None:
        return _empty(), np.zeros(0, dtype=np.int64)
    stop = len(sequence.available) if stop is None else stop
    available = np.asarray(sequence.available[start:stop], dtype=bool)
    edges = start + np.flatnonzero(
        np.diff(np.concatenate(([False], available, [False])).astype(np.int8))
    )
    parts: list[tuple[RowBoxes, np.ndarray]] = []
    try:
        for first, last in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
            found, rows = window_boxes(sequence, first, last, polygon_policy)
            if len(found):
                placed = _placed(found, track_ids)
                if track_ids == "unused":
                    parts.append((placed, rows))
                    continue
                ids, code = track_id_codes(placed.track_ids)
                if len(np.unique(rows * len(ids) + code)) != len(rows):
                    raise ValueError("a track id names two boxes of one row")
                parts.append((placed, rows))
    except ValueError:
        # The runs before this one passed the same checks, so its first refusing row is the
        # window's: re-read the failing run row by row for that row's own error.
        if track_ids == "required":
            for row in range(first, last):
                row_boxes(sequence.at(row), polygon_policy)
        raise
    if not parts:
        return _empty(), np.zeros(0, dtype=np.int64)
    box, rows = zip(*parts, strict=True)
    return RowBoxes(
        tuple(track_id for part in box for track_id in part.track_ids),
        *(np.concatenate([getattr(part, name) for part in box]) for name in _ARRAYS),
    ), np.concatenate(rows)
