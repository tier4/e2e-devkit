"""The compact row encoding of an anchor data list: scenes and centre runs.

``encode_runs`` compresses ``(scene, centre)`` rows into a scene table and runs, keeping row
order exactly; ``expand_runs`` and ``RowView`` read them back without materialising a Python
object per row. ``duplicate_row_samples`` counts repeated rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import (
    Any,
    Container,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
)

import numpy as np

from e2e_devkit.common.validation import (
    require_int,
    require_text,
)

from .references import AnchorRef, Row


def encode_runs(
    rows: Iterable[Row], *, stride: Optional[int] = None
) -> Tuple[List[str], List[List[int]]]:
    """Compress rows into a scene table and centre runs.

    Row order is preserved exactly: a run is only extended by the row that physically follows it,
    and a scene reappearing later opens a new run rather than joining its earlier one. A training
    sampler derives its permutation from row order and scene first-appearance order, so re-sorting
    here would change which windows a seed produces.

    ``stride`` is the centre spacing the list was built at. With it, a delta that is not the stride
    ends the run instead of defining it: holes left by gates that drop centres become run
    boundaries, every run carries the real build stride, and the list stays thinnable.

    Without ``stride`` a run takes its step from the first delta it sees. Two surviving centres 112
    rows apart then encode as one run of step 112, and ``with_center_stride`` would read that as a
    list built at 112 and refuse to thin it. ``None`` is for callers that re-encode rows they did
    not build.

    :param rows: ``(scene, centre)`` pairs, in list order.
    :param stride: the centre spacing the list was built at, if known.
    :return: the distinct scenes in first-appearance order, and the runs.
    """
    scenes: Dict[str, int] = {}
    runs: List[List[int]] = []
    scene_index = start = previous = step = 0
    length = 0

    def flush() -> None:
        # A one-row run never observed a step: any positive step describes it, and 1 keeps the
        # numbers small.
        stride = step or 1
        runs.append([scene_index, start, previous + stride, stride])

    for scene, centre in rows:
        scene = require_text(scene, "data-list scene")
        centre = require_int(centre, "data-list center")
        index = scenes.setdefault(scene, len(scenes))
        if length == 0:
            scene_index, start, previous, step, length = index, centre, centre, 0, 1
            continue
        if index == scene_index:
            delta = centre - previous
            # A run needs a single positive step. Duplicated or descending centres are broken out
            # into runs of their own: a list may hold them and must read back as it was written.
            if length == 1 and delta > 0 and (stride is None or delta == stride):
                step, previous, length = delta, centre, 2
                continue
            if length >= 2 and delta == step:
                previous, length = centre, length + 1
                continue
        flush()
        scene_index, start, previous, step, length = index, centre, centre, 0, 1
    if length:
        flush()
    return list(scenes), runs


def is_encoding(rows: RowView, stride: Optional[int]) -> bool:
    """Whether ``rows`` carries runs and a scene table that ``encode_runs(rows, stride=stride)``
    would return as they are, decided over the runs, not the rows.

    Runs read from a file may be coarser or finer than what the encoder makes of their rows:
    a one-row run of any step (the encoder writes step 1), a step other than ``stride`` on a
    run of several rows, a stop past the last centre's step, or two runs the encoder would
    have joined.
    """
    runs = rows.known_runs
    if runs is None:
        return False
    scenes = rows.scene_dirs
    if not len(runs):
        return not scenes
    table = np.asarray(runs, dtype=np.int64).reshape(-1, 4)
    scene, start, stop, step = table.T
    if np.any(step <= 0) or np.any(stop <= start):
        return False
    sizes = (stop - start + step - 1) // step
    several = sizes > 1
    if np.any(~several & (step != 1)):  # a lone row is written with step 1
        return False
    if np.any(several & ((stop - start) % step != 0)):
        return False
    if stride is not None and np.any(several & (step != stride)):
        return False
    same = scene[1:] == scene[:-1]
    gap = start[1:] - start[:-1]
    joins = np.where(
        several[:-1],
        start[1:] == stop[:-1],
        (gap > 0) & (True if stride is None else gap == stride),
    )
    if np.any(same & joins):
        return False
    used, first = np.unique(scene, return_index=True)
    return (
        len(set(scenes)) == len(scenes)
        and np.array_equal(used, np.arange(len(scenes)))
        and bool(np.all(np.diff(first) > 0))
    )


def expand_runs(runs: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Materialise runs into the flat index arrays a map-style dataset needs.

    The arrays are ``int32``: a dataloader holds them for the whole of training, and the same rows
    as Python objects take many times the memory and, being refcounted, are copied into every
    forked worker instead of shared.

    :param runs: ``[scene_index, start, stop, step]`` rows.
    :return: parallel arrays of scene index and centre row.
    """
    if len(runs) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    table = np.asarray(runs, dtype=np.int64)
    start, stop, step = table[:, 1], table[:, 2], table[:, 3]
    if np.any(step <= 0):
        raise ValueError("data-list run step must be positive")
    counts = (stop - start + step - 1) // step
    if np.any(counts <= 0):
        raise ValueError("data-list run must cover at least one centre")
    scene_idx = np.repeat(table[:, 0], counts).astype(np.int32, copy=False)
    centre = np.concatenate(
        [np.arange(a, z, s, dtype=np.int32) for a, z, s in zip(start, stop, step, strict=True)]
    )
    return scene_idx, centre


class RowView(Sequence):
    """The rows of a run-encoded list, addressed without materialising them.

    It is a sequence of ``AnchorRef`` that can be indexed, sliced, iterated and compared. A row's
    centre is a Python ``int``, never ``np.int32``: the evaluation digest is
    ``fingerprint(list(rows))``, which serialises through ``json.dumps(..., default=str)``, and a
    numpy scalar would land as ``"30"`` instead of ``30`` and change every ``data_digest``.
    """

    __slots__ = ("_centre", "_runs", "_scene_idx", "_scenes")

    def __init__(
        self,
        scenes: Sequence[str],
        scene_idx: np.ndarray,
        centre: np.ndarray,
        runs: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        """
        :param scenes: the scene table, in first-appearance order.
        :param scene_idx: per-row index into ``scenes``.
        :param centre: per-row centre row.
        :param runs: the runs these arrays were expanded from, when known.
        """
        self._scenes = list(scenes)
        self._scene_idx = scene_idx
        self._centre = centre
        self._runs: Optional[List[List[int]]] = None if runs is None else [list(r) for r in runs]

    def __len__(self) -> int:
        return int(self._centre.shape[0])

    def __getitem__(self, index: int | slice) -> AnchorRef | list[AnchorRef]:
        if isinstance(index, slice):
            return [
                AnchorRef(self._scenes[int(s)], int(c))
                for s, c in zip(self._scene_idx[index], self._centre[index], strict=True)
            ]
        return AnchorRef(self._scenes[int(self._scene_idx[index])], int(self._centre[index]))

    def __iter__(self) -> Iterator[Row]:
        scenes = self._scenes
        for scene_index, centre in zip(
            self._scene_idx.tolist(), self._centre.tolist(), strict=True
        ):
            yield AnchorRef(scenes[scene_index], centre)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, RowView):
            return (
                self._scenes == other._scenes
                and np.array_equal(self._scene_idx, other._scene_idx)
                and np.array_equal(self._centre, other._centre)
            )
        if isinstance(other, (list, tuple)):
            return len(self) == len(other) and all(
                tuple(mine) == tuple(theirs) for mine, theirs in zip(self, other, strict=True)
            )
        return NotImplemented

    def __repr__(self) -> str:
        return f"RowView({len(self)} rows over {len(self._scenes)} scenes)"

    def _compact(self, keep: np.ndarray, runs: Optional[List[List[int]]]) -> RowView:
        """The rows ``keep`` selects, over the scenes they use (first-appearance order) and ``runs``
        (of these rows, by this view's scene indices) when given."""
        scene_idx = self._scene_idx[keep]
        used, first = np.unique(scene_idx, return_index=True)
        order = used[np.argsort(first)]
        remap = np.zeros(len(self._scenes), dtype=np.int32)
        remap[order] = np.arange(len(order), dtype=np.int32)
        return RowView(
            [self._scenes[i] for i in order.tolist()],
            remap[scene_idx],
            self._centre[keep],
            runs=None if runs is None else [[int(remap[r[0]]), *r[1:]] for r in runs],
        )

    def of_scenes(self, wanted: Container[str]) -> RowView:
        """:return: the rows of the scenes in ``wanted``, in order, as a view of their own."""
        flags = np.fromiter((scene in wanted for scene in self._scenes), bool, len(self._scenes))
        known = None if self._runs is None else [r for r in self._runs if flags[r[0]]]
        return self._compact(flags[self._scene_idx], known)

    def head(self, count: int) -> RowView:
        """:return: the first ``count`` rows as a view of their own."""
        runs = None
        if self._runs is not None:
            table = np.asarray(self._runs, dtype=np.int64).reshape(-1, 4)
            sizes = (table[:, 2] - table[:, 1] + table[:, 3] - 1) // table[:, 3]
            take = np.clip(count - (np.cumsum(sizes) - sizes), 0, sizes)
            runs = [
                [scene, start, stop if kept == size else start + kept * step, step]
                for (scene, start, stop, step), kept, size in zip(
                    self._runs, take.tolist(), sizes.tolist(), strict=True
                )
                if kept
            ]
        return self._compact(np.arange(len(self)) < count, runs)

    @property
    def scene_dirs(self) -> List[str]:
        """:return: the distinct scene directories, in first-appearance order.

        The scene table already is that list, so the answer does not require a
        pass over the rows.
        """
        return list(self._scenes)

    @property
    def known_runs(self) -> Optional[List[List[int]]]:
        """:return: the runs held so far, or None before any.

        Runs are held once read from the file or derived by :attr:`runs`. Unlike :attr:`runs` it
        derives none, so a caller can tell a list read with its runs from one assembled from bare
        arrays.
        """
        return self._runs

    @property
    def runs(self) -> List[List[int]]:
        """:return: the centre runs behind these rows.

        Kept from the file when the view was read from one, so re-striding is a pass over the runs
        rather than over every row. A view assembled from bare arrays derives them once, on demand.
        """
        if self._runs is None:
            self._runs = encode_runs(self)[1]
        return self._runs

    @property
    def scene_index(self) -> np.ndarray:
        """:return: the per-row index into :attr:`scene_dirs`, read-only.

        A consumer that groups rows by scene, as a training sampler does, can do it in numpy over
        this array instead of materialising a Python int per row.
        """
        view = self._scene_idx.view()
        view.flags.writeable = False
        return view


def _address_arrays(rows: Sequence[Row]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return compact numeric address arrays and their scene table."""
    if isinstance(rows, RowView):
        return rows._scene_idx, rows._centre, rows._scenes

    scene_ids: Dict[str, int] = {}
    scene_indices = np.empty(len(rows), dtype=np.int32)
    centres = np.empty(len(rows), dtype=np.int32)
    for position, (scene, centre) in enumerate(rows):
        scene = require_text(scene, "data-list scene")
        index = scene_ids.setdefault(scene, len(scene_ids))
        scene_indices[position] = index
        centres[position] = require_int(centre, "data-list center")
    return scene_indices, centres, list(scene_ids)


def _duplicate_positions(scene_indices: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Return duplicate row positions, excluding each address's first row."""
    if len(scene_indices) < 2:
        return np.empty(0, dtype=np.int64)

    # Include the original position as a final tie-breaker. This makes the
    # first item in each equal-address group the first occurrence in the list,
    # independent of the sort implementation's treatment of equal keys.
    positions = np.arange(len(scene_indices), dtype=np.int64)
    order = np.lexsort((positions, centres, scene_indices))
    duplicate_mask = (scene_indices[order[1:]] == scene_indices[order[:-1]]) & (
        centres[order[1:]] == centres[order[:-1]]
    )
    return order[1:][duplicate_mask]


def duplicate_row_samples(rows: Sequence[Row]) -> Tuple[int, List[Row]]:
    """Count repeated addresses without retaining Python rows.

    A list already holds compact numeric scene/index arrays. A Python ``set`` of millions of
    ``(scene, centre)`` tuples would undo that memory saving on every load, so numeric keys are
    sorted and adjacent values compared. In-memory row lists are converted to the same compact
    representation to avoid retaining a second Python object per row.

    :param rows: rows in either list representation.
    :return: the repeat count and at most three representative addresses.
    """
    scene_indices, centres, scenes = _address_arrays(rows)
    duplicate_positions = _duplicate_positions(scene_indices, centres)
    samples = [
        (scenes[int(scene_indices[position])], int(centres[position]))
        for position in duplicate_positions[:3]
    ]
    return int(duplicate_positions.size), samples
