"""Scan a T4 tree into a catalog of Parquet files.

The scan is the expensive half and it is pure: :func:`~e2e_devkit.database.catalog.scan.scan_scene`
opens a scene, reads what the catalog stores and returns plain Python, never raising and
never touching the artifact, so it fans out across processes and this module only turns
what comes back into columns.

Rows arrive per scene and are written per table, in scene order. That ordering is the
whole index: ``frame`` and ``agent_box`` are sorted by ``(scene_id, frame_index)``
inside every file, so DuckDB's zone maps skip whole row groups for a scene-id range.
``agent_box`` is partitioned by ``source`` (the scene's annotation source).
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import deque
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from e2e_devkit.common.parallel import process_pool
from e2e_devkit.common.provenance import build_provenance
from e2e_devkit.common.timestamps import ns_to_us
from e2e_devkit.data.t4.tag_sets import read_tag_sets
from e2e_devkit.data.t4.writer import write_recording_index
from e2e_devkit.database.catalog.publish import publish
from e2e_devkit.database.catalog.scan import enumerate_scenes, scan_scene
from e2e_devkit.database.catalog.schema import TABLES

logger = logging.getLogger(__name__)

__all__ = ["ROWS_PER_FILE", "build"]

#: Rows per Parquet file. Large enough that row-group statistics are worth
#: consulting, small enough that one file is not the unit of a re-read.
ROWS_PER_FILE = 2_000_000

#: Where the scan puts a box's trailing fields (see scan._box_rows): the label ends
#: the leading columns, then the scene-local track index.
_BOX_LABEL_END, _BOX_TRACK = 12, 12

#: How the scan's per-scene lists map onto tables. Each row gets ``scene_id`` in front;
#: ``track`` additionally gets a globally unique id.
_CHILDREN = {"frame": "frames", "route_primitive": "route"}


def _numbered_box_rows(
    scene_id: int, base: int, rows: Iterable[tuple], source: str
) -> Iterator[tuple]:
    """The scan's box tuples as ``agent_box`` rows.

    The scene-local track index becomes ``base`` plus it, and ``source`` is the partition value.
    """
    for row in rows:
        yield (
            scene_id,
            *row[:_BOX_LABEL_END],
            None if row[_BOX_TRACK] is None else base + row[_BOX_TRACK],
            source,
        )


#: Scans in flight per worker: enough to keep workers busy past one slow scene.
_WINDOW_PER_WORKER = 4


def _scan_task(task: tuple) -> dict:
    """Top-level so ``ProcessPoolExecutor`` can pickle it."""

    scene_dir, root, with_sync, boxes = task
    return scan_scene(Path(scene_dir), Path(root), with_sync=with_sync, boxes=boxes)


def _scan_all(
    scene_dirs: Sequence[Path], root: Path, *, workers: int, with_sync: bool, boxes: str
) -> Iterator[dict]:
    """Yield one scan per scene, in the order given."""

    tasks = ((str(s), str(root), with_sync, boxes) for s in scene_dirs)
    if workers <= 1:
        yield from map(_scan_task, tasks)
        return
    with process_pool(workers) as pool:
        # ``pool.map`` submits everything up front and yields in order, so a slow
        # first scene keeps every later result alive. Keep a fixed window of
        # futures instead: a result is yielded in order and only then is the
        # next task submitted.
        pending: deque = deque(
            pool.submit(_scan_task, task) for task in islice(tasks, workers * _WINDOW_PER_WORKER)
        )
        while pending:
            result = pending.popleft().result()
            for task in islice(tasks, 1):
                pending.append(pool.submit(_scan_task, task))
            yield result


class _Writer:
    """Accumulate rows for one table and spill them to Parquet in order."""

    def __init__(
        self, name: str, schema: pa.Schema, out: Path, partition: Optional[str] = None
    ) -> None:
        self.name = name
        self.schema = schema
        self.out = out
        self.partition = partition
        self._rows: list[tuple] = []
        self._files = 0
        self.total = 0

    def add(self, rows: Iterable[tuple]) -> None:
        # Pull at most ROWS_PER_FILE rows at a time so an oversized iterable
        # flushes as it goes instead of being held whole.
        iterator = iter(rows)
        while batch := list(islice(iterator, ROWS_PER_FILE)):
            self._rows.extend(batch)
            if len(self._rows) >= ROWS_PER_FILE:
                self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        columns = list(zip(*self._rows, strict=True))
        table = pa.Table.from_arrays(
            [_column(values, field) for values, field in zip(columns, self.schema, strict=True)],
            schema=self.schema,
        )
        self._rows = []
        self.total += table.num_rows
        if self.partition is None:
            directory = self.out / self.name
            directory.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, directory / f"{self._files:05d}.parquet", compression="zstd")
            self._files += 1
            return
        # One flush can hold several partition values; each goes to its own directory,
        # and the file name is per (table, partition, index).
        for value in table.column(self.partition).unique().to_pylist():
            mask = pc.call_function("equal", [table.column(self.partition), value])
            part = table.filter(mask)
            directory = self.out / self.name / f"{self.partition}={value}"
            directory.mkdir(parents=True, exist_ok=True)
            pq.write_table(part, directory / f"{self._files:05d}.parquet", compression="zstd")
        self._files += 1


def _tag_links(sets: list, scenes: list[dict]) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """``(tag_interval rows, tag_value rows, scene_tag rows)`` of tag sets laid on scenes.

    An interval links the scenes of its set's vehicle, at the frames whose sweep times it
    contains (``[start, end)``; an instant holds the frame stamped exactly then). A link
    covering no frame is not made.
    """
    intervals: list[tuple] = []
    values: list[tuple] = []
    links: list[tuple] = []
    by_vehicle: dict = {}
    for tag_set in sets:
        first_id = len(intervals)
        for interval in tag_set.intervals:
            tag_id = len(intervals)
            intervals.append(
                (
                    tag_id,
                    tag_set.source,
                    tag_set.taxonomy_version,
                    tag_set.vehicle_id,
                    ns_to_us(interval.start_ns),
                    ns_to_us(interval.end_ns),
                    None if interval.key_ns is None else ns_to_us(interval.key_ns),
                )
            )
            values.extend((tag_id, key, value) for key, value in interval.tags)
        start = np.fromiter(
            (i.start_ns for i in tag_set.intervals), np.int64, len(tag_set.intervals)
        )
        end = np.fromiter((i.end_ns for i in tag_set.intervals), np.int64, len(tag_set.intervals))
        # a set without intervals spans nothing and links nothing
        span = (int(start.min()), int(end.max())) if len(start) else (1, 0)
        by_vehicle.setdefault(tag_set.vehicle_id, []).append((first_id, start, end, span))
    for scene in scenes:
        times = scene["sweep_times_ns"]
        if scene["vehicle_id"] is None or times is None or not len(times):
            continue
        t_first, t_last = int(times[0]), int(times[-1])
        for first_id, start, end, (lo, hi) in by_vehicle.get(scene["vehicle_id"], ()):
            if hi < t_first or lo > t_last:  # no interval of the set can hold a sweep time
                continue
            first = np.searchsorted(times, start, side="left")
            last = np.searchsorted(times, end, side="left")
            instant = end == start
            exact = times[np.minimum(first, len(times) - 1)] == start
            last = np.where(instant, first + exact, last)
            for k in np.flatnonzero(last > first):
                links.append((scene["scene_id"], first_id + int(k), int(first[k]), int(last[k])))
    return intervals, values, links


def build(
    root: Path,
    out: Path,
    *,
    workers: int = 1,
    globs: Optional[Sequence[str]] = None,
    exclude: Sequence[str] = (),
    with_sync: bool = False,
    boxes: str = "human",
    tags: Sequence[Path] = (),
) -> dict:
    """Scan ``root`` and publish a catalog at ``out``.

    :param root: the dataset root: the directory scene paths are relative to. A root without
        scenes raises FileNotFoundError and leaves the published catalog as it is.
    :param out: where the ``catalog`` pointer should live.
    :param workers: scan processes; the scan is the expensive half.
    :param globs: root-relative patterns narrowing the walk to the directories they name.
        Recorded in the manifest.
    :param exclude: root-relative patterns whose scenes are not described at all.
        Recorded in the manifest.
    :param with_sync: also measure camera/LiDAR sync, from the Scene's sensor times.
    :param boxes: whose boxes are stored: those of ``human``-labelled scenes, ``all``, or ``none``.
    :param tags: directories of tag set files (``*.json``), laid on the scenes of their vehicle.
    :return: the manifest that was published.
    """

    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"the dataset root {root} is not a directory")
    provenance = build_provenance(tool="t4e2e database catalog build", argv=[])
    tag_dirs = [Path(t).resolve() for t in tags]
    tag_sets = [tag_set for directory in tag_dirs for tag_set in read_tag_sets(directory)]
    scene_dirs = enumerate_scenes(root, globs, exclude=exclude)
    if not scene_dirs:
        raise FileNotFoundError(
            f"no scene (a directory holding t4scene/manifest.json) under {root}"
            f" with globs {globs} and exclude {exclude}"
        )
    logger.info("scanning %d scenes with %d worker(s)", len(scene_dirs), workers)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.staging.") as directory:
        staged = Path(directory)
        writers = {
            name: _Writer(name, schema, staged, partition="source" if name == "agent_box" else None)
            for name, schema in TABLES.items()
        }
        scene_writer = writers["scene"]
        scene_columns = [f.name for f in TABLES["scene"]]

        next_track_id = 0
        unreadable = 0
        dataset_entries = []
        tagged: list[dict] = []
        calibrations = _Calibrations()
        for scene_id, scanned in enumerate(
            _scan_all(scene_dirs, root, workers=workers, with_sync=with_sync, boxes=boxes)
        ):
            scanned["scene_id"] = scene_id
            if not scanned.get("readable"):
                unreadable += 1
            else:
                dataset_entries.append(scanned["dataset_entry"])
            scene_writer.add([tuple(scanned.get(name) for name in scene_columns)])
            if tag_sets:
                tagged.append({k: scanned[k] for k in ("scene_id", "vehicle_id", "sweep_times_ns")})

            # A scene-local track index becomes a globally unique id, and the boxes that
            # referenced the local one are re-pointed in the same pass.
            tracks = scanned["tracks"]
            base = next_track_id
            next_track_id += len(tracks)
            writers["track"].add((base + i, scene_id, *row) for i, row in enumerate(tracks))
            source = scanned.get("annotation_source") or "unknown"
            writers["agent_box"].add(_numbered_box_rows(scene_id, base, scanned["boxes"], source))
            for table, key in _CHILDREN.items():
                writers[table].add((scene_id, *row) for row in scanned[key])
            # Calibration is content-addressed: scenes share a few distinct (intrinsics,
            # extrinsics) pairs, so the camera row carries an id into that table.
            for camera in scanned["cameras"]:
                camera["calibration_id"] = calibrations.add(camera)
            writers["scene_camera"].add(
                (
                    scene_id,
                    *(camera.get(f.name) for f in TABLES["scene_camera"] if f.name != "scene_id"),
                )
                for camera in scanned["cameras"]
            )

        if tag_sets:
            for table, rows in zip(
                ("tag_interval", "tag_value", "scene_tag"),
                _tag_links(tag_sets, tagged),
                strict=True,
            ):
                writers[table].add(rows)
        writers["calibration"].add(calibrations.rows)
        for writer in writers.values():
            writer.flush()

        if dataset_entries:
            write_recording_index(staged / "dataset/index.json", root, dataset_entries)
        manifest = {
            "root": str(root),
            "dataset_index": "dataset/index.json" if dataset_entries else None,
            "scene_count": scene_writer.total,
            "unreadable": unreadable,
            "with_sync": with_sync,
            "boxes": boxes,
            "tags": [str(d) for d in tag_dirs],
            "globs": None if globs is None else list(globs),
            "exclude": list(exclude),
            "rows": {name: writer.total for name, writer in writers.items()},
            "engines": _engine_versions(),
            "provenance": provenance,
        }
        version = publish(staged, out, manifest)
        logger.info(
            "published %s (%d scenes, %d unreadable)", version.name, scene_writer.total, unreadable
        )
        return manifest


class _Calibrations:
    """The ``calibration`` table, content-addressed: one row per distinct calibration, however
    many scenes share it."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}
        self.rows: list[tuple] = []

    def add(self, camera: dict) -> Optional[int]:
        intrinsics, extrinsics = camera.get("intrinsics"), camera.get("extrinsics")
        if intrinsics is None or extrinsics is None:
            return None
        digest = hashlib.sha256(bytes(intrinsics) + bytes(extrinsics)).hexdigest()
        found = self.ids.get(digest)
        if found is None:
            found = self.ids[digest] = len(self.ids)
            self.rows.append(
                (
                    found,
                    digest,
                    bytes(intrinsics),
                    bytes(extrinsics),
                    camera.get("fx"),
                    camera.get("fy"),
                    camera.get("cx"),
                    camera.get("cy"),
                )
            )
        return found


def _column(values: tuple, field: pa.Field) -> pa.Array:
    """Build one Arrow column, converting where the scan's type is not the stored one.

    The scan writes a flag as ``0`` or ``1``, which Arrow does not coerce to a
    boolean, so it is converted here.
    """

    if pa.types.is_boolean(field.type):
        return pa.array([None if v is None else bool(v) for v in values], type=pa.bool_())
    return pa.array(values, type=field.type)


def _engine_versions() -> dict[str, str]:
    """Record what wrote the files, so a reader can refuse what it cannot read."""

    import duckdb

    return {
        "pyarrow": pa.__version__,
        "duckdb": duckdb.__version__,
    }
