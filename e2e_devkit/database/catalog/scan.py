"""Fill the catalog from the tree: one scan per scene, one writer, one publish.

A scene is a directory holding ``t4scene/manifest.json``; everything the catalog stores
about it is read from its Scene (``scene.pb``) and its index.

:func:`scan_scene` never raises: a scene it cannot open comes back ``readable = 0``
with ``error`` set, which is a row a curation query can find, and the build goes on.
A build fills a staging directory beside the target and
:func:`~e2e_devkit.database.catalog.publish.publish` swaps a symlink over it,
so a reader never sees half of a build.
"""

from __future__ import annotations

import logging
import os
from contextlib import closing
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from t4scene.data.ego import EgoSequence, EgoShape, rotate_vector
from t4scene.data.objects import ObjectSequence
from t4scene.data.route import RouteSequence

from e2e_devkit.common.timestamps import ns_to_us
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.data.t4.constants import T4_LIDAR_PACK_NAME
from e2e_devkit.data.t4.recording import root_relative_scene_dir
from e2e_devkit.data.t4.sensors.camera_source import available_cameras
from e2e_devkit.data.t4.stored import StoredScene, has_scene, pack_coverage
from e2e_devkit.database.catalog.gates import (
    SceneFacts,
    frame_cameras,
    last_goal,
    route_lights,
    scene_facts,
)

logger = logging.getLogger(__name__)

__all__ = ["BOX_SCOPES", "enumerate_scenes", "scan_scene"]

#: The scene columns a scan fills, in the schema's order after ``scene_id``.
_SCENE_COLUMNS: tuple[str, ...] = (
    "scene_dir", "vehicle_id", "map_sha256", "annotation_source",
    "n_frames", "lidar_first_frame", "lidar_frames", "frame_offset",
    "content_digest", "format_version", "has_lidar_pack",
    "goal_x", "goal_y", "goal_heading",
    "wheel_base", "ego_length", "ego_width", "t_start_us", "t_end_us",
    "speed_mean", "speed_max", "frac_stopped",
    "accel_min", "accel_max", "yaw_rate_absmax", "path_length_m",
    "min_x", "max_x", "min_y", "max_y",
    "readable", "error",
)  # fmt: skip


def enumerate_scenes(
    root: Path, globs: Optional[Sequence[str]] = None, exclude: Sequence[str] = ()
) -> List[Path]:
    """Every scene directory under ``root``: a directory holding ``t4scene/manifest.json``.

    Without ``globs`` the tree is walked (symlinks are not followed) and a walk stops
    descending at a scene. ``globs`` (root-relative) narrow it to the directories they
    name; ``exclude`` (root-relative patterns, ``*`` crossing ``/``) drops scenes.

    :return: absolute scene directories in path order.
    """
    found: Dict[Path, None] = {}
    if globs is None:
        for directory, names, _ in os.walk(root):
            if has_scene(Path(directory)):
                found[Path(directory)] = None
                names.clear()
    else:
        for pattern in globs:
            for candidate in root.glob(pattern):
                if candidate.is_dir() and has_scene(candidate):
                    found.setdefault(candidate, None)
    return sorted(
        path
        for path in found
        if not any(fnmatchcase(path.relative_to(root).as_posix(), p) for p in exclude)
    )


# --------------------------------------------------------------------------- #
# Scanning one scene
# --------------------------------------------------------------------------- #


def _number(value: Any) -> Optional[float]:
    """Coerce a numpy scalar to a finite Python float, or to ``None``.

    NaN and infinity become ``None`` too, which the catalog stores as NULL.
    """
    if value is None:
        return None
    number = float(value)
    return None if number != number or number in (float("inf"), float("-inf")) else number


def _integer(value: Any) -> Optional[int]:
    """Coerce to a Python ``int``, or to ``None`` when there is nothing to read."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _route_signals(stored: StoredScene, facts: SceneFacts) -> List[Optional[int]]:
    """Each frame's signal on its route, from :func:`~e2e_devkit.database.catalog.gates.route_lights`.

    It is the state of the nearest signalised route lanelet ahead, NULL without one.

    A map the Scene's reference cannot be read from is a scene problem rather than a
    build problem: NULL throughout.
    """
    frames = [int(row) for row in facts.sweep_rows]
    try:
        lanelets = stored.read(0, stored.rows, 0, fields=("map",)).map
    except (OSError, ValueError, KeyError):
        return [None] * len(frames)
    states = route_lights(replace(facts, scene=replace(facts.scene, map=lanelets)), frames)
    return [None if (state := states[row]) is None else int(state) for row in frames]


def _camera_rows(
    scene_dir: Path,
    names: Sequence[str],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    presence: Optional[np.ndarray],
    offsets: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """One row per declared camera, with calibration when available.

    :param scene_dir: the scene directory.
    :param names: the calibration register, in the recording's order.
    :param intrinsics: ``[C, 3, 3]``, NaN for a camera never recorded.
    :param extrinsics: ``[C, 4, 4]``, likewise.
    :param presence: the ``[n_frames, n_cameras]`` presence mask, when there is one.
    :param offsets: per-camera capture offsets (:func:`_capture_offsets`), when asked for.
    :return: one mapping per camera.
    """
    stored = {
        name.upper(): kind for name, kind in available_cameras(scene_dir, decodable=False).items()
    }
    rows: List[Dict[str, Any]] = []
    for ordinal, name in enumerate(names):
        if name.upper() in stored:
            storage = stored[name.upper()]
        elif (scene_dir / "data" / f"{name}.mp4").is_file():
            # An mp4 the manifest does not map: recorded but not readable, which
            # is why "absent" would be a lie.
            storage = "video"
        else:
            storage = "absent"
        # A camera the recording registers but never calibrates: unknown, not zero.
        known_intrinsic = np.asarray(intrinsics[ordinal], dtype=np.float32)
        known_extrinsic = np.asarray(extrinsics[ordinal], dtype=np.float32)
        intrinsic = known_intrinsic if np.isfinite(known_intrinsic).all() else None
        extrinsic = known_extrinsic if np.isfinite(known_extrinsic).all() else None
        sync = offsets.get(name, {})
        rows.append(
            {
                "channel": name,
                "ordinal": ordinal,
                "storage": storage,
                "present_frames": (None if presence is None else int(presence[:, ordinal].sum())),
                "intrinsics": None
                if intrinsic is None
                else np.ascontiguousarray(intrinsic).tobytes(),
                "extrinsics": None
                if extrinsic is None
                else np.ascontiguousarray(extrinsic).tobytes(),
                "fx": None if intrinsic is None else _number(intrinsic[0, 0]),
                "fy": None if intrinsic is None else _number(intrinsic[1, 1]),
                "cx": None if intrinsic is None else _number(intrinsic[0, 2]),
                "cy": None if intrinsic is None else _number(intrinsic[1, 2]),
                "sync_mean_ms": _number(sync.get("mean_ms")),
                "sync_std_ms": _number(sync.get("std_ms")),
                "sync_min_ms": _number(sync.get("min_ms")),
                "sync_max_ms": _number(sync.get("max_ms")),
                "sync_usable": None if "usable" not in sync else int(bool(sync["usable"])),
                "sync_reason": sync.get("reason"),
            }
        )
    return rows


def _capture_offsets(
    stored: StoredScene, names: Sequence[str], image_times: np.ndarray
) -> Dict[str, Dict[str, Any]]:
    """Each camera's capture time against its frame's sweep, keyed by camera name.

    The values are those of :func:`~e2e_devkit.data.t4.sensors.sync.camera_offsets`.
    """
    from e2e_devkit.data.t4.sensors.sync import ChannelTimes, camera_offsets

    def channel(name: str, stamps_ns: np.ndarray) -> ChannelTimes:
        stamps = np.ma.filled(np.ma.asarray(stamps_ns, dtype=np.int64), -1).tolist()
        frames = {frame: stamp for frame, stamp in enumerate(stamps) if stamp >= 0}
        return ChannelTimes(name, frames)

    channels = {T4_LIDAR_PACK_NAME: channel(T4_LIDAR_PACK_NAME, stored.sweep_times_ns)}
    if len(image_times):
        for index, name in enumerate(names):
            channels[name] = channel(name, image_times[stored.sweep_rows, index])
    return camera_offsets(stored.path, channels=channels)


def _route_rows(routes: Optional[RouteSequence], row: int) -> List[Tuple[int, int, int, int]]:
    """The route the scene follows, as primitives: its route at row ``row``, its last frame's.

    :return: ``(segment_index, primitive_index, primitive_id, preferred)``; every
        primitive of a Scene's route is a lanelet.
    """
    if routes is None:
        return []
    used = int(np.asarray(routes.indices)[row])
    if used < 0:
        return []
    rows: List[Tuple[int, int, int, int]] = []
    for segment_index, segment in enumerate(routes.rows[used].segments):
        preferred = segment.preferred_lane_id
        for primitive_index, lane in enumerate(np.asarray(segment.lane_ids).tolist()):
            rows.append((segment_index, primitive_index, int(lane), int(lane == preferred)))
    return rows


#: Which scenes' boxes a build stores: those a person labelled, every scene's, or none.
BOX_SCOPES: Tuple[str, ...] = ("human", "all", "none")


def _take(values: Any, index: np.ndarray, width: int = 0) -> np.ndarray:
    """``values[index]`` as float64, NaN where the Scene states nothing."""
    if values is None:
        return np.full((len(index), width) if width else len(index), np.nan)
    return np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan)[index]


def _box_rows(
    facts: SceneFacts, source: Optional[str], scope: str
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """The ``agent_box`` and ``track`` rows of a Scene's boxes group, one numpy pass.

    Boxes come in the order of their LiDAR frames; a box carries the index of its track
    in the second list, which the writer turns into a catalog-wide ``track_id``. A track
    is a Scene track id; a box without one has no track.
    """
    sequence = facts.scene.annotations
    if (
        sequence is None
        or sequence.values.boxes is None
        or scope == "none"
        or (scope == "human" and source != "human")
    ):
        return [], []
    boxes, rows = sequence.values.boxes, facts.sweep_rows
    offsets = np.asarray(sequence.box_offsets, dtype=np.int64)
    counts = np.where(
        np.asarray(sequence.available, dtype=bool)[rows], offsets[rows + 1] - offsets[rows], 0
    )
    total = int(counts.sum())
    if not total:
        return [], []
    frame = np.repeat(np.arange(len(rows)), counts)
    first = np.cumsum(counts) - counts
    within = np.arange(total) - np.repeat(first, counts)
    index = np.repeat(offsets[rows], counts) + within
    position = _take(boxes.positions, index, 3)
    size = _take(boxes.dimensions, index, 3)
    velocity = _take(boxes.velocities, index, 2)
    heading = _take(boxes.headings, index)
    labels = (
        np.full(total, -1)
        if boxes.labels is None
        else np.ma.filled(np.ma.asarray(boxes.labels, dtype=np.int64), -1)[index]
    )
    ids = (
        np.full(total, "", dtype=object)
        if boxes.track_ids is None
        else np.array([i or "" for i in boxes.track_ids], dtype=object)[index]
    )
    # Tracks by first appearance; a box without an id has track -1.
    keys, first_at, inverse = np.unique(ids, return_index=True, return_inverse=True)
    order = np.argsort(first_at)
    rank = np.empty(len(keys), dtype=np.int64)
    rank[order] = np.arange(len(keys))
    track = rank[inverse]
    named = ids != ""
    track[~named] = -1
    tracks: List[Tuple[Any, ...]] = []
    if named.any():
        at = np.flatnonzero(named)
        t = track[at]
        n_tracks = int(t.max()) + 1
        n_boxes = np.bincount(t, minlength=n_tracks)
        low, high = np.full(n_tracks, np.iinfo(np.int64).max), np.full(n_tracks, -1)
        np.minimum.at(low, t, frame[at])
        np.maximum.at(high, t, frame[at])
        speed = np.hypot(velocity[at, 0], velocity[at, 1])
        top = np.full(n_tracks, -np.inf)
        np.maximum.at(top, t, np.where(np.isfinite(speed), speed, -np.inf))
        ego = facts.xy[rows[frame[at]]]
        distance = np.hypot(position[at, 0] - ego[:, 0], position[at, 1] - ego[:, 1])
        near = np.full(n_tracks, np.inf)
        np.minimum.at(near, t, np.where(np.isfinite(distance), distance, np.inf))
        head = np.empty(n_tracks, dtype=np.int64)
        head[t[::-1]] = at[::-1]  # each track's first box
        source_labels = None if boxes.source_label is None else np.ma.asarray(boxes.source_label)
        tracks = [
            (
                ids[head[k]],
                None if labels[head[k]] < 0 else int(labels[head[k]]),
                None
                if source_labels is None or source_labels[index[head[k]]] is np.ma.masked
                else sequence.source_label_names[int(source_labels[index[head[k]]])],
                int(low[k]),
                int(high[k]),
                int(n_boxes[k]),
                _number(top[k]) if np.isfinite(top[k]) else None,
                _number(near[k]) if np.isfinite(near[k]) else None,
            )
            for k in range(n_tracks)
        ]
    columns = [
        frame.tolist(),
        within.tolist(),
        *(_nullable(position[:, k]) for k in range(3)),
        *(_nullable(size[:, k]) for k in range(3)),
        _nullable(heading),
        _nullable(velocity[:, 0]),
        _nullable(velocity[:, 1]),
        [None if v < 0 else v for v in labels.tolist()],
        [None if v < 0 else v for v in track.tolist()],
    ]
    return list(zip(*columns, strict=True)), tracks


def _nullable(values: Any) -> List[Any]:
    """A float column as a list, an unknown value (masked or NaN) as NULL.

    A NaN would survive every comparison silently -- ``WHERE cov_xx < 0.1``
    drops it, ``AVG(cov_xx)`` poisons the whole aggregate -- so it becomes NULL.
    """
    filled = np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan).ravel().tolist()
    return [None if value != value else value for value in filled]


def _ego(facts: SceneFacts) -> EgoSequence:
    ego = facts.scene.ego
    if ego is None:  # scene_facts refuses a Scene without one
        raise ValueError("the Scene has no ego")
    return ego


def _motion(facts: SceneFacts) -> Dict[str, np.ndarray]:
    """Each LiDAR frame's ego motion, from its row: position and heading in the Scene's
    axes, velocity and acceleration in the vehicle's, NaN where unknown."""
    ego = _ego(facts)
    rows = facts.sweep_rows

    def at(column: Any, width: int = 0) -> np.ndarray:
        shape = (len(rows), width) if width else (len(rows),)
        if column is None:
            return np.full(shape, np.nan)
        return np.ma.filled(np.ma.asarray(column, dtype=np.float64), np.nan)[rows]

    velocity = at(rotate_vector(ego.velocities_3d, ego.poses_3d, inverse=True), 3)
    acceleration = at(rotate_vector(ego.accelerations_3d, ego.poses_3d, inverse=True), 3)
    covariance = ego.position_covariances_3d
    # The Scene's axes are the map's: the pose's x and y variances.
    variances = (
        np.full((len(rows), 2), np.nan) if covariance is None else at(covariance)[:, [0, 1], [0, 1]]
    )
    return {
        "x": facts.xy[rows, 0],
        "y": facts.xy[rows, 1],
        "heading": facts.yaw[rows],
        "vx": velocity[:, 0],
        "vy": velocity[:, 1],
        "ax": acceleration[:, 0],
        "ay": acceleration[:, 1],
        "speed": np.hypot(velocity[:, 0], velocity[:, 1]),
        "yaw_rate": at(ego.yaw_rates),
        "steering": at(ego.tire_steering_angles),
        "cov_xx": variances[:, 0],
        "cov_yy": variances[:, 1],
    }


def _object_counts(annotations: Optional[ObjectSequence], rows: np.ndarray) -> List[Any]:
    """Objects each frame's row labels; NULL where the row has no annotation batch."""
    if annotations is None:
        return [None] * len(rows)
    counts = np.zeros(len(annotations.available), dtype=np.int64)
    for offsets in (
        annotations.box_offsets,
        annotations.cylinder_offsets,
        annotations.polygon_offsets,
    ):
        if offsets is not None:
            counts += np.diff(np.asarray(offsets, dtype=np.int64)).astype(np.int64)
    available = np.asarray(annotations.available, dtype=bool)
    return [int(counts[row]) if available[row] else None for row in rows]


def _frame_rows(
    facts: SceneFacts,
    motion: Dict[str, np.ndarray],
    timestamps: Sequence[int],
    presence: Optional[np.ndarray],
    route_signals: Sequence[Optional[int]],
) -> List[Tuple[Any, ...]]:
    """One tuple per LiDAR frame, in ``FRAME``'s column order, in plain Python types."""
    scene = facts.scene
    rows = facts.sweep_rows
    n_frames = len(rows)
    if presence is None:
        cam_bits: List[Optional[int]] = [None] * n_frames
    else:
        weights = 1 << np.arange(presence.shape[1], dtype=np.int64)
        cam_bits = (presence.astype(np.int64) @ weights).tolist()
    turn = _ego(facts).turn_indicators
    turns: List[Optional[int]] = [None] * n_frames
    if turn is not None:
        # The column holds the TurnIndicator range 0..4; a scene carrying anything
        # else records nothing rather than aborting the whole build.
        values = np.ma.filled(np.ma.asarray(turn, dtype=np.int64), -1)[rows].tolist()
        turns = [value if 0 <= value <= 4 else None for value in values]
    columns: List[Sequence[Any]] = [
        list(range(n_frames)),
        list(timestamps),
        *(_nullable(motion[name]) for name in ("x", "y", "heading", "vx", "vy", "ax", "ay")),
        _nullable(motion["speed"]),
        _nullable(motion["yaw_rate"]),
        _nullable(motion["steering"]),
        turns,
        cam_bits,
        _object_counts(scene.annotations, rows),
        list(route_signals),
        _nullable(motion["cov_xx"]),
        _nullable(motion["cov_yy"]),
    ]
    return list(zip(*columns, strict=True))


def _aggregates(
    motion: Dict[str, np.ndarray], shape: Optional[EgoShape], timestamps: Sequence[int]
) -> Dict[str, Any]:
    """Whole-scene numbers over the frames whose values are known, so a curation query
    never opens a ``frame`` row."""

    def known(name: str) -> np.ndarray:
        values = motion[name]
        return values[np.isfinite(values)]

    speed, accel, yaw_rate = known("speed"), known("ax"), known("yaw_rate")
    xy = np.stack([motion["x"], motion["y"]], axis=1)
    xy = xy[np.isfinite(xy).all(axis=1)]
    t_start = timestamps[0] if len(timestamps) else None
    t_end = timestamps[-1] if len(timestamps) else None
    return {
        "wheel_base": None if shape is None else _number(shape.wheel_base),
        "ego_length": None if shape is None else _number(shape.length),
        "ego_width": None if shape is None else _number(shape.width),
        "t_start_us": t_start,
        "t_end_us": t_end,
        "speed_mean": _number(speed.mean()) if speed.size else None,
        "speed_max": _number(speed.max()) if speed.size else None,
        "frac_stopped": _number((speed < STANDSTILL_MPS).mean()) if speed.size else None,
        "accel_min": _number(accel.min()) if accel.size else None,
        "accel_max": _number(accel.max()) if accel.size else None,
        "yaw_rate_absmax": _number(np.abs(yaw_rate).max()) if yaw_rate.size else None,
        "path_length_m": _number(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) else 0.0,
        "min_x": _number(xy[:, 0].min()) if len(xy) else None,
        "max_x": _number(xy[:, 0].max()) if len(xy) else None,
        "min_y": _number(xy[:, 1].min()) if len(xy) else None,
        "max_y": _number(xy[:, 1].max()) if len(xy) else None,
    }


def _blank_scene(rel: str) -> Dict[str, Any]:
    """The row a scene gets before anything inside it has been opened."""
    scene: Dict[str, Any] = dict.fromkeys(_SCENE_COLUMNS)
    scene.update(scene_dir=rel, readable=0)
    scene.update(cameras=[], frames=[], route=[], boxes=[], tracks=[], sweep_times_ns=None)
    return scene


def scan_scene(
    scene_dir: Path, root: Path, *, with_sync: bool = False, boxes: str = "human"
) -> Dict[str, Any]:
    """Read everything about one scene that the catalog stores, and never raise.

    Pure and picklable: this runs in a worker process and returns plain Python. It reads
    the stored Scene's public fields (:class:`~e2e_devkit.data.t4.stored.StoredScene`);
    no image and no LiDAR sweep is decoded. A scene that cannot be opened comes back
    ``readable = 0`` with ``error`` naming the exception: a row a query can find, not a
    build that dies partway.

    :param with_sync: also measure each camera's capture time against its sweep.
    :param boxes: ``human``, ``all`` or ``none`` (:data:`BOX_SCOPES`).
    """
    scene_dir = Path(scene_dir)
    scene = _blank_scene(root_relative_scene_dir(scene_dir, root))
    try:
        _fill_scene(scene, scene_dir, with_sync=with_sync, boxes=boxes)
        scene["readable"] = 1
    except Exception as error:
        scene["error"] = f"{type(error).__name__}: {error}"
    return scene


def _fill_scene(scene: Dict[str, Any], scene_dir: Path, *, with_sync: bool, boxes: str) -> None:
    """Open the stored Scene and fill every column that needs its contents."""
    with closing(StoredScene(scene_dir, scene["scene_dir"])) as stored:
        facts = scene_facts(stored, with_map=False)
        route_signals = _route_signals(stored, facts)
        names = stored.camera_names
        intrinsics, extrinsics, recorded, image_times = stored.camera_records()
        presence = frame_cameras(stored, names) if names and len(recorded) else None
        offsets = _capture_offsets(stored, names, image_times) if with_sync else {}
        timestamps = ns_to_us(stored.sweep_times_ns).tolist()
        from e2e_devkit.data.t4.writer import recording_entry

        scene["dataset_entry"] = recording_entry(
            stored,
            facts.scene.scene_metadata,
            scene_dir.parents[len(Path(scene["scene_dir"]).parts) - 1],
        )
        info = stored.info
        scene["sweep_times_ns"] = stored.sweep_times_ns
        for name in ("vehicle_id", "map_sha256", "annotation_source", "has_lidar_pack"):
            scene[name] = getattr(stored, name)
    n_frames = len(timestamps)
    scene["has_lidar_pack"] = int(scene["has_lidar_pack"])
    scene["n_frames"] = n_frames
    scene["lidar_first_frame"], scene["lidar_frames"], scene["frame_offset"] = pack_coverage(
        info, n_frames
    )
    scene["content_digest"] = stored.digest
    # The conversion conventions the Scene states (its manifest's format_version), the number a
    # list gates on (``--where 'format_version >= N'``); none for a Scene without it.
    scene["format_version"] = _integer(info.get("format_version"))

    goal = last_goal(facts.scene)
    if goal is not None:
        scene["goal_x"] = _number(goal[0, 3])
        scene["goal_y"] = _number(goal[1, 3])
        scene["goal_heading"] = _number(np.arctan2(goal[1, 0], goal[0, 0]))

    scene["channels"] = names
    motion = _motion(facts)
    scene.update(_aggregates(motion, _ego(facts).shape, timestamps))
    scene["frames"] = _frame_rows(facts, motion, timestamps, presence, route_signals)
    scene["cameras"] = _camera_rows(scene_dir, names, intrinsics, extrinsics, presence, offsets)
    scene["route"] = _route_rows(facts.scene.routes, int(facts.sweep_rows[-1])) if n_frames else []
    scene["boxes"], scene["tracks"] = _box_rows(facts, scene["annotation_source"], boxes)
