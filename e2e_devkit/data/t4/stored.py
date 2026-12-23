"""A stored Scene, read a window at a time.

A scene directory keeps its recording as ``t4scene/manifest.json`` and ``t4scene/scene.pb``.
Camera images and LiDAR points stay in the files beside it (``data/``); the Scene's
camera and LiDAR records name them. A Scene file of a dataset (``scenes/<n>.pb``) holds
one window or continuous range, its sensors inline or absent. Compact indexed ranges
share a bounded view of the requested numeric blocks across overlapping reads. Other
reads decode their requested rows and, for a recording, fill images and sweeps of
the rows a :class:`SensorRequest` names from their files. :meth:`StoredScene.window`
normally expresses the rows in the axes of the current ego (``reanchor``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from t4scene import Array, T4Scene
from t4scene.autoware import register_regulatory_elements
from t4scene.data.array_ops import to_numpy
from t4scene.data.camera import Cameras
from t4scene.data.lidar import Lidar
from t4scene.protobuf import MapResourceStore
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.protobuf.arrays import array_from_proto, spec_for
from t4scene.requirements import FIELD_MEMBERS

from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.validation import require_bool
from e2e_devkit.data.scene_fields import requested_fields
from e2e_devkit.data.t4.recording import RECORDING_MANIFEST, read_recording
from e2e_devkit.data.t4.sensors.camera_source import CameraSource, open_camera_source
from e2e_devkit.data.t4.sensors.lidar_pack import T4LidarPackReader
from e2e_devkit.data.window_id import window_id
from e2e_devkit.maps.resources import read_map_resource

__all__ = [
    "SensorRequest",
    "StoredScene",
    "WindowError",
    "camera_calibration",
    "camera_records",
    "content_digest",
    "has_scene",
    "pack_coverage",
    "with_ego",
]


def with_ego(fields: Optional[Iterable[str]]) -> Optional[frozenset]:
    """``fields`` and the ego, whose current pose is the axes of a window."""
    return None if fields is None else frozenset(fields) | {"ego"}


class WindowError(DevkitError):
    """A window the stored rows cannot provide."""


@dataclass(frozen=True)
class SensorRequest:
    """The images and sweeps a read carries, each at its own steps relative to the
    current row (``0``; ``-1`` is the row before).

    :param cameras: camera name -> the steps its image is read at. Names are upper-cased,
        unique ignoring case.
    :param image_size_hw: the images' ``(height, width)``; intrinsics follow. Required when
        ``cameras`` are requested.
    :param lidar: the steps a sweep is read at; none by default.
    """

    cameras: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    image_size_hw: Optional[Tuple[int, int]] = None
    lidar: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        def steps(values: Iterable[int]) -> Tuple[int, ...]:
            return tuple(sorted({int(step) for step in values}))

        cameras = {str(name).upper(): steps(values) for name, values in self.cameras.items()}
        if len(cameras) != len(self.cameras):
            raise ValueError("camera names must be unique, ignoring case")
        cameras = {k: v for k, v in cameras.items() if v}
        object.__setattr__(self, "cameras", cameras)
        object.__setattr__(self, "lidar", steps(self.lidar))


NO_SENSORS = SensorRequest()


# Bound decoded row sharing to compact flat ranges. Long recordings may outlive
# the reader through in-flight windows that retain their selected column views.
_MAX_SHARED_RANGE_BYTES = 16 * 1024 * 1024
_SHARED_WINDOW_MULTIPLIER = 4
_ROW_FIELDS = {"annotations", "routes", "traffic_lights"}
_UNSHARED_FIELDS = {"cameras", "lidar", "model_data"}


#: The process's map resources when a caller brings none, one map at a time: a map
#: decodes in seconds and holds hundreds of megabytes, and a build meets the scenes of a
#: map together (they sit together in path order).
_PROCESS_MAPS = MapResourceStore(max_maps=1)


class StoredScene:
    """One stored Scene: a recording's scene directory, or a dataset's Scene file.

    :param path: the scene directory (``t4scene/manifest.json`` inside), or a Scene file.
    :param recording_id: the name a recording's windows carry, usually the directory
        relative to the dataset root. None for a Scene file, whose windows keep the
        metadata stored with them.
    :param maps: the map resources Scenes resolve their map references through, shared
        by the scenes of a source; by default the process's, one map at a time.
    :param map_files: ``(root, {sha256: path})``: map resource files a dataset index lists,
        relative to ``root``; a recording without an entry is resolved by its header.
    :param validate: validate what ``T4Scene.from_proto`` decodes.
    """

    def __init__(
        self,
        path: str | Path,
        recording_id: Optional[str] = None,
        maps: Optional[MapResourceStore] = None,
        *,
        sample: Mapping | None = None,
        verify_digest: bool = True,
        map_files: Optional[Tuple[Path, Mapping]] = None,
        validate: bool = True,
    ) -> None:
        self.path = Path(path)
        scene_manifest = None if sample is None else sample.get("scene_manifest")
        self.manifest = None
        if scene_manifest is not None and sample is not None:
            if map_files is None:
                raise ValueError("a Scene manifest requires the dataset storage root")
            self.manifest = read_recording(map_files[0] / scene_manifest, root=map_files[0])
            recording_id = sample["scene_id"] if recording_id is None else recording_id
        elif self.path.is_dir():
            if recording_id is None:
                raise ValueError(f"{self.path}: a recording's windows need a recording_id")
            root = self.path.parents[len(Path(recording_id).parts) - 1]
            self.manifest = read_recording(self.path, root=root)
        if (
            self.manifest is not None
            and sample is not None
            and self.manifest.digest != sample["recording_digest"]
        ):
            raise ValueError(f"{path}: Scene manifest or pack differs from the indexed recording")
        self.is_recording = self.manifest is not None
        self.recording_id = recording_id
        self._physical_recording_id = recording_id if sample is None else sample.get("recording_id")
        self.info = {} if self.manifest is None else self.manifest.info
        if self.manifest is not None:
            self.path = self.manifest.scene_dir
        scene_file = (
            self.manifest.scene_file if self.manifest is not None and Path(path).is_dir() else path
        )
        payload = Path(scene_file).read_bytes()
        if (
            sample is not None
            and verify_digest
            and hashlib.sha256(payload).hexdigest() != sample["sha256"]
        ):
            raise ValueError(f"{path}: Scene digest differs from index")
        self._message = pb.T4Scene.FromString(payload)
        self._share_rows = (
            sample is not None
            and recording_id is not None
            and len(payload) <= _MAX_SHARED_RANGE_BYTES
        )
        self._row_cache: tuple[frozenset[str], int, int, T4Scene | None] | None = None
        self._maps = _PROCESS_MAPS if maps is None else maps
        self._map_files = map_files
        self._validate = validate
        message = self._message
        self.times_ns = np.asarray(
            array_from_proto(message.timestamps_ns, spec_for(message, "timestamps_ns"), "times")
        )
        #: Each row's LiDAR frame number; rows without a sweep repeat a neighbour's.
        self.frame_indices = (
            np.asarray(
                array_from_proto(
                    message.frame_indices, spec_for(message, "frame_indices"), "frame indices"
                )
            )
            if message.HasField("frame_indices")
            else np.arange(len(self.times_ns))
        )
        if sample is not None:
            self._require_indexed(path, sample, scene_manifest)
        self._scene_digest = (
            sample["recording_digest" if scene_manifest else "sha256"]
            if sample is not None
            else None
        )
        #: The rows that carry a sweep of their own, in order: LiDAR frames 0, 1, ...,
        #: and each sweep's own time.
        empty = np.zeros(0, np.int64)
        sweeps = _lidar_frames(message) if message.HasField("lidar") else (empty, empty)
        self.sweep_times_ns: np.ndarray = sweeps[0]
        self.sweep_rows: np.ndarray = sweeps[1]
        lidar = self.info.get("lidar") or {}
        pack = lidar.get("pack")
        self._pack_path = self.resolve_path(str(pack)) if pack else None
        #: The raw frame number of LiDAR frame 0.
        self.frame_offset = int(lidar.get("frame_offset") or 0)
        #: The cameras the Scene registers, in its register's order.
        self.camera_names = [] if self.manifest is None else self.manifest.camera_names
        self._pack: Optional[T4LidarPackReader] = None
        self._cameras: Dict[Tuple[str, Tuple[int, int]], CameraSource] = {}

    def _require_indexed(
        self, path: str | Path, sample: Mapping, scene_manifest: str | None
    ) -> None:
        """Raise unless the decoded Scene agrees with its index row `sample`."""
        if (
            self.rows != sample["rows"]
            or self.current_index != sample["current_index"]
            or int(self.times_ns[0]) != sample["start_time_ns"]
            or int(self.times_ns[-1]) + 1 != sample["end_time_ns"]
            or (
                "first_frame" in sample
                and not np.array_equal(
                    self.frame_indices, sample["first_frame"] + np.arange(self.rows)
                )
            )
            or self.map_sha256 != sample.get("map_id")
            or (not scene_manifest and self._message.scene_metadata.scene_id != sample["scene_id"])
        ):
            raise ValueError(f"{path}: Scene metadata differs from index")

    def resolve_path(self, path: str) -> Path:
        """A path the index records: absolute, or relative to the dataset root, which is
        the scene directory's ancestor its recording id is relative to."""
        if self.manifest is None:
            return self.path.parent / path
        return self.manifest.resolve(path)

    @property
    def rows(self) -> int:
        return len(self.times_ns)

    @cached_property
    def _object_observation_rows(self) -> np.ndarray:
        """Row indices with a received batch, including observed empty batches."""
        if not self._message.HasField("annotations"):
            return np.empty(0, dtype=np.int64)
        block = self._message.annotations
        flags = array_from_proto(
            block.available, spec_for(block, "available"), "annotations.available"
        )
        if flags.shape != (self.rows,) or np.ma.getmaskarray(flags).any():
            raise ValueError("annotations.available must contain one known flag per recorded row")
        return np.flatnonzero(flags)

    def first_object_observation(
        self, start: int, stop: int, *, eligible: np.ndarray | None = None
    ) -> int | None:
        """First tracked-object observation in [start, stop), optionally restricted to eligible absolute rows."""
        if not 0 <= start < stop <= self.rows:
            raise ValueError(f"invalid requested recording rows [{start}, {stop})")
        rows = self._object_observation_rows
        if eligible is not None:
            rows = np.intersect1d(rows, eligible)
        index = int(np.searchsorted(rows, start))
        return int(rows[index]) if index < len(rows) and rows[index] < stop else None

    @property
    def map_sha256(self) -> Optional[str]:
        """The Scene's ``MapReference.sha256``, None for a Scene without a map."""
        return self._message.map.sha256 if self._message.HasField("map") else None

    @property
    def vehicle_id(self) -> Optional[str]:
        """``SceneMetadata.vehicle_id``, None when the Scene does not state it."""
        meta = self._message.scene_metadata
        return meta.vehicle_id if meta.HasField("vehicle_id") else None

    @property
    def annotation_source(self) -> Optional[str]:
        """``SceneMetadata.object_annotation_source`` in lower case, or None."""
        meta = pb.SceneMetadata
        value = self._message.scene_metadata.object_annotation_source
        return (
            None
            if value == meta.OBJECT_ANNOTATION_SOURCE_UNSPECIFIED
            else meta.ObjectAnnotationSource.Name(value).lower()
        )

    @property
    def has_lidar_pack(self) -> bool:
        """Whether the scene's LiDAR pack is a file."""
        return self._pack_path is not None and self._pack_path.is_file()

    def camera_records(self, names: Optional[Sequence[str]] = None) -> tuple:
        """:func:`camera_records` of cameras ``names``, the registered ones by default."""
        return camera_records(self._message, self.camera_names if names is None else names)

    def row(self, frame: int) -> int:
        """The row whose sweep is LiDAR frame ``frame``.

        :raises WindowError: when no row carries that frame.
        """
        rows = np.flatnonzero(self.frame_indices == int(frame))
        if not len(rows):
            raise WindowError(f"{self.recording_id}: no row carries LiDAR frame {frame}")
        return int(rows[0])

    @cached_property
    def digest(self) -> str:
        """The recording's :func:`content_digest`, which a data list records and its source
        checks at startup; it versions the ids of the recording's windows."""
        if self._scene_digest is not None:
            return self._scene_digest
        if self.manifest is None:
            raise ValueError(f"{self.path}: only a recording has a content digest")
        return self.manifest.digest

    def anchor(self, row: int) -> tuple[str, int]:
        """``(scene_id, timestamp_ns)`` of the window anchored at ``row``.

        What that window's Scene carries as its identity (``window_id``, versioned by the
        recording's content digest) and decision time, and so what a ``PlanningOutput``
        made from it is keyed by.
        """
        if self.recording_id is None:
            raise ValueError(f"{self.path}: only a recording's windows have an id")
        return window_id(self.recording_id, self.frame_indices[row], self.digest), int(
            self.times_ns[row]
        )

    def read(
        self,
        start: int,
        stop: int,
        current: int,
        *,
        fields: Iterable[str] | None = None,
        sensors: SensorRequest = NO_SENSORS,
    ) -> T4Scene:
        """Rows ``[start, stop)`` in the stored Scene axes, ``current`` among them.

        :param fields: public fields to decode; all by default.
        :param sensors: images and sweeps to read, at steps relative to ``current``.
        :raises WindowError: when the rows are not within the Scene, or a sensor step
            falls outside them.
        """
        if not 0 <= start <= current < stop <= self.rows:
            raise WindowError(
                f"{self.recording_id}: rows [{start}, {stop}) with current {current} "
                f"are not within the stored {self.rows}"
            )
        steps = (*sensors.lidar, *(step for each in sensors.cameras.values() for step in each))
        outside = [step for step in steps if not start <= current + step < stop]
        if outside:
            raise WindowError(
                f"{self.recording_id}: sensor steps {sorted(set(outside))} fall outside "
                f"rows [{start}, {stop}) with current {current}"
            )
        skipped = {FIELD_MEMBERS[f] for f in requested_fields() - requested_fields(fields)}
        # A recording's sensors are read from their files below; a Scene file's are inline.
        if self.is_recording and not sensors.cameras:
            skipped.add("cameras")
        if self.is_recording and not sensors.lidar:
            skipped.add("lidar")
        selected = self._payload_fields - skipped
        reference = self._message.map if "map" in selected else None
        if reference is not None:
            self._register_map(reference)
        # Let the SDK handle whole, model and sensor reads and non-int bounds.
        whole = (start, stop) == (0, self.rows) and current == self.current_index
        scene = None
        if (
            self._share_rows
            and type(start) is type(stop) is type(current) is int
            and not whole
            and not steps
            and selected & _ROW_FIELDS
            and not selected & _UNSHARED_FIELDS
        ):
            scene = self._read_shared_rows(start, stop, current, selected - {"map"}, reference)
        if scene is None:
            scene = T4Scene.from_proto(
                self._project(selected),
                map_resources=self._maps,
                validate=self._validate,
                rows=None if whole else (start, stop),
                current_index=None if whole else current,
            )
        if not self.is_recording:
            return scene
        scene = replace(
            scene,
            scene_metadata=replace(
                scene.scene_metadata,
                scene_id=self.anchor(current)[0],
                recording_id=self._physical_recording_id,
            ),
        )
        if sensors.lidar and scene.lidar is not None:
            rows = [current - start + step for step in sensors.lidar]
            scene.lidar = self._sweeps(scene.lidar, start, rows)
        if sensors.cameras and scene.cameras is not None:
            scene.cameras = self._images(scene.cameras, start, current - start, sensors)
        return scene

    @cached_property
    def _payload_fields(self) -> frozenset[str]:
        """Names of the message blocks present in this stored payload."""
        return frozenset(
            field.name for field, _ in self._message.ListFields() if field.message_type is not None
        )

    def _project(self, selected: frozenset[str]) -> pb.T4Scene:
        """Leave unrequested blocks unread without copying an unchanged wire message."""
        if selected == self._payload_fields:
            return self._message
        wire = pb.T4Scene(current_index=self._message.current_index)
        for name in selected:
            getattr(wire, name).CopyFrom(getattr(self._message, name))
        return wire

    def _read_shared_rows(
        self,
        start: int,
        stop: int,
        current: int,
        selected: frozenset[str],
        reference: pb.MapReference | None,
    ) -> T4Scene | None:
        """Slice a checked immutable numeric decode without retaining resolved map geometry."""
        cached = self._row_cache
        limit = _SHARED_WINDOW_MULTIPLIER * (stop - start)
        if (
            cached is None
            or cached[0] != selected
            or not cached[1] <= start < stop <= cached[2]
            or cached[2] - cached[1] > limit
        ):
            block_stop = min(start + limit, self.rows)
            wire = self._project(selected)
            try:
                # The SDK's row decoder already compacts numeric time columns and
                # masks into read-only byte buffers. Only the fixed origin is shared
                # across slices without being a time column.
                rows = T4Scene.from_proto(
                    wire, rows=(start, block_stop), current_index=current, validate=self._validate
                )
                if rows.global_origin_3d is not None:
                    origin = np.asarray(rows.global_origin_3d)
                    rows.global_origin_3d = np.frombuffer(
                        origin.tobytes(), dtype=origin.dtype
                    ).reshape(origin.shape)
            except ValueError:
                # A bad row in the block must not fail windows that exclude it; those
                # decode and validate their own rows below.
                rows = None
            cached = self._row_cache = (selected, start, block_stop, rows)
        _, block_start, _, rows = cached
        if rows is None:
            return None
        scene = replace(rows, current_index=current - block_start).slice_time(
            start - block_start, stop - block_start
        )
        scene.map = self._maps.resolve(reference) if reference is not None else None
        # SDK numeric slices are read-only, but these small records are editable.
        if scene.global_origin_3d is not None:
            scene.global_origin_3d = scene.global_origin_3d.view()
        if scene.ego is not None:
            scene.ego.shape = copy(scene.ego.shape)
        if scene.routes is not None:
            scene.routes.rows = deepcopy(scene.routes.rows)
        if scene.annotations is not None:
            scene.annotations.values.source_label_names = dict(
                scene.annotations.values.source_label_names
            )
        signals = scene.traffic_lights
        if signals is not None and signals.values.group_ids is None:
            signals.values = copy(signals.values)
        # The block was validated once at decode. Only the resolved map, which is
        # attached per window, is checked here.
        if self._validate and scene.map is not None:
            scene.map.validate()
        return scene

    def read_ranges(
        self, starts: Sequence[int], frames: Sequence[int], history_frames: int = 1
    ) -> list[T4Scene]:
        """Decode overlapping ranges once. History includes the start row, clipped at row zero."""
        if history_frames < 1:
            raise ValueError("history_frames must include the current row")
        if len(starts) == len(frames) == 0:
            return []
        spans = []
        for row, count in zip(starts, frames, strict=True):
            first, last = max(0, row - history_frames + 1), row + count - 1
            if row < 0 or count < 2 or last >= self.rows:
                raise WindowError(
                    f"{self.recording_id}: rows {row}..{last} with "
                    f"{history_frames} history rows are not within the stored {self.rows} rows"
                )
            if not np.array_equal(
                self.frame_indices[row : last + 1], self.frame_indices[row] + np.arange(count)
            ):
                raise WindowError(
                    f"{self.recording_id}: the replayed rows are not consecutive frames"
                )
            spans.append((first, last))
        low, high = min(first for first, _ in spans), max(last for _, last in spans) + 1
        decoded = self.read(low, high, starts[0])
        # SDK slices retain their recording buffers. Copy each union of overlapping
        # ranges once so episodes share their rows without retaining the whole recording.
        runs: list[tuple[int, int]] = []
        for first, last in sorted(spans):
            if runs and first <= runs[-1][1]:
                runs[-1] = (runs[-1][0], max(runs[-1][1], last))
            else:
                runs.append((first, last))
        copies = {}
        for run in runs:
            sliced = replace(decoded, current_index=run[0] - low).slice_time(
                run[0] - low, run[1] + 1 - low
            )
            copies[run] = replace(to_numpy(replace(sliced, map=None), detach=True), map=sliced.map)
        ranges = []
        for row, (first, last) in zip(starts, spans, strict=True):
            run = next(run for run in runs if run[0] <= first <= run[1])
            rows = copies[run]
            ranges.append(
                replace(
                    rows,
                    current_index=row - run[0],
                    scene_metadata=(
                        replace(rows.scene_metadata, scene_id=self.anchor(row)[0])
                        if self.is_recording
                        else rows.scene_metadata
                    ),
                ).slice_time(first - run[0], last + 1 - run[0])
            )
        return ranges

    def window(
        self,
        current: int,
        history: int,
        future: int,
        *,
        fields: Iterable[str] | None = None,
        sensors: SensorRequest = NO_SENSORS,
        reanchor: bool = True,
    ) -> T4Scene:
        """``history`` rows up to and including ``current`` and ``future`` rows after it,
        in current-ego axes unless ``reanchor=False``, which keeps the stored axes."""
        require_bool(reanchor, "reanchor")
        scene = self.read(
            current - history + 1,
            current + future + 1,
            current,
            fields=with_ego(fields) if reanchor else fields,
            sensors=sensors,
        )
        return scene.reanchor() if reanchor else scene

    @property
    def current_index(self) -> int:
        """The current row the Scene was stored with."""
        return int(self._message.current_index)

    def _register_map(self, reference: pb.MapReference) -> None:
        try:
            self._maps.resolve(reference)
            return
        except KeyError:
            pass
        if self._map_files is not None and reference.sha256 in self._map_files[1]:
            root, listed = self._map_files
            path = root / listed[reference.sha256]
        elif self.is_recording:
            path = self.resolve_path(self.info["map"]["resource"])
        else:
            raise ValueError(f"{self.path}: the index lists no map {reference.sha256}")
        # Every map a devkit process decodes is registered here, and a recorded map may use
        # Autoware regulatory elements (detection areas, crosswalks), which stock Lanelet2 rejects.
        register_regulatory_elements()
        self._maps.register(read_map_resource(path, reference.sha256))

    def _sweeps(self, records: Sequence[Lidar | None], start: int, rows: Sequence[int]) -> list:
        """The window's LiDAR records with the points of ``rows`` read from the pack."""
        if self._pack_path is None:
            raise WindowError(f"{self.recording_id}: the index names no LiDAR pack")
        if self._pack is None:
            self._pack = T4LidarPackReader(self._pack_path)
        out = list(records)
        for row in rows:
            record = out[row]
            if record is None:
                continue
            frame = int(self.frame_indices[start + row]) + self.frame_offset
            out[row] = Lidar(
                lidar_pc=self._pack.read_frame(frame), timestamp_ns=record.timestamp_ns
            )
        return [None if i not in rows else value for i, value in enumerate(out)]

    def _images(
        self, registers: Sequence[Cameras | None], start: int, current: int, sensors: SensorRequest
    ) -> list:
        """The window's camera registers at the requested steps (``current`` is the
        current row's index in the window), each camera's image read at its own steps."""
        size = sensors.image_size_hw
        if size is None:
            raise ValueError(
                f"cameras {sorted(sensors.cameras)} are requested without an image_size_hw; "
                "the size decides the intrinsics, so pass SensorRequest(image_size_hw=(height, width))"
            )
        wanted: Dict[int, List[str]] = {}
        for name, steps in sensors.cameras.items():
            for step in steps:
                wanted.setdefault(current + step, []).append(name)
        out: list = [None] * len(registers)
        for row, names in wanted.items():
            register = registers[row]
            if register is None:
                continue
            frame = int(self.frame_indices[start + row]) + self.frame_offset
            cameras = {}
            for name in names:
                camera = register.cameras.get(name)
                if camera is None:
                    continue
                source = self._camera(name, size)
                image = source.read(frame)
                cameras[name] = replace(
                    camera, image=image, intrinsics=_scaled(camera.intrinsics, source, image)
                )
            out[row] = Cameras(cameras)
        return out

    def _camera(self, name: str, size: Tuple[int, int]) -> CameraSource:
        key = (name, size)
        if key not in self._cameras:
            self._cameras[key] = open_camera_source(self.path, name, size)
        return self._cameras[key]

    def close(self) -> None:
        self._row_cache = None
        if self._pack is not None:
            self._pack.close()
            self._pack = None
        for source in self._cameras.values():
            source.close()
        self._cameras.clear()


def _scaled(
    intrinsics: Array | None, source: CameraSource, image: np.ndarray | None
) -> Array | None:
    """``intrinsics`` at the read image's resolution, from the stored one."""
    if intrinsics is None or image is None:
        return intrinsics
    native = source.native_size()  # (width, height)
    if native is None or tuple(native) == (image.shape[1], image.shape[0]):
        return intrinsics
    scale = np.diag([image.shape[1] / native[0], image.shape[0] / native[1], 1.0])
    return scale @ np.asarray(intrinsics, dtype=np.float64)


def has_scene(scene_dir: str | Path) -> bool:
    """Whether ``scene_dir`` stores its recording (``t4scene/manifest.json``)."""
    return (Path(scene_dir) / RECORDING_MANIFEST).is_file()


def pack_coverage(info: Mapping, frames: int) -> tuple[int, int, int]:
    """``(first frame, frame count, frame offset)`` of the LiDAR pack the index names.

    A pack that holds fewer frames than the recording (a reduced copy) says so with
    ``lidar.pack_first_frame`` and ``lidar.pack_frames``, counted in the scene's frames;
    otherwise it covers all ``frames``. ``frame_offset`` maps a scene frame to a pack frame.
    """
    lidar = info.get("lidar") or {}
    return (
        int(lidar.get("pack_first_frame", 0)),
        int(lidar.get("pack_frames", frames)),
        int(lidar.get("frame_offset") or 0),
    )


def content_digest(scene_dir: str | Path) -> str:
    """Identify a recording by its exact manifest bytes and indexed LiDAR pack size."""
    return read_recording(scene_dir).digest


def _lidar_frames(message: pb.T4Scene) -> tuple[np.ndarray, np.ndarray]:
    """``(stamps_ns, rows)`` of the Scene's LiDAR frames: a row with a sweep is a frame."""
    stamps = np.array(
        [r.value.timestamp_ns if r.HasField("value") else -1 for r in message.lidar.rows],
        dtype=np.int64,
    )
    rows = np.flatnonzero(stamps >= 0)
    return stamps[rows], rows


def camera_calibration(scene_dir: str | Path) -> tuple:
    """``(names, intrinsics [C, 3, 3], extrinsics [C, 4, 4])`` of the cameras a scene
    registers, in its register's order (:func:`camera_records`)."""
    manifest = read_recording(scene_dir)
    names = manifest.camera_names
    message = pb.T4Scene.FromString(manifest.scene_file.read_bytes())
    intrinsics, extrinsics, _, _ = camera_records(message, names)
    return names, intrinsics, extrinsics


def camera_records(message: pb.T4Scene, names: Sequence[str]) -> tuple:
    """``(intrinsics [C, 3, 3], extrinsics [C, 4, 4], recorded [T, C], times_ns [T, C])``
    of cameras ``names`` from a Scene's camera records. Calibration is each camera's
    first record, at the stored resolution, NaN for a camera never recorded; a row
    records a camera when its record lists it; ``times_ns`` is masked where the row has
    no image time."""
    from t4scene.protobuf.blocks import read_fields

    rows = message.cameras.rows if message.HasField("cameras") else ()
    slot = {name: i for i, name in enumerate(names)}
    intrinsics = np.full((len(names), 3, 3), np.nan)
    extrinsics = np.full((len(names), 4, 4), np.nan)
    recorded = np.zeros((len(rows), len(names)), dtype=bool)
    times = np.ma.masked_all((len(rows), len(names)), dtype=np.int64)
    for row, record in enumerate(rows):
        if not record.HasField("value"):
            continue
        for camera in record.value.cameras:
            index = slot.get(camera.name)
            if index is None:
                continue
            recorded[row, index] = True
            if camera.HasField("timestamp_ns"):
                times[row, index] = camera.timestamp_ns
            if np.isnan(intrinsics[index, 0, 0]):
                fields = read_fields(camera, exclude=("name", "timestamp_ns", "image"))
                intrinsics[index] = np.asarray(fields["intrinsics"])
                extrinsics[index] = np.eye(4)
                extrinsics[index, :3, :3] = np.asarray(fields["camera2ego_rotation"])
                extrinsics[index, :3, 3] = np.asarray(fields["camera2ego_translation"])
    return intrinsics, extrinsics, recorded, times
