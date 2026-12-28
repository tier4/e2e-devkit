"""Read stored T4Scene windows and ranges, or select rows with a data list."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.autoware import register_regulatory_elements
from t4scene.protobuf import MapResourceStore
from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.common.artifact_io import fingerprint
from e2e_devkit.common.errors import DevkitError, refusing
from e2e_devkit.common.validation import require_bool, require_int, require_path_text, require_text
from e2e_devkit.data.scene_fields import requested_fields
from e2e_devkit.data.t4.associations import validate_map_associations
from e2e_devkit.data.t4.datalists import (
    AnchorDataList,
    RangeDataList,
    data_list_from_spec,
    list_snapshot,
    verify_scene_identity,
)
from e2e_devkit.data.t4.references import AnchorRef, RangeRef, WindowRef
from e2e_devkit.data.t4.runs import RowView
from e2e_devkit.data.t4.stored import (
    NO_SENSORS,
    SensorRequest,
    StoredScene,
)
from e2e_devkit.data.t4.tag_sets import TagIndex, TagSet
from e2e_devkit.data.window_id import parse_window_id
from e2e_devkit.maps.native import MAP_CACHE_SIZE
from e2e_devkit.maps.resources import read_map_resource

from .constants import ANCHOR_LIST_FORMAT, RANGE_LIST_FORMAT
from .index import (
    RangeIndex,
    dataset_metadata,
    dataset_snapshot,
    index_from_spec,
    map_paths,
    osm_companions,
    read_osm_companion,
    sample_metadata,
    storage_root,
    stored_samples,
)

__all__ = ["DEFAULT_SCENE_CACHE_SIZE", "SceneSource", "validate_scene_dataset"]

#: Recordings a process keeps open: a few megabytes of protobuf each.
DEFAULT_SCENE_CACHE_SIZE = 4


def validate_scene_dataset(path: str | Path) -> None:
    """Verify a stored Scene index, its Scene file paths and all indexed map resources."""
    with SceneSource(path, validate=False, scene_cache_size=1) as source:
        if source.data_list is not None:
            raise ValueError("dataset validation requires an index of stored Scenes")
        for row in source._samples:
            scene_path = source._root / row["path"]
            if not scene_path.is_file():
                raise ValueError(f"indexed Scene file is missing: {scene_path}")
        if source._maps:
            register_regulatory_elements()
            store = MapResourceStore(max_maps=1)
            for key, relative in source._maps.items():
                resource_path = source._root / relative
                resource = read_map_resource(resource_path, key)
                store.register(resource)
                if key in source._osm_companions:
                    if resource.encoding != pb.MapResource.SIMPLE_LANELET2_SNAPSHOT:
                        raise ValueError(f"{resource_path}: paired primary must be a snapshot")
                    _validate_osm_companion(
                        store, key, read_osm_companion(source._root, source._osm_companions[key])
                    )


def _validate_osm_companion(store: MapResourceStore, key: str, osm: pb.MapResource) -> None:
    """Check the SDK digest and the companion's local coordinates and topology."""
    reference = pb.MapReference(sha256=key, scope=pb.MapReference.FULL, has_elevation=False)
    data = store.resolve(reference)
    exported = store.export_map(data)
    if osm.projection != exported.projection:
        raise ValueError(f"projection mismatch for OSM companion of {key}")
    if osm.data != exported.data:
        try:
            matches = ElementTree.canonicalize(
                osm.data, strip_text=True
            ) == ElementTree.canonicalize(exported.data, strip_text=True)
        except ElementTree.ParseError as error:
            raise ValueError(f"invalid OSM companion for {key}: {error}") from error
        if not matches:
            raise ValueError(f"OSM companion differs from the paired snapshot {key}")
    store.adopt(data, osm)


class SceneSource:
    """Read stored Scenes and typed Window, Anchor and Range selections.

    A stored window is read as it was stored. An anchor's window is ``history`` rows up
    to and including its row and ``future`` rows after it, in the
    axes of its current ego by default, with the images and sweeps ``sensors`` asks for; its scene
    id is ``<indexed scene id>@<LiDAR frame of its row>@<version>`` (``window_id``);
    its recording id remains the Dataset entry's physical recording id.

    :param path: the index file or its directory, or an anchor or range DataList.
    :param history: rows up to and including an anchor; the list's window
        (``temporal``) by default.
    :param future: rows after an anchor; the list's window by default.
    :param sensors: the images and sweeps windows of recordings carry.
    :param reanchor: put anchor windows in current-ego axes; false keeps the stored axes.
    :param scene_tags: tag sets (:func:`~e2e_devkit.data.t4.tag_sets.read_tag_sets`); a
        recording's window carries the tags of its vehicle's sets that hold the current row.
        Anchors in flat stored ranges also retain the range's fixed tags.
    :param verify_scenes: check each recording against the identity the index recorded.
    :param scene_cache_size: recordings kept open (at least one).
    :param validate: validate the Scenes as they are decoded.
    :param map_cache_size: decoded maps kept.
    """

    def __init__(
        self,
        path: str | Path | AnchorDataList | RangeDataList,
        *,
        history: Optional[int] = None,
        future: Optional[int] = None,
        sensors: SensorRequest = NO_SENSORS,
        reanchor: bool = True,
        scene_tags: Sequence[TagSet] = (),
        verify_scenes: bool = True,
        scene_cache_size: int = DEFAULT_SCENE_CACHE_SIZE,
        validate: bool = True,
        map_cache_size: int = MAP_CACHE_SIZE,
    ) -> None:
        given = isinstance(path, (AnchorDataList, RangeDataList))
        with refusing("the data list" if given else path):
            require_bool(validate, "validate")
            self._reanchor = require_bool(reanchor, "reanchor")
            self._index: Optional[bytes] = None
            content, data_list = self._load_selection(path)
            index_root = Path() if self.path is None else self.path.parent
            dataset: RangeIndex | None
            if isinstance(data_list, RangeDataList):
                dataset = data_list.range_index
            elif isinstance(data_list, AnchorDataList):
                dataset = data_list.dataset
            else:
                dataset = None
            if dataset is None:
                self._root = (
                    storage_root(self.path, content)
                    if self.path is not None and data_list is None
                    else index_root
                )
                self.metadata = dataset_metadata(index_root, content)
                self._maps = map_paths(content)
                self._osm_companions = osm_companions(content, self._maps)
            else:
                self._root = dataset.root
                self.metadata = dataset.metadata
                self._maps = dataset.maps
                self._osm_companions = dataset.osm_companions
            self.validate = validate
            self._map_cache_size = map_cache_size
            self._resources = MapResourceStore(max_maps=map_cache_size)
            self._range_mode = self.metadata.get("profile", {}).get("mode") == "range"
            # An index of anchors alone has no stored windows; one without anchors lists its
            # stored windows, even none.
            self._samples: List[dict] = stored_samples(
                content, profile=self.metadata.get("profile"), anchors=data_list is not None
            )
            self._metadata = tuple(sample_metadata(row) for row in self._samples)
            self._by_id = {m.scene_id: i for i, m in enumerate(self._metadata)}
            if len(self._by_id) != len(self._samples):
                raise ValueError("duplicate Scene IDs")
            for row in self._samples:
                if row.get("map_id") is not None and row["map_id"] not in self._maps:
                    raise ValueError("sample references an unregistered map")

            self.data_list = data_list

            # Only anchors are cut by a window; stored windows are read as stored.
            spec = (
                data_list.temporal
                if isinstance(data_list, AnchorDataList) and None in (history, future)
                else None
            )
            self.history = require_int(
                (1 if spec is None else spec.history_span + 1) if history is None else history,
                "history",
                minimum=1,
            )
            self.future = require_int(
                (0 if spec is None else spec.future_span) if future is None else future,
                "future",
                minimum=0,
            )
            if not isinstance(sensors, SensorRequest):
                raise ValueError(f"sensors must be a SensorRequest, not {sensors!r}")
            self.sensors = sensors
            if isinstance(scene_tags, str) or not isinstance(scene_tags, Sequence):  # type: ignore[unreachable]
                raise ValueError(
                    f"scene_tags must be a sequence of TagSets, not {type(scene_tags).__name__}"
                )
            for tags in scene_tags:
                if not isinstance(tags, TagSet):
                    raise ValueError(
                        f"scene_tags must be a sequence of TagSets, not of {type(tags).__name__}"
                    )
            self._tag_index = TagIndex(scene_tags)
            self.scene_cache_size = require_int(scene_cache_size, "scene_cache_size", minimum=1)
        self._recordings = frozenset(() if data_list is None else data_list.scene_dirs)
        self._stored: "OrderedDict[str, StoredScene]" = OrderedDict()
        self._map_keys: Dict[str, Optional[str]] = {}
        if isinstance(data_list, AnchorDataList) and verify_scenes:
            drift = verify_scene_identity(data_list)
            if drift:
                raise DevkitError(
                    "the scenes this index names are no longer the scenes it was built "
                    "from; rebuild it, or pass verify_scenes=False:\n  " + "\n  ".join(drift)
                )

    def _load_selection(
        self, path: str | Path | AnchorDataList | RangeDataList
    ) -> tuple[dict[str, Any], AnchorDataList | RangeDataList | None]:
        """Read the index or data list `path`: the dataset index content (empty for a data list) and the data list, if any."""
        if isinstance(path, (AnchorDataList, RangeDataList)):
            content: dict = {}
            data_list: Optional[AnchorDataList | RangeDataList] = path
            self.path = None if path.path is None else Path(path.path).resolve()
        else:
            self.path = Path(require_path_text(path, "path")).resolve()
            if self.path.is_dir():
                self.path = self.path / "index.json"
            self._index = self.path.read_bytes()
            content = json.loads(self._index)
            if not isinstance(content, dict):
                raise ValueError("expected a dataset index or data list")
            if content.get("format") == RANGE_LIST_FORMAT:
                data_list = RangeDataList.from_spec(content, self.path)
                content = {}
            else:
                data_list = (
                    data_list_from_spec(content, self.path)
                    if content.get("format") == ANCHOR_LIST_FORMAT
                    else None
                )
                if data_list is None:
                    content = index_from_spec(self.path, content)
        return content, data_list

    def snapshot(self, indices: Iterable[int] | None = None) -> str:
        """A fingerprint of the dataset as this source opened it.

        For a data list it covers what the list selects (`datalists.list_snapshot`) and the history
        and future this source cuts its windows to. For a dataset index it covers the index it read
        and the Scene files of its samples as they are now under the root it opened
        (`index.dataset_snapshot`), restricted to the samples at `indices` when given. A data list
        ignores `indices`: it selects its own.
        """
        if self.data_list is not None:
            return fingerprint(
                {
                    "list": list_snapshot(self.data_list),
                    "history": self.history,
                    "future": self.future,
                }
            )
        if self._index is None:
            raise ValueError("a source without a data list has no index file to identify")
        chosen = self._samples if indices is None else [self._samples[i] for i in indices]
        return dataset_snapshot(self._index, self._root, [row["path"] for row in chosen])

    def __getstate__(self) -> dict[str, Any]:
        # Open files and decoded maps do not cross into a worker.
        skipped = {"_resources", "_stored"}
        return {key: value for key, value in vars(self).items() if key not in skipped}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._stored = OrderedDict()
        self._resources = MapResourceStore(max_maps=self._map_cache_size)

    def __len__(self) -> int:
        return len(self._samples) + (0 if self.data_list is None else len(self.data_list))

    def _anchor(self, index: int) -> Optional[Tuple[str, int]]:
        """The ``(recording, Scene row)`` of row ``index``, or None for a stored window."""
        if index < len(self._samples):
            return None
        if self.data_list is None:
            raise IndexError(index)
        ref = self.data_list[index - len(self._samples)]
        if isinstance(ref, RangeRef):
            return ref.scene_id, ref.start_row
        recording, row = ref
        return recording, int(row)

    def sample_recording_id(self, index: int) -> Optional[str]:
        """The recording named by the sample index or anchor list, for rank assignment."""
        anchor = self._anchor(index)
        if anchor is None:
            return self._metadata[index].recording_id
        return self._recording_metadata(anchor[0]).recording_id

    def _recording_metadata(self, recording: str) -> SceneMetadata:
        if self.data_list is None:
            return self._metadata[self._by_id[recording]]
        dataset = (
            self.data_list.range_index
            if isinstance(self.data_list, RangeDataList)
            else self.data_list.dataset
        )
        return sample_metadata(dataset[recording])

    def sample_metadata(self, index: int) -> SceneMetadata:
        """Row ``index``'s identity and tags, as its Scene carries them; an anchor's tags
        are those of its current row (its recording is opened for the row's time)."""
        anchor = self._anchor(index)
        if anchor is None:
            return self._metadata[index]
        recording, row = anchor
        if isinstance(self.data_list, RangeDataList):
            return self._recording_metadata(recording)
        return self._anchor_metadata(recording, row)

    def _anchor_metadata(self, recording: str, row: int) -> SceneMetadata:
        stored = self.stored(recording)
        scene_id, now = stored.anchor(row)
        metadata = self._recording_metadata(recording)
        tags = self._tag_index.anchor_tags(stored.vehicle_id, now)
        if not stored.is_recording:
            tags = tuple(dict.fromkeys((*metadata.tags, *tags)))
        return replace(metadata, scene_id=scene_id, tags=tags)

    def sample_map_key(self, index: int) -> str | None:
        """Map resource identity for scheduling, without reading a Scene or map."""
        anchor = self._anchor(index)
        if anchor is None:
            return self._samples[index].get("map_id")
        recording = anchor[0]
        if recording not in self._map_keys:
            if self.data_list is None:
                raise IndexError(index)
            self._map_keys[recording] = self.data_list.map_key(recording)
        return self._map_keys[recording]

    def sample_map_resource_ids(self, index: int) -> frozenset[str]:
        """Indexed encodings of one map, for matching windows across datasets."""
        key = self.sample_map_key(index)
        if key is None:
            return frozenset()
        return frozenset((key, self._osm_companions.get(key, key)))

    def osm_resource(self, scene_id: str) -> Optional[pb.MapResource]:
        """Read a selected Scene's OSM without decoding its payload or touching the map cache."""
        if self.data_list is None:
            index = self._by_id[scene_id]
            key = self._samples[index].get("map_id")
        else:
            recording = scene_id
            if recording not in self._recordings:
                try:
                    recording, _, _ = parse_window_id(scene_id)
                except ValueError:
                    return None
                if recording not in self._recordings:
                    return None
            key = self.data_list.map_key(recording)
        companion = None if key is None else self._osm_companions.get(key)
        if companion is None:
            return None
        return read_osm_companion(self._root, companion)

    def window_index(self, ref: WindowRef | AnchorRef) -> int:
        """Resolve a window or a range anchor against the index without opening a payload."""
        scene_id = ref.scene_id
        anchor_row = ref.row if isinstance(ref, AnchorRef) else None
        index = self._by_id.get(scene_id)
        if index is None:
            raise ValueError(f"{scene_id}: unknown Scene ID")
        sample = self._samples[index]
        if self._range_mode:
            row = require_int(anchor_row, f"{scene_id}: anchor_row", minimum=0)
            if row + 1 < self.history or row + self.future >= sample["rows"]:
                raise ValueError(f"{scene_id}: window at row {row} exceeds the stored range")
        elif anchor_row is not None:
            raise ValueError(f"{scene_id}: a stored window already has an anchor")
        return index

    def read(
        self, ref: WindowRef | AnchorRef | RangeRef, *, fields: Iterable[str] | None = None
    ) -> T4Scene:
        """Resolve one reference, applying this source's coordinate policy to anchors."""
        if isinstance(ref, RangeRef):
            stored = self.stored(ref.scene_id)
            scene = stored.read(
                max(0, ref.start_row - self.history + 1),
                ref.stop,
                ref.start_row,
                fields=fields,
                sensors=self.sensors,
            )
            if self.validate:
                validate_map_associations(scene)
            return replace(scene, scene_metadata=self._recording_metadata(ref.scene_id))
        if isinstance(ref, AnchorRef):
            scene = self.window(ref.scene_id, ref.row, fields=fields)
            return replace(scene, scene_metadata=self._anchor_metadata(ref.scene_id, ref.row))
        return self.get_scene(self.window_index(ref), fields=fields)

    def get_scene(self, index: int, *, fields: Iterable[str] | None = None) -> T4Scene:
        """Read a stored Scene or the Window, Anchor or Range selected by its DataList."""
        if isinstance(self.data_list, RangeDataList):
            return self.read(self.data_list[index], fields=fields)
        anchor = self._anchor(index)
        if anchor is None:
            return self._sample(index, fields=requested_fields(fields))
        return self.read(AnchorRef(*anchor), fields=fields)

    @property
    def map_prefetch_limit(self) -> int:
        """Reserve half the cache for maps encountered before a warmed map is used."""
        return (self._map_cache_size + 1) // 2

    # -- stored windows -------------------------------------------------------

    def _stored_sample(self, index: int) -> StoredScene:
        """Open an indexed window or range and verify its stored anchor."""
        row = self._samples[index]
        stored = StoredScene(
            self._root / row["path"],
            recording_id=row["scene_id"] if self._range_mode else None,
            sample=row,
            verify_digest=self.validate or self._range_mode,
            maps=self._resources,
            map_files=(self._root, self._maps),
            validate=self.validate,
        )
        if int(stored.times_ns[stored.current_index]) != row["anchor_time_ns"]:
            raise ValueError("Scene anchor differs from index")
        return stored

    def _sample(self, index: int, *, fields: frozenset[str]) -> T4Scene:
        """Decode selected fields and verify the indexed identity and original anchor."""
        stored = (
            self.stored(self._metadata[index].scene_id)
            if "scene_manifest" in self._samples[index]
            else self._stored_sample(index)
        )
        scene = stored.read(
            0, stored.rows, stored.current_index, fields=fields, sensors=self.sensors
        )
        if stored.is_recording:
            scene = replace(
                scene,
                scene_metadata=replace(
                    scene.scene_metadata,
                    scene_id=self._metadata[index].scene_id,
                    recording_id=self._metadata[index].recording_id,
                ),
            )
        if scene.scene_metadata != self._metadata[index]:
            raise ValueError("Scene metadata differs from index")
        if self.validate:
            validate_map_associations(scene)
        return scene

    # -- recordings -----------------------------------------------------------

    def stored(self, recording: str) -> StoredScene:
        """The open stored Scene of ``recording``, kept in this source's cache."""
        recording = require_text(recording, "recording")
        stored = self._stored.get(recording)
        if stored is None:
            if self.data_list is not None and recording in self._recordings:
                stored = self.data_list.open_scene(
                    recording, self._resources, validate=self.validate
                )
            elif recording in self._by_id:
                stored = self._stored_sample(self._by_id[recording])
            else:
                raise ValueError(f"{recording} is not a recording of this index")
            self._stored[recording] = stored
            while len(self._stored) > self.scene_cache_size:
                self._stored.popitem(last=False)[1].close()
        else:
            self._stored.move_to_end(recording)
        return stored

    def window(self, recording: str, row: int, *, fields: Iterable[str] | None = None) -> T4Scene:
        """The window around row ``row`` of ``recording``'s Scene."""
        if recording in self._by_id and not self._range_mode:
            raise ValueError(f"{recording}: a stored window already has an anchor")
        stored = self.stored(recording)
        row = require_int(row, "row", minimum=0)
        scene = stored.window(
            row,
            self.history,
            self.future,
            fields=fields,
            sensors=self.sensors,
            reanchor=self._reanchor,
        )
        if not stored.is_recording:
            if (
                recording in self._by_id
                and scene.scene_metadata != self._metadata[self._by_id[recording]]
            ):
                raise ValueError("Scene metadata differs from index")
            if self.validate:
                validate_map_associations(scene)
            return scene
        return self._tagged(scene)

    def _tagged(self, scene: T4Scene) -> T4Scene:
        metadata = scene.scene_metadata
        now = int(scene.timestamps_ns[scene.current_index])
        tags = self._tag_index.anchor_tags(metadata.vehicle_id, now)
        return replace(scene, scene_metadata=replace(metadata, tags=tags))

    def scene_groups(self) -> Tuple[List[int], ...]:
        """Row indices per recording, in index order, for samplers that keep a
        recording's rows together."""
        groups: Dict[object, List[int]] = {}
        for index, metadata in enumerate(self._metadata):
            key = ("stored", metadata.recording_id or metadata.scene_id)
            groups.setdefault(key, []).append(index)
        if self.data_list is not None:
            offset = len(self._samples)
            rows: Sequence[RangeRef | tuple[str, int]] = self.data_list.rows
            if isinstance(rows, RowView):
                # One stable sort, not one full scan per recording (recordings x rows).
                scene_index = np.asarray(rows.scene_index)
                order = np.argsort(scene_index, kind="stable") + offset
                sizes = np.bincount(scene_index, minlength=len(rows.scene_dirs))
                for i, (end, size) in enumerate(zip(np.cumsum(sizes), sizes, strict=True)):
                    groups.setdefault(("recording", i), []).extend(order[end - size : end].tolist())
            else:
                for index, ref in enumerate(rows):
                    scene = ref.scene_id if isinstance(ref, RangeRef) else ref[0]
                    groups.setdefault(("recording", scene), []).append(index + offset)
        return tuple(groups.values())

    def close(self) -> None:
        for stored in self._stored.values():
            stored.close()
        self._stored = OrderedDict()
        self._resources = MapResourceStore(max_maps=self._map_cache_size)

    def __enter__(self) -> "SceneSource":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
