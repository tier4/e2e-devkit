"""Serialize public Scenes and publish an index with shared map resources."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from t4scene import SceneMetadata, T4Scene
from t4scene.data.map import MapData, MapReference
from t4scene.protobuf import MapResourceStore
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.protobuf.maps import map_from_proto

from e2e_devkit.common.artifact_io import write_bytes_atomic
from e2e_devkit.data.t4.constants import SCENE_INDEX_FORMAT

from .associations import validate_map_associations
from .index import (
    dataset_metadata,
    map_paths,
    osm_companions,
    profile_digest,
    read_index,
    stored_samples,
    validate_grid,
    validate_profile,
)
from .recording import RecordingManifest, SensorResources, write_recording

if TYPE_CHECKING:
    from .stored import StoredScene


class SceneDatasetWriter:
    """Write Scenes and publish an index after successful export.

    Workers share storage with disjoint Scene filenames. One coordinator publishes
    the catalog from their returned samples. Every writer declares its profile;
    map resources use their SDK resource hash as the filename.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        profile: dict[str, Any],
        storage_root: str | Path | None = None,
    ) -> None:
        self._profile = deepcopy(profile)
        validate_profile(self._profile)
        self.path = Path(path)
        self.storage_root = self.path if storage_root is None else Path(storage_root)
        self._resources = MapResourceStore(map_encoding="simple_lanelet2_snapshot")
        self._osm_resources = MapResourceStore(map_encoding="lanelet2_osm", max_maps=1)
        self.samples: list[dict[str, Any]] = []
        self.map_paths: dict[str, str] = {}
        self.osm_companions: dict[str, str] = {}
        self._ids: set[str] = set()

    def _publish_map(self, resource: pb.MapResource) -> str:
        """Publish the map's resource, immutable and named by its hash."""
        relative = Path("maps") / f"{resource.sha256}.pb"
        payload = resource.SerializeToString(deterministic=True)
        target = self.storage_root / relative
        try:
            if not target.exists():
                write_bytes_atomic(target, payload, overwrite=False)
                return relative.as_posix()
        except FileExistsError:
            pass  # Another writer published this map while we were encoding.
        if payload != target.read_bytes():
            raise ValueError(f"conflicting map resource at {target}")
        return relative.as_posix()

    def _snapshot_reference(self, geometry: MapData) -> pb.MapReference:
        try:
            return self._resources.reference(geometry)
        except KeyError:
            self._resources.export_map(geometry)
            return self._resources.reference(geometry)

    def write_map(self, geometry: MapData) -> tuple[MapReference, str, str]:
        """Publish both map encodings for a Scene or recording.

        Return the registered snapshot reference and the snapshot and OSM paths
        relative to this dataset. The caller indexes the completed Scene or recording.
        """
        reference = self._snapshot_reference(geometry)
        snapshot = self._publish_map(self._resources.resource(reference.sha256))
        osm = self._publish_map(self._osm_resources.export_map(geometry))
        return map_from_proto(reference), snapshot, osm

    def write(
        self,
        scene: T4Scene,
        *,
        name: str | int | None = None,
        path: str | Path | None = None,
        sensor_resources: SensorResources | RecordingManifest | None = None,
    ) -> tuple[dict[str, Any], str | None, str | None]:
        """Store a window or continuous range without changing its anchor or sampling grid."""
        if sensor_resources is not None and not isinstance(
            sensor_resources, (SensorResources, RecordingManifest)
        ):
            raise TypeError(
                "sensor_resources must describe resources or reference a recording manifest"
            )
        if path is not None and name is not None:
            raise ValueError("choose either name or path")
        if scene.scene_metadata.scene_id in self._ids:
            raise ValueError("duplicate Scene ID")
        name = str(len(self.samples)) if name is None else str(name)
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Scene name must be one filename component")
        relative = Path(path) if path is not None else Path("scenes") / f"{name}.pb"
        target = self.storage_root / relative
        if path is not None and (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".pb"
            or relative.parts[0] == "maps"
            or not target.resolve().is_relative_to(self.storage_root.resolve())
        ):
            raise ValueError("expected a dataset-relative Scene .pb path outside maps/")
        if target.exists():
            raise FileExistsError(target)
        map_id = None
        if scene.map is not None:
            if not isinstance(scene.map, MapData):
                raise ValueError("dataset export requires loaded map geometry")
            validate_map_associations(scene)
            map_id = self._snapshot_reference(scene.map).sha256
        wire = scene.to_proto(map_resources=self._resources)
        # SDK serialization validates every timestamp. Check the resulting grid
        # against the profile before publishing any resource or Scene file.
        metadata = scene.scene_metadata
        sample: dict[str, Any] = {
            "path": relative.as_posix(),
            "rows": len(scene.timestamps_ns),
            "current_index": int(scene.current_index),
            "scene_id": metadata.scene_id,
            "recording_id": metadata.recording_id,
            "tags": list(metadata.tags),
            "vehicle_id": metadata.vehicle_id,
            "object_annotation_source": metadata.object_annotation_source,
            "anchor_time_ns": int(scene.timestamps_ns[scene.current_index]),
            "start_time_ns": int(scene.timestamps_ns[0]),
            "end_time_ns": int(scene.timestamps_ns[-1]) + 1,
            "map_id": map_id,
        }
        if scene.frame_indices is None:
            sample["first_frame"] = 0
        validate_grid(self._profile["grid"], sample)
        resource = companion = None
        if map_id is not None:
            resource = self.map_paths.get(map_id)
            companion = self.osm_companions.get(map_id)
            if resource is None:
                if scene.map is None:
                    raise ValueError("a Scene with a map ID needs its map")
                _, resource, osm_path = self.write_map(scene.map)
                companion = Path(osm_path).stem
        manifest = sensor_resources if isinstance(sensor_resources, RecordingManifest) else None
        if manifest is not None:
            manifest_path = manifest.path.resolve().relative_to(self.storage_root.resolve())
        digest, written_manifest = write_recording(
            target,
            wire,
            resources=sensor_resources if isinstance(sensor_resources, SensorResources) else None,
            root=self.storage_root,
            map_resource=resource,
        )
        sample["sha256"] = digest
        if written_manifest is not None:
            manifest = written_manifest
            manifest_path = manifest.path.resolve().relative_to(self.storage_root.resolve())
        if manifest is not None:
            sample["scene_manifest"] = manifest_path.as_posix()
            sample["recording_digest"] = manifest.digest
        self.include_written_sample(sample, resource, companion)
        return sample, resource, companion

    def include_written_sample(
        self, sample: dict[str, Any], resource: str | None, companion: str | None
    ) -> None:
        """Add an already-written sample and its map path to the index."""
        validate_grid(self._profile["grid"], sample)
        scene_id, key = sample["scene_id"], sample.get("map_id")
        if scene_id in self._ids:
            raise ValueError(f"duplicate Scene ID: {scene_id}")
        if key is not None:
            if resource is None or companion is None:
                raise ValueError("sample requires both a map snapshot and its OSM companion")
            if self.map_paths.setdefault(key, resource) != resource:
                raise ValueError(f"conflicting map resource for {key}")
            if self.osm_companions.setdefault(key, companion) != companion:
                raise ValueError(f"conflicting OSM companion for {key}")
        self.samples.append(sample)
        self._ids.add(scene_id)

    def finish(self, *, metadata: dict[str, Any] | None = None) -> None:
        """Publish the final dataset catalog and its explicitly declared profile."""
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("dataset metadata must be a JSON object")
            if "profile" in metadata:
                raise ValueError("set profile on SceneDatasetWriter before writing Scenes")
        index = {
            "format": SCENE_INDEX_FORMAT,
            "profile_sha256": profile_digest(self._profile),
            "maps": self.map_paths,
            "samples": self.samples,
        }
        if self.storage_root.resolve() != self.path.resolve():
            index["storage_root"] = os.path.relpath(self.storage_root, self.path)
        previous = self.path / "index.json"
        if (
            previous.exists()
            and read_index(previous).get("profile_sha256") != index["profile_sha256"]
        ):
            raise ValueError("cannot change the profile of a published dataset")
        document = {"profile": self._profile, **(metadata or {})}
        write_bytes_atomic(self.path / "metadata.json", json.dumps(document, indent=2).encode())
        if self.osm_companions:
            index["osm_companions"] = self.osm_companions
        write_bytes_atomic(previous, json.dumps(index, indent=2).encode())


def written_dataset(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, tuple[dict[str, Any], str | None, str | None]]]:
    """The profile of the Scene dataset a `SceneDatasetWriter` published at `path`, and its samples.

    The samples are keyed by Scene ID. Each is `(sample, map resource path, OSM companion)`, the
    last two None without a map, as `include_written_sample` takes them.
    """
    path = Path(path)
    content = read_index(path / "index.json")
    profile = dataset_metadata(path, content)["profile"]
    maps = map_paths(content)
    companions = osm_companions(content, maps)
    samples: dict[str, tuple[dict[str, Any], str | None, str | None]] = {}
    for sample in stored_samples(content, profile=profile):
        map_id = sample.get("map_id")
        samples[sample["scene_id"]] = (
            (sample, None, None)
            if map_id is None
            else (sample, maps.get(map_id), companions.get(map_id))
        )
    return profile, samples


def recording_entry(
    stored: StoredScene, metadata: SceneMetadata, root: str | Path
) -> tuple[dict[str, Any], int | None, str | None]:
    """Register the already-open recording and its sensor manifest without re-encoding it."""
    scene = stored.path.relative_to(root)
    manifest = stored.manifest
    if manifest is None:
        raise ValueError(f"{stored.path}: a registered recording needs its sensor manifest")
    sample = {
        "path": manifest.scene_file.resolve().relative_to(Path(root).resolve()).as_posix(),
        "scene_manifest": manifest.path.resolve().relative_to(Path(root).resolve()).as_posix(),
        "recording_digest": stored.digest,
        "scene_id": scene.as_posix(),
        "recording_id": scene.as_posix(),
        "vehicle_id": metadata.vehicle_id,
        "object_annotation_source": metadata.object_annotation_source,
        "tags": list(metadata.tags),
        "rows": stored.rows,
        "current_index": stored.current_index,
        "sha256": stored.info["scene_sha256"],
        "start_time_ns": int(stored.times_ns[0]),
        "anchor_time_ns": int(stored.times_ns[stored.current_index]),
        "end_time_ns": int(stored.times_ns[-1]) + 1,
        "map_id": stored.map_sha256,
    }
    step = int(stored.times_ns[1] - stored.times_ns[0]) if stored.rows > 1 else None
    resource = stored.info.get("map") or {}
    return (
        sample,
        step,
        (
            os.path.relpath(stored.resolve_path(resource["resource"]), root)
            if sample["map_id"] is not None
            else None
        ),
    )


def write_recording_index(
    path: str | Path,
    root: str | Path,
    entries: Sequence[tuple[dict[str, Any], int | None, str | None]],
) -> Path:
    """Publish one dataset index over existing payloads and external sensor files."""
    path, root = Path(path), Path(root)
    profile: dict[str, Any] = {"mode": "range", "grid": {"interval_ns": entries[0][1]}}
    writer = SceneDatasetWriter(path.parent, profile=profile, storage_root=root)
    for sample, step, resource in entries:
        if step != profile["grid"]["interval_ns"]:
            raise ValueError("recordings with different grids require separate datasets")
        validate_grid(profile["grid"], sample)
        writer.samples.append(sample)
        if sample["map_id"] is not None:
            if resource is None:
                raise ValueError("a recording with a map ID needs its map resource")
            writer.map_paths.setdefault(sample["map_id"], resource)
    writer.finish(metadata={"source": "registered_recordings"})
    return path
