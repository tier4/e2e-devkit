"""Parse the index shared by stored Scene readers and sharded dataset writers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from t4scene import SceneMetadata
from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.common.artifact_io import fingerprint
from e2e_devkit.common.validation import require_int
from e2e_devkit.data.t4.constants import SCENE_INDEX_FORMAT
from e2e_devkit.data.window_id import parse_window_id
from e2e_devkit.maps.resources import read_map_resource

if TYPE_CHECKING:
    from t4scene.protobuf import MapResourceStore

    from .stored import StoredScene

_SHA = re.compile(r"[0-9a-f]{64}")


def sample_metadata(row: Mapping[str, Any]) -> SceneMetadata:
    """The public Scene metadata recorded in one stored Scene index row."""
    return SceneMetadata(
        row["scene_id"],
        row.get("recording_id"),
        row["tags"],
        vehicle_id=row["vehicle_id"],
        object_annotation_source=row["object_annotation_source"],
    )


def map_paths(content: dict[str, Any]) -> dict[str, str]:
    """The map resource file of each SHA-256 map ID an index lists."""
    # An index of anchors alone may list no maps: a recording's header names its map.
    maps = content.get("maps", {} if "runs" in content or not content else None)
    if not isinstance(maps, dict) or any(
        not isinstance(key, str)
        or _SHA.fullmatch(key) is None
        or not isinstance(path, str)
        or not path
        for key, path in maps.items()
    ):
        raise ValueError("Scene index requires map paths keyed by SHA-256 map IDs")
    return maps


def osm_companions(content: dict[str, Any], maps: Mapping[str, str]) -> dict[str, str]:
    """The optional OSM resource IDs keyed by their indexed snapshot map IDs."""
    companions = content.get("osm_companions", {})
    if not isinstance(companions, dict) or any(
        key not in maps
        or not isinstance(resource, str)
        or _SHA.fullmatch(resource) is None
        or key == resource
        for key, resource in companions.items()
    ):
        raise ValueError("osm_companions requires an OSM resource ID for each listed snapshot ID")
    return companions


def read_index(path: Path) -> dict[str, Any]:
    """Read a Scene index using the canonical index format."""
    return index_from_spec(path, json.loads(path.read_bytes()))


def index_from_spec(path: Path, content: Any) -> dict[str, Any]:
    """Validate a dataset marker on an already-parsed document."""
    if not isinstance(content, dict) or content.get("format") != SCENE_INDEX_FORMAT:
        raise ValueError(
            f"{path}: unsupported Scene dataset format; re-export with the current writer"
        )
    return content


def storage_root(index: Path, content: dict) -> Path:
    """Resolve payload storage independently of the index and its metadata files."""
    value = content.get("storage_root", ".")
    if not isinstance(value, str) or not value:
        raise ValueError("storage_root must be a path")
    return (index.parent / value).resolve()


def profile_digest(profile: object) -> str:
    """Bind a portable index to its generation settings, independent of JSON layout."""
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def validate_profile(profile: object) -> None:
    """Check only the SDK settings needed to interpret the stored grid."""
    if not isinstance(profile, dict) or profile.get("mode") not in ("window", "range"):
        raise ValueError("profile.mode must be window or range")
    grid = profile.get("grid")
    if not isinstance(grid, dict) or "interval_ns" not in grid:
        raise ValueError("profile.grid requires interval_ns")
    if grid["interval_ns"] is not None or profile["mode"] == "range":
        require_int(grid["interval_ns"], "interval_ns", minimum=1)
    for key in ("history_steps", "future_steps"):
        if key in grid:
            if profile["mode"] != "window":
                raise ValueError(f"{key} only applies to window profiles")
            require_int(grid[key], key, minimum=0)


def dataset_metadata(root: Path, content: dict[str, Any]) -> dict[str, Any]:
    """Read the dataset profile once. Selection files have no profile of their own."""
    if "samples" not in content:
        return {}
    path = root / "metadata.json"
    if not path.is_file():
        raise ValueError(f"{root}: a v6 Scene dataset requires metadata.json")
    metadata = json.loads(path.read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError("dataset metadata must be a JSON object")
    profile = metadata.get("profile")
    validate_profile(profile)
    if profile_digest(profile) != content.get("profile_sha256"):
        raise ValueError("dataset profile differs from the indexed profile")
    return metadata


def validate_grid(grid: Mapping[str, Any], sample: Mapping[str, Any]) -> None:
    """Check timestamps against the dataset cadence and any fixed window extents."""
    rows, current = sample["rows"], sample["current_index"]
    start, anchor, end = sample["start_time_ns"], sample["anchor_time_ns"], sample["end_time_ns"]
    step = grid["interval_ns"]
    if rows > 1 and step is None:
        raise ValueError("multiple Scene rows require interval_ns")
    if step is not None and (
        anchor != start + current * step or end != start + (rows - 1) * step + 1
    ):
        raise ValueError("Scene timing differs from profile.grid.interval_ns")
    if (
        grid.get("history_steps", current) != current
        or grid.get("future_steps", rows - current - 1) != rows - current - 1
    ):
        raise ValueError("Scene window differs from profile history_steps or future_steps")


def stored_samples(
    content: dict[str, Any], *, profile: Mapping[str, Any] | None = None, anchors: bool = False
) -> list[dict[str, Any]]:
    """Get the stored Scene rows with a file path, Scene ID and optional map ID."""
    samples = content.get("samples", [] if anchors else None)
    if not isinstance(samples, list):
        raise ValueError("Scene index requires a samples list")
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("path"), str)
        or not row["path"]
        or not isinstance(row.get("scene_id"), str)
        or not row["scene_id"]
        for row in samples
    ):
        raise ValueError("each indexed sample requires a Scene file path and Scene ID")
    if any(
        map_id is not None and (not isinstance(map_id, str) or _SHA.fullmatch(map_id) is None)
        for map_id in (row.get("map_id") for row in samples)
    ):
        raise ValueError("indexed sample map IDs must be SHA-256 resource IDs")
    for row in samples:
        if "kind" in row:
            raise ValueError("Scene mode belongs to metadata.profile, not sample kind")
        if not isinstance(row.get("sha256"), str) or not _SHA.fullmatch(row["sha256"]):
            raise ValueError("indexed Scene requires a sha256 digest")
        require_int(row.get("rows"), "rows", minimum=1)
        if require_int(row.get("current_index"), "current_index", minimum=0) >= row["rows"]:
            raise ValueError("current_index outside stored Scene")
        if "scene_manifest" in row:
            manifest = row["scene_manifest"]
            if (
                not isinstance(manifest, str)
                or Path(manifest).is_absolute()
                or ".." in Path(manifest).parts
            ):
                raise ValueError("scene_manifest must be dataset-relative")
            if not isinstance(row.get("recording_digest"), str) or not _SHA.fullmatch(
                row["recording_digest"]
            ):
                raise ValueError("Scene manifests require a recording_digest")
        if "first_frame" in row:
            require_int(row["first_frame"], "first_frame", minimum=0)
        if Path(row["path"]).is_absolute() or ".." in Path(row["path"]).parts:
            raise ValueError("Scene path must be dataset-relative")
        start = require_int(row.get("start_time_ns"), "start_time_ns")
        anchor = require_int(row.get("anchor_time_ns"), "anchor_time_ns")
        end = require_int(row.get("end_time_ns"), "end_time_ns")
        if not start <= anchor < end:
            raise ValueError("stored Scene requires start_time_ns <= anchor_time_ns < end_time_ns")
        if profile is None:
            raise ValueError("stored Scenes require the dataset profile")
        validate_grid(profile["grid"], row)
    return samples


def read_osm_companion(root: Path, companion: str) -> pb.MapResource:
    """The Lanelet2 OSM resource ``companion`` of the dataset stored under ``root``."""
    path = root / "maps" / f"{companion}.pb"
    resource = read_map_resource(path, companion)
    if resource.encoding != pb.MapResource.LANELET2_OSM:
        raise ValueError(f"{path}: companion map resource must be OSM")
    return resource


class RangeIndex:
    """Resolve IDs once per selection without loading Scene payloads."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        payload = self.raw = self.path.read_bytes()
        self.digest = hashlib.sha256(payload).hexdigest()
        content = index_from_spec(self.path, json.loads(payload))
        self.root = storage_root(self.path, content)
        self.metadata = dataset_metadata(self.path.parent, content)
        if (
            content["format"] != SCENE_INDEX_FORMAT
            or self.metadata.get("profile", {}).get("mode") != "range"
        ):
            raise ValueError("expected an indexed range dataset")
        self.interval_ns = self.metadata["profile"]["grid"]["interval_ns"]
        self.maps = map_paths(content)
        self.osm_companions = osm_companions(content, self.maps)
        samples = stored_samples(content, profile=self.metadata["profile"])
        self.by_id = {row["scene_id"]: row for row in samples}
        if len(self.by_id) != len(samples):
            raise ValueError("duplicate Scene IDs")

    def __getitem__(self, scene: str) -> dict:
        row = self.by_id.get(scene)
        if row is None:
            raise ValueError(f"{scene}: expected an indexed range")
        if row.get("map_id") is not None and row["map_id"] not in self.maps:
            raise ValueError(f"{scene}: unregistered map")
        return row

    def osm_resource(self, scene_id: str) -> pb.MapResource | None:
        """The stored Lanelet2 OSM of the map of `scene_id`, a range or a window of one
        (`window_id`); None if the index lists none, or not the Scene."""
        scene = scene_id
        if scene not in self.by_id:
            try:
                scene = parse_window_id(scene_id)[0]
            except ValueError:
                return None
            if scene not in self.by_id:
                return None
        map_id = self[scene].get("map_id")
        companion = None if map_id is None else self.osm_companions.get(map_id)
        return None if companion is None else read_osm_companion(self.root, companion)

    def open_scene(
        self, scene: str, maps: MapResourceStore | None = None, *, validate: bool = True
    ) -> StoredScene:
        from .stored import StoredScene

        sample = self[scene]
        return StoredScene(
            self.root / sample["path"],
            scene,
            maps,
            validate=validate,
            map_files=(self.root, self.maps),
            sample=sample,
        )

    def rows_for_interval(self, scene: str, start_ns: int, end_ns: int) -> tuple[int, int]:
        """Locate the first grid row at or after each bound without decoding a range."""
        sample = self[scene]
        first = sample["start_time_ns"]
        last = sample["end_time_ns"] - 1
        step = self.interval_ns
        start_ns = require_int(start_ns, "start_ns")
        end_ns = require_int(end_ns, "end_ns")
        if not first <= start_ns < end_ns <= last + step:
            raise ValueError(f"{scene}: interval outside the stored range")
        return (start_ns - first + step - 1) // step, (end_ns - first + step - 1) // step


def dataset_snapshot(raw: bytes, root: Path, paths: Iterable[str]) -> str:
    """The identity of a Scene dataset: its index bytes and the size of its payloads.

    ``raw`` is the index file's content. ``root`` is the root the Source resolved when it opened.
    ``paths`` are the dataset-relative payloads the caller selects (de-duplicated and sorted here).
    For each, the file's size now is included, None for one that cannot be stat-ed. It costs one
    stat per path. File times are left out, so a copy of a dataset has the same identity. A Scene
    file rewritten at the same size under an unchanged index is not seen here: the index holds its
    SHA-256, which reading checks (stored windows read with ``validate=False`` are not checked).

    A data list's index holds the content digests of its recordings, so its bytes identify them.
    """
    files: list[list[Any]] = []
    for relative in sorted(set(paths)):
        try:
            stat = (root / relative).stat()
        except OSError:
            # Recorded as missing: the case that reads the file fails on its own.
            files.append([relative, None])
        else:
            files.append([relative, stat.st_size])
    return fingerprint({"index": hashlib.sha256(raw).hexdigest(), "files": files})
