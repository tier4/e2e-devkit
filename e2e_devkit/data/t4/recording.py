"""Scene payload writing, the shared recording resource manifest, and how a scene directory is
spelled as the join key of every store (``root_relative_scene_dir``)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.common.artifact_io import write_bytes_atomic
from e2e_devkit.common.validation import require_int, require_text

RECORDING_MANIFEST = Path("t4scene/manifest.json")


@dataclass(frozen=True)
class SensorResources:
    """External resources of one recording, addressed by its original frame numbers."""

    recording_id: str
    lidar_pack: str | None
    frames: int
    camera_names: tuple[str, ...] = ()
    frame_offset: int = 0
    annotation_source: str | None = None
    format_version: int | None = None

    def __post_init__(self) -> None:
        require_text(self.recording_id, "recording_id")
        name = Path(self.recording_id)
        if name.is_absolute() or ".." in name.parts or name == Path():
            raise ValueError("recording_id must be a dataset-relative directory")
        require_int(self.frames, "frames", minimum=0)
        require_int(self.frame_offset, "frame_offset")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("camera_names must be unique")


def recording_directory(manifest_path: str | Path) -> Path:
    """Locate a recording directory from its resource manifest without reading payloads."""
    return Path(manifest_path).parent.parent


@dataclass(frozen=True)
class RecordingManifest:
    """One parsed recording manifest and the roots its resource paths address."""

    path: Path
    info: Mapping
    payload: bytes
    root: Path

    @property
    def scene_dir(self) -> Path:
        return recording_directory(self.path)

    @property
    def scene_file(self) -> Path:
        return self.path.parent / self.info["scene"]

    def resolve(self, path: str) -> Path:
        return self.root / path

    @property
    def camera_names(self) -> list[str]:
        return [str(name) for name in (self.info.get("cameras") or {}).get("names") or []]

    @property
    def digest(self) -> str:
        if not self.info["scene_sha256"]:
            raise ValueError(f"{self.path}: states no scene_sha256")
        if not self.scene_file.is_file():
            raise FileNotFoundError(f"{self.scene_file}: the indexed Scene is gone")
        digest = hashlib.sha256(self.payload)
        pack = (self.info.get("lidar") or {}).get("pack")
        if pack:
            resource = self.resolve(pack)
            size = resource.stat().st_size if resource.is_file() else -1
            digest.update(f"{pack}:{size}".encode())
        return digest.hexdigest()


def read_recording(path: str | Path, *, root: Path | None = None) -> RecordingManifest:
    """Read a manifest or a recording directory once, retaining its exact identity bytes."""
    path = Path(path)
    if path.is_dir():
        path = path / RECORDING_MANIFEST
    payload = path.read_bytes()
    info = json.loads(payload)
    if not isinstance(info, dict):
        raise ValueError(f"{path}: expected a recording manifest")
    if root is None:
        parts = Path(require_text(info.get("scene_id"), "scene_id")).parts
        scene_dir = recording_directory(path)
        root = scene_dir.parents[len(parts) - 1]
    return RecordingManifest(path, info, payload, Path(root))


def write_recording(
    target: str | Path,
    wire: pb.T4Scene,
    *,
    resources: SensorResources | None = None,
    root: str | Path | None = None,
    map_resource: str | None = None,
) -> tuple[str, RecordingManifest | None]:
    """Write one Scene payload and, when supplied, its sole external-resource manifest."""
    target = Path(target)
    manifest_path = None
    if resources is not None:
        if root is None:
            raise ValueError("a recording with sensor resources needs its storage root")
        root = Path(root)
        manifest_path = root / resources.recording_id / RECORDING_MANIFEST
        if manifest_path.exists():
            raise FileExistsError(manifest_path)
        if resources.lidar_pack is not None and not (root / resources.lidar_pack).is_file():
            raise FileNotFoundError(
                f"{resources.lidar_pack}: write the LiDAR pack before the Scene"
            )
    payload = wire.SerializeToString(deterministic=True)
    digest = hashlib.sha256(payload).hexdigest()
    write_bytes_atomic(target, payload, overwrite=False)
    if resources is None:
        return digest, None
    if root is None or manifest_path is None:
        raise ValueError("a recording with sensor resources needs its storage root")
    info: dict[str, Any] = {
        "format": "t4e2e.t4scene.v1",
        "scene": os.path.relpath(target, manifest_path.parent),
        "scene_sha256": digest,
        "scene_id": resources.recording_id,
        "annotation_source": resources.annotation_source,
        "lidar": {
            "pack": resources.lidar_pack,
            "frame_offset": int(resources.frame_offset),
            "frames": int(resources.frames),
        },
        "map": {
            "resource": map_resource,
            "sha256": wire.map.sha256 if wire.HasField("map") else None,
        },
        "cameras": {"names": list(resources.camera_names)},
    }
    if resources.format_version is not None:
        info["format_version"] = int(resources.format_version)
    try:
        write_bytes_atomic(manifest_path, json.dumps(info).encode(), overwrite=False)
    except BaseException:
        target.unlink()
        raise
    return digest, read_recording(manifest_path, root=Path(root))


def root_relative_scene_dir(scene_dir: "str | Path", root: "str | Path") -> str:
    """Spell a scene directory the way every store keys on it.

    ``scene_dir`` is the join key across both databases, so every store computes it with this
    function. A path under ``root`` is made relative to it; an absolute one is retried with both
    sides resolved, so ``root`` may be a symlink or contain ``..``. Any other relative path is
    returned as POSIX.

    :param scene_dir: the scene directory, absolute or already root-relative.
    :param root: the dataset root.
    :return: the root-relative POSIX path.
    :raises ValueError: if an absolute ``scene_dir`` is not under ``root``. It does not fall back
        to an absolute path: such a key would match no row.
    """
    scene_path, root_path = Path(scene_dir), Path(root)
    try:
        return scene_path.relative_to(root_path).as_posix()
    except ValueError:
        pass
    if scene_path.is_absolute():
        return scene_path.resolve().relative_to(root_path.resolve()).as_posix()
    return scene_path.as_posix()
