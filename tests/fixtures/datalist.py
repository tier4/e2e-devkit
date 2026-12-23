"""Dataset-backed anchor lists for selection and stored-recording tests."""

from __future__ import annotations

from contextlib import closing
from itertools import count
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from e2e_devkit.data.t4.datalists import AnchorDataList
from e2e_devkit.data.t4.references import Row
from e2e_devkit.data.t4.stored import StoredScene, has_scene
from e2e_devkit.data.t4.writer import SceneDatasetWriter, recording_entry, write_recording_index

_INDEXES = count()


def identified(
    root: Path,
    rows: Sequence[Row],
    manifest: Optional[Mapping[str, Any]] = None,
    path: Optional[Path] = None,
) -> AnchorDataList:
    """Register recording fixtures or missing-payload entries in a real Dataset index."""
    root = Path(root)
    index = root / ".datasets" / str(next(_INDEXES)) / "index.json"
    entries = []
    for name in dict.fromkeys(scene for scene, _ in rows):
        directory = root / name
        if has_scene(directory) and (directory / "t4scene/scene.pb").is_file():
            with closing(StoredScene(directory, name, validate=False)) as stored:
                metadata = stored.read(0, stored.rows, 0, fields=()).scene_metadata
                entries.append(recording_entry(stored, metadata, root))
        else:
            count_rows = max(1, int(max([0, *(row for scene, row in rows if scene == name)])) + 1)
            step = 100_000_000
            entries.append(
                (
                    {
                        "path": f"{name}/t4scene/scene.pb",
                        "scene_id": name,
                        "recording_id": name,
                        "vehicle_id": None,
                        "object_annotation_source": None,
                        "tags": [],
                        "rows": count_rows,
                        "current_index": 0,
                        "sha256": "0" * 64,
                        "start_time_ns": 0,
                        "anchor_time_ns": 0,
                        "end_time_ns": (count_rows - 1) * step + 1,
                        "map_id": None,
                    },
                    step,
                    None,
                )
            )
    if entries:
        write_recording_index(index, root, entries)
    else:
        writer = SceneDatasetWriter(
            index.parent,
            profile={"mode": "range", "grid": {"interval_ns": 100_000_000}},
            storage_root=root,
        )
        writer.finish()
    listing = AnchorDataList.from_dataset(index, rows, manifest=manifest)
    listing.path = path
    return listing
