"""Generate indexed T4Scenes from selected ROS recordings using SDK presets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import yaml
from t4scene.data.ego import EgoShape
from t4scene.data.map import MapData

from e2e_devkit.common.artifact_io import read_config
from e2e_devkit.common.parallel import parallel_map
from e2e_devkit.common.validation import require_int, require_text
from e2e_devkit.data.t4.source import validate_scene_dataset
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.maps.frames import attach_projected_map


@dataclass(frozen=True)
class Recording:
    """One resolved bag and the map and vehicle used for its export."""

    recording_id: str
    bag: Path
    osm: Path
    projection: Path
    vehicle_id: str
    shape: EgoShape


@dataclass(frozen=True)
class Decision:
    """A selected decision time before matching it to the recorded odometry."""

    scene_id: str
    timestamp_ns: int
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Range:
    """A half-open interval on the measurement clock, or the entire drive."""

    scene_id: str
    start_ns: int | None = None
    end_ns: int | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.start_ns is None and self.end_ns is None:
            return
        if require_int(self.start_ns, "start_ns") >= require_int(self.end_ns, "end_ns"):
            raise ValueError("a range needs start_ns < end_ns")


def export_windows(
    recordings: Iterable[tuple[Recording, Sequence[Decision]]],
    output: Path,
    *,
    profile: Path | None = None,
    workers: int = 1,
    box_expansion: Mapping | None = None,
) -> Path:
    """Export the decision snapshots requested for each recording."""
    return _export(recordings, output, "window", profile, box_expansion, workers)


def export_ranges(
    recordings: Iterable[tuple[Recording, Sequence[Range]]],
    output: Path,
    *,
    profile: Path | None = None,
    workers: int = 1,
    box_expansion: Mapping | None = None,
) -> Path:
    """Export bounded or complete recordings without applying evaluation policy."""
    return _export(recordings, output, "range", profile, box_expansion, workers)


def _export(
    recordings: Iterable[tuple[Recording, Sequence[Decision | Range]]],
    output: Path,
    kind: str,
    profile: Path | None,
    box_expansion: Mapping | None,
    workers: int,
) -> Path:
    """Open each bag once and publish the index only after every selection succeeds."""

    if profile is None:
        from ament_index_python.packages import get_package_share_directory

        presets = Path(get_package_share_directory("t4scene_generation")) / "configs"
        profile = presets / f"{kind}.yaml"
    profile_text = Path(profile).read_text()
    config = read_config(profile)
    visibility = "decision_snapshot" if kind == "window" else "all_observations"
    if (
        config["mode"] != kind
        or config["frames"]["scene"] != "map"
        or config["observations"]["visibility"] != visibility
    ):
        raise ValueError(
            f"expected a {kind} profile in map coordinates with {visibility} visibility"
        )
    require_int(config["grid"]["interval_ns"], "interval_ns", minimum=1)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(output)
    workers = require_int(workers, "workers", minimum=1)
    groups: list[list] = [[] for _ in range(workers)]
    sizes = [0] * workers
    count = 0
    for recording, requests in recordings:
        if not requests:
            continue
        rank = min(range(workers), key=sizes.__getitem__)
        groups[rank].append((count, recording, requests))
        sizes[rank] += len(requests)
        count += len(requests)
    if not count:
        raise ValueError("no Scenes selected")
    output.parent.mkdir(parents=True, exist_ok=True)
    expansion = dict(box_expansion or {})
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        # Every worker reads exactly the configuration published with this dataset.
        profile = Path(temporary) / "profile.yaml"
        profile.write_text(profile_text)
        write = partial(
            _write_group,
            output=stage,
            config=config,
            profile=profile,
            box_expansion=expansion,
        )
        active = [group for group in groups if group]
        shards = parallel_map(write, active, len(active))
        writer = SceneDatasetWriter(stage, profile=config)
        for _, sample in sorted(item for shard in shards for item in shard):
            writer.include_written_sample(*sample)
        writer.finish(metadata={"box_expansion": expansion})
        validate_scene_dataset(stage)
        stage.rename(output)
    return output / "index.json"


def _write_group(
    group: list[tuple[int, Recording, Sequence[Decision | Range]]],
    *,
    output: Path,
    config: dict[str, Any],
    profile: Path,
    box_expansion: Mapping,
) -> list[tuple[int, tuple[dict[str, Any], str | None, str | None]]]:
    """Keep one bag open at a time and return only small index rows to the parent."""
    from t4scene.autoware import load_autoware_map
    from t4scene_generation import SceneBuilder

    written = []
    writer = SceneDatasetWriter(output, profile=config)
    kind = config["mode"]
    interval = config["grid"]["interval_ns"]

    @lru_cache(maxsize=4)
    def load_map(osm: Path, projection: Path) -> MapData:
        return load_autoware_map(str(osm), yaml.safe_load(Path(projection).read_text()))

    for first, recording, requests in group:
        require_text(recording.recording_id, "recording_id")
        require_text(recording.vehicle_id, "vehicle_id")
        geometry = load_map(recording.osm, recording.projection)
        builder = SceneBuilder.open_bag(recording.bag, profile, box_expansion=box_expansion)
        odometry = builder.observation_timestamps_ns("odometry") if kind == "window" else None
        for position, item in enumerate(requests, first):
            require_text(item.scene_id, "scene_id")
            if odometry is not None and isinstance(item, Decision):
                stamp = require_int(item.timestamp_ns, "timestamp_ns")
                pos = int(odometry.searchsorted(stamp))
                # On a tie keep the earlier observation.
                near = odometry[max(0, pos - 1) : pos + 1]
                anchor = min(map(int, near), key=lambda t: abs(t - stamp), default=None)
                if anchor is None or abs(anchor - stamp) > interval:
                    raise ValueError(f"{item.scene_id}: no odometry within one interval of {stamp}")
                scene = builder.build_recorded_window(anchor, item.scene_id)
            elif kind == "range" and isinstance(item, Range):
                scene = builder.build_range(
                    item.scene_id, start_ns=item.start_ns, end_ns=item.end_ns
                )
            else:
                raise ValueError(f"unexpected {kind} selection {item!r}")
            if scene.ego is None or not scene.ego.available[scene.current_index]:
                raise ValueError(f"{item.scene_id}: ego unavailable at the selected anchor")
            # The validated profile and loaded geometry share the projected ROS map frame.
            scene = replace(
                scene,
                global_origin_3d=np.eye(4),
                scene_metadata=replace(
                    scene.scene_metadata,
                    recording_id=recording.recording_id,
                    vehicle_id=recording.vehicle_id,
                    tags=item.tags,
                ),
                ego=replace(scene.ego, shape=recording.shape),
            )
            sample = writer.write(attach_projected_map(scene, geometry), name=f"{position:06d}")
            written.append((position, sample))
        del builder
    return written
