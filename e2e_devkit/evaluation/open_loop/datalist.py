"""An ordered open-loop selection of stored windows and anchors in continuous ranges."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from t4scene import SceneMetadata, T4Scene
from t4scene.protobuf import t4_scene_pb2 as pb

from e2e_devkit.common.artifact_io import file_sha256, fingerprint, write_json_atomic
from e2e_devkit.common.errors import DevkitError, refusing
from e2e_devkit.common.validation import require_int, require_mapping, require_text
from e2e_devkit.data.t4.datalists import T4DataList
from e2e_devkit.data.t4.references import AnchorRef, WindowRef
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    SCORING_WINDOW_FUTURE_FRAMES,
    SCORING_WINDOW_HISTORY_FRAMES,
)
from e2e_devkit.maps.native import MAP_CACHE_SIZE

FORMAT = "t4_open_loop.v1"


@dataclass(frozen=True)
class OpenLoopCase:
    """A report ID and either a stored window or a zero-based row in a range."""

    id: str
    dataset: str
    ref: WindowRef | AnchorRef


def write_data_list(
    path: str | Path,
    datasets: Mapping[str, str | Path],
    cases: Iterable[OpenLoopCase],
    *,
    history: int = SCORING_WINDOW_HISTORY_FRAMES,
    future: int = SCORING_WINDOW_FUTURE_FRAMES,
) -> Path:
    """Validate all references before publishing a portable list. Never copy Scene files."""
    path = Path(path).resolve()
    indexes = {}
    for name, index in datasets.items():
        index = Path(index).resolve()
        if index == path:
            raise ValueError("a data list cannot overwrite its dataset index")
        indexes[name] = {"path": os.path.relpath(index, path.parent), "sha256": file_sha256(index)}
    rows = []
    for case in cases:
        if not isinstance(case.ref, (WindowRef, AnchorRef)):
            raise ValueError("expected a WindowRef or AnchorRef")
        row: dict[str, object] = {
            "id": case.id,
            "dataset": case.dataset,
            "scene_id": case.ref.scene_id,
        }
        if isinstance(case.ref, AnchorRef):
            row["anchor_row"] = case.ref.row
        rows.append(row)
    spec: dict[str, object] = {"format": FORMAT, "datasets": indexes, "cases": rows}
    if any("anchor_row" in row for row in rows):
        spec.update(history=history, future=future)
    selection = OpenLoopDataList(spec, root=path.parent)
    try:
        return selection.write(path)
    finally:
        selection.close()


class OpenLoopDataList(T4DataList[OpenLoopCase]):
    """Resolve a list once and expose its ordered cases to the open-loop pipeline."""

    def __init__(
        self,
        path: str | Path | dict[str, Any],
        *,
        validate: bool = True,
        map_cache_size: int = MAP_CACHE_SIZE,
        root: Path | None = None,
    ) -> None:
        if root is None:
            path = Path(cast("str | Path", path)).resolve()
            root = path.parent
            with refusing(path):
                spec = require_mapping(json.loads(path.read_text()), "open-loop data list")
                if spec.get("format") != FORMAT:
                    raise ValueError(f"expected {FORMAT} data list")
        else:
            spec = cast("dict[str, Any]", path)
        cases = spec.get("cases")
        if not isinstance(cases, list) or not cases:
            raise DevkitError("expected nonempty open-loop cases")
        history = require_int(
            spec.get("history", SCORING_WINDOW_HISTORY_FRAMES), "history", minimum=1
        )
        future = require_int(spec.get("future", SCORING_WINDOW_FUTURE_FRAMES), "future", minimum=0)
        self._spec = spec
        self.sources: dict[str, SceneSource] = {}
        self._rows: list[tuple[SceneSource, int, OpenLoopCase]] = []
        self._ids: dict[str, int] = {}
        seen = set()
        try:
            for name, entry in require_mapping(spec.get("datasets"), "datasets").items():
                require_text(name, "dataset name")
                entry = require_mapping(entry, "dataset")
                index_path = (root / require_text(entry.get("path"), "dataset path")).resolve()
                if file_sha256(index_path) != entry.get("sha256"):
                    raise ValueError(f"{name}: dataset index changed")
                self.sources[name] = SceneSource(
                    index_path,
                    validate=validate,
                    map_cache_size=map_cache_size,
                    history=history,
                    future=future,
                )
            for item in cases:
                row = require_mapping(item, "case")
                if set(row) - {"anchor_row"} != {"id", "dataset", "scene_id"}:
                    raise ValueError("expected id, dataset, scene_id and optional anchor_row")
                case_id = require_text(row["id"], "case id")
                key = require_text(row["dataset"], "dataset")
                if key not in self.sources:
                    raise ValueError(f"{case_id}: unknown dataset {key}")
                source = self.sources[key]
                scene_id = require_text(row["scene_id"], "scene_id")
                anchor = (
                    require_int(row["anchor_row"], "anchor_row", minimum=0)
                    if "anchor_row" in row
                    else None
                )
                ref = WindowRef(scene_id) if anchor is None else AnchorRef(scene_id, anchor)
                case = OpenLoopCase(case_id, key, ref)
                index = source.window_index(case.ref)
                identity = (source.path, index, anchor)
                if case_id in self._ids or identity in seen:
                    raise ValueError(f"{case_id}: duplicate case or decision")
                seen.add(identity)
                self._ids[case_id] = len(self._rows)
                self._rows.append((source, index, case))
            self.rows = tuple(case for _, _, case in self._rows)
        except Exception:
            self.close()
            raise

    @classmethod
    def load(cls, path: str | Path) -> OpenLoopDataList:
        return cls(path)

    def write(self, path: str | Path) -> Path:
        path = Path(path).resolve()
        datasets = {}
        for name, source in self.sources.items():
            if source.path is None or source.path == path:
                raise ValueError("a data list cannot overwrite its dataset index")
            datasets[name] = {
                **self._spec["datasets"][name],
                "path": os.path.relpath(source.path, path.parent),
            }
        return write_json_atomic(path, {**self._spec, "datasets": datasets})

    def sample_metadata(self, index: int) -> SceneMetadata:
        """Return report identity and stored tags even when the payload is unavailable."""
        source, row, case = self._rows[index]
        meta = source.sample_metadata(row)
        return meta if case.id == meta.scene_id else replace(meta, scene_id=case.id)

    def sample_recording_id(self, index: int) -> str | None:
        """Keep decisions from the same recording together on one rank."""
        source, row, _ = self._rows[index]
        return source.sample_recording_id(row)

    def sample_map_key(self, index: int) -> str | None:
        """Resolve the map for scheduling without decoding a Scene."""
        source, row, _ = self._rows[index]
        return source.sample_map_key(row)

    @property
    def map_prefetch_limit(self) -> int:
        return min(source.map_prefetch_limit for source in self.sources.values())

    def osm_resource(self, scene_id: str) -> pb.MapResource | None:
        """Resolve the original map companion for a report case."""
        source, _, case = self._rows[self._ids[scene_id]]
        return source.osm_resource(case.ref.scene_id)

    def get_scene(self, index: int, *, fields: Iterable[str] | None = None) -> T4Scene:
        """Read or slice the selected window, preserving the report ID."""
        source, row, case = self._rows[index]
        scene = source.read(case.ref, fields=fields)
        if scene.scene_metadata.scene_id != case.id:
            scene = replace(scene, scene_metadata=self.sample_metadata(index))
        return scene

    def snapshot(self) -> str:
        """The content of this list: the list as loaded and each dataset's snapshot.

        A dataset's snapshot is its index bytes and one stat per Scene file a case selects. It
        catches a stored window replaced under an unchanged list and index, as ``validate=False``
        lets it.
        """
        return fingerprint(
            {
                "list": self._spec,
                "datasets": {
                    name: source.snapshot(
                        sorted({row for src, row, _ in self._rows if src is source})
                    )
                    for name, source in self.sources.items()
                },
            }
        )

    def close(self) -> None:
        """Release each dataset's map and recording caches."""
        for source in self.sources.values():
            source.close()
