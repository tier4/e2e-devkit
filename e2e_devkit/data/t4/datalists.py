"""T4 data lists: an ordered selection of references bound to one indexed dataset.

``AnchorDataList`` holds decision rows (``references.AnchorRef``, run-encoded on disk, see
``runs``); ``RangeDataList`` holds spans (``references.RangeRef``). ``load_data_list`` reads
either. A list's manifest records how it was narrowed (``runtime_filter`` slots); a list built
from a dataset also carries its scenes' content identities in memory (``scene_identity``,
checked by ``verify_scene_identity``), which ``write`` leaves out: a written list binds the
dataset index instead. The list contract is independent of evaluation policy.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    TypeVar,
)

import numpy as np

from e2e_devkit.common.artifact_io import (
    file_sha256,
    fingerprint,
    write_json_atomic,
    write_text_atomic,
)
from e2e_devkit.common.parallel import parallel_map
from e2e_devkit.common.provenance import build_provenance
from e2e_devkit.common.validation import (
    require_int,
    require_mapping,
    require_path_text,
    require_string_tuple,
    require_text,
)
from e2e_devkit.data.t4.constants import (
    ANCHOR_LIST_FORMAT,
    RANGE_LIST_FORMAT,
)
from e2e_devkit.data.t4.temporal import TemporalSpec

from .index import RangeIndex, dataset_snapshot
from .recording import recording_directory
from .references import RangeRef, Row
from .runs import RowView, duplicate_row_samples, encode_runs, expand_runs, is_encoding

if TYPE_CHECKING:
    from t4scene.protobuf import MapResourceStore

    from .stored import StoredScene

Item = TypeVar("Item")


class T4DataList(ABC, Generic[Item]):
    """An ordered selection. Indexing returns a reference, never a decoded Scene."""

    rows: Sequence[Item]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Item:
        return self.rows[index]

    def __iter__(self) -> Iterator[Item]:
        return iter(self.rows)

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> T4DataList[Item]:
        """Read a selection and resolve its relative paths."""

    @abstractmethod
    def write(self, path: str | Path) -> Path:
        """Write only the selection, leaving the referenced data in place."""


class RangeDataList(T4DataList[RangeRef]):
    """Intervals in one indexed dataset, stored with a shared or per-item length."""

    def __init__(
        self, index: Path | RangeIndex, rows: Iterable[RangeRef], *, path: Path | None = None
    ) -> None:
        self.range_index = index if isinstance(index, RangeIndex) else RangeIndex(Path(index))
        self.index = self.range_index.path
        self.path = path
        self.root = self.range_index.root
        self.digest = self.range_index.digest
        self.rows = tuple(rows)
        # A span is one episode whatever its perception mode, so the mode does not make it distinct.
        spans = {(ref.scene_id, ref.start_row, ref.num_rows) for ref in self.rows}
        if not self.rows or len(spans) != len(self.rows):
            raise ValueError("expected nonempty, distinct ranges")
        for ref in self.rows:
            sample = self.range_index[ref.scene_id]
            if ref.stop > sample["rows"]:
                raise ValueError(f"{ref.scene_id}: range exceeds the stored Scene")

    @property
    def scene_dirs(self) -> list[str]:
        return list(dict.fromkeys(ref.scene_id for ref in self))

    def map_key(self, scene: str) -> str | None:
        return self.range_index[scene].get("map_id")

    def open_scene(
        self, scene: str, maps: MapResourceStore | None = None, *, validate: bool = True
    ) -> StoredScene:
        return self.range_index.open_scene(scene, maps, validate=validate)

    def filtered(self, *, scene_dirs: Sequence[str]) -> RangeDataList:
        """Select recordings without changing their intervals, order or dataset binding."""
        wanted = set(require_string_tuple(scene_dirs, "scene_dirs"))
        return RangeDataList(
            self.range_index,
            (ref for ref in self.rows if ref.scene_id in wanted),
            path=self.path,
        )

    @classmethod
    def load(cls, path: str | Path) -> RangeDataList:
        path = Path(path).resolve()
        return cls.from_spec(_read_data_list_spec(path), path)

    @classmethod
    def from_spec(cls, spec: Mapping, path: Path) -> RangeDataList:
        if spec.get("format") != RANGE_LIST_FORMAT or not isinstance(spec.get("spans"), list):
            raise ValueError("expected a t4_range_list.v1 list")
        index = path.parent / require_path_text(spec.get("dataset_index"), "dataset_index")
        shared = "num_rows" in spec
        keys = {"scene_id", "start_row"} if shared else {"scene_id", "start_row", "num_rows"}
        rows = []
        for item in spec["spans"]:
            if not isinstance(item, dict) or set(item) - {"perception_mode"} != keys:
                raise ValueError("specify num_rows once per list or once per span")
            rows.append(
                RangeRef(
                    item["scene_id"],
                    item["start_row"],
                    (spec if shared else item)["num_rows"],
                    item.get("perception_mode"),
                )
            )
        result = cls(index, rows, path=path)
        if result.digest != spec.get("sha256"):
            raise ValueError("range dataset index changed")
        return result

    def write(self, path: str | Path) -> Path:
        path = Path(path).resolve()
        if path == self.index:
            raise ValueError("a data list cannot overwrite its dataset index")
        lengths = {ref.num_rows for ref in self}
        spec: dict[str, Any] = {
            "format": RANGE_LIST_FORMAT,
            "dataset_index": os.path.relpath(self.index, path.parent),
            "sha256": self.digest,
        }
        if len(lengths) == 1:
            spec["num_rows"] = self[0].num_rows
        spec["spans"] = [
            {
                "scene_id": ref.scene_id,
                "start_row": ref.start_row,
                **({} if len(lengths) == 1 else {"num_rows": ref.num_rows}),
                **({} if ref.perception_mode is None else {"perception_mode": ref.perception_mode}),
            }
            for ref in self
        ]
        return write_json_atomic(path, spec)


#: Stand-in for the rows while the header is serialized; chosen so it cannot
#: collide with a value a manifest would legitimately hold.
_RUNS_PLACEHOLDER = "__t4_e2e_runs__"
_SCENES_PLACEHOLDER = "__t4_e2e_scenes__"


#: Manifest keys written first, in this order. What a list is and who wrote it come before the
#: build's gate statistics, which can run to thousands of entries (``scenes_with_errors``). Every
#: other key keeps its manifest order, and the bulk blocks (scenes and runs) go last.
_HEADER_KEYS = ("format", "dataset_index", "sha256", "n_scenes", "n_rows", "provenance")


#: The ``runtime_filter`` slot this devkit records its own narrowing under.
DEVKIT_RUNTIME_SLOT = "devkit_runtime"
#: The slot read-time centre thinning records under.
RESTRIDE_SLOT = "center_stride"


def is_safe_scene_path(scene: str) -> bool:
    """Whether ``scene`` is a safe repository-relative scene path."""
    normalized = str(scene).replace("\\", "/")
    path = PurePosixPath(normalized)
    return not path.is_absolute() and ".." not in path.parts


#: Resolved content identities of the Dataset's selected Scenes, kept in memory only.
#: Serialized lists bind the Dataset index once rather than repeating this mapping.
SCENE_IDENTITY_KEY = "scene_identity"


def scene_identity(scene_dir: str | Path) -> Optional[str]:
    """:return: the scene's :func:`~e2e_devkit.data.t4.stored.content_digest` today, or
    ``None`` when it has no readable recording.

    The builder and the checker both call this, so what a list records and what a check
    compares it against cannot drift apart.
    """
    from e2e_devkit.data.t4.stored import content_digest

    try:
        if Path(scene_dir).is_file():
            return file_sha256(scene_dir)
        return content_digest(scene_dir)
    except (OSError, ValueError, KeyError):
        return None


def runtime_filter_slots(manifest: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    """The selection stages a manifest records under ``runtime_filter``.

    :param manifest: a data list's manifest.
    :return: slot name -> what that stage recorded, empty when there is none.
    """
    block = manifest.get("runtime_filter")
    if not isinstance(block, Mapping):
        return {}
    return {
        str(name): require_mapping(value, f"runtime_filter.{name}") for name, value in block.items()
    }


def record_filter_pass(
    manifest: Mapping[str, Any], name: str, source: str, selection: str, payload: Mapping[str, Any]
) -> Dict[str, Any]:
    """Append one narrowing pass to the ``runtime_filter`` slot ``name``.

    A slot is ``{source, selection, passes: [...]}``: each stage that narrows a list writes
    its own slot, and each run of the stage is one pass carrying what it restricted, what
    that cost and the other slots that already existed (``applied_after``), so the order
    of stages is recorded rather than inferred from row counts.

    :param manifest: the manifest to record into; not modified.
    :param name: the slot this stage owns.
    :param source: who ran the stage.
    :param selection: what kind of narrowing it is.
    :param payload: what the pass decided and what it cost.
    :return: a new manifest carrying the extended block.
    """
    block = dict(manifest.get("runtime_filter") or {})
    previous = block.get(name) or {}
    stage_pass = {**payload, "applied_after": sorted(set(block) - {name})}
    block[name] = {
        "source": source,
        "selection": selection,
        "passes": [*previous.get("passes", ()), stage_pass],
    }
    return {**manifest, "runtime_filter": block}


def _recorded_center_stride(manifest: Mapping[str, Any]) -> Optional[int]:
    """Effective spacing declared by the build and subsequent stride selections."""
    previous = runtime_filter_slots(manifest).get(RESTRIDE_SLOT, {})
    stages = [manifest, *previous.get("passes", ())]
    strides = [
        require_int(stage["center_stride"], "center_stride", minimum=1)
        for stage in stages
        if stage.get("center_stride") is not None
    ]
    return max(strides, default=None)


def _spans_several_centres(run: Sequence[int]) -> bool:
    """Whether a `(scene, start, stop, step)` run holds several centres.

    Only then is its step a spacing, not just how a singleton was encoded.
    """
    return run[2] - run[1] > run[3]


@dataclass
class AnchorDataList(T4DataList[Row]):
    """Selected decision rows bound to one indexed range Dataset."""

    rows: Sequence[Row]
    manifest: Dict[str, Any] = field(default_factory=dict)
    path: Optional[Path] = None
    dataset: RangeIndex = field(kw_only=True)

    @property
    def root(self) -> Path:
        """The payload root of the bound Dataset."""
        return self.dataset.root

    @classmethod
    def from_dataset(
        cls,
        index: Path | RangeIndex,
        rows: Sequence[Row],
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> AnchorDataList:
        dataset = index if isinstance(index, RangeIndex) else RangeIndex(Path(index))
        result = cls(rows, dict(manifest or {}), dataset=dataset)
        result.manifest[SCENE_IDENTITY_KEY] = {
            scene: dataset[scene][
                "recording_digest" if "scene_manifest" in dataset[scene] else "sha256"
            ]
            for scene in result.scene_dirs
        }
        return result

    @classmethod
    def load(cls, path: str | Path) -> AnchorDataList:
        path = Path(path)
        return data_list_from_spec(_read_data_list_spec(path), path)

    def map_key(self, scene: str) -> str | None:
        return self.dataset[scene].get("map_id")

    def open_scene(
        self, scene: str, maps: MapResourceStore | None = None, *, validate: bool = True
    ) -> StoredScene:
        return self.dataset.open_scene(scene, maps, validate=validate)

    @property
    def temporal(self) -> TemporalSpec:
        """The window every row was selected for; the frame counts are its derived spans."""
        recorded = self.manifest.get("temporal")
        if recorded is None:
            raise ValueError("the list records no temporal window")
        return TemporalSpec.from_dict(recorded)

    @property
    def scene_dirs(self) -> List[str]:
        """:return: the distinct scene directories, in first-appearance order."""
        rows = self.rows
        if isinstance(rows, RowView):
            return rows.scene_dirs
        seen: Dict[str, None] = {}
        for scene, _ in rows:
            seen.setdefault(scene, None)
        return list(seen)

    def absolute_scene_dir(self, scene: str) -> Path:
        """
        :param scene: a row's scene directory, relative to the root.
        :return: the absolute path to that scene.
        """
        sample = self.dataset[require_text(scene, "scene")]
        if "scene_manifest" in sample:
            return recording_directory(self.root / sample["scene_manifest"])
        return self.root / sample["path"]

    def scene_table_and_runs(self) -> Tuple[List[str], List[List[int]]]:
        """:return: the scene table and centre runs describing these rows."""
        rows = self.rows
        stride = _recorded_center_stride(self.manifest)
        if isinstance(rows, RowView) and (
            stride is None
            or (
                rows.known_runs is not None
                and all(
                    stop - start <= step or step == stride
                    for _, start, stop, step in rows.known_runs
                )
            )
        ):
            return rows.scene_dirs, rows.runs
        return encode_runs(rows, stride=stride)

    def with_center_stride(self, stride: int) -> AnchorDataList:
        """Keep centers on a grid spaced ``stride`` Scene rows apart.

        Lists anchor the grid at the window's history span; filtering
        holes never restarts it.

        The stride is absolute and must be a multiple of the list's existing
        stride. Requesting the recorded stride leaves the list unchanged. Further
        thinning requires a grid compatible with the declared history origin;
        otherwise rebuild at stride 1. Filtered-out windows are never restored.
        """
        stride = require_int(stride, "center stride", minimum=1)

        recorded_stride = _recorded_center_stride(self.manifest)
        if stride == recorded_stride:
            return self
        scenes, runs = self.scene_table_and_runs()
        # Only multi-center runs reveal their spacing. Recorded build/runtime
        # strides still constrain sparse lists consisting entirely of singletons.
        built_at = {int(run[3]) for run in runs if _spans_several_centres(run)}
        if recorded_stride is not None:
            built_at.add(recorded_stride)
        offenders = sorted(step for step in built_at if stride % step)
        if offenders:
            raise ValueError(
                f"cannot re-stride to {stride}: this list was built at centre "
                f"stride {offenders if len(offenders) > 1 else offenders[0]}, and a "
                "loader can only thin the centres a list holds, not recover the "
                "ones the build dropped; rebuild with --center-stride 1 for a "
                "list that serves every stride"
            )

        anchor = self.temporal.history_span
        # Without a recorded stride, only a run of several centres shows a grid; a singleton's
        # step is how it was encoded, not a spacing.
        grid = [
            (run[1], recorded_stride or run[3])
            for run in runs
            if recorded_stride or _spans_several_centres(run)
        ]
        if any((start - anchor) % step for start, step in grid):
            raise ValueError(
                "center grid does not match the list's history origin; "
                "rebuild with --center-stride 1 before changing its stride"
            )
        thinned: List[List[int]] = []
        for index, start, stop, step in runs:
            first = start + (anchor - start) % stride
            last = start + ((stop - 1 - start) // step) * step
            if first <= last and (first - start) % step == 0:
                kept = (last - first) // stride + 1
                thinned.append([index, first, first + kept * stride, stride])

        # A recording is dropped when none of its centers lie on the requested grid; keep the
        # scene table aligned with the surviving rows.
        indices = list(dict.fromkeys(run[0] for run in thinned))
        remap = {old: new for new, old in enumerate(indices)}
        thinned = [[remap[index], start, stop, step] for index, start, stop, step in thinned]
        rows = RowView([scenes[index] for index in indices], *expand_runs(thinned), runs=thinned)
        manifest = record_filter_pass(
            self.manifest,
            RESTRIDE_SLOT,
            "e2e-devkit",
            "center_stride",
            {
                "center_stride": int(stride),
                "rows_before": len(self.rows),
                "rows_after": len(rows),
                "scenes_before": len(self.scene_dirs),
                "scenes_after": len(indices),
            },
        )
        return AnchorDataList(rows=rows, manifest=manifest, path=self.path, dataset=self.dataset)

    def filtered(
        self,
        max_rows: Optional[int] = None,
        scene_dirs: Optional[Sequence[str]] = None,
    ) -> AnchorDataList:
        """Narrow a list without rebuilding it.

        Every restriction is recorded in the returned manifest, under the
        :data:`DEVKIT_RUNTIME_SLOT` slot of ``runtime_filter``, beside the selection that
        produced the list.

        :param max_rows: keep at most this many rows.
        :param scene_dirs: keep only these scene directories.
        :return: a new data list.
        """
        rows = self.rows
        applied: Dict[str, Any] = {}

        if max_rows is not None:
            max_rows = require_int(max_rows, "max_rows", minimum=0)

        if scene_dirs is not None:
            scene_dirs = require_string_tuple(scene_dirs, "scene_dirs")
            wanted = set(scene_dirs)
            rows = (
                rows.of_scenes(wanted)
                if isinstance(rows, RowView)
                else [row for row in rows if row[0] in wanted]
            )
            applied["scene_dirs"] = sorted(wanted)
        if max_rows is not None and len(rows) > max_rows:
            rows = rows.head(max_rows) if isinstance(rows, RowView) else rows[:max_rows]
            applied["max_rows"] = int(max_rows)

        manifest: Dict[str, Any] = dict(self.manifest)
        if applied:
            manifest = record_filter_pass(
                manifest,
                DEVKIT_RUNTIME_SLOT,
                "e2e-devkit",
                "runtime_narrowing",
                {
                    **applied,
                    "rows_before": len(self.rows),
                    "rows_after": len(rows),
                    "scenes_before": len(self.scene_dirs),
                    "scenes_after": len(rows.scene_dirs)
                    if isinstance(rows, RowView)
                    else len({row[0] for row in rows}),
                },
            )
        return AnchorDataList(
            rows=rows if isinstance(rows, RowView) else list(rows),
            manifest=manifest,
            path=self.path,
            dataset=self.dataset,
        )

    def write(
        self,
        path: str | Path,
        *,
        tool: str = "e2e_devkit.T4DataList.write",
        **extra_manifest: Any,
    ) -> Path:
        """
        Write this list to disk in the devkit format.
        :param path: destination file.
        :param tool: what is doing the writing, recorded in the provenance block.
        :param extra_manifest: additional manifest entries to record.
        :return: the written path.
        :raises ValueError: for rows that `load` would refuse: none, a repeated row or a centre
            outside its Scene.
        """
        path = Path(path)
        manifest = {k: v for k, v in self.manifest.items() if k not in ("dataset_index", "sha256")}
        # A list carried over from a load or a filter carries the stamp of the file it came from.
        # This file is written by this run, so that stamp becomes ``derived_from``: the parent's
        # gates produced these rows, and its revision must not be claimed as this file's.
        inherited = manifest.get("provenance")
        manifest.update(extra_manifest)
        if "provenance" not in extra_manifest:
            stamp = build_provenance(tool=tool)
            if isinstance(inherited, Mapping):
                stamp["derived_from"] = dict(inherited)
            manifest["provenance"] = stamp
        # Preserve build/runtime spacing; filtered holes are run boundaries.
        stride = _recorded_center_stride(manifest)
        if isinstance(self.rows, RowView) and is_encoding(self.rows, stride):
            scenes, runs = self.rows.scene_dirs, self.rows.runs
        else:
            scenes, runs = encode_runs(self.rows, stride=stride)
        manifest.update(
            {
                "format": ANCHOR_LIST_FORMAT,
                "n_scenes": len(scenes),
                "n_rows": len(self.rows),
            }
        )
        # What `load` refuses is not written.
        _validate_data_list_rows(path, manifest, self.rows)
        _require_centres_in_scenes(path, scenes, runs, self.dataset)
        manifest.pop("root", None)
        manifest["dataset_index"] = os.path.relpath(self.dataset.path, path.resolve().parent)
        manifest["sha256"] = self.dataset.digest
        # The header is pretty-printed but each scene and run takes one line: with indent=2 every
        # entry would take four to six lines. json stays the only serializer: the bulk blocks go in
        # as placeholders and are substituted afterwards.
        manifest.pop(SCENE_IDENTITY_KEY, None)

        ordered = {key: manifest[key] for key in _HEADER_KEYS if key in manifest}
        ordered.update({key: value for key, value in manifest.items() if key not in ordered})
        document = json.dumps(
            {**ordered, "scenes": _SCENES_PLACEHOLDER, "runs": _RUNS_PLACEHOLDER},
            indent=2,
        )
        for placeholder, entries, empty, indent in (
            (_SCENES_PLACEHOLDER, [json.dumps(scene) for scene in scenes], "[]", "    "),
            (_RUNS_PLACEHOLDER, [json.dumps(run) for run in runs], "[]", "    "),
        ):
            body = f",\n{indent}".join(entries)
            block = f"{empty[0]}\n{indent}{body}\n{indent[:-2]}{empty[1]}" if entries else empty
            document = document.replace(json.dumps(placeholder), block)
        return write_text_atomic(path, document + "\n")


def _read_data_list_spec(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"T4 data list not found: {path}")

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"T4 data list must be a JSON object: {path}")
    if value.get("format") not in (
        ANCHOR_LIST_FORMAT,
        RANGE_LIST_FORMAT,
    ):
        raise ValueError(
            f"{path}: unknown T4 data-list format {value.get('format')!r}; "
            f"expected an anchor or range data list"
        )
    return value


def _validate_data_list_rows(
    path: Path,
    spec: Mapping[str, Any],
    rows: Sequence[Row],
) -> None:
    if not rows:
        raise ValueError(f"{path}: data list has no rows")

    # A list whose header disagrees with its rows was edited by hand (sliced, merged, truncated),
    # and every number the manifest reports is then about a different set of windows.
    declared_rows = spec.get("n_rows")
    if declared_rows is not None:
        try:
            declared_rows = require_int(declared_rows, f"{path}: n_rows", minimum=0)
        except ValueError as error:
            raise ValueError(f"{path}: invalid n_rows: {error}") from error
    if declared_rows is not None and declared_rows != len(rows):
        raise ValueError(
            f"{path}: header says n_rows={declared_rows} but the file carries "
            f"{len(rows)} rows; rewrite it through AnchorDataList.write so the "
            "manifest describes the rows it ships with"
        )

    repeat_count, repeat_samples = duplicate_row_samples(rows)
    if repeat_count:
        raise ValueError(
            f"{path}: {repeat_count} of {len(rows)} rows repeat a (scene, centre) "
            f"address; first: {repeat_samples}. Rebuild the list."
        )


def _require_centres_in_scenes(
    path: Path | str, scenes: Sequence[str], runs: Sequence[Sequence[int]], dataset: RangeIndex
) -> None:
    """Refuse runs with a centre that is not a row of its stored Scene."""
    scene, start, stop, step = np.asarray(runs, dtype=np.int64).T
    rows = np.asarray([dataset[name]["rows"] for name in scenes], dtype=np.int64)
    last = start + (stop - 1 - start) // step * step
    outside = np.flatnonzero((start < 0) | (last >= rows[scene]))
    if outside.size:
        run = outside[0]
        name = scenes[scene[run]]
        centre = start[run] if start[run] < 0 else last[run]
        raise ValueError(
            f"{path}: {name}: centre {centre} is outside the stored Scene's {rows[scene[run]]} rows"
        )


def load_data_list(path: str | Path) -> AnchorDataList | RangeDataList:
    """Resolve a compact recording list or a list of indexed Scene spans."""
    path = Path(path).resolve()
    spec = _read_data_list_spec(path)
    if spec["format"] == RANGE_LIST_FORMAT:
        return RangeDataList.from_spec(spec, path)
    return data_list_from_spec(spec, path)


#: Row-address blocks serialized separately from selection metadata.
_NOT_MANIFEST = {"runs", "scenes"}


def data_list_from_spec(
    spec: Mapping[str, Any],
    path: Path,
) -> AnchorDataList:
    """The `AnchorDataList` a parsed ``t4_anchor_list.v1`` document describes.

    The list is bound to its dataset index.
    """
    if spec.get("format") != ANCHOR_LIST_FORMAT:
        raise ValueError(f"expected {ANCHOR_LIST_FORMAT} data list")
    rows, _ = _read_rows(spec, path)
    _validate_data_list_rows(path, spec, rows)

    manifest = {key: value for key, value in spec.items() if key not in _NOT_MANIFEST}
    index = path.parent / require_path_text(spec.get("dataset_index"), "dataset_index")
    dataset = RangeIndex(index)
    if spec.get("sha256") != dataset.digest:
        raise ValueError("anchor dataset index changed")
    _require_centres_in_scenes(path, rows.scene_dirs, rows.runs, dataset)
    result = AnchorDataList.from_dataset(dataset, rows, manifest=manifest)
    result.path = path
    return result


def select_data_list(
    data_list: AnchorDataList | str | Path,
    *,
    center_stride: int | None = None,
    max_rows: int | None = None,
    max_scenes: int | None = None,
) -> AnchorDataList:
    """Load a data list and apply the standard run-time row restrictions.

    ``max_scenes`` is applied first, then ``center_stride`` selects one centre
    every N frames within each remaining scene, and ``max_rows`` applies the
    final prefix limit. Keeping the order here makes every evaluation entry
    point operate on the same rows and record the same provenance.
    """
    selected = (
        data_list if isinstance(data_list, AnchorDataList) else AnchorDataList.load(data_list)
    )
    if max_scenes is not None:
        max_scenes = require_int(max_scenes, "max_scenes", minimum=1)
        selected = selected.filtered(scene_dirs=selected.scene_dirs[:max_scenes])
    if center_stride is not None:
        center_stride = require_int(center_stride, "center_stride", minimum=1)
        selected = selected.with_center_stride(center_stride)
    if max_rows is not None:
        max_rows = require_int(max_rows, "max_rows", minimum=0)
        selected = selected.filtered(max_rows=max_rows)
    return selected


def list_snapshot(data_list: AnchorDataList | RangeDataList) -> str:
    """A fingerprint of what `data_list` selects.

    It covers the dataset index (the bytes the list was loaded from, pinned by digest), the Scene
    files of the recordings the list references only (one stat each, under the root the index
    resolved, `dataset_snapshot`), the references in order (a range span with its perception mode)
    and, for anchors, the temporal window that cuts them. No recording is opened: the index holds
    every recording's content digest.
    """
    if isinstance(data_list, RangeDataList):
        index = data_list.range_index
        # The mode decides how a closed loop rolls a span out, so it is part of what the list
        # selects.
        rows: Any = [
            (ref.scene_id, ref.start_row, ref.num_rows, ref.perception_mode) for ref in data_list
        ]
        temporal = None
        scenes = {ref.scene_id for ref in data_list}
    else:
        index = data_list.dataset
        rows = data_list.scene_table_and_runs()
        temporal = data_list.manifest.get("temporal")
        scenes = set(rows[0])
    paths = [index.by_id[scene]["path"] for scene in scenes]
    return fingerprint(
        {
            "dataset": dataset_snapshot(index.raw, index.root, paths),
            "rows": rows,
            "temporal": temporal,
        }
    )


def verify_scene_identity(
    data_list: AnchorDataList,
    *,
    max_report: int = 20,
    workers: int = 1,
) -> List[str]:
    """Check the scenes a list names against the ones it was built from.

    A scene regenerated after the build leaves the list naming centres that no longer exist (a
    scene can keep its ``n_frames`` and still shift its frames in time). Reading each scene's digest
    back at startup reports that before the first batch.

    :param data_list: the list to check, loaded from disk.
    :param max_report: how many drifted scenes to name before summarising.
    :param workers: processes to read the scenes' headers with.
    :return: one line per drifted scene, at most ``max_report`` of them plus a closing
        count when more drifted; empty when the tree still matches.
    """
    recorded = data_list.manifest[SCENE_IDENTITY_KEY]
    scenes = [s for s in data_list.scene_dirs if s in recorded]
    paths = [data_list.absolute_scene_dir(s) for s in scenes]
    drifted = [
        f"{scene}: its t4scene/ recording is gone or unreadable"
        if current is None
        else f"{scene}: content_digest {recorded[scene]!r} -> {current!r}"
        for scene, current in zip(scenes, parallel_map(scene_identity, paths, workers), strict=True)
        if current != recorded[scene]
    ]
    if len(drifted) > max_report:
        drifted[max_report:] = [
            f"... and {len(drifted) - max_report} more; {len(drifted)} of {len(recorded)} "
            "recorded scenes no longer match the list"
        ]
    return drifted


def _read_rows(spec: Mapping[str, Any], path: Path) -> Tuple[RowView, List[str]]:
    """Read the scene table and runs of a parsed data list.

    :param spec: the parsed document.
    :param path: the source file, for error messages.
    :return: a view over the rows, and the scene table.
    """
    raw_scenes = spec.get("scenes", [])
    if not isinstance(raw_scenes, list):
        raise ValueError(f"{path}: data-list scenes must be a JSON array")

    scenes: List[str] = []
    for scene in raw_scenes:
        try:
            scene = require_text(scene, "data-list scene")
        except ValueError as error:
            raise ValueError(f"{path}: invalid data-list scene {scene!r}: {error}") from error
        if not is_safe_scene_path(scene):
            raise ValueError(f"{path}: scene path must be relative and stay below root: {scene!r}")
        scenes.append(scene)

    raw_runs = spec.get("runs", [])
    if not isinstance(raw_runs, list):
        raise ValueError(f"{path}: data-list runs must be a JSON array")

    runs: List[List[int]] = []
    for run in raw_runs:
        if not isinstance(run, (list, tuple)) or len(run) != 4:
            raise ValueError(f"{path}: invalid data-list run: {run!r}")
        try:
            index = require_int(run[0], "data-list run scene index", minimum=0)
            start = require_int(run[1], "data-list run start")
            stop = require_int(run[2], "data-list run stop")
            step = require_int(run[3], "data-list run step", minimum=1)
        except ValueError as error:
            raise ValueError(f"{path}: invalid data-list run {run!r}: {error}") from error
        if not 0 <= index < len(scenes):
            raise ValueError(f"{path}: data-list run names scene {index}, outside the scene table")
        if stop <= start:
            raise ValueError(f"{path}: invalid data-list run: {run!r}")
        runs.append([index, start, stop, step])

    scene_idx, centre = expand_runs(runs)
    return RowView(scenes, scene_idx, centre, runs=runs), scenes
