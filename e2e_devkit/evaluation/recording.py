"""Exchange evaluation cases in memory or through a versioned run.json and T4Scene files."""

import shutil
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from t4scene import ControlOutputs, PlanningOutput, PlanningOutputs, T4Scene
from t4scene.autoware import register_regulatory_elements
from t4scene.data.array_ops import is_tensor, to_numpy
from t4scene.data.map import MapData
from t4scene.data.tags import normalize_tags
from t4scene.protobuf import (
    MapResourceStore,
    control_outputs_pb2,
    from_proto,
    t4_scene_pb2,
    to_proto,
)

from e2e_devkit.common.artifact_io import (
    json_value,
    read_config,
    write_bytes_atomic,
    write_json_atomic,
    write_npz_atomic,
)
from e2e_devkit.common.validation import (
    require_int,
    require_mapping,
    require_string_tuple,
    require_text,
)
from e2e_devkit.data.t4.plan_files import decode_plan_file
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.maps.resources import read_map_resource

from .base.episode_evaluator import SimulationContext
from .base.evaluator import validated_span_s
from .open_loop.datalist import OpenLoopDataList

RUN_FORMAT_VERSION = 1


def _excluded_evaluators(value: object) -> tuple[str, ...]:
    """Validate per-case exclusions and keep each alias once in its original order."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("excluded_evaluators must be a list of names")
    return tuple(dict.fromkeys(require_string_tuple(value, "excluded_evaluators")))


def host_plans(plans: Iterable[PlanningOutput | None]) -> list[PlanningOutput | None]:
    """Copy tensor fields for recording and drawing once per device and dtype per scoring group."""
    host = list(plans)
    plan_fields = fields(PlanningOutput)
    groups: defaultdict[tuple[torch.device, torch.dtype], list[tuple[Any, str, torch.Tensor]]] = (
        defaultdict(list)
    )
    for i, plan in enumerate(host):
        if plan is None:
            continue
        for plan_field in plan_fields:
            value = getattr(plan, plan_field.name)
            if not isinstance(value, torch.Tensor):
                continue
            if host[i] is plan:
                host[i] = replace(plan)
            if value.device.type == "cpu":
                setattr(host[i], plan_field.name, to_numpy(value, detach=True, copy_arrays=False))
            else:
                groups[value.device, value.dtype].append((host[i], plan_field.name, value.detach()))
    for group in groups.values():
        # Horizons and candidate counts can differ. Restore views onto one flat host buffer.
        parts = [value.reshape(-1) for _, _, value in group]
        flat = to_numpy(torch.cat(parts) if len(parts) > 1 else parts[0], copy_arrays=False)
        start = 0
        for plan, name, value in group:
            end = start + value.numel()
            setattr(plan, name, flat[start:end].reshape(value.shape))
            start = end
    return host


def _rejected_stream(key: str, errors: Mapping[str, str]) -> bool:
    """Whether ``errors`` discard stream ``key``.

    A bad recording discards every stream, and an invalid evaluator exclusion list discards the
    planning outputs.
    """
    return (
        "recording" in errors
        or key in errors
        or (key == "planning_outputs" and "excluded_evaluators" in errors)
    )


@dataclass(frozen=True, kw_only=True)
class EvaluationCase:
    """One independent window or drive. Its borrowed Scene and output data must stay read-only."""

    case_id: str
    tags: tuple[str, ...] = ()  # Producer labels available even without a Scene.
    reference_scene: T4Scene | None = None
    executed_scene: T4Scene | None = None
    planning_outputs: PlanningOutputs | None = None
    control_outputs: ControlOutputs | None = None
    planning_scenes: tuple[T4Scene | None, ...] = ()  # Rejected observations keep their slots.
    span_s: float | None = None
    status: str | None = None
    simulation_context: SimulationContext | None = None
    errors: dict[str, str] = field(default_factory=dict)
    excluded_evaluators: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate each stream once, keeping unrelated evidence usable on failure."""
        if self.tags != ():
            try:
                tags = normalize_tags(self.tags)
            except ValueError as error:
                object.__setattr__(self, "errors", {**self.errors, "tags": str(error)})
                tags = ()
            object.__setattr__(self, "tags", tags)
        if "excluded_evaluators" in self.errors:
            object.__setattr__(self, "excluded_evaluators", ())
        elif self.excluded_evaluators != ():
            names = _excluded_evaluators(self.excluded_evaluators)
            object.__setattr__(self, "excluded_evaluators", names)
        if "simulation_context" in self.errors:
            object.__setattr__(self, "simulation_context", None)
        elif "simulation_facts" in self.errors and self.simulation_context is not None:
            context = replace(self.simulation_context, facts={})
            object.__setattr__(self, "simulation_context", context)
        if self.errors:
            execution = self._accepted_scene("scene", self.executed_scene)
            object.__setattr__(self, "executed_scene", execution)
            reference = None if "source_index" in self.errors else self.reference_scene
            object.__setattr__(
                self, "reference_scene", self._accepted_scene("reference", reference)
            )
            if _rejected_stream("observations", self.errors):
                object.__setattr__(self, "planning_scenes", ())
            elif self.planning_scenes:
                views = tuple(
                    self._accepted_scene(f"observations[{i}]", scene)
                    for i, scene in enumerate(self.planning_scenes)
                )
                object.__setattr__(self, "planning_scenes", views)
        if self.span_s is not None:
            try:
                span = validated_span_s(self.span_s)
            except ValueError as error:
                object.__setattr__(self, "errors", {**self.errors, "span_s": str(error)})
                span = None
            object.__setattr__(self, "span_s", span)
        for name, batch, expected in (
            ("planning_outputs", self.planning_outputs, PlanningOutputs),
            ("control_outputs", self.control_outputs, ControlOutputs),
        ):
            if batch is None:
                continue
            if _rejected_stream(name, self.errors):
                object.__setattr__(self, name, None)
                continue
            try:
                if not isinstance(batch, expected):
                    raise TypeError(f"expected {expected.__name__}")
                batch.validate()
                self._validate_stream(batch)
            except (TypeError, ValueError) as error:
                object.__setattr__(self, "errors", {**self.errors, name: str(error)})
                object.__setattr__(self, name, None)

    def _accepted_scene(self, key: str, scene: T4Scene | None) -> T4Scene | None:
        """Keep valid rows available when only the map was rejected by the producer."""
        if _rejected_stream(key, self.errors):
            return None
        if scene is not None and f"{key}.map" in self.errors:
            return replace(scene, map=None)
        return scene

    def _validate_stream(self, batch: PlanningOutputs | ControlOutputs) -> None:
        """Bind decisions to the execution when present, otherwise to the reference window."""
        scene = self.executed_scene if self.executed_scene is not None else self.reference_scene
        if scene is None:
            raise ValueError("cannot verify decision scene_id without an input Scene")
        if batch.meta.scene_id != scene.scene_metadata.scene_id:
            raise ValueError("decision scene_id does not match its input Scene")
        stamps = [item.timestamp_ns for item in batch.outputs]
        if any(b <= a for a, b in pairwise(stamps)):
            raise ValueError("decision timestamps must increase strictly")

    def observations(self, errors: dict[str, str]) -> dict[int, T4Scene | None]:
        """Match only unambiguous input snapshots from this drive to plan timestamps."""
        if self.executed_scene is None:
            return {}
        views: dict[int, T4Scene | None] = {}
        execution = self.executed_scene.scene_metadata
        for scene in self.planning_scenes:
            if scene is None:
                continue
            stamp = int(scene.current_frame.timestamp_ns)
            observation = scene.scene_metadata
            if observation.scene_id != execution.scene_id or (
                observation.recording_id is not None
                and execution.recording_id is not None
                and observation.recording_id != execution.recording_id
            ):
                errors["observations"] = "planning Scene belongs to another execution"
            elif stamp in views:
                errors["observations"] = "duplicate planning observation"
                views[stamp] = None
            else:
                views[stamp] = scene
        return views


class EvaluationRunWriter:
    """Write a new directory incrementally and publish run.json last."""

    def __init__(self, directory: Path) -> None:
        """Reserve an empty destination so a retry cannot mix two producers' files."""
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=False)
        self._rows: dict[str, dict[str, Any]] = {}
        self.maps = MapResourceStore(map_encoding="simple_lanelet2_snapshot")

    def write_scene(self, scene: T4Scene | None, path: str) -> dict[str, str]:
        """Write a Scene and share map geometry by SDK resource digest."""
        if scene is None:
            raise ValueError(f"missing Scene for {path}")
        files = {"scene": path}
        if isinstance(scene.map, MapData):
            resource = self.maps.export_map(scene.map)
            files["map"] = f"maps/{resource.sha256}.pb"
            if not (self.root / files["map"]).exists():
                write_bytes_atomic(self.root / files["map"], resource.SerializeToString())
        message = to_proto(scene, map_resources=self.maps)
        write_bytes_atomic(self.root / path, message.SerializeToString())
        return files

    def _new_id(self, case_id: object) -> str:
        """Reject collisions before writing any files."""
        key = require_text(case_id, "case id")
        if key in self._rows:
            raise ValueError(f"duplicate case id {key}")
        return key

    def append(self, case: EvaluationCase, *, source_index: int | None = None) -> None:
        """Store one case, optionally referencing the original data-list row."""
        key = self._new_id(case.case_id)
        if case.errors:
            raise ValueError(f"cannot export case {key!r} with invalid inputs: {case.errors}")
        prefix = f"cases/{len(self._rows)}"
        directory = self.root / prefix
        directory.mkdir(parents=True, exist_ok=False)
        try:
            row: dict[str, Any] = {
                "id": key,
                "status": case.status,
                "span_s": case.span_s,
                "recording": self._write_files(case, prefix, source_index),
            }
            if case.tags:
                row["tags"] = list(case.tags)
            if case.excluded_evaluators:
                row["excluded_evaluators"] = list(case.excluded_evaluators)
            if case.simulation_context is not None:
                row["simulation_context"] = self._write_context(case.simulation_context, prefix)
            self._rows[key] = row
        except BaseException:
            shutil.rmtree(directory)
            raise

    def _write_context(self, context: SimulationContext, prefix: str) -> dict:
        """Keep small facts in the index. Only array-valued facts need an extra file."""
        data = context.metadata()
        facts, arrays = {}, {}
        for key, value in context.facts.items():
            if not isinstance(value, np.ndarray) and not is_tensor(value):
                facts[key] = json_value(value, what=key, require_finite=True)
                continue
            if not key.isidentifier() or key in {"file", "allow_pickle"}:
                raise ValueError(f"invalid NPZ fact name {key!r}")
            array = to_numpy(value, detach=True, copy_arrays=False)
            if np.ma.isMaskedArray(array) or array.dtype.kind not in "biuf":
                raise ValueError(f"{key} needs an unmasked numeric or boolean array")
            arrays[key] = array
        if facts:
            data["facts"] = facts
        if arrays:
            data["arrays"] = f"{prefix}/simulation_facts.npz"
            write_npz_atomic(self.root / data["arrays"], arrays)
        return data

    def _write_files(
        self, case: EvaluationCase, prefix: str, source_index: int | None
    ) -> dict[str, Any]:
        """Encode the evidence inside the directory reserved for this case."""
        files: dict[str, Any] = {}
        if case.executed_scene is not None:
            files.update(self.write_scene(case.executed_scene, f"{prefix}/executed.pb"))
        if source_index is not None:
            files["source_index"] = source_index
        elif case.reference_scene is not None:
            files["reference"] = self.write_scene(case.reference_scene, f"{prefix}/reference.pb")
        if case.planning_scenes:
            files["observations"] = [
                self.write_scene(scene, f"{prefix}/observations/{i}.pb")
                for i, scene in enumerate(case.planning_scenes)
            ]
        for name, batch in (
            ("planning_outputs", case.planning_outputs),
            ("control_outputs", case.control_outputs),
        ):
            if batch is not None:
                files[name] = f"{prefix}/{name}.pb"
                write_bytes_atomic(
                    self.root / files[name], batch.to_proto(validate=False).SerializeToString()
                )
        return files

    def append_recording(self, row: dict[str, Any]) -> None:
        """Register files already exported by a simulator, or a case without a recording."""
        key = self._new_id(row.get("id"))
        files = require_mapping(row.get("recording", {}), "recording")
        if "source_index" in files and "reference" in files:
            raise ValueError("use either reference or source_index")
        if "excluded_evaluators" in row:
            _excluded_evaluators(row["excluded_evaluators"])
        row = deepcopy(row)
        if "tags" in row:
            row["tags"] = list(normalize_tags(row["tags"]))
        self._rows[key] = row

    def finish(
        self,
        *,
        data_list: str | Path | None = None,
        scene_source: str | Path | None = None,
        identity: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Publish the index after the final case, with the original selection identity if used."""
        index: dict[str, Any] = {
            "format_version": RUN_FORMAT_VERSION,
            "cases": list(self._rows.values()),
        }
        if metadata is not None:
            if {"cases", "format_version", "source"} & metadata.keys():
                raise ValueError("run metadata cannot override the recording index")
            index.update(metadata)
        if data_list is not None and scene_source is not None:
            raise ValueError("use either data_list or scene_source")
        if data_list is not None or scene_source is not None:
            key, path = (
                ("data_list", data_list) if scene_source is None else ("scene_source", scene_source)
            )
            index["source"] = {
                key: str(Path(path).resolve()),  # type: ignore[arg-type]
                "identity": require_text(identity, "reference snapshot"),
            }
        path = write_json_atomic(self.root / "run.json", index, allow_nan=False)
        self.index = index
        return path


class EvaluationRunReader:
    """Load the public recording fields lazily, without importing a simulator or model."""

    _last_map: tuple[Path, str] | None

    def __init__(self, path: Path) -> None:
        """Check the recording version and case identities before loading any evidence."""
        self.root = Path(path).parent
        self.index = read_config(path)
        if require_int(self.index.get("format_version"), "format_version") != RUN_FORMAT_VERSION:
            raise ValueError("unsupported evaluation run format_version")
        ids = [require_text(row["id"], "case id") for row in self.index["cases"]]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate case id")

    def _scene(self, files: Mapping[str, str], errors: dict[str, str], key: str) -> T4Scene:
        """Resolve a public Scene against its declared map, including geometry verification."""
        message = t4_scene_pb2.T4Scene.FromString((self.root / files["scene"]).read_bytes())
        if "map" not in files or not message.HasField("map"):
            return from_proto(message)
        register_regulatory_elements()
        resource = (self.root / files["map"], message.map.sha256)
        if resource != self._last_map:
            try:
                self.maps.register(read_map_resource(*resource))
            except Exception as error:
                errors[f"{key}.map"] = f"{type(error).__name__}: {error}"
                return from_proto(message)
            self._last_map = resource
        return from_proto(message, map_resources=self.maps)

    def _context(
        self, raw: Mapping[str, Any], errors: dict[str, str], *, metadata_only: bool = False
    ) -> SimulationContext:
        """Keep execution health available when an optional fact archive is damaged."""
        data = require_mapping(raw, "simulation_context")
        raw_facts = data.pop("facts", {})
        path = data.pop("arrays", None)
        if metadata_only:
            return SimulationContext(**data)
        try:
            facts = require_mapping(raw_facts, "facts")
            for key in facts:
                require_text(key, "fact name")
            if "arrays" in raw:
                with np.load(self.root / path, allow_pickle=False) as archive:
                    arrays = dict(archive)
                if facts.keys() & arrays.keys() or any(
                    a.dtype.kind not in "biuf" for a in arrays.values()
                ):
                    raise ValueError("duplicate or non-numeric simulation facts")
                facts.update(arrays)
        except Exception as error:
            errors["simulation_facts"] = str(error)
            facts = {}
        return SimulationContext(**data, facts=facts)

    def _case(
        self,
        row: Mapping[str, Any],
        source: SceneSource | OpenLoopDataList | None,
        *,
        source_error: str | None = None,
        metadata_only: bool = False,
    ) -> EvaluationCase:
        """Keep malformed optional evidence local to the metrics that consume it."""
        errors: dict[str, str] = {}
        try:
            files = {} if metadata_only else require_mapping(row.get("recording", {}), "recording")
        except ValueError as error:
            files = {}
            errors["recording"] = str(error)
        if "source_index" in files and "reference" in files:
            errors["reference"] = "use either reference or source_index"
            del files["reference"], files["source_index"]
        values: dict[str, Any] = {}
        if not metadata_only and "excluded_evaluators" in row:
            try:
                values["excluded_evaluators"] = _excluded_evaluators(row["excluded_evaluators"])
            except ValueError as error:
                errors["excluded_evaluators"] = str(error)
        if "simulation_context" in row:
            try:
                values["simulation_context"] = self._context(
                    row["simulation_context"], errors, metadata_only=metadata_only
                )
            except (TypeError, ValueError) as error:
                errors["simulation_context"] = str(error)
        for key in (
            "scene",
            "reference",
            "source_index",
            "planning_outputs",
            "control_outputs",
            "observations",
        ):
            if key not in files or _rejected_stream(key, errors):
                continue
            try:
                if key == "scene":
                    values["executed_scene"] = self._scene(files, errors, key)
                elif key == "reference":
                    values["reference_scene"] = self._scene(files[key], errors, key)
                elif key == "source_index":
                    if source_error is not None:
                        errors[key] = source_error
                        continue
                    if source is None:
                        raise ValueError("source_index requires a reference source")
                    values["reference_scene"] = source.get_scene(
                        require_int(files[key], key, minimum=0)
                    )
                elif key == "observations":
                    views: list[T4Scene | None] = []
                    for i, item in enumerate(files[key]):
                        observation = f"observations[{i}]"
                        try:
                            views.append(self._scene(item, errors, observation))
                        except Exception as error:
                            errors[observation] = f"{type(error).__name__}: {error}"
                            views.append(None)  # Preserve the indices of subsequent errors.
                    values["planning_scenes"] = tuple(views)
                elif key == "planning_outputs":
                    values[key] = decode_plan_file(self.root / files[key])
                else:
                    message = control_outputs_pb2.ControlOutputs.FromString(
                        (self.root / files[key]).read_bytes()
                    )
                    values[key] = ControlOutputs.from_proto(message, validate=False)
            except Exception as error:
                errors[key] = f"{type(error).__name__}: {error}"
        return EvaluationCase(
            case_id=row["id"],
            tags=row.get("tags", ()),
            status=row.get("status"),
            span_s=None if metadata_only else row.get("span_s"),
            errors=errors,
            **values,
        )

    def attempts(self) -> Iterator[EvaluationCase]:
        """Read terminal status and simulator metadata entirely from the index."""
        for row in self.index["cases"]:
            yield self._case(row, None, metadata_only=True)

    def __iter__(self) -> Iterator[EvaluationCase]:
        """Verify the immutable data-list selection once before serving referenced windows."""
        self.maps = MapResourceStore()
        self._last_map = None
        source: SceneSource | OpenLoopDataList | None = None
        source_error = None
        try:
            if "source" in self.index:
                try:
                    ref = self.index["source"]
                    if ("scene_source" in ref) == ("data_list" in ref):
                        raise ValueError("expected one reference data_list or scene_source")
                    if "scene_source" in ref:
                        source = SceneSource(self.root / ref["scene_source"])
                    else:
                        source = OpenLoopDataList.load(self.root / ref["data_list"])
                    if source.snapshot() != ref["identity"]:
                        raise ValueError("reference source changed since recording")
                except Exception as error:
                    source_error = f"{type(error).__name__}: {error}"
            for row in self.index["cases"]:
                yield self._case(row, source, source_error=source_error)
        finally:
            if source is not None:
                source.close()
