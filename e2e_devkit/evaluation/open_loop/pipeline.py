"""Bounded CPU work alongside the rank's model inference.

The reader owns Source creation, window reads, close and input preparation. Native
map warmup uses map-only Scenes already read by this thread. Sources must return Scenes
whose arrays and maps remain valid and read-only after the next read. The main thread
owns inference; an ordered worker scores and writes results.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache, partial
from itertools import groupby
from typing import TYPE_CHECKING, Any

from t4scene import SceneMetadata, T4Scene

from e2e_devkit.common.launch import input_record, shard
from e2e_devkit.common.validation import require_int
from e2e_devkit.data.contract import (
    IndexedMapSource,
    MapPrefetchLimit,
    RecordingSource,
    SnapshotSource,
)
from e2e_devkit.drivers.contract import PreparesMaps
from e2e_devkit.evaluation.base.episode_evaluator import PlanningRecordRequirements
from e2e_devkit.evaluation.base.evaluator import EvaluatorRequirements, validated_span_s
from e2e_devkit.evaluation.evaluators.aggregation import tag_groups
from e2e_devkit.evaluation.runtime import construction
from e2e_devkit.evaluation.runtime.construction import metadata

from .policy import CaseOptions
from .runner import OpenLoopCase

if TYPE_CHECKING:
    from e2e_devkit.drivers.contract import Driver

    from .config import SceneOpenLoopConfig

_LOG = logging.getLogger(__name__)
_MAP_LOOKAHEAD = 4

#: One loaded sample: its case (None when unreadable), info, evaluator names and read error.
Loaded = tuple[OpenLoopCase | None, dict[str, Any], tuple[str, ...], str | None]


def _shard(
    source: Any,
    rank: int,
    world_size: int,
    map_key: Callable[[int], str | None] | None = None,
) -> list[int]:
    """Assign whole recordings to ranks, retaining the Source order within a recording."""
    indices = list(range(len(source)))
    if not isinstance(source, RecordingSource):
        if world_size == 1:
            return indices
        raise ValueError("parallel jobs require a Source with sample_recording_id(index)")
    recordings = [source.sample_recording_id(i) for i in indices]
    if world_size == 1 and not all(recordings):
        return indices
    if not all(isinstance(recording, str) and recording for recording in recordings):
        raise ValueError("every sample requires a nonempty recording_id")
    if map_key is None:
        map_key = source.sample_map_key if isinstance(source, IndexedMapSource) else lambda _: None
    map_keys = [map_key(i) for i in indices]
    return shard(indices, rank, world_size, group=lambda i: (map_keys[i] or "", recordings[i]))


class _MapPreloader:
    """Read map-only Scenes on the Source thread and warm native maps ahead."""

    def __init__(
        self,
        indices: Sequence[int],
        keys: Mapping[int, str | None],
        read_map: Callable[[int], T4Scene],
        prepare_map: Callable[[T4Scene], None],
        pool: ThreadPoolExecutor,
        limit: int,
    ) -> None:
        self.read_map = read_map
        self.prepare_map = prepare_map
        self.pool = pool
        self.pending: dict[str, Future[None]] = {}
        self.warned: set[str] = set()
        self.lookahead: dict[int, dict[str, int]] = {}
        runs = [(key, next(run)) for key, run in groupby(indices, key=keys.__getitem__) if key]
        upcoming: OrderedDict[str, int] = OrderedDict()
        for key, index in reversed(runs):
            upcoming[key] = index
            upcoming.move_to_end(key, last=False)
            if len(upcoming) > limit:
                upcoming.popitem()
            self.lookahead[index] = dict(upcoming)

    def _warn(self, key: str, index: int, error: Exception) -> None:
        """Log a failed speculation once for this map."""
        if key not in self.warned:
            self.warned.add(key)
            _LOG.warning(
                "Could not prewarm map %s (source index %s): %s: %s",
                key,
                index,
                type(error).__name__,
                error,
            )

    def before_read(self, index: int) -> None:
        """Advance lookahead at a map transition and wait for the current map's preparation."""
        upcoming = self.lookahead.get(index)
        if upcoming is None:
            return
        for key in self.pending.keys() - upcoming.keys():
            self.pending.pop(key).cancel()
        for key, representative in upcoming.items():
            if key in self.pending:
                continue
            try:
                scene = self.read_map(representative)
                if scene.map is not None:
                    self.pending[key] = self.pool.submit(self.prepare_map, scene)
            except Exception as error:
                self._warn(key, representative, error)
        key = next(iter(upcoming))
        if key in self.pending:
            try:
                self.pending[key].result()
            except Exception as error:
                self._warn(key, index, error)


class ScenePrefetcher:
    """One outstanding batch, with Source lifetime confined to one thread."""

    def __init__(
        self,
        config: SceneOpenLoopConfig,
        requirements: Mapping[str, EvaluatorRequirements | PlanningRecordRequirements],
        *,
        map_workers: int = 0,
    ) -> None:
        self.config = config
        self.fields: dict[str, frozenset[str]] = {}
        self.history_fields: frozenset[str] = frozenset()
        for name, required in requirements.items():
            scene = required.planning_scene
            self.fields[name] = scene.requested_fields if scene is not None else frozenset()
            # An unscored anchor can provide the previous plan for a later score.
            if (
                isinstance(required, PlanningRecordRequirements)
                and required.previous_interval_ns is not None
            ):
                self.history_fields |= self.fields[name]
        self.driver_fields: frozenset[str] = (
            frozenset()
        )  # the Driver's requested fields, set once it is built
        self.source: Any = None
        self.policy: Callable[[SceneMetadata], CaseOptions] = lambda _: CaseOptions()
        self.span_policy: Callable[[SceneMetadata, int], float | None] | None = None
        self.reader = ThreadPoolExecutor(1, thread_name_prefix="scene-reader")
        self.map_workers = map_workers
        self._map_pool: ThreadPoolExecutor | None = None
        self._map_key: Callable[[int], str | None] | None = None

    def _open(self) -> list[int]:
        if self.config.case_policy is not None:
            self.policy = construction.factory(self.config.case_policy)
            if not callable(self.policy):
                raise TypeError("case_policy factory must return a callable")
        if self.config.span_policy is not None:
            self.span_policy = construction.factory(self.config.span_policy)
            if not callable(self.span_policy):
                raise TypeError("span_policy factory must return a callable")
        self.source = construction.factory(self.config.source)  # type: ignore[arg-type]
        if self.map_workers and isinstance(self.source, IndexedMapSource):
            self._map_key = cache(self.source.sample_map_key)
        source: Any = self.source
        self.input = input_record(
            source.snapshot() if isinstance(source, SnapshotSource) else None,
            len(source),
        )
        return _shard(self.source, self.config.rank, self.config.world_size, self._map_key)

    def __enter__(self) -> ScenePrefetcher:
        try:
            self.indices = self.reader.submit(self._open).result()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_: object) -> None:
        try:
            if self.source is not None:
                # Queued after any pending read, on the same worker.
                self.reader.submit(self._close).result()
        finally:
            self.reader.shutdown(wait=True, cancel_futures=True)

    def on_reader(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run `fn(*args)` on the reader thread, after any read in flight, and return its result."""
        return self.reader.submit(fn, *args).result()

    def _close(self) -> None:
        """Finish native map tasks before closing the Source on its owning thread."""
        if self._map_pool is not None:
            self._map_pool.shutdown(wait=True, cancel_futures=True)
        self.source.close()

    def _options(self, options: CaseOptions) -> tuple[tuple[str, ...], dict[str, str | None]]:
        """The evaluators and the output name that a policy chose; an invalid choice raises."""
        if not isinstance(options, CaseOptions):
            raise TypeError("case_policy must return CaseOptions")
        # Recording-only jobs still use the display name, but select no metrics.
        names = (
            tuple(self.fields)
            if options.evaluators is None or not self.fields
            else options.evaluators
        )
        unknown = set(names) - self.fields.keys()
        if unknown:
            raise ValueError(f"case_policy selected unknown evaluators: {sorted(unknown)}")
        return names, {"output_name": options.output_name}

    def _load(self, indices: Sequence[int], preloader: _MapPreloader | None) -> list[Loaded]:
        loaded: list[Loaded] = []
        for index in indices:
            if preloader is not None:
                preloader.before_read(index)
            info: dict[str, Any] = {"case_id": str(index), "tags": [], "source_index": index}
            names = tuple(self.fields)
            try:
                selected = (
                    self.source.sample_metadata(index)
                    if hasattr(self.source, "sample_metadata")
                    else None
                )
            except Exception as error:
                loaded.append((None, info, names, f"{type(error).__name__}: {error}"))
                continue
            if selected is not None:
                info.update(metadata(selected))
                if self.config.tag_groups:
                    # Known before the read, so a case whose policy or read fails is still grouped.
                    info["groups"] = tag_groups(selected, self.config.tag_groups)
                try:
                    options = self.policy(selected)
                except Exception as error:
                    loaded.append((None, info, names, f"{type(error).__name__}: {error}"))
                    continue
                names, reporting = self._options(options)
                info.update(reporting)
            fields = self.driver_fields.union(
                self.history_fields, *(self.fields[name] for name in names)
            )
            if self.config.recording == "portable":
                # Preserve the public evidence needed to score a different metric later.
                fields |= {"ego", "map", "route", "annotations", "traffic_lights"}
            if self.config.visualize != "none":
                fields |= {"ego", "map", "annotations"}
            try:
                scene = self.source.get_scene(index, fields=fields)
            except Exception as error:
                loaded.append((None, info, names, f"{type(error).__name__}: {error}"))
                continue
            if selected is not None and scene.scene_metadata != selected:
                raise ValueError("Source sample_metadata differs from Scene metadata")
            info.update(metadata(scene.scene_metadata))
            if self.config.tag_groups:
                info["groups"] = tag_groups(scene.scene_metadata, self.config.tag_groups)
            info["frame_time_ns"] = int(scene.timestamps_ns[scene.current_index])
            if scene.frame_indices is not None:
                info["frame_index"] = int(scene.frame_indices[scene.current_index])
            if selected is None:
                try:
                    options = self.policy(scene.scene_metadata)
                except Exception as error:
                    loaded.append((None, info, names, f"{type(error).__name__}: {error}"))
                    continue
                names, reporting = self._options(options)
                info.update(reporting)
            if self.span_policy is not None:
                try:
                    span = validated_span_s(
                        self.span_policy(scene.scene_metadata, info["frame_time_ns"])
                    )
                except Exception as error:
                    loaded.append((None, info, names, f"{type(error).__name__}: {error}"))
                    continue
                if span is not None:
                    info["span_s"] = span
            case = OpenLoopCase(
                case_id=str(info["case_id"]),
                scene=scene,
                evaluators=names,
                span_s=info.get("span_s"),
            )
            loaded.append((case, info, names, None))
        return loaded

    def __iter__(self) -> Iterator[list[Loaded]]:
        for loaded, _ in self.batches():
            yield loaded

    def _load_batch(
        self,
        indices: Sequence[int],
        prepare: Callable[[list[OpenLoopCase | None]], Any] | None,
        preloader: _MapPreloader | None,
    ) -> tuple[list[Loaded], Any]:
        loaded = self._load(indices, preloader)
        prepared = None if prepare is None else prepare([case for case, _, _, _ in loaded])
        return loaded, prepared

    def _map_preloader(self, driver: Driver | None) -> _MapPreloader | None:
        """Open native map warming when the Source and Driver opt in."""
        if not self.map_workers or driver is None:
            return None
        if (
            "map" not in self.driver_fields
            or not isinstance(self.source, IndexedMapSource)
            or not isinstance(driver, PreparesMaps)
            or self._map_key is None
        ):
            _LOG.warning(
                "Rank %s uses the ordered reader without map warming. A compatible Source "
                "and driver requesting indexed maps are required.",
                self.config.rank,
            )
            return None
        keys = {index: self._map_key(index) for index in self.indices}
        if not any(keys.values()):
            return None
        limits = [
            component.map_prefetch_limit
            for component in (self.source, driver)
            if isinstance(component, MapPrefetchLimit)
        ]
        limit = min(
            require_int(value, "map_prefetch_limit", minimum=1)
            for value in (_MAP_LOOKAHEAD, *limits)
            if value is not None
        )
        if self._map_pool is None:
            self._map_pool = ThreadPoolExecutor(self.map_workers, thread_name_prefix="scene-map")
        return _MapPreloader(
            self.indices,
            keys,
            partial(self.source.get_scene, fields={"map"}),
            driver.prepare_map,
            self._map_pool,
            limit,
        )

    def batches(
        self,
        prepare: Callable[[list[OpenLoopCase | None]], Any] | None = None,
        *,
        driver: Driver | None = None,
    ) -> Iterator[tuple[list[Loaded], Any]]:
        """Prefetch one batch, including optional CPU input preparation."""
        size = self.config.batch_size
        if not self.indices:
            return
        preloader = self.reader.submit(self._map_preloader, driver).result()
        pending = self.reader.submit(self._load_batch, self.indices[:size], prepare, preloader)
        for offset in range(0, len(self.indices), size):
            batch = pending.result()
            if offset + size < len(self.indices):
                pending = self.reader.submit(
                    self._load_batch,
                    self.indices[offset + size : offset + 2 * size],
                    prepare,
                    preloader,
                )
            yield batch
