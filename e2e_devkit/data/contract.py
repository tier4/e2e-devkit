"""The Source contract: the optional capabilities a job finds on the Source it reads Scenes from.

A Source is any object with ``len(source)``, ``get_scene(index, fields=...)`` and ``close()``
(``data.t4.source.SceneSource`` is the devkit's own). ``sample_metadata(index)`` is optional:
without it, the open-loop reader takes the returned Scene's metadata. The runtime-checkable
protocols below name the other capabilities a job uses when a Source offers them; one it does
not offer is simply not used. A Driver's capabilities are in ``drivers.contract``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from t4scene import T4Scene
from t4scene.protobuf import t4_scene_pb2 as pb


@runtime_checkable
class RecordingSource(Protocol):
    """A Source that assigns every sample to a recording, for multi-rank evaluation."""

    def sample_recording_id(self, index: int) -> str | None: ...


@runtime_checkable
class SnapshotSource(Protocol):
    """A Source that fingerprints the dataset as it opened it.

    Ranks compare the fingerprints to tell that they read the same content. Results from a Source
    without it are merged on case coverage alone.
    """

    def snapshot(self) -> str: ...


@runtime_checkable
class IndexedMapSource(Protocol):
    """A Source with indexed map identities and map-only reads on its reader thread."""

    def sample_map_key(self, index: int) -> str | None: ...

    def get_scene(self, index: int, *, fields: set[str]) -> T4Scene: ...


@runtime_checkable
class OsmResourceSource(Protocol):
    """A Source that can locate a window's stored OSM without preparing the Python map."""

    def osm_resource(self, scene_id: str) -> pb.MapResource | None: ...


@runtime_checkable
class MapPrefetchLimit(Protocol):
    """An optional bound on the distinct maps that a Source, or a Driver, can keep warmed."""

    @property
    def map_prefetch_limit(self) -> int | None: ...
