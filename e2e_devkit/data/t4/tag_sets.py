"""Recording-level tag sets: one source's time-ranged labels of one drive.

A tag set holds the labels one source gave a vehicle's drive, on the recording clock
(epoch ns). A Scene takes the sets whose ``vehicle_id`` is its own
``SceneMetadata.vehicle_id``; a Scene that states no vehicle takes none.

File format: one JSON file per drive (vehicle and day)::

    {"format": "t4_e2e_devkit.tag_set", "version": 1,
     "source": "auto_label", "taxonomy_version": "0.1", "vehicle_id": "vehicle-1",
     "producer": "classifier 2.3",
     "intervals": [{"start_ns": 0, "end_ns": 10000000000, "key_ns": 0,
                    "tags": [["lateral", "follow_lane"], ["event", "cruising"]]}]}

``producer`` and ``key_ns`` are optional; a reader refuses any other format or version.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from t4scene.data.tags import normalize_tags
from t4scene.data.timestamps import as_int64
from t4scene.protobuf import t4_scene_pb2

from e2e_devkit.common.errors import DevkitError, refusing

__all__ = [
    "TAG_SET_FORMAT",
    "TAG_SET_VERSION",
    "TagIndex",
    "TagInterval",
    "TagSet",
    "read_tag_set",
    "read_tag_sets",
    "write_tag_set",
]

TAG_SET_FORMAT = "t4_e2e_devkit.tag_set"
TAG_SET_VERSION = 1

#: Who made the labels: the SDK's ``SceneMetadata.ObjectAnnotationSource`` names in lower case.
SOURCES = tuple(
    name.lower()
    for name, number in t4_scene_pb2.SceneMetadata.ObjectAnnotationSource.items()
    if number != t4_scene_pb2.SceneMetadata.OBJECT_ANNOTATION_SOURCE_UNSPECIFIED
)


def _label(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty string without surrounding spaces")
    return value


@dataclass(slots=True)
class TagInterval:
    """Labels of ``[start_ns, end_ns)`` on the recording clock; ``end_ns == start_ns`` is
    one instant. ``tags`` are ``(key, value)`` pairs; the values' vocabulary is the source's."""

    start_ns: int
    end_ns: int
    tags: Sequence[tuple[str, str]]
    key_ns: Optional[int] = None

    def validate(self) -> None:
        start = as_int64(self.start_ns, "tag interval start_ns")
        end = as_int64(self.end_ns, "tag interval end_ns")
        if end < start:
            raise ValueError("tag interval end_ns must not precede start_ns")
        if self.key_ns is not None:
            key_ns = as_int64(self.key_ns, "tag interval key_ns")
            if not start <= key_ns <= end:
                raise ValueError("tag interval key_ns must lie within the interval")
        if not self.tags:
            raise ValueError("a tag interval needs at least one tag")
        seen = set()
        for pair in self.tags:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("tags must be (key, value) pairs")
            key, value = pair
            if ":" in _label(key, "tag key"):
                raise ValueError("a tag key must not contain ':'")
            _label(value, "tag value")
            if (key, value) in seen:
                raise ValueError(f"tag {key}:{value} listed twice in one interval")
            seen.add((key, value))

    def contains(self, time_ns: int) -> bool:
        if self.end_ns == self.start_ns:
            return time_ns == self.start_ns
        return self.start_ns <= time_ns < self.end_ns


@dataclass(slots=True)
class TagSet:
    """One source's labels of one drive, the tool and version in ``producer``; intervals
    may overlap and need no order."""

    source: str  # one of SOURCES
    taxonomy_version: str
    vehicle_id: str
    intervals: Sequence[TagInterval] = field(default_factory=list)
    producer: Optional[str] = None

    def validate(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"tag set source must be one of {', '.join(SOURCES)}")
        for name in ("taxonomy_version", "vehicle_id"):
            _label(getattr(self, name), f"tag set {name}")
        if self.producer is not None and not isinstance(self.producer, str):
            raise ValueError("tag set producer must be a string")
        for interval in self.intervals:
            if not isinstance(interval, TagInterval):
                raise ValueError("tag set intervals must be TagInterval objects")
            interval.validate()

    def to_json(self) -> dict:
        self.validate()
        result: dict = {
            "format": TAG_SET_FORMAT,
            "version": TAG_SET_VERSION,
            "source": self.source,
            "taxonomy_version": self.taxonomy_version,
            "vehicle_id": self.vehicle_id,
        }
        if self.producer is not None:
            result["producer"] = self.producer
        result["intervals"] = [_interval_json(i) for i in self.intervals]
        return result

    @classmethod
    def from_json(cls, data: Any) -> TagSet:
        """Decode and validate; refuses another format or version, and unknown or missing keys."""
        if not isinstance(data, dict) or data.get("format") != TAG_SET_FORMAT:
            raise ValueError(f"not a {TAG_SET_FORMAT} file")
        if data.get("version") != TAG_SET_VERSION:
            raise ValueError(f"unsupported {TAG_SET_FORMAT} version {data.get('version')!r}")
        body = {k: v for k, v in data.items() if k not in ("format", "version")}
        _keys(body, {"source", "taxonomy_version", "vehicle_id", "intervals"}, {"producer"})
        if not isinstance(body["intervals"], list):
            raise ValueError("tag set intervals must be a list")
        result = cls(
            body["source"],
            body["taxonomy_version"],
            body["vehicle_id"],
            [_interval_from_json(i) for i in body["intervals"]],
            body.get("producer"),
        )
        result.validate()
        return result


def _keys(data: Any, required: set[str], optional: set[str]) -> None:
    """Refuse a non-object, a missing required key, or a key beyond the known ones."""
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    if missing := required - set(data):
        raise ValueError(f"missing keys: {sorted(missing)}")
    if extra := set(data) - required - optional:
        raise ValueError(f"unknown keys: {sorted(extra)}")


def _interval_json(interval: TagInterval) -> dict:
    result: dict = {"start_ns": interval.start_ns, "end_ns": interval.end_ns}
    if interval.key_ns is not None:
        result["key_ns"] = interval.key_ns
    result["tags"] = [[key, value] for key, value in interval.tags]
    return result


def _interval_from_json(data: Any) -> TagInterval:
    _keys(data, {"start_ns", "end_ns", "tags"}, {"key_ns"})
    if not isinstance(data["tags"], list):
        raise ValueError("tag interval tags must be a list")
    return TagInterval(
        data["start_ns"],
        data["end_ns"],
        tuple(tuple(pair) if isinstance(pair, list) else pair for pair in data["tags"]),
        data.get("key_ns"),
    )


def write_tag_set(path: str | Path, tag_set: TagSet) -> None:
    """Write ``tag_set`` (validated) as one JSON file."""
    Path(path).write_text(json.dumps(tag_set.to_json(), indent=1) + "\n")


def read_tag_set(path: str | Path) -> TagSet:
    """One validated tag set file."""
    with refusing(path):
        return TagSet.from_json(json.loads(Path(path).read_text()))


def read_tag_sets(path: str | Path) -> list[TagSet]:
    """Every ``*.json`` under ``path`` as a validated TagSet, in path order.

    :raises DevkitError: when ``path`` holds none, or a file is not a tag set.
    """
    files = sorted(Path(path).rglob("*.json"))
    if not files:
        raise DevkitError(f"{path} holds no tag set (*.json)")
    return [read_tag_set(f) for f in files]


class TagIndex:
    """Tag sets indexed per vehicle for :meth:`anchor_tags`, built once.

    Intervals sit sorted by start beside the longest interval's length, so a query is two
    bisects and a filter instead of a scan of every interval. The index holds the sets as they
    are when it is built; a set changed afterwards needs a new index.
    """

    def __init__(self, tag_sets: Sequence[TagSet]) -> None:
        per_vehicle: dict[str, list[tuple[int, int, int, TagInterval]]] = {}
        ordinal = 0
        for tag_set in tag_sets:
            items = per_vehicle.setdefault(tag_set.vehicle_id, [])
            for interval in tag_set.intervals:
                items.append((interval.start_ns, interval.end_ns, ordinal, interval))
                ordinal += 1
        self._by_vehicle: dict[str, tuple[list[int], int, list]] = {}
        for vehicle_id, items in per_vehicle.items():
            if items:
                items.sort(key=lambda item: item[:3])
                self._by_vehicle[vehicle_id] = (
                    [item[0] for item in items],
                    max(item[1] - item[0] for item in items),
                    items,
                )

    def anchor_tags(self, vehicle_id: Optional[str], time_ns: int) -> tuple[str, ...]:
        """``key:value`` tags of the intervals of ``vehicle_id``'s sets that hold ``time_ns``
        (the SDK's anchor rule), first appearance first, once."""
        if vehicle_id is None:
            return ()
        entry = self._by_vehicle.get(vehicle_id)
        if entry is None:
            return normalize_tags([])
        starts, longest, items = entry
        # an interval holding the time starts in [time - longest, time]
        hits = [
            item
            for item in items[
                bisect_left(starts, time_ns - longest) : bisect_right(starts, time_ns)
            ]
            if item[3].contains(time_ns)
        ]
        hits.sort(key=lambda item: item[2])  # the sets' own order
        return normalize_tags(
            [f"{key}:{value}" for *_, interval in hits for key, value in interval.tags]
        )
