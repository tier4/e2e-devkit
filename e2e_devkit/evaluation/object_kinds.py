"""The one mapping from an SDK ``PerceptionLabelV1`` to the kind of object the evaluators judge.

Every evaluator, the PDM scorer and the road-user judges alike, reads a category through this
mapping and nothing else. A motorcycle is a vehicle everywhere. In PDM the kind only decides
membership of ``AGENT_TYPES`` (an at-fault collision scores 0.0 against an agent, 0.5 against a
static object) and which tracks may associate in time; the road-user judges keep vehicles,
bicycles and pedestrians.
"""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

_VEHICLES = (
    PerceptionLabelV1.VEHICLE,
    PerceptionLabelV1.CAR,
    PerceptionLabelV1.TRUCK,
    PerceptionLabelV1.BUS,
    PerceptionLabelV1.MOTORCYCLE,
    PerceptionLabelV1.TRAILER,
)

#: Every category -> its kind; whatever is no vehicle, bicycle or pedestrian is a generic object.
OBJECT_KIND = MappingProxyType(
    {
        **dict.fromkeys(PerceptionLabelV1, TrackedObjectType.GENERIC_OBJECT),
        **dict.fromkeys(_VEHICLES, TrackedObjectType.VEHICLE),
        PerceptionLabelV1.BICYCLE: TrackedObjectType.BICYCLE,
        PerceptionLabelV1.PEDESTRIAN: TrackedObjectType.PEDESTRIAN,
    }
)
#: The kinds of the road users: the agents of PDM and the targets of the road-user judges.
ROAD_USER_KINDS = frozenset(
    {TrackedObjectType.VEHICLE, TrackedObjectType.BICYCLE, TrackedObjectType.PEDESTRIAN}
)
#: The road-user categories -> kind, and the categories of the vehicle kind.
ROAD_USER_TYPES: Mapping[int, TrackedObjectType] = MappingProxyType(
    {category: kind for category, kind in OBJECT_KIND.items() if kind in ROAD_USER_KINDS}
)
VEHICLE_CATEGORIES = tuple(int(category) for category in _VEHICLES)
#: The road-user kinds in the order a tie of ``track_kinds`` goes (by name).
_TIE_ORDER = tuple(sorted(ROAD_USER_KINDS, key=lambda kind: kind.name))
_ROAD_CATEGORIES = np.array(sorted(ROAD_USER_TYPES), dtype=np.int64)
_TIE_INDEX = np.array(
    [_TIE_ORDER.index(ROAD_USER_TYPES[int(c)]) for c in _ROAD_CATEGORIES], dtype=np.int64
)

_KIND_OF_VALUE = np.full(
    max(PerceptionLabelV1) + 1, int(TrackedObjectType.GENERIC_OBJECT), np.int64
)
for _category, _kind in OBJECT_KIND.items():
    _KIND_OF_VALUE[_category] = int(_kind)


def track_kinds(column: ArrayLike, labels: ArrayLike, count: int) -> np.ndarray:
    """``int(TrackedObjectType)`` of each of ``count`` tracks, shape `(count,)`.

    ``labels`` are the public categories of the observations and ``column`` the track index of
    each observation (both `(N,)`). A track gets its most frequent road-user kind; a tie goes to
    the first kind by name. A track without a road-user observation is a generic object.
    """
    column, labels = np.asarray(column, dtype=np.int64), np.asarray(labels, dtype=np.int64)
    road = np.isin(labels, _ROAD_CATEGORIES)
    votes = np.zeros((count, len(_TIE_ORDER)), dtype=np.int64)
    np.add.at(votes, (column[road], _TIE_INDEX[np.searchsorted(_ROAD_CATEGORIES, labels[road])]), 1)
    chosen = np.array([int(kind) for kind in _TIE_ORDER], dtype=np.int64)[votes.argmax(axis=1)]
    return np.where(votes.any(axis=1), chosen, int(TrackedObjectType.GENERIC_OBJECT))


def object_kinds(labels: np.ndarray | None) -> np.ndarray:
    """``int(TrackedObjectType)`` of each public category in ``labels``.

    A missing or invalid category raises ValueError.
    """
    if labels is None or np.ma.getmaskarray(labels).any():
        raise ValueError("scoring requires known object categories")
    values = np.asarray(labels)
    if values.dtype.kind not in "iu" or not np.isin(values, list(PerceptionLabelV1)).all():
        raise ValueError("scoring requires valid public object categories")
    return _KIND_OF_VALUE[values]
