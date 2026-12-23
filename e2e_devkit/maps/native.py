"""Reads of Lanelet2 primitives, the type vocabularies that select map elements, and the per-map cache."""

import threading
from collections import OrderedDict
from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np

#: How many maps a process keeps prepared geometry of (every per-map cache of the evaluators).
MAP_CACHE_SIZE = 10

#: Line-string types that are physical road borders.
BORDER_TYPES = frozenset({"road_border", "curbstone"})
#: Area subtypes that are drivable ground.
AREA_SUBTYPES = frozenset({"intersection", "road", "parking_access"})
#: Lanelet subtype of a pedestrian crossing.
CROSSWALK_SUBTYPE = "crosswalk"
#: Regulatory-element subtype of a traffic light.
TRAFFIC_LIGHT_SUBTYPE = "traffic_light"


def attribute(obj: Any, name: str, default: Any = None) -> Any:
    """A native element's attribute, `default` when it has none."""
    return obj.attributes[name] if name in obj.attributes else default  # noqa: SIM401 -- native map has no get()


def points(line: Any) -> np.ndarray:
    """Native polyline -> [P,3] map coordinates, metres."""
    return np.array([(p.x, p.y, p.z) for p in line], dtype=np.float64).reshape(-1, 3)


def per_map[T](function: Callable[..., T]) -> Callable[..., T]:
    """Cache `function(data, *args)` by the native map of `data` and `args`, for the last `MAP_CACHE_SIZE` entries.

    Registrations of one immutable native map share the result, which stays read-only by convention.

    Safe across threads (the open-loop job prepares maps on a pool while it scores): the cache is
    read and written under a lock, and the value is built outside it, so maps build in parallel;
    threads that miss one key together build it twice and share the first stored.
    """
    cache: OrderedDict[tuple[Any, ...], T] = OrderedDict()
    lock = threading.Lock()

    @wraps(function)
    def cached(data: Any, *args: Any) -> T:
        key = (data.lanelet_map, *args)
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        value = function(data, *args)
        with lock:
            value = cache.setdefault(key, value)
            cache.move_to_end(key)
            while len(cache) > MAP_CACHE_SIZE:
                cache.popitem(last=False)
        return value

    return cached
