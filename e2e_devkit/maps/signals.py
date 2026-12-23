"""Lane signal selection following Autoware's lane-signal selection.

Select from the first mapped traffic-light group. Ignore UNKNOWN colors, prefer
arrows matching the lane direction, then circles, then any remaining element.
Within a priority use confidence, retaining source order for ties. Diagonal
up-left/up-right shapes neither match direction priority nor set the arrow flag,
as Autoware's selection does.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import numpy as np
from t4scene import Array, T4Scene
from t4scene.data.map import MapData
from t4scene.data.traffic_light import (
    SignalShape,
    SignalState,
    SignalStatus,
    TrafficLights,
)

from .native import TRAFFIC_LIGHT_SUBTYPE

if TYPE_CHECKING:
    from lanelet2.core import Lanelet, LaneletMap


#: A group's latest recognised colour within this long counts as its state.
LIGHT_MAX_AGE_NS = 500_000_000
#: Default age limit for each group when exporting a Scene or reading a simulator recording.
ROW_LIGHT_AGE_NS = 300_000_000

_ARROWS = frozenset(
    (
        SignalShape.LEFT_ARROW,
        SignalShape.RIGHT_ARROW,
        SignalShape.UP_ARROW,
        SignalShape.DOWN_ARROW,
        SignalShape.DOWN_LEFT_ARROW,
        SignalShape.DOWN_RIGHT_ARROW,
    )
)
_DIRECTIONS: dict[str | None, set[SignalShape]] = {
    "left": {SignalShape.LEFT_ARROW},
    "right": {SignalShape.RIGHT_ARROW},
    "straight": {SignalShape.UP_ARROW},
}


@dataclass(frozen=True)
class LaneSignal:
    """Selected color and arrow flag, plus the original status for evaluation.

    UNKNOWN includes missing/empty observations, as in Autoware. NO_SIGNAL
    means no mapped light. None marks masked input that cannot be selected
    without inventing values (ROS messages have no masks).
    """

    lane_id: int
    group_id: int | None
    state: SignalState | None
    status: SignalStatus | None = None
    is_arrow: bool | None = False


_GROUPS_BY_MAP: WeakKeyDictionary[LaneletMap, frozenset[int]] = WeakKeyDictionary()


def traffic_light_group_ids(data: MapData) -> frozenset[int]:
    """The IDs of the map's traffic-light regulatory elements, collected once per shared native map."""
    native = data.lanelet_map
    groups = _GROUPS_BY_MAP.get(native)
    if groups is None:
        groups = frozenset(
            element.id
            for element in native.regulatoryElementLayer
            if "subtype" in element.attributes
            and element.attributes["subtype"] == TRAFFIC_LIGHT_SUBTYPE
        )
        _GROUPS_BY_MAP[native] = groups
    return groups


def interpret_lane_signal(lane: Lanelet, lights: TrafficLights | None) -> LaneSignal:
    """Select the first mapped group's signal using Autoware's priority rules."""
    return _interpret(lane, lights, _group_index(lights), {})


def interpret_lane_signals(
    data: MapData, lights: TrafficLights | None, *, lane_ids: Iterable[int] | None = None
) -> dict[int, LaneSignal]:
    """Index observations once and select requested lanes, including route lanes."""
    groups = _group_index(lights)
    layer = data.lanelet_map.laneletLayer
    lanes = layer if lane_ids is None else (layer[int(identity)] for identity in lane_ids)
    result = {}
    cache: dict[tuple[int | None, str | None], LaneSignal] = {}
    for lane in lanes:
        if int(lane.id) not in result:
            result[int(lane.id)] = _interpret(lane, lights, groups, cache)
    return result


def _value(column: Array | None, position: int) -> Any:
    return None if column is None or np.ma.is_masked(column[position]) else column[position]


def _group_index(lights: TrafficLights | None) -> dict[int, int]:
    if lights is None:
        return {}
    lights.validate()
    if lights.group_ids is None:
        return {}
    # As with a group-ID keyed recognition map, the last duplicate row wins.
    return {int(identity): row for row, identity in enumerate(lights.group_ids)}


def _interpret(
    lane: Lanelet,
    lights: TrafficLights | None,
    groups: dict[int, int],
    cache: dict[tuple[int | None, str | None], LaneSignal],
) -> LaneSignal:
    identity = next(
        (
            int(reg.id)
            for reg in lane.regulatoryElements
            if "subtype" in reg.attributes and reg.attributes["subtype"] == TRAFFIC_LIGHT_SUBTYPE
        ),
        None,
    )
    direction = None
    if "turn_direction" in lane.attributes:
        direction = lane.attributes["turn_direction"]
    key = identity, direction
    if key not in cache:
        cache[key] = _select(int(lane.id), identity, direction, lights, groups)
    return replace(cache[key], lane_id=int(lane.id))


def select_element(
    direction: str | None,
    colors: Sequence[int | None],
    shapes: Sequence[int | None],
    confidences: Sequence[float | None],
) -> int | None:
    """The element whose light a lane takes, from one group's per-element values.

    UNKNOWN colours do not count; of the rest an arrow of the lane's turn direction
    (``"left"``, ``"right"``, ``"straight"``; any other direction matches shape UNKNOWN),
    else a circle, else any is preferred, and ties go to the highest confidence, the
    first among equals.

    :param colors, shapes, confidences: one value per element, ``None`` where masked.
    :return: the element's index; ``-1`` when none is lit; ``None`` when a value the choice
        needs is masked.
    """
    effective = []
    for position, color in enumerate(colors):
        if color is None:
            return None
        if color != SignalState.UNKNOWN:
            effective.append(position)
    if len(effective) < 2:
        return effective[0] if effective else -1
    matching_shapes = _DIRECTIONS.get(direction, {SignalShape.UNKNOWN})
    matching, circles = [], []
    for position in effective:
        shape = shapes[position]
        if shape is None:
            return None
        if shape in matching_shapes:
            matching.append(position)
        if shape == SignalShape.CIRCLE:
            circles.append(position)
    candidates = matching or circles or effective
    if len(candidates) == 1:
        return candidates[0]
    ranking = [confidences[p] for p in candidates]
    if any(value is None for value in ranking):
        return None
    # ROS confidences use float32; preserve ties.
    return candidates[int(np.argmax(np.asarray(ranking, dtype=np.float32)))]


def _select(
    lane_id: int,
    identity: int | None,
    direction: str | None,
    lights: TrafficLights | None,
    groups: dict[int, int],
) -> LaneSignal:
    if identity is None:
        return LaneSignal(lane_id, None, SignalState.NO_SIGNAL)
    if identity not in groups:
        return LaneSignal(lane_id, identity, SignalState.UNKNOWN)
    if lights is None or lights.element_offsets is None:
        raise ValueError("the frame has no traffic light rows")
    row = groups[identity]
    start, stop = map(int, lights.element_offsets[row : row + 2])
    values = [
        [None if column is None else _value(column, p) for p in range(start, stop)]
        for column in (lights.element_colors, lights.element_shapes, lights.element_confidences)
    ]
    chosen = select_element(direction, *values)
    if chosen is None:
        return LaneSignal(lane_id, identity, None, is_arrow=None)
    if chosen < 0:
        return LaneSignal(lane_id, identity, SignalState.UNKNOWN)
    if lights.element_colors is None:
        raise ValueError("a traffic light element has no colour")
    selected = start + chosen
    shape = _value(lights.element_shapes, selected)
    status = _value(lights.element_statuses, selected)
    return LaneSignal(
        lane_id,
        identity,
        SignalState(int(lights.element_colors[selected])),
        None if status is None else SignalStatus(int(status)),
        None if shape is None else shape in _ARROWS,
    )


def _column(values: Array | None, first: int, stop: int, unknown: float) -> np.ndarray:
    """``values[first:stop]`` with masked entries ``unknown``; all ``unknown`` for a column
    the Scene omits (an element's shape and confidence are optional)."""
    if values is None:
        return np.full(stop - first, unknown)
    return np.ma.filled(values[first:stop], unknown)


def recognised_lights(scene: T4Scene, row: int) -> dict:
    """``{group id: (colors, shapes, confidences)}`` of a window's row, by the node's rule: for
    each group, the latest observation with a recognised colour, at most 500 ms old and not
    after the row (``context_input_provider.cpp``, ``select_traffic_signals_at``).

    An observation is the elements of one group that share a stamp. The rows hold them as
    group entries, a group may appear in several entries of a row, and an entry's elements may
    carry different stamps; all are read, so a row of one message per group and a row of every
    message in its interval give the node's answer alike. On a stamp tie the later entry (the
    later received message) wins. An observation cannot appear in a row before its stamp,
    so only rows within the last 500 ms can contribute, including the boundary row.

    The node reads a message, which has no masks: an element's shape or confidence the Scene
    does not state reads as the message's default, UNKNOWN and 0.0, not as unknown-to-us.
    """
    sequence = scene.traffic_lights
    if sequence is None:
        return {}
    times = scene.timestamps_ns
    t = int(times[row])
    v = sequence.values
    groups = np.asarray(sequence.group_offsets)
    if v.element_offsets is None:
        return {}
    elements = np.asarray(v.element_offsets)
    best: dict = {}
    earliest = t - LIGHT_MAX_AGE_NS
    q = row
    while q >= 0 and int(times[q]) >= earliest:
        for g in reversed(range(int(groups[q]), int(groups[q + 1]))):
            e0, e1 = int(elements[g]), int(elements[g + 1])
            if e1 == e0:
                continue
            if v.element_colors is None or v.group_ids is None:
                raise ValueError("traffic light elements need colours and group IDs")
            # A Scene need not stamp its elements: the row's own time then.
            stamps = (
                np.full(e1 - e0, int(times[q]))
                if v.element_timestamps_ns is None
                else np.ma.filled(v.element_timestamps_ns[e0:e1], int(times[q])).astype(np.int64)
            )
            colors = np.ma.filled(v.element_colors[e0:e1], 0)
            gid = int(v.group_ids[g])
            for stamp in np.unique(stamps)[::-1]:
                if stamp > t:
                    continue
                if stamp < earliest or (gid in best and best[gid][0] >= stamp):
                    break
                at = stamps == stamp
                if (colors[at] != 0).any():
                    best[gid] = (
                        int(stamp),
                        (
                            colors[at],
                            _column(v.element_shapes, e0, e1, 0)[at],
                            _column(v.element_confidences, e0, e1, 0.0)[at],
                        ),
                    )
                    break
        q -= 1
    return {gid: seen for gid, (_, seen) in best.items()}


def lights_at(scene: T4Scene, row: int) -> TrafficLights | None:
    """What the lights of `scene` say at `row` as one frame of one entry per group:
    :func:`recognised_lights`, for :func:`interpret_lane_signals`. None without lights."""
    if scene.traffic_lights is None:
        return None
    seen = recognised_lights(scene, row)
    if not seen:
        return TrafficLights(
            group_ids=np.empty(0, np.int64),
            element_offsets=np.zeros(1, np.int64),
            element_colors=np.empty(0, np.int32),
        )
    sizes = [len(colors) for colors, _, _ in seen.values()]
    columns = [np.concatenate([part[i] for part in seen.values()]) for i in range(3)]
    return TrafficLights(
        group_ids=np.fromiter(seen, np.int64, len(seen)),
        element_offsets=np.r_[0, np.cumsum(sizes)].astype(np.int64),
        element_colors=columns[0],
        element_shapes=columns[1],
        element_confidences=columns[2],
    )
