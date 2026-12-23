"""Lane selection follows Autoware's rule, without inventing diagonal-arrow permissions."""

from dataclasses import FrozenInstanceError
from itertools import count

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, TrafficLight
from t4scene.data.map import MapData
from t4scene.data.traffic_light import SignalShape as Shape
from t4scene.data.traffic_light import SignalState as Color
from t4scene.data.traffic_light import SignalStatus as Status
from t4scene.data.traffic_light import TrafficLights

from e2e_devkit.maps.signals import interpret_lane_signal, interpret_lane_signals


def native_map(turns=("straight",), groups=(100,)):
    ids = count(1000)

    def line(xy):
        return LineString3d(next(ids), [Point3d(next(ids), x, y, 0) for x, y in xy])

    stop = line([(0, -3), (0, 3)])
    bulb = line([(0, 4), (0, 5)])
    controls = [
        TrafficLight(identity, {"subtype": "traffic_light"}, [bulb], stop) for identity in groups
    ]
    native = LaneletMap()
    lanes = []
    for i, turn in enumerate(turns):
        lane = Lanelet(
            10 + i,
            line([(-10, i * 6 + 3), (10, i * 6 + 3)]),
            line([(-10, i * 6 - 3), (10, i * 6 - 3)]),
        )
        if turn is not None:
            lane.attributes["turn_direction"] = turn
        for control in controls:
            lane.addRegulatoryElement(control)
        native.add(lane)
        lanes.append(lane)
    return MapData(native, scope="full", has_elevation=True), lanes


def element(color=Color.RED, shape=Shape.CIRCLE, status=Status.ON, confidence=0.8, time=50):
    return color, shape, status, confidence, time


def observations(*groups, batch_time=100):
    rows = [value for _, values in groups for value in values]

    def column(index, dtype):
        values = [row[index] for row in rows]
        return np.ma.array(
            [0 if value is None else value for value in values],
            mask=[value is None for value in values],
            dtype=dtype,
        )

    return TrafficLights(
        group_ids=np.array([identity for identity, _ in groups], dtype=np.int64),
        element_offsets=np.cumsum([0, *[len(values) for _, values in groups]], dtype=np.int64),
        element_colors=column(0, np.int32),
        element_shapes=column(1, np.int32),
        element_statuses=column(2, np.int32),
        element_confidences=column(3, np.float64),
        element_timestamps_ns=column(4, np.int64),
        timestamp_ns=batch_time,
    )


def test_selected_signal_is_small_immutable_and_preserves_status():
    _, (lane,) = native_map()
    raw = observations((100, [element()]))
    result = interpret_lane_signal(lane, raw)
    assert result.lane_id == lane.id and result.group_id == 100
    assert result.state == Color.RED and result.status == Status.ON
    assert result.is_arrow is False
    with pytest.raises(FrozenInstanceError):
        result.state = Color.GREEN


@pytest.mark.parametrize("direction", ["straight", "left", "right"])
@pytest.mark.parametrize(
    "shape,directions",
    [
        (Shape.LEFT_ARROW, ("left",)),
        (Shape.RIGHT_ARROW, ("right",)),
        (Shape.UP_ARROW, ("straight",)),
        (Shape.UP_LEFT_ARROW, ()),
        (Shape.UP_RIGHT_ARROW, ()),
    ],
)
def test_matching_arrows_precede_higher_confidence_circle(direction, shape, directions):
    _, (lane,) = native_map((direction,))
    raw = observations((100, [element(confidence=1), element(Color.GREEN, shape, confidence=0.1)]))
    result = interpret_lane_signal(lane, raw)
    matches = direction in directions
    assert result.state == (Color.GREEN if matches else Color.RED)
    assert result.is_arrow is matches
    assert raw.element_colors.tolist() == [Color.RED, Color.GREEN]


@pytest.mark.parametrize("status", [Status.ON, Status.OFF, Status.FLASHING, Status.UNKNOWN, None])
def test_single_element_bypasses_direction_and_status_filter(status):
    _, (lane,) = native_map(("left",))
    result = interpret_lane_signal(
        lane, observations((100, [element(Color.GREEN, Shape.RIGHT_ARROW, status)]))
    )
    assert result.state == Color.GREEN and result.is_arrow
    assert result.status == status


@pytest.mark.parametrize("direction", ["left", "straight", None])
def test_unknown_color_is_ignored_before_priority_selection(direction):
    _, (lane,) = native_map((direction,))
    raw = observations((100, [element(Color.UNKNOWN, Shape.LEFT_ARROW), element()]))
    assert interpret_lane_signal(lane, raw).state == Color.RED


def test_confidence_and_first_tie_win_even_with_different_statuses():
    _, (lane,) = native_map(("left",))
    red = element(Color.RED, Shape.LEFT_ARROW, Status.OFF, 0.9)
    green = element(Color.GREEN, Shape.LEFT_ARROW, Status.FLASHING, 0.8)
    result = interpret_lane_signal(lane, observations((100, [green, red])))
    assert result.state == Color.RED and result.status == Status.OFF
    green = element(Color.GREEN, Shape.LEFT_ARROW, Status.FLASHING, 0.9)
    assert interpret_lane_signal(lane, observations((100, [green, red]))).state == Color.GREEN
    assert interpret_lane_signal(lane, observations((100, [red, green]))).state == Color.RED


def test_no_direction_uses_unknown_shape_then_circle_then_confidence():
    _, (lane,) = native_map((None,))
    raw = observations((100, [element(), element(Color.GREEN, Shape.UNKNOWN, confidence=0.1)]))
    assert interpret_lane_signal(lane, raw).state == Color.GREEN
    raw = observations((100, [element(), element(Color.GREEN, Shape.LEFT_ARROW, confidence=1)]))
    assert interpret_lane_signal(lane, raw).state == Color.RED
    raw = observations(
        (
            100,
            [
                element(Color.RED, Shape.LEFT_ARROW, confidence=0.1),
                element(Color.GREEN, Shape.RIGHT_ARROW),
            ],
        )
    )
    assert interpret_lane_signal(lane, raw).state == Color.GREEN


def test_only_first_map_group_is_used_in_map_order():
    _, (lane,) = native_map(("left",), (101, 100))
    raw = observations((100, [element(Color.GREEN, Shape.LEFT_ARROW)]), (101, [element()]))
    result = interpret_lane_signal(lane, raw)
    assert result.group_id == 101 and result.state == Color.RED
    assert interpret_lane_signal(lane, observations((100, [element()]))).state == Color.UNKNOWN


def test_missing_empty_unknown_and_no_signal():
    _, (lane,) = native_map()
    for raw in [
        None,
        observations(),
        observations((100, [])),
        observations((100, [element(Color.UNKNOWN)])),
    ]:
        result = interpret_lane_signal(lane, raw)
        assert result.state == Color.UNKNOWN and not result.is_arrow
    _, (lane,) = native_map(groups=())
    assert interpret_lane_signal(lane, None).state == Color.NO_SIGNAL


def test_masks_do_not_invent_confidence_or_shape():
    _, (lane,) = native_map()
    raw = observations((100, [element(confidence=None), element(Color.GREEN)]))
    assert interpret_lane_signal(lane, raw).state is None
    raw = observations((100, [element(shape=None)]))
    result = interpret_lane_signal(lane, raw)
    assert result.state == Color.RED and result.is_arrow is None
    raw = observations((100, [element(shape=None), element(Color.GREEN)]))
    assert interpret_lane_signal(lane, raw).state is None
    raw = observations((100, [element(None)]))
    assert interpret_lane_signal(lane, raw).state is None


def test_duplicate_observation_group_uses_last_row():
    _, (lane,) = native_map()
    raw = observations((100, [element()]), (100, [element(Color.GREEN)]))
    assert interpret_lane_signal(lane, raw).state == Color.GREEN


def test_batch_and_route_reuse_same_selection_and_validate_once(monkeypatch):
    data, lanes = native_map(("straight", "left"))
    raw = observations((100, [element(), element(Color.GREEN, Shape.LEFT_ARROW)]))
    original = TrafficLights.validate
    calls = []

    def counted(self):
        calls.append(self)
        return original(self)

    monkeypatch.setattr(TrafficLights, "validate", counted)
    route = [lanes[1].id, lanes[0].id, lanes[1].id]
    signals = interpret_lane_signals(data, raw, lane_ids=route)
    assert len(calls) == 1
    assert [signals[identity].state for identity in route] == [Color.GREEN, Color.RED, Color.GREEN]
    for lane in lanes:
        assert signals[lane.id] == interpret_lane_signal(lane, raw)


def test_batch_reuses_shared_group_and_direction(monkeypatch):
    import e2e_devkit.maps.signals as module

    data, lanes = native_map(("left", "left", "straight"))
    raw = observations((100, [element(), element(Color.GREEN, Shape.LEFT_ARROW)]))
    select = module._select
    calls = []

    def counted(*args):
        calls.append(args)
        return select(*args)

    monkeypatch.setattr(module, "_select", counted)
    result = interpret_lane_signals(data, raw)
    assert len(calls) == 2
    assert [result[lane.id].state for lane in lanes] == [Color.GREEN, Color.GREEN, Color.RED]
    assert [result[lane.id].lane_id for lane in lanes] == [lane.id for lane in lanes]


def test_confidence_ties_use_ros_float32_precision():
    _, (lane,) = native_map()
    raw = observations(
        (100, [element(Color.GREEN, confidence=0.5), element(Color.RED, confidence=0.500000001)])
    )
    assert interpret_lane_signal(lane, raw).state == Color.GREEN


@pytest.mark.parametrize("shape", [Shape.UP_LEFT_ARROW, Shape.UP_RIGHT_ARROW])
def test_selected_upward_diagonal_matches_native_non_arrow_flag(shape):
    _, (lane,) = native_map()
    result = interpret_lane_signal(lane, observations((100, [element(Color.GREEN, shape)])))
    assert result.state == Color.GREEN and result.is_arrow is False


@pytest.mark.parametrize(
    "green_stamp_ns, at_600_ms", [(100_000_000, Color.GREEN), (99_999_999, Color.UNKNOWN)]
)
def test_lights_at_gives_the_latest_recognised_colour_within_half_a_second(
    green_stamp_ns, at_600_ms
):
    from types import SimpleNamespace

    from t4scene.data.traffic_light import TrafficLightSequence

    from e2e_devkit.maps.signals import lights_at

    ns = 100_000_000
    data, (lane,) = native_map()
    rows = [
        observations((100, [element(Color.RED, time=0)]), batch_time=0),
        observations((100, [element(Color.GREEN, time=green_stamp_ns)]), batch_time=ns),
        observations((100, [element(Color.UNKNOWN, time=2 * ns)]), batch_time=2 * ns),
        None,
        None,
        None,
        None,
        None,
    ]
    scene = SimpleNamespace(
        timestamps_ns=np.arange(8) * ns, traffic_lights=TrafficLightSequence.from_frames(rows)
    )
    # The colour-less message of row 2 does not replace the green of row 1 ...
    assert interpret_lane_signals(data, lights_at(scene, 3))[lane.id].state == Color.GREEN
    # ... which still counts at exactly 500 ms but expires one nanosecond later.
    assert interpret_lane_signals(data, lights_at(scene, 6))[lane.id].state == at_600_ms
    assert interpret_lane_signals(data, lights_at(scene, 7))[lane.id].state == Color.UNKNOWN
    assert lights_at(SimpleNamespace(traffic_lights=None), 3) is None
