"""Selective geometry packing preserves scores, padding and input validation; the behavior judges take one standstill speed by name."""

import json

import numpy as np
import pytest
import torch
from t4scene.data.ego import planar_pose_3d
from t4scene.data.route import RouteSequence

from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput
from e2e_devkit.evaluation.evaluators.behavior.lane_change import LaneChangeEvaluator
from e2e_devkit.evaluation.evaluators.behavior.lane_follow import LaneFollowEvaluator
from e2e_devkit.evaluation.evaluators.behavior.simple_turn import SimpleTurnEvaluator
from e2e_devkit.evaluation.evaluators.behavior.stop_line import StopLineEvaluator
from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot import StopOvershootEvaluator
from e2e_devkit.evaluation.runtime.artifacts import encode
from tests.fixtures.open_loop import prediction, scene
from tests.fixtures.plans import ego_plan, plan_of


@pytest.fixture
def geometry_scene():
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData
    from t4scene.data.route import RouteData, RouteSegment

    identities = iter(range(1, 10000))

    def line(xy):
        return LineString3d(
            next(identities),
            [Point3d(next(identities), x, y, 0) for x, y in xy],
            {"type": "line_thin"},
        )

    native = LaneletMap()
    lane = Lanelet(
        next(identities),
        line([(-20, 2), (5, 2), (30, 3)]),
        line([(-20, -2), (5, -2), (30, -3)]),
        {"subtype": "road"},
    )
    native.add(lane)
    # A long, unrelated lane makes the full-map padding much larger than the route.
    xs = np.linspace(-20, 30, 512)
    distant = Lanelet(
        next(identities),
        line([(x, 102) for x in xs]),
        line([(x, 98) for x in xs]),
        {"subtype": "road"},
    )
    native.add(distant)
    for x in (4, 10):
        stop = line([(x, -3), (x, 3)])
        stop.attributes["type"] = "stop_line"
        native.add(stop)
    recorded = scene()
    _planar_poses = recorded.ego.poses.copy()
    _planar_poses[:, 1] = np.clip((np.arange(111) - 30) / 80, 0, 1) * 3
    recorded.ego.poses_3d = planar_pose_3d(_planar_poses)
    recorded.map = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    recorded.routes = RouteSequence(
        rows=[RouteData([RouteSegment([lane.id], preferred_lane_id=lane.id)], timestamp_ns=0)],
        indices=np.zeros(111, dtype=np.int64),
    )
    return recorded, lane, distant, line


def evidence_alone(recorded, *, keys=None, map_range_m=200.0):
    """The map evidence `(1, ...)` of `recorded` read alone, as the behavior evaluators build it: `shared_map_evidence` around the Scene's own anchor."""
    from e2e_devkit.evaluation.evaluators.behavior.evidence import (
        evidence_bases,
        shared_map_evidence,
    )

    _, anchors = evidence_bases([recorded])
    return shared_map_evidence(recorded, anchors[0], anchors, keys=keys, map_range_m=map_range_m)[0]


def test_lane_change_is_invariant_to_unrelated_lane_vertex_count(geometry_scene):
    from lanelet2.core import LaneletMap
    from t4scene.data.map import MapData

    recorded, lane, distant, line = geometry_scene
    lane.leftBound = line([(-20, 2), (5, 2), (30, 4)])
    lane.rightBound = line([(-20, -2), (5, -2), (30, -4)])
    output = prediction()
    output.poses[0][:, 1] = np.linspace(0, 3, 80)
    results = []
    for include_distant in (False, True):
        native = LaneletMap()
        native.add(lane)
        if include_distant:
            native.add(distant)
        recorded.map = MapData(
            lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
        )
        result = LaneChangeEvaluator().evaluate(
            EvaluatorInput(planning_scene=recorded, planner_output=output)
        )
        results.append(result)
    assert results[0].passed is True
    assert encode(results[1]) == encode(results[0])


@pytest.mark.parametrize("padding", ["none", "zero", "repeat"])
def test_lane_width_preserves_legacy_padding_semantics(padding):
    from e2e_devkit.evaluation.evaluators.behavior.source_lane import lane_half_widths

    # The origin vertex determines the median; dropping it would produce 1 m.
    lane = torch.tensor(
        [[-10, 0, 1, 0, 0, 1, 0, -1], [0, 0, 1, 0, 0, 2, 0, -2], [10, 0, 1, 0, 0, 4, 0, -4]],
        dtype=torch.float64,
    )
    if padding != "none":
        tail = torch.zeros_like(lane[-1:]) if padding == "zero" else lane[-1:]
        lane = torch.cat([lane, tail.expand(509, -1)])
    assert lane_half_widths(lane) == pytest.approx(
        (4.0, 4.0) if padding == "repeat" else (2.0, 2.0)
    )


def test_lane_width_of_an_even_number_of_points_is_between_the_middle_two():
    from e2e_devkit.evaluation.evaluators.behavior.source_lane import lane_half_widths

    lane = torch.tensor([[x, 0, 1, 0, 0, w, 0, -2 * w] for x, w in enumerate((1.0, 2.0, 4.0, 5.0))])
    padded = torch.cat((lane, torch.zeros(3, 8)))
    assert lane_half_widths(torch.stack((padded, padded.flip(0)))) == (
        pytest.approx([3.0, 3.0]),
        pytest.approx([6.0, 6.0]),
    )


@pytest.mark.parametrize(
    "evaluator_type,expected_packs",
    [
        (LaneFollowEvaluator, [(1, 8)]),
        (LaneChangeEvaluator, [(2, 8)]),
        (StopLineEvaluator, [(1, 8), (2, 2)]),
        (StopOvershootEvaluator, [(1, 8)]),
    ],
)
@pytest.mark.parametrize("lateral_shift", [0.0, 3.0])
def test_selective_packing_preserves_complete_result(
    geometry_scene, monkeypatch, evaluator_type, expected_packs, lateral_shift
):
    from e2e_devkit.evaluation.evaluators.behavior import evidence as module

    recorded, *_ = geometry_scene
    output = prediction()
    output.poses[0][:, 1] = np.linspace(0, lateral_shift, 80)
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=output)
    evaluator = evaluator_type()
    full = evaluator_type()
    full.geometry_keys = None
    expected = json.dumps(encode(full.evaluate(inputs)), sort_keys=True)
    all_geometry = evidence_alone(recorded)
    selected = evidence_alone(recorded, keys=evaluator.geometry_keys)
    assert set(selected) == set(evaluator.geometry_keys)
    for key, tensor in selected.items():
        np.testing.assert_array_equal(tensor.numpy(), all_geometry[key].numpy())

    packs = []
    packed = module.packed

    def observed_pack(rows, lines, index, width, **kwargs):
        packs.append((len(index), rows.shape[-1]))
        return packed(rows, lines, index, width, **kwargs)

    monkeypatch.setattr(module, "packed", observed_pack)
    actual = evaluator.evaluate(inputs)
    assert json.dumps(encode(actual), sort_keys=True) == expected
    # Checking allocation inputs detects an unused tensor even if later discarded.
    assert packs == expected_packs


@pytest.mark.parametrize("keys", [("lanes",), ("route_lanes",), ("route_lanes", "stop_lines")])
@pytest.mark.parametrize(
    "invalid", ["missing_route", "non_drivable_route", "route_boundary", "tilt"]
)
def test_selective_packing_retains_geometry_validation(geometry_scene, keys, invalid):
    recorded, lane, distant, line = geometry_scene
    if invalid == "missing_route":
        recorded.routes = None
    elif invalid == "non_drivable_route":
        lane.attributes["participant:vehicle"] = "no"
    elif invalid == "route_boundary":
        distant = lane
        distant.leftBound = line([(-20, 102), (-20, 102)])
    else:
        recorded.map.has_elevation = False
        theta = 0.2
        c, s = np.cos(theta), np.sin(theta)
        recorded.map.global_origin_3d = np.array(
            [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]
        )
    with pytest.raises(ValueError) as full_error:
        evidence_alone(recorded)
    with pytest.raises(ValueError) as selected_error:
        evidence_alone(recorded, keys=keys)
    assert str(selected_error.value) == str(full_error.value)


@pytest.mark.parametrize("keys", [("route_lanes",), ("route_lanes", "stop_lines")])
def test_shared_geometry_does_not_repeat_boundary_interpolation(geometry_scene, monkeypatch, keys):
    recorded, *_ = geometry_scene
    full = evidence_alone(recorded)
    calls = []
    interpolate = np.interp

    def observed_interpolate(*args, **kwargs):
        if np.ndim(args[0]):
            calls.append(len(args[0]))
        return interpolate(*args, **kwargs)

    monkeypatch.setattr(np, "interp", observed_interpolate)
    selected = evidence_alone(recorded, keys=keys)
    # Geometry prepared by the first consumer is reused by subsequent evaluators.
    assert len(calls) == 0
    for key, value in selected.items():
        np.testing.assert_array_equal(value.numpy(), full[key].numpy())


def test_unrelated_invalid_lane_does_not_prevent_route_scoring(geometry_scene):
    recorded, _, distant, line = geometry_scene
    distant.leftBound = line([(-20, 102), (-20, 102)])
    with pytest.raises(ValueError, match="degenerate lane boundary"):
        evidence_alone(recorded)
    result = evidence_alone(recorded, keys=("route_lanes", "stop_lines"))
    assert result["route_lanes"].shape[1] == 1


def test_stop_query_keeps_crossings_with_endpoints_outside_route_bounds(geometry_scene):
    recorded, _, _, line = geometry_scene
    for xy in ([(2, -300), (2, 300)], [(2, 290), (2, 300)]):
        stop = line(xy)
        stop.attributes["type"] = "stop_line"
        recorded.map.lanelet_map.add(stop)
    selected = evidence_alone(recorded, keys=("route_lanes", "stop_lines"))
    assert selected["stop_lines"].shape[1] == 3
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    full = StopLineEvaluator()
    full.geometry_keys = None
    assert encode(StopLineEvaluator().evaluate(inputs)) == encode(full.evaluate(inputs))


def test_untyped_regulatory_stop_line_is_preserved(geometry_scene):
    from lanelet2.core import TrafficLight

    recorded, lane, _, line = geometry_scene
    stop = line([(2, -3), (2, 3)])
    bulb = line([(2, 3), (2, 4)])
    lane.addRegulatoryElement(TrafficLight(20000, {}, [bulb], stop))
    result = evidence_alone(recorded, keys=("route_lanes", "stop_lines"))
    assert result["stop_lines"].shape[1] == 3
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    full = StopLineEvaluator()
    full.geometry_keys = None
    assert encode(StopLineEvaluator().evaluate(inputs)) == encode(full.evaluate(inputs))


@pytest.mark.parametrize("tilt", [0.0, 0.2])
def test_full_route_keeps_far_stop_line(geometry_scene, tilt):
    recorded, lane, _, line = geometry_scene
    lane.leftBound = line([(50, 2), (300, 2)])
    lane.rightBound = line([(50, -2), (300, -2)])
    stop = line([(200, -3), (200, 3)])
    stop.attributes["type"] = "stop_line"
    recorded.map.lanelet_map.add(stop)
    if tilt:
        recorded.map.has_elevation = True
        c, s = np.cos(tilt), np.sin(tilt)
        recorded.map.global_origin_3d = np.array(
            [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]
        )
    result = evidence_alone(recorded, keys=("route_lanes", "stop_lines"))
    assert any((value[:, 0] > 100).all() for value in result["stop_lines"][0].numpy())
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    full = StopLineEvaluator()
    full.geometry_keys = None
    assert encode(StopLineEvaluator().evaluate(inputs)) == encode(full.evaluate(inputs))


def test_unknown_route_id_has_route_diagnostic(geometry_scene):
    from t4scene.data.route import RouteData, RouteSegment

    recorded, *_ = geometry_scene
    recorded.routes = RouteSequence(
        rows=[RouteData([RouteSegment([999999], preferred_lane_id=999999)], timestamp_ns=0)],
        indices=np.zeros(111, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="route references missing/non-drivable lanelets"):
        evidence_alone(recorded, keys=("route_lanes", "stop_lines"))


def test_a_route_without_preferred_lanes_is_named_as_such(geometry_scene):
    from t4scene.data.route import RouteData, RouteSegment

    recorded, *_ = geometry_scene
    recorded.routes = RouteSequence(
        rows=[RouteData([RouteSegment([999999])], timestamp_ns=0)],
        indices=np.zeros(111, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="route has no preferred lanes"):
        evidence_alone(recorded, keys=("route_lanes", "stop_lines"))


def test_local_window_filters_remote_map_and_retains_crossing_lines(geometry_scene):
    recorded, _, distant, line = geometry_scene
    distant.leftBound = line([(-20, 302), (30, 302)])
    distant.rightBound = line([(-20, 298), (30, 298)])
    for xy in ([(-400, 0), (400, 0)], [(250, -3), (250, 3)]):
        stop = line(xy)
        stop.attributes["type"] = "stop_line"
        recorded.map.lanelet_map.add(stop)
    local = evidence_alone(recorded)
    assert local["lanes"].shape[1] == 1
    assert local["stop_lines"].shape[1] == 3
    wider = evidence_alone(recorded, map_range_m=400)
    assert wider["lanes"].shape[1] == 2
    assert wider["stop_lines"].shape[1] == 4


def test_cached_geometry_is_shared_but_transformed_per_scene(geometry_scene):
    from dataclasses import replace

    from e2e_devkit.maps.lane_index import evaluation_map_geometry

    recorded, *_ = geometry_scene
    first = evidence_alone(recorded, keys=("route_lanes",))["route_lanes"].numpy().copy()
    poses = recorded.ego.poses.copy()
    poses[:, 0] += 5
    poses[:, 2] += 0.7
    moved = replace(recorded, ego=replace(recorded.ego, poses_3d=planar_pose_3d(poses)))
    assert evaluation_map_geometry(recorded.map) is evaluation_map_geometry(moved.map)
    actual = evidence_alone(moved, keys=("route_lanes",))["route_lanes"].numpy()
    c, s = np.cos(0.7), np.sin(0.7)
    expected = (first[..., :2] - [5, 0]) @ np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(actual[..., :2], expected, atol=1e-10)
    np.testing.assert_array_equal(
        evidence_alone(recorded, keys=("route_lanes",))["route_lanes"].numpy(), first
    )


def test_cached_line_preserves_inverted_order(geometry_scene):
    from e2e_devkit.maps.lane_index import evaluation_map_geometry

    recorded, lane, *_ = geometry_scene
    geometry = evaluation_map_geometry(recorded.map)
    forward = geometry.line(lane.leftBound)
    backward = geometry.line(lane.leftBound.invert())
    np.testing.assert_array_equal(backward, forward[::-1])
    assert not forward.flags.writeable


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "200"])
def test_invalid_map_range_rejected(value):
    with pytest.raises(ValueError, match="map_range_m"):
        StopLineEvaluator(map_range_m=value)


def test_lane_rows_run_along_the_lanelet_whatever_its_bounds_direction(geometry_scene):
    """A lane's centre is the mean of its bounds, from the lanelet's first point to its last, also when a bound is stored backwards."""
    from lanelet2.core import Lanelet

    from e2e_devkit.maps.lane_index import LANE_POINTS, evaluation_map_geometry

    recorded, lane, distant, line = geometry_scene
    backwards = Lanelet(
        90001,
        line([(30, 12), (-20, 12)]).invert(),
        line([(30, 8), (-20, 8)]).invert(),
        {"subtype": "road"},
    )
    recorded.map.lanelet_map.add(backwards)
    geometry = evaluation_map_geometry(recorded.map)
    positions = [
        int(np.flatnonzero(geometry.lanes.ids == item.id)[0]) for item in (lane, backwards)
    ]
    rows = geometry.lane_rows(positions, np.eye(4))
    assert rows.shape == (2, LANE_POINTS, 8)
    np.testing.assert_allclose(rows[0, [0, -1], :2], [[-20, 0], [30, 0]], atol=1e-9)
    np.testing.assert_allclose(rows[1, [0, -1], :2], [[-20, 10], [30, 10]], atol=1e-9)
    np.testing.assert_allclose(rows[:, :, 2:4], np.broadcast_to([1.0, 0.0], (2, LANE_POINTS, 2)))
    np.testing.assert_allclose(
        rows[1, :, 4:8], np.broadcast_to([0, 2, 0, -2], (LANE_POINTS, 4)), atol=1e-9
    )


def test_local_route_does_not_shortcut_an_omitted_excursion(geometry_scene):
    from lanelet2.core import Lanelet
    from t4scene.data.route import RouteData, RouteSegment

    recorded, _, _, line = geometry_scene
    paths = [
        ([(-20, 0), (210, 0)], 30001),
        ([(210, 0), (300, 50), (210, 4)], 30002),
        ([(210, 4), (-20, 4)], 30003),
    ]
    for xy, identity in paths:
        lane = Lanelet(
            identity,
            line([(x, y + 1) for x, y in xy]),
            line([(x, y - 1) for x, y in xy]),
            {"subtype": "road"},
        )
        recorded.map.lanelet_map.add(lane)
    recorded.routes = RouteSequence(
        rows=[
            RouteData([RouteSegment([i], preferred_lane_id=i) for _, i in paths], timestamp_ns=0)
        ],
        indices=np.zeros(111, dtype=np.int64),
    )
    selected = evidence_alone(recorded, keys=("route_lanes",))
    assert selected["route_lanes"].shape[1] == 1
    np.testing.assert_allclose(selected["route_lanes"][0, 0, [0, -1], :2], paths[0][0], atol=1e-9)


@pytest.mark.parametrize(
    "left_type,shift,passed",
    [("line_thin", 0.0, True), ("line_thin", 1.5, False), ("virtual", 1.5, True)],
)
def test_lane_follow_reads_the_route_bound_types_from_the_map(
    geometry_scene, left_type, shift, passed
):
    from e2e_devkit.maps.lanes import LINE_TYPES

    recorded, lane, *_ = geometry_scene
    lane.leftBound.attributes["type"] = left_type
    lane.rightBound.attributes["type"] = "road_border"
    read = evidence_alone(recorded, keys=("route_lanes", "route_lane_types"))
    types = read["route_lane_types"][0].numpy()
    expected = np.zeros((1, 2 * len(LINE_TYPES)))
    expected[0, LINE_TYPES.index(left_type)] = 1
    expected[0, len(LINE_TYPES) + LINE_TYPES.index("road_border")] = 1
    np.testing.assert_array_equal(types, expected)

    # A 2 m wide ego 1.5 m left puts its tyres 0.4 m over the 2 m left bound, its centre inside.
    output = prediction()
    output.poses[0][:, 1] = shift
    result = LaneFollowEvaluator().evaluate(
        EvaluatorInput(planning_scene=recorded, planner_output=output)
    )
    details = result.diagnostics["lane_follow"]["details"]["lane_follow"]
    assert result.passed is passed
    assert details["centre_out_m"] == pytest.approx(0.0)
    if not passed:
        assert details["line_depth_m"] > 0.4
        assert details["line_type"] == LINE_TYPES.index("line_thin")


def test_off_route_fence_is_geometry_and_does_not_block_route_scoring(geometry_scene):
    from e2e_devkit.maps.lanes import LINE_TYPES

    recorded, _, distant, _ = geometry_scene
    distant.leftBound.attributes["type"] = "fence"
    geometry = evidence_alone(recorded)
    assert geometry["lanes"].shape[1] == 2
    assert geometry["route_lanes"].shape[1] == 1
    right = LINE_TYPES.index("line_thin") + len(LINE_TYPES)
    left = LINE_TYPES.index("line_thin")
    assert geometry["route_lane_types"][0, 0].nonzero().flatten().tolist() == [left, right]

    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    assert LaneFollowEvaluator().evaluate(inputs).passed is True


def test_stop_line_reads_route_geometry_without_classifying_its_bound_types(geometry_scene):
    recorded, lane, _, _ = geometry_scene
    lane.leftBound.attributes["type"] = "fence"
    evaluator = StopLineEvaluator()
    geometry = evidence_alone(recorded, keys=evaluator.geometry_keys)
    assert geometry["route_lanes"].shape[1] == 1
    assert geometry["stop_lines"].shape[1] == 2

    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    assert isinstance(evaluator.evaluate(inputs).passed, bool)
    with pytest.raises(ValueError, match=f"lanelet {lane.id}.*line type 'fence'"):
        LaneFollowEvaluator().evaluate(inputs)


def test_map_evidence_rejects_an_unknown_geometry_key(geometry_scene):
    """A geometry key the evidence does not build is an error, not a missing tensor."""
    recorded, *_ = geometry_scene
    with pytest.raises(KeyError, match="road_border"):
        evidence_alone(recorded, keys=("road_border",))


def test_simple_turn_reads_road_borders_without_a_route(geometry_scene):
    """The Simple turn rule uses only the ego box and the map's road borders: a Scene with those and no route is scored, and the evaluator does not ask for a route."""
    from e2e_devkit.evaluation.evaluators.behavior.simple_turn import SimpleTurnEvaluator

    recorded, _, _, line = geometry_scene
    border = line([(-20, -6), (30, -6)])
    border.attributes["type"] = "road_border"
    recorded.map.lanelet_map.add(border)
    recorded.routes = None
    evaluator = SimpleTurnEvaluator()
    assert "route" not in evaluator.requirements.planning_scene.fields
    result = evaluator.evaluate(
        EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    )
    assert result.passed is True


@pytest.mark.parametrize("kind", ["road_border", "curbstone"])
def test_simple_turn_reads_curbs_as_road_borders(geometry_scene, kind):
    """A curb across the predicted path fails the Simple turn rule as a road border does: the
    evidence reads the border types EPDMS and the simulator read (`maps.native.BORDER_TYPES`)."""
    from e2e_devkit.evaluation.evaluators.behavior.simple_turn import SimpleTurnEvaluator

    recorded, _, _, line = geometry_scene
    border = line([(2, -5), (2, 5)])
    border.attributes["type"] = kind
    recorded.map.lanelet_map.add(border)
    result = SimpleTurnEvaluator().evaluate(
        EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    )
    assert result.passed is False


def test_simple_turn_passes_scenes_without_road_borders(geometry_scene):
    """Scenes whose map has no road border pass the Simple turn rule with no border distance, one at a time or in a batch."""
    recorded, *_ = geometry_scene
    evaluator = SimpleTurnEvaluator()
    inputs = [EvaluatorInput(planning_scene=recorded, planner_output=prediction())] * 2
    for result in [evaluator.evaluate(inputs[0]), *evaluator.evaluate_batch(inputs)]:
        assert result.passed is True
        details = result.diagnostics["simple_turn"]["details"]["simple_turn"]
        assert np.isnan(details["min_border_distance_m"])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize(
    "name",
    [
        "departure",
        "yield_progress",
        "simple_turn",
        "stop_line",
        "lane_follow",
        "lane_change",
        "stop_overshoot",
        "arrival",
        "object_avoidance",
    ],
)
def test_evaluate_batch_matches_independent_evaluate_calls(geometry_scene, name, device):
    """Several predictions of one Scene and span scored in one batch, on any device, give each prediction's own `evaluate` result; object avoidance on a box parked 8 m ahead, at its measurement clocks."""
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.builders import build_evaluators

    recorded, _, _, line = geometry_scene
    border = line([(-20, -2.5), (30, -2.5)])
    border.attributes["type"] = "road_border"
    recorded.map.lanelet_map.add(border)
    recorded.annotations = ObjectSequence.from_frames(
        [
            Objects(
                boxes=BoxObjects(
                    positions=np.array([[8.0, 0.5, 0.0]]),
                    headings=np.array([0.0]),
                    dimensions=np.array([[2.0, 4.0, 2.0]]),
                ),
                timestamp_ns=int(t),
            )
            for t in recorded.timestamps_ns
        ]
    )
    outputs = []
    for speed, shift in ((0.0, 0.0), (1.0, 0.0), (8.0, 0.0), (6.0, 2.5)):
        output = prediction(speed)
        output.poses[0][:, 1] = np.linspace(0, shift, 80)
        outputs.append(output)
    inputs = [
        EvaluatorInput(planning_scene=recorded, planner_output=o, span_s=span)
        for o in outputs
        for span in (None, 3.0)
    ]
    short = prediction(1.0)
    short = ego_plan(plan_of(short.poses[0][:40]))
    inputs.insert(3, EvaluatorInput(planning_scene=recorded, planner_output=short, span_s=3.0))
    evaluator = build_evaluators({name: {"type": name, "device": device}})[name]
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    actual = [
        json.dumps(encode(result), sort_keys=True) for result in evaluator.evaluate_batch(inputs)
    ]
    assert actual == expected
    assert len(set(expected)) > 1


@pytest.mark.parametrize("name", ["departure", "yield_progress", "lane_follow", "stop_line"])
def test_a_plan_is_read_up_to_its_own_span_beside_a_longer_one(geometry_scene, name):
    """NaN from 2.1 s on does not count in a case of 2 s, alone or beside one of 4 s; at 2 s it does."""
    from e2e_devkit.evaluation.evaluators.builders import build_evaluators

    broken = prediction(1.0)
    broken.poses[0][20:] = np.nan
    inputs = [
        EvaluatorInput(planning_scene=geometry_scene[0], planner_output=output, span_s=span)
        for output, span in ((broken, 2.0), (prediction(2.0), 4.0))
    ]
    evaluator = build_evaluators({name: {"type": name}})[name]
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    actual = [
        json.dumps(encode(result), sort_keys=True) for result in evaluator.evaluate_batch(inputs)
    ]
    assert actual == expected
    broken.poses[0][19] = np.nan
    with pytest.raises(ValueError, match="nonfinite poses"):
        evaluator.evaluate_batch(inputs)


def test_a_behavior_evaluator_scores_on_the_gpu_only_where_there_is_one(monkeypatch):
    """Without CUDA a behavior evaluator's default device is the CPU, and one configured for the GPU is refused when built."""
    from e2e_devkit.evaluation.evaluators.builders import build_evaluators

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    built = build_evaluators({"lane_follow": {"type": "lane_follow"}})["lane_follow"]
    assert built.device == torch.device("cpu")
    with pytest.raises(ValueError, match="needs CUDA"):
        build_evaluators({"lane_follow": {"type": "lane_follow", "device": "cuda"}})


def test_lane_follow_scores_several_scenes_in_one_batch_as_each_alone(geometry_scene):
    """Predictions of two Scenes whose routes differ (the route lanelet, and a 512-point one 100 m away, so the route lanes are zero-padded to one shape) and of spans on one grid, scored in one batch, give each prediction's own `evaluate` result."""
    from dataclasses import replace

    from t4scene.data.route import RouteData, RouteSegment

    recorded, _, distant, _ = geometry_scene
    other = replace(
        recorded,
        routes=RouteSequence(
            rows=[
                RouteData(
                    [RouteSegment([distant.id], preferred_lane_id=distant.id)], timestamp_ns=0
                )
            ],
            indices=np.zeros(111, dtype=np.int64),
        ),
    )
    evaluator = LaneFollowEvaluator()
    inputs = [
        EvaluatorInput(planning_scene=scene, planner_output=prediction(speed), span_s=span)
        for scene in (recorded, other)
        for speed in (1.0, 6.0)
        for span in (3.0, 3.04)
    ]
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    actual = [
        json.dumps(encode(result), sort_keys=True) for result in evaluator.evaluate_batch(inputs)
    ]
    assert actual == expected


@pytest.mark.parametrize("name", ["departure", "yield_progress", "lane_follow", "arrival"])
def test_scenes_of_one_grid_are_scored_in_one_kernel_call_as_each_alone(geometry_scene, name):
    """Predictions of two Scenes and of spans on two grids are scored with one kernel call per grid and give each prediction's own `evaluate` result."""
    from dataclasses import replace

    from e2e_devkit.evaluation.evaluators.builders import build_evaluators

    recorded = geometry_scene[0]
    other = replace(recorded)
    outputs = []
    for speed, shift in ((0.0, 0.0), (1.0, 0.0), (8.0, 0.0), (6.0, 2.5)):
        output = prediction(speed)
        output.poses[0][:, 1] = np.linspace(0, shift, 80)
        outputs.append(output)
    inputs = [
        EvaluatorInput(planning_scene=scene, planner_output=output, span_s=span)
        for scene in (recorded, other)
        for output in outputs
        for span in (None, 3.0)
    ]
    evaluator = build_evaluators({name: {"type": name}})[name]
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    calls = []
    kernel = evaluator.function
    evaluator.function = lambda *args, **kwargs: calls.append(1) or kernel(*args, **kwargs)
    actual = [
        json.dumps(encode(result), sort_keys=True) for result in evaluator.evaluate_batch(inputs)
    ]
    assert actual == expected
    assert len(calls) == 2
    assert len(set(expected)) > 1


@pytest.mark.parametrize("evaluator_type", [StopLineEvaluator, StopOvershootEvaluator])
def test_scenes_of_different_route_and_stop_line_counts_are_scored_in_one_call_as_each_alone(
    geometry_scene, evaluator_type
):
    """Predictions of two Scenes on different maps, with one and two route lanelets and two and three stop lines ahead, are scored in one kernel call per grid and give each prediction's own `evaluate` result."""
    from dataclasses import replace

    from lanelet2.core import Lanelet, LaneletMap
    from t4scene.data.route import RouteData, RouteSegment

    recorded, lane, _, line = geometry_scene
    native = LaneletMap()
    native.add(lane)
    ahead = Lanelet(
        20000, line([(30, 3), (60, 3)]), line([(30, -3), (60, -3)]), {"subtype": "road"}
    )
    native.add(ahead)
    for x in (4, 7, 10):
        stop = line([(x, -3), (x, 3)])
        stop.attributes["type"] = "stop_line"
        native.add(stop)
    route = RouteData(
        [RouteSegment([row.id], preferred_lane_id=row.id) for row in (lane, ahead)], timestamp_ns=0
    )
    other = replace(
        recorded,
        map=replace(recorded.map, lanelet_map=native),
        routes=RouteSequence(rows=[route], indices=np.zeros(111, dtype=np.int64)),
    )
    inputs = [
        EvaluatorInput(planning_scene=scene, planner_output=prediction(speed), span_s=span)
        for scene in (recorded, other)
        for speed in (0.0, 1.0, 8.0)
        for span in (None, 3.0)
    ]

    counts = [
        [evidence_alone(scene, keys=(key,))[key].shape[1] for scene in (recorded, other)]
        for key in ("route_lanes", "stop_lines")
    ]
    assert counts == [[1, 2], [2, 3]]
    evaluator = evaluator_type()
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    calls = []
    kernel = evaluator.function
    evaluator.function = lambda *args, **kwargs: calls.append(1) or kernel(*args, **kwargs)
    actual = [
        json.dumps(encode(result), sort_keys=True) for result in evaluator.evaluate_batch(inputs)
    ]
    assert actual == expected
    assert len(calls) == 2
    assert len(set(expected)) > 1


def test_the_window_keeps_each_line_whose_bounds_meet_it():
    """Of map lines tested in one call, a line inside, one crossing without a point inside and one touching the window's edge are kept; one outside and an empty one are not; with no window every non-empty line is kept."""
    from e2e_devkit.maps.lane_index import within_window

    lines = [
        np.array([[1.0, 1.0], [2.0, 2.0]]),
        np.array([[-50.0, 3.0], [50.0, 3.0]]),
        np.array([[10.0, -1.0], [15.0, 1.0]]),
        np.array([[11.0, 0.0], [20.0, 0.0]]),
        np.empty((0, 2)),
    ]
    assert within_window(lines, 10.0) == [True, True, True, False, False]
    assert within_window(lines, None) == [True, True, True, True, False]
    assert within_window([], 10.0) == []


def moved_copy(recorded, lateral_m, yaw_rad):
    """`recorded` with every ego pose shifted to its left by `lateral_m` and turned by `yaw_rad`, the map and the route shared."""
    from dataclasses import replace

    poses = recorded.ego.poses.copy()
    poses[:, 0] -= lateral_m * np.sin(poses[:, 2])
    poses[:, 1] += lateral_m * np.cos(poses[:, 2])
    poses[:, 2] += yaw_rad
    return replace(recorded, ego=replace(recorded.ego, poses_3d=planar_pose_3d(poses)))


def cut_as_alone(scenes, keys=None, map_range_m=200.0):
    """The map evidence of `scenes` from one read of the map around the first, checked against `evidence_alone` of each; returns the shared ones."""
    from e2e_devkit.evaluation.evaluators.behavior.evidence import (
        evidence_bases,
        shared_map_evidence,
    )

    bases, anchors = evidence_bases(scenes)
    assert bases == [0] * len(scenes)
    shared = shared_map_evidence(scenes[0], anchors[0], anchors, keys=keys, map_range_m=map_range_m)
    for cut, scene_ in zip(shared, scenes, strict=True):
        alone = evidence_alone(scene_, keys=keys, map_range_m=map_range_m)
        assert list(cut) == list(alone)
        for key, value in alone.items():
            # The same lines, packed to the longest line any of the Scenes reads.
            assert cut[key].shape[:2] == value.shape[:2], key
            if key == "route_lane_types" or not value.shape[1]:
                np.testing.assert_array_equal(cut[key].numpy(), value.numpy())
                continue
            width = value.shape[2]
            np.testing.assert_allclose(cut[key][:, :, :width].numpy(), value.numpy(), atol=1e-9)
            rest = cut[key][:, :, width:]
            filler = torch.zeros_like(rest) if key == "lanes" else cut[key][:, :, width - 1 : width]
            np.testing.assert_allclose(rest.numpy(), filler.expand_as(rest).numpy(), atol=0)
    return shared


def test_scenes_are_grouped_with_the_first_within_reach(geometry_scene):
    from e2e_devkit.evaluation.evaluators.behavior.evidence import evidence_bases

    recorded, *_ = geometry_scene
    near, far = moved_copy(recorded, 0.6, 0.05), moved_copy(recorded, 3.0, 0.0)
    bases, _ = evidence_bases([recorded, near, far, moved_copy(far, 0.5, 0.0)])
    assert bases == [0, 0, 2, 2]


def test_the_anchors_of_several_scenes_are_those_of_each_alone(geometry_scene):
    """Scenes read together, with a row count of its own, a masked row, an unavailable row and a wrapping yaw among them, get the anchor pose each gets alone, to the last digit."""
    from dataclasses import replace

    from e2e_devkit.data.plans import anchor_ego_pose, anchor_ego_poses

    recorded, *_ = geometry_scene
    turning = moved_copy(recorded, 0.6, 0.0)
    poses = turning.ego.poses.copy()
    poses[:, 2] = np.linspace(3.0, 3.6, len(poses))
    turning = replace(turning, ego=replace(turning.ego, poses_3d=planar_pose_3d(poses)))
    masked = np.ma.array(recorded.ego.poses.copy(), mask=False)
    masked[recorded.current_index] = np.ma.masked
    masked = replace(recorded, ego=replace(recorded.ego, poses_3d=planar_pose_3d(masked)))
    available = np.ones(len(recorded.timestamps_ns), dtype=bool)
    available[recorded.current_index] = False
    absent = replace(recorded, ego=replace(recorded.ego, available=available))
    scenes = [recorded, moved_copy(recorded, -0.4, 0.7), turning, scene(future=40), masked, absent]
    together = anchor_ego_poses(scenes)
    assert together.shape == (6, 3)
    for pose, scene_ in zip(together, scenes, strict=True):
        np.testing.assert_array_equal(pose, anchor_ego_pose(scene_))
    # The anchor's own row masked or unavailable: the same pose, between its neighbours.
    np.testing.assert_array_equal(together[5], together[4])
    assert together[4, 1] > together[0, 1] == 0


def test_the_search_test_gives_the_lines_the_map_search_gives(geometry_scene):
    """`lines_in_search` on the lines of a wide read, against `nearby` around each of many frames: the same line strings and the same lanelets."""
    from lanelet2.core import Lanelet

    from e2e_devkit.evaluation.evaluators.behavior.evidence import line_set, lines_in_search
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.arrays import float64
    from e2e_devkit.geometry.transforms import planar_matrix
    from e2e_devkit.maps.lane_index import evaluation_map_geometry

    recorded, _, _, line = geometry_scene
    native = recorded.map.lanelet_map
    random = np.random.default_rng(0)
    centres, turns = random.uniform(-60, 60, (300, 2)), random.uniform(0, np.pi, 300)
    for index, (centre, turn, length) in enumerate(
        zip(centres, turns, random.uniform(1, 40, 300), strict=True)
    ):
        along = length * np.array([np.cos(turn), np.sin(turn)])
        across = np.array([-along[1], along[0]]) / length
        if index % 2:
            left = line([centre + across, centre + along + across])
            native.add(
                Lanelet(
                    50000 + index,
                    left,
                    line([centre - across, centre + along - across]),
                    {"subtype": "road"},
                )
            )
        else:
            native.add(line([centre, centre + along]))
    geometry = evaluation_map_geometry(recorded.map)
    frames = np.column_stack((random.uniform(-40, 40, (64, 2)), random.uniform(-np.pi, np.pi, 64)))
    to_frames = torch.linalg.inv(planar_matrix(xy_yaw_to_xy_cos_sin(float64(frames))))
    for layer, bounds_of in (
        (native.lineStringLayer, lambda item: geometry.bounds(item)),
        (native.laneletLayer, lambda item: geometry.bounds(item.leftBound, item.rightBound)),
    ):
        items = sorted(layer, key=lambda item: item.id)
        lines = line_set([np.zeros((2, 2))] * len(items), [bounds_of(item) for item in items], 2)
        found = lines_in_search(lines, to_frames, 15.0)
        assert 0 < int(found.sum()) < found.numel()
        for row, to_frame in zip(found, to_frames, strict=True):
            searched = {item.id for item in geometry.nearby(layer, to_frame.numpy(), 15.0)}
            assert {
                item.id for item, keep in zip(items, row.tolist(), strict=True) if keep
            } == searched


def test_copies_read_the_map_through_their_own_window(geometry_scene):
    """A lane, a stop line and a road border just past the first Scene's window, which a copy's window holds, and a stop line that the window test of a turned copy keeps but the map search for it does not give: each copy's shared evidence is that of the copy alone, and the copies do not all keep the same rows."""
    from lanelet2.core import Lanelet

    recorded, _, _, line = geometry_scene
    native = recorded.map.lanelet_map
    native.add(
        Lanelet(
            40001,
            line([(-20, 201.3), (30, 201.3)]),
            line([(-20, 199.3), (30, 199.3)]),
            {"subtype": "road"},
        )
    )
    for xy, kind in (
        ([(200.2, -3), (200.2, 3)], "stop_line"),
        ([(210.5, -250), (210.5, 0)], "stop_line"),
        ([(-20, 200.3), (30, 200.3)], "road_border"),
        ([(-20, -199.8), (30, -199.8)], "road_border"),
    ):
        added = line(xy)
        added.attributes["type"] = kind
        native.add(added)
    scenes = [
        recorded,
        moved_copy(recorded, 0.6, 0.05),
        moved_copy(recorded, 0.6, 0.0),
        moved_copy(recorded, 0.0, 0.05),
        moved_copy(recorded, -0.4, 0.5),
    ]
    shared = cut_as_alone(scenes)
    for key in ("lanes", "stop_lines", "road_borders"):
        assert len({data[key].shape[1] for data in shared}) > 1, key
    for keys in (("route_lanes", "stop_lines"), ("road_borders",), ("lanes",)):
        cut_as_alone(scenes, keys=keys)
    # Scored in one call, the copies that read fewer lines get zero lines, which the kernels skip.
    inputs = [
        EvaluatorInput(planning_scene=scene_, planner_output=prediction()) for scene_ in scenes
    ]
    for evaluator in (
        LaneChangeEvaluator(),
        SimpleTurnEvaluator(),
        StopLineEvaluator(),
        StopOvershootEvaluator(),
    ):
        assert evaluator.zero_rows_absent
        for result, item in zip(evaluator.evaluate_batch(inputs), inputs, strict=True):
            alone = evaluator.evaluate(item)
            assert result.passed == alone.passed
            assert result.metrics == pytest.approx(alone.metrics, abs=1e-9, nan_ok=True)
            details = result.diagnostics[evaluator.name]["details"]
            for section, values in alone.diagnostics[evaluator.name]["details"].items():
                assert details[section] == pytest.approx(values, abs=1e-9, nan_ok=True)


@pytest.mark.parametrize("keys", [("route_lanes", "route_lane_types"), ("road_borders",)])
def test_map_window_without_geometry_returns_empty_evidence(geometry_scene, keys):
    """A valid map and route can lie entirely outside the Scene's local search window."""
    recorded, *_ = geometry_scene
    far = moved_copy(recorded, 500, 0)
    for evidence in cut_as_alone([far, moved_copy(far, 1, 0)], keys=keys, map_range_m=2):
        assert list(evidence) == list(keys)
        assert all(value.shape[:2] == (1, 0) for value in evidence.values())


def test_a_copy_is_judged_along_the_route_section_nearest_to_itself(geometry_scene):
    """A route that leaves the window and comes back beside itself: the first Scene is nearest to the way out and a copy 1.5 m to its left to the way back, and each reads its own section."""
    from lanelet2.core import Lanelet
    from t4scene.data.route import RouteData, RouteSegment

    recorded, _, _, line = geometry_scene
    paths = [
        ([(-20, 0), (210, 0)], 30001),
        ([(210, 0), (300, 50), (210, 2)], 30002),
        ([(210, 2), (-20, 2)], 30003),
    ]
    for xy, identity in paths:
        lane = Lanelet(
            identity,
            line([(x, y + 1) for x, y in xy]),
            line([(x, y - 1) for x, y in xy]),
            {"subtype": "road"},
        )
        recorded.map.lanelet_map.add(lane)
    recorded.routes = RouteSequence(
        rows=[
            RouteData([RouteSegment([i], preferred_lane_id=i) for _, i in paths], timestamp_ns=0)
        ],
        indices=np.zeros(111, dtype=np.int64),
    )
    keys = ("route_lanes", "route_lane_types")
    first, copy = cut_as_alone([recorded, moved_copy(recorded, 1.5, 0.0)], keys=keys)
    np.testing.assert_allclose(first["route_lanes"][0, 0, [0, -1], :2], paths[0][0], atol=1e-9)
    np.testing.assert_allclose(
        copy["route_lanes"][0, 0, [0, -1], :2], np.array(paths[2][0]) - [0, 1.5], atol=1e-9
    )


@pytest.mark.parametrize("map_range_m", [200.0, 3.9])
@pytest.mark.parametrize(
    "evaluator_type",
    [
        LaneFollowEvaluator,
        LaneChangeEvaluator,
        SimpleTurnEvaluator,
        StopLineEvaluator,
        StopOvershootEvaluator,
    ],
)
def test_copies_of_a_scene_score_together_as_each_alone(
    geometry_scene, evaluator_type, map_range_m
):
    """Copies scored in one batch get the results of each alone, also with a window (3.9 m) whose edge lies between the stop line 4 m ahead as the first Scene sees it and as a turned copy does, so the copies read evidence of different shapes."""
    recorded, _, _, line = geometry_scene
    for y in (-3.5, 3.5):
        border = line([(-20, y), (30, y)])
        border.attributes["type"] = "road_border"
        recorded.map.lanelet_map.add(border)
    scenes = [recorded, moved_copy(recorded, 0.6, 0.05), moved_copy(recorded, -0.4, -0.03)]
    if map_range_m < 200:
        shared = cut_as_alone(scenes, keys=("route_lanes", "stop_lines"), map_range_m=map_range_m)
        assert len({data["stop_lines"].shape[1] for data in shared}) > 1
    inputs = []
    for scene_, lateral in zip(scenes, (0.0, 3.0, 1.0), strict=True):
        output = prediction()
        output.poses[0][:, 1] = np.linspace(0, lateral, 80)
        inputs.append(EvaluatorInput(planning_scene=scene_, planner_output=output))
    evaluator = evaluator_type(map_range_m=map_range_m)
    together = evaluator.evaluate_batch(inputs)
    for result, item in zip(together, inputs, strict=True):
        alone = evaluator.evaluate(item)
        assert result.passed == alone.passed
        assert result.metrics == pytest.approx(alone.metrics, abs=1e-9)


def test_a_behavior_metric_judges_in_steps_of_the_scenes_own_interval():
    """On a 0.2 s Scene an 8 s horizon is 40 steps of 0.2 s, not 80 of 0.1 s."""
    from t4scene import SceneMetadata, T4Scene
    from t4scene.data.ego import EgoSequence

    from e2e_devkit.common.timestamps import s_to_ns
    from e2e_devkit.evaluation.evaluators.behavior.departure import DepartureEvaluator

    rows = 31 + 40
    recorded = T4Scene(
        SceneMetadata("slow-clock", "recording"),
        np.arange(rows, dtype=np.int64) * s_to_ns(0.2),
        30,
        ego=EgoSequence.from_planar(
            poses=np.column_stack(((np.arange(rows) - 30) * 0.2, np.zeros((rows, 2))))
        ),
        global_origin_3d=np.eye(4),
    )
    plan = ego_plan(
        plan_of(np.column_stack((np.arange(1, 41) * 0.2, np.zeros((40, 2)))), 0.2), recorded
    )
    evaluator = DepartureEvaluator(horizon_s=8.0, minimum_displacement_m=1.0)
    result = evaluator.evaluate(EvaluatorInput(planning_scene=recorded, planner_output=plan))
    details = result.diagnostics["departure"]["details"]["departure"]
    assert details["horizon_s"] == pytest.approx(8.0)
    assert details["max_displacement_m"] == pytest.approx(8.0)
    with pytest.raises(ValueError, match="whole number of 0.3 s steps"):
        DepartureEvaluator(horizon_s=8.0, minimum_displacement_m=1.0).case_steps(None, s_to_ns(0.3))


def test_the_behavior_judges_take_the_standstill_speed_by_name():
    from e2e_devkit.evaluation.evaluators.behavior.stop_line import StopLineEvaluator
    from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot import StopOvershootEvaluator

    for judge in (StopLineEvaluator, StopOvershootEvaluator):
        assert judge(device="cpu").parameters["standstill_mps"] == STANDSTILL_MPS
        assert judge(device="cpu", standstill_mps=0.1).parameters["standstill_mps"] == 0.1


def _lanelet(points, left_m, right_m, width=12):
    """One lanelet row `(width, 8)`: centre points, direction, left and right offsets, zero padding."""
    points = torch.as_tensor(points, dtype=torch.float64)
    direction = torch.diff(points, dim=0, append=2 * points[-1:] - points[-2:-1])
    unit = direction / direction.norm(dim=-1, keepdim=True)
    normal = torch.stack((-unit[:, 1], unit[:, 0]), -1)
    row = torch.cat((points, direction, normal * left_m, -normal * right_m), -1)
    return torch.cat((row, row.new_zeros(width - len(row), 8)))


def _lanes_and_oncoming(width=12):
    """The rows `(3, width, 8)` of an oncoming lanelet, and of the successor of the lanelet under the ego and that lanelet."""
    xs = torch.linspace(-10, 10, 5, dtype=torch.float64)
    ahead = torch.linspace(10, 40, 7, dtype=torch.float64)
    back = torch.linspace(40, -10, 9, dtype=torch.float64)
    source = _lanelet(torch.stack((xs, torch.zeros(5)), -1), 1.5, 1.5, width)
    successor = _lanelet(torch.stack((ahead, torch.zeros(7)), -1), 2.0, 1.0, width)
    oncoming = _lanelet(torch.stack((back, torch.full((9,), 3.5)), -1), 1.75, 1.75, width)
    return torch.stack((oncoming, successor, source))


def test_lane_change_scores_a_path_shorter_than_another_as_alone():
    """The second scene has no successor. Past the end of its path the padded points are those of
    other lanelets, and they are not scored."""
    from e2e_devkit.evaluation.evaluators.behavior.lane_change_rules import (
        lane_change_components,
    )

    lanes = _lanes_and_oncoming(width=9)[None].repeat(2, 1, 1, 1)
    lanes[1, 1] = 0.0
    t = torch.arange(1, 41, dtype=torch.float64) * 0.1
    poses = torch.stack((7.5 * t, 3.5 * t / 4, torch.ones(40), torch.zeros(40)), -1)
    poses = poses[None].repeat(2, 1, 1)
    data = {"lanes": lanes, "ego_agent_future": poses}
    together = lane_change_components(poses, data, 40, 1.0)
    for row in (slice(0, 1), slice(1, 2)):
        alone = lane_change_components(poses[row], {k: v[row] for k, v in data.items()}, 40, 1.0)
        for key, value in alone.items():
            assert torch.equal(together[key][row].nan_to_num(-1.0), value.nan_to_num(-1.0)), key


def test_lane_change_reads_the_lanelet_under_the_last_recorded_pose():
    """The source lane starts on the lanelet under the ego and chains its successor; the half
    widths are those of the lanelet that holds the last recorded pose, the successor here. Turned
    90 degrees, no lanelet runs along the ego: the source is the nearest one, the lanelet under
    the ego still, not aligned, and the last recorded pose is nearest its segments, so its own
    widths are read."""
    from e2e_devkit.evaluation.evaluators.behavior.lane_change_rules import (
        lane_change_components,
    )

    lanes = _lanes_and_oncoming()[None].repeat(2, 1, 1, 1)
    turned = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    lanes[1, ..., :2] = lanes[1, ..., :2] @ turned.T
    lanes[1, ..., 2:4] = lanes[1, ..., 2:4] @ turned.T
    lanes[1, ..., 4:6] = lanes[1, ..., 4:6] @ turned.T
    lanes[1, ..., 6:8] = lanes[1, ..., 6:8] @ turned.T
    t = torch.arange(1, 41, dtype=torch.float64) * 0.1
    future = torch.stack((7.5 * t, 0.5 * t / 4, torch.ones(40), torch.zeros(40)), -1)
    poses = future.clone()[None].expand(2, -1, -1)
    data = {"lanes": lanes, "ego_agent_future": poses.clone()}
    out = lane_change_components(poses, data, 40, 1.0)
    assert out["source_lane_index"].tolist() == [2.0, 2.0]
    assert out["source_lane_heading_aligned"].tolist() == [1.0, 0.0]
    # Aligned: the last recorded pose (x = 30 m) is on the successor, 2 m left and 1 m right.
    assert out["lane_half_width_left_m"].tolist() == [2.0, 1.5]
    assert out["lane_half_width_right_m"].tolist() == [1.0, 1.5]


def test_lane_change_scores_scenes_on_different_maps_in_one_call_as_each_alone(geometry_scene):
    """Predictions of two Scenes on different maps, with two lanelets and with one, are scored in one kernel call per grid and give each prediction's own `evaluate` result, passed or failed."""
    from dataclasses import replace

    from lanelet2.core import LaneletMap

    recorded, lane, _, _ = geometry_scene
    native = LaneletMap()
    native.add(lane)
    other = replace(recorded, map=replace(recorded.map, lanelet_map=native))
    lanes = [evidence_alone(value, keys=("lanes",))["lanes"] for value in (recorded, other)]
    assert [value.shape[1] for value in lanes] == [2, 1]
    outputs = [prediction() for _ in range(3)]
    for output, shift in zip(outputs, (0.0, 1.0, 3.0), strict=True):
        output.poses[0][:, 1] = np.linspace(0, shift, 80)
    inputs = [
        EvaluatorInput(planning_scene=value, planner_output=output, span_s=span)
        for value in (recorded, other)
        for output in outputs
        for span in (None, 6.0)
    ]
    evaluator = LaneChangeEvaluator()
    expected = [json.dumps(encode(evaluator.evaluate(item)), sort_keys=True) for item in inputs]
    calls = []
    function = evaluator.function
    evaluator.function = lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)
    results = evaluator.evaluate_batch(inputs)
    assert [json.dumps(encode(result), sort_keys=True) for result in results] == expected
    assert len(calls) == 2  # one per grid: the 8 s horizon and the 6 s span
    assert {result.passed for result in results} == {True, False}


def _straight_route_lane(length_m: float) -> torch.Tensor:
    """One straight 3.5 m wide route lane `(1, 1, P, 8)` along +x from the origin, a point every metre."""
    xs = torch.arange(0.0, length_m + 1e-9, 1.0, dtype=torch.float64)
    lane = torch.zeros(len(xs), 8, dtype=torch.float64)
    lane[:, 0], lane[:, 2], lane[:, 5], lane[:, 7] = xs, 1.0, 1.75, -1.75
    return lane[None, None]


def test_scored_steps_keep_the_lane_s_last_segment_and_take_no_predictions():
    """A prediction driven to beside the last segment of its lane (whose end is within the search margin) is alongside it at every step, and no predictions give no rows."""
    from e2e_devkit.evaluation.evaluators.behavior.lane_follow_rules import scored_steps

    lanes = _straight_route_lane(30.0)
    xs = torch.linspace(0.5, 29.5, 30, dtype=torch.float64)
    centres = torch.stack((xs, torch.zeros_like(xs)), -1)[None]
    within = torch.ones(1, 30, dtype=torch.bool)
    scene = torch.zeros(1, dtype=torch.long)
    assert scored_steps(lanes, centres, within, scene, 0.5).all()
    empty = scored_steps(lanes, centres[:0], within[:0], scene[:0], 0.5)
    assert empty.shape == (0, 30)


@pytest.mark.parametrize(
    "evaluator, name",
    [
        (StopLineEvaluator, "stopping_deceleration_mps2"),
        (LaneChangeEvaluator, "minimum_lateral_shift_m"),
    ],
)
def test_a_zero_the_rule_cannot_use_is_refused_when_the_evaluator_is_built(evaluator, name):
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        evaluator(**{name: 0})
