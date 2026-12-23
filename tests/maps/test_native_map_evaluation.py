"""Business rules on native maps, independent of prepared tensor layouts; known map verdicts survive missing samples."""

import numpy as np
import pytest
import shapely
from lanelet2.core import Area, Lanelet, LaneletMap, LineString3d, Point3d, TrafficLight
from shapely.geometry import box
from t4scene.data.ego import planar_pose_3d
from t4scene.data.map import MapData
from t4scene.data.route import RouteSequence
from t4scene.data.traffic_light import (
    SignalShape,
    SignalState,
    SignalStatus,
    TrafficLights,
    TrafficLightSequence,
)

from e2e_devkit.maps.queries import (
    MapQueries,
    drivable_compliance,
    ring_parts,
    traffic_light_compliance,
)
from e2e_devkit.maps.signals import interpret_lane_signal
from tests.fixtures.maps import lights, road, scene_with_native_map
from tests.fixtures.plans import plan_of


def test_complete_footprint_not_only_corners():
    outer = LineString3d(
        1,
        [
            Point3d(i + 2, x, y, 0)
            for i, (x, y) in enumerate([(-10, -10), (10, -10), (10, 10), (-10, 10)])
        ],
    )
    inner = LineString3d(
        10,
        [Point3d(i + 11, x, y, 0) for i, (x, y) in enumerate([(-1, -1), (-1, 1), (1, 1), (1, -1)])],
    )
    area = Area(20, [outer], [[inner]])
    area.attributes["subtype"] = "intersection"
    native = LaneletMap()
    native.add(area)
    q = MapQueries(MapData(native, scope="local", has_elevation=True))
    footprint = box(-2, -2, 2, 2)
    assert all(
        q.drivable.covers(lanelet_point)
        for lanelet_point in shapely.points(np.array(footprint.exterior.coords))
    )
    assert not q.drivable.covers(footprint)


def test_full_and_local_maps_use_supplied_road_geometry():
    data, lane, _ = road()
    q = MapQueries(data)
    assert q.drivable.covers(box(-2, -1, 2, 1))
    assert not q.drivable.covers(box(-2, -1, 2, 4))
    assert q.drivable.covers(box(-2, -3, 2, 3))
    data.scope = "local"
    q = MapQueries(data)
    assert not q.drivable.covers(box(-2, -1, 2, 4))
    assert q.drivable.covers(box(-2, -1, 2, 1))
    assert not q.drivable.covers(box(100, 100, 102, 102))


def test_red_crossing_stop_touch_reverse_parallel_and_missing():
    data, lane, light = road()
    q = MapQueries(data)
    red = lights(light.id)
    assert q.red_light_crossing([-1, 0], [1, 0], red) is True
    assert q.red_light_crossing([-1, 0], [-0.1, 0], red) is False
    assert q.red_light_crossing([0, 0], [0, 0], red) is False
    assert q.red_light_crossing([0, 0], [0, 1], red) is False
    assert q.red_light_crossing([1, 0], [-1, 0], red) is False
    assert q.red_light_crossing([-1, 0], [0, 0], red) is False
    assert q.red_light_crossing([0, 0], [1, 0], red) is True
    assert q.red_light_crossing([-1, 0], [1, 0], None) is None
    assert q.red_light_crossing([-1, 0], [1, 0], lights(light.id, SignalState.GREEN)) is False
    assert q.red_light_crossing([-1, 5], [1, 5], red) is False


@pytest.mark.parametrize(
    "status, red, green",
    [
        (SignalStatus.ON, True, False),
        (SignalStatus.UNKNOWN, True, False),  # what recorded recognition publishes
        (SignalStatus.OFF, None, None),
        (SignalStatus.FLASHING, None, None),
    ],
)
def test_unknown_status_is_steady_but_off_and_flashing_are_not(status, red, green):
    data, _, light = road()
    q = MapQueries(data)
    for color, expected in ((SignalState.RED, red), (SignalState.GREEN, green)):
        value = lights(light.id, color)
        value.element_statuses = np.array([status])
        assert q.red_light_crossing([-1, 0], [1, 0], value) is expected


def test_directional_green_arrow_overrides_red_only_for_its_lane():
    _, lane, light = road()
    value = lights(light.id)
    value.element_offsets = np.array([0, 2])
    value.element_colors = np.array([SignalState.RED, SignalState.GREEN])
    value.element_shapes = np.array([SignalShape.CIRCLE, SignalShape.LEFT_ARROW])
    value.element_statuses = np.array([SignalStatus.ON] * 2)
    assert interpret_lane_signal(lane, value).state == SignalState.RED
    lane.attributes["turn_direction"] = "left"
    assert interpret_lane_signal(lane, value).state == SignalState.GREEN
    del lane.attributes["turn_direction"]
    assert interpret_lane_signal(lane, value).state == SignalState.RED


def test_signals_preserve_empty_groups_missing_and_masked_elements():
    empty = TrafficLights(
        group_ids=np.array([101], dtype=np.int64),
        element_offsets=np.array([0, 0]),
        element_colors=np.array([], dtype=np.int32),
    )
    masked = TrafficLights(
        group_ids=np.array([101], dtype=np.int64),
        element_offsets=np.array([0, 1]),
        element_colors=np.ma.array([SignalState.RED], mask=[True]),
    )
    seq = TrafficLightSequence.from_frames([None, empty, masked])
    seq.validate(3)
    assert seq.at(0) is None
    assert list(seq.at(1).group_ids) == [101]
    assert list(seq.at(1).element_offsets) == [0, 0]
    assert np.ma.is_masked(seq.at(2).element_colors[0])
    assert seq.at(2).group_ids.tolist() == [101]


def test_shared_stop_line_applies_only_to_the_crossed_lane():
    data, straight, light = road()
    left = Lanelet(
        100,
        LineString3d(101, [Point3d(102, -20, 9, 0), Point3d(103, 30, 9, 0)]),
        straight.leftBound,
    )
    left.attributes["subtype"] = "road"
    left.attributes["turn_direction"] = "left"
    light.stopLine = LineString3d(104, [Point3d(105, 0, -3, 0), Point3d(106, 0, 9, 0)])
    left.addRegulatoryElement(light)
    data.lanelet_map.add(left)
    signals = TrafficLights(
        group_ids=np.array([light.id]),
        element_offsets=np.array([0, 2]),
        element_colors=np.array([SignalState.RED, SignalState.GREEN]),
        element_shapes=np.array([SignalShape.CIRCLE, SignalShape.LEFT_ARROW]),
        element_statuses=np.array([SignalStatus.ON, SignalStatus.ON]),
    )
    queries = MapQueries(data)
    assert queries.red_light_crossing([-1, 6], [1, 6], signals) is False
    assert queries.red_light_crossing([-1, 0], [1, 0], signals) is True


def test_stop_line_outside_lane_bounds_is_unresolved():
    data, _, light = road()
    light.stopLine = LineString3d(100, [Point3d(101, -21, -3, 0), Point3d(102, -21, 3, 0)])
    assert MapQueries(data).red_light_crossing([-22, 0], [-20.5, 0], lights(light.id)) is None


def test_public_scene_scorer_and_gpu_bridge_need_no_model_data():
    import torch

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
        _drivable_area,
        _prepare_scene,
        _traffic_light,
    )
    from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
    from tests.fixtures.pdms_oracle import OracleScorer

    scene = scene_with_native_map()
    scene.validate()
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.5, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    scorer = OracleScorer(config)
    result = scorer._score_components(
        trajectory, scene, metric_names=["traffic_light_compliance", "drivable_area_compliance"]
    )
    assert result["traffic_light_compliance"] == 0
    assert result["drivable_area_compliance"] == 1
    prepared = _prepare_scene(
        scene,
        config,
        torch.device("cpu"),
        torch.float64,
        ["traffic_light_compliance", "drivable_area_compliance"],
    )
    xy = np.vstack([[0.0, 0.0, 0.0], poses])
    plan = torch.from_numpy(xy)
    assert float(_traffic_light(plan, prepared)) == 0
    assert float(_drivable_area(plan, prepared)) == 1


def test_public_scene_map_rules_respect_nonzero_ego_pose_and_axle_offset():
    from e2e_devkit.maps.queries import drivable_compliance, traffic_light_compliance

    scene = scene_with_native_map()
    # Same physical pose represented with a different Scene origin and local ego.
    frame = scene.current_frame
    plan = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    expected = traffic_light_compliance(frame, plan, frame.ego_status.ego_shape)
    scene.global_origin_3d[0, 3] -= 5
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, 0] += 5
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    shifted = scene.current_frame
    assert traffic_light_compliance(shifted, plan, shifted.ego_status.ego_shape) == expected == 0
    assert drivable_compliance(shifted, plan, shifted.ego_status.ego_shape) == 1


def test_missing_stop_line_is_not_a_clear_result():
    data, lane, light = road()
    lane.removeRegulatoryElement(light)
    bulb = LineString3d(90, [Point3d(91, 0, 4, 0), Point3d(92, 0, 5, 0)])
    without_stop = TrafficLight(93, {}, [bulb])
    lane.addRegulatoryElement(without_stop)
    assert MapQueries(data).red_light_crossing([-1, 0], [1, 0], lights(93)) is None
    assert (
        MapQueries(MapData(LaneletMap(), scope="local", has_elevation=True)).red_light_crossing(
            [-1, 0], [1, 0], None
        )
        is None
    )


def test_red_crossing_uses_actual_path_even_outside_the_mission_route():
    from t4scene.data.route import RouteData, RouteSegment

    from e2e_devkit.maps.queries import traffic_light_compliance

    scene = scene_with_native_map()
    other = Lanelet(
        100,
        LineString3d(101, [Point3d(102, -20, 13, 0), Point3d(103, 30, 13, 0)]),
        LineString3d(104, [Point3d(105, -20, 7, 0), Point3d(106, 30, 7, 0)]),
    )
    other.attributes["subtype"] = "road"
    scene.map.lanelet_map.add(other)
    scene.routes = RouteSequence(
        rows=[RouteData([RouteSegment([other.id])], timestamp_ns=0)],
        indices=np.zeros(len(scene.timestamps_ns), dtype=np.int64),
    )
    frame = scene.current_frame
    assert traffic_light_compliance(frame, [[0, 0, 0], [10, 0, 0]], frame.ego_status.ego_shape) == 0
    # An adjacent path which does not cross the controlled line is still safe.
    assert (
        traffic_light_compliance(frame, [[0, 10, 0], [10, 10, 0]], frame.ego_status.ego_shape) == 1
    )


def test_trajectory_reuses_lane_interpretation_without_caching_across_observations(monkeypatch):
    import e2e_devkit.maps.queries as geometry

    scene = scene_with_native_map()
    frame = scene.current_frame
    group = frame.traffic_lights.group_ids[0]
    frame.traffic_lights = lights(group, SignalState.GREEN)
    poses = [[0, 0, 0], [10, 0, 0], [0, 0, 0], [10, 0, 0]]
    calls = []
    interpret = geometry.interpret_lane_signal

    def counted(lane, observations):
        calls.append(lane.id)
        return interpret(lane, observations)

    monkeypatch.setattr(geometry, "interpret_lane_signal", counted)
    assert geometry.traffic_light_compliance(frame, poses, frame.ego_status.ego_shape) == 1
    assert len(calls) == 1
    frame.traffic_lights = lights(group, SignalState.RED)
    assert geometry.traffic_light_compliance(frame, poses, frame.ego_status.ego_shape) == 0
    assert len(calls) == 2


def test_a_red_stop_line_of_another_road_level_is_not_crossed():
    data, _, light = road()
    q = MapQueries(data)
    red = lights(light.id)
    level = q.stop_heights[0]
    a, b = [-1, 0], [1, 0]
    assert q.red_light_crossing(a, b, red, height=level + 1.0, level=(4.0, 0.05)) is True
    assert q.red_light_crossing(a, b, red, height=level + 8.0, level=(4.0, 0.05)) is False
    assert q.red_light_crossing(a, b, red, height=level - 8.0, level=(4.0, 0.05)) is False


@pytest.mark.parametrize(
    ("states", "mask", "expected"),
    [
        ([SignalState.RED, SignalState.GREEN], [False, True], None),
        ([SignalState.RED, SignalState.GREEN], [False, False], None),
        ([SignalState.RED, SignalState.GREEN], [True, True], None),
    ],
)
def test_masked_color_or_missing_ranking_confidence_is_unavailable(states, mask, expected):
    _, lane, group = road()
    observed = TrafficLights(
        group_ids=np.array([group.id]),
        element_offsets=np.array([0, 2]),
        element_colors=np.ma.array(states, mask=mask),
        element_shapes=np.array([SignalShape.CIRCLE] * 2),
        element_statuses=np.array([SignalStatus.ON] * 2),
    )
    assert interpret_lane_signal(lane, observed).state == expected


def test_local_path_without_controlled_crossing_is_clear():
    data, lane, light = road()
    lane.removeRegulatoryElement(light)
    data.scope = "local"
    assert MapQueries(data).red_light_crossing([-1, 0], [1, 0], None) is False


@pytest.mark.parametrize(
    ("poses", "expected"),
    [
        ([[0, 0, 0], [100, 0, 0]], 1.0),
        ([[0, 4, 0], [100, 0, 0]], 1.0),
        ([[100, 0, 0], [101, 0, 0]], 1.0),
    ],
)
def test_drivable_compliance_without_borders_passes(poses, expected):
    scene = scene_with_native_map()
    scene.map.scope = "local"
    frame = scene.current_frame
    result = drivable_compliance(frame, poses, frame.ego_status.ego_shape)
    assert np.isnan(result) if np.isnan(expected) else result == expected


@pytest.mark.parametrize("color", [SignalState.RED, SignalState.GREEN, SignalState.YELLOW])
def test_traffic_reduction_keeps_known_crossing_beyond_map_extent(color):
    scene = scene_with_native_map()
    scene.map.scope = "local"
    frame = scene.current_frame
    group = frame.traffic_lights.group_ids[0]
    frame.traffic_lights = lights(group, color)
    poses = [[0, 0, 0], [10, 0, 0], [100, 0, 0]]
    result = traffic_light_compliance(frame, poses, frame.ego_status.ego_shape)
    assert result == (0.0 if color == SignalState.RED else 1.0)
    # The verdict must not depend on splitting one straight path into two steps.
    assert (
        traffic_light_compliance(frame, [poses[0], poses[-1]], frame.ego_status.ego_shape) == result
    )
    assert (
        traffic_light_compliance(frame, [[100, 0, 0], [101, 0, 0]], frame.ego_status.ego_shape)
        == 1.0
    )


def test_single_color_selection_does_not_require_shape_but_scoring_requires_status():
    data, _, group = road()
    observation = lights(group.id)
    observation.element_shapes = None
    assert MapQueries(data).red_light_crossing([-1, 0], [1, 0], observation) is True
    observation.element_statuses = None
    assert MapQueries(data).red_light_crossing([-1, 0], [1, 0], observation) is None


def test_ring_parts_cut_a_polygon_with_a_hole_into_hole_free_rings():
    """An area with a hole (a 10 m square less a 2 m one off centre) becomes hole-free rings that cover exactly the area outside the hole."""
    shell = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hole = [(6.0, 6.0), (8.0, 6.0), (8.0, 8.0), (6.0, 8.0)]
    rings = ring_parts(np.asarray(shell), [np.asarray(hole)])
    parts = [shapely.Polygon(ring) for ring in rings]
    assert all(part.is_valid and not part.interiors for part in parts)
    covered = shapely.union_all(parts)
    assert covered.area == pytest.approx(96.0)
    assert covered.symmetric_difference(shapely.Polygon(shell, [hole])).area == pytest.approx(
        0.0, abs=1e-9
    )
    assert not covered.contains(shapely.Point(7.0, 7.0))
