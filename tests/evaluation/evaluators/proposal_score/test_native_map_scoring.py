"""Public native-map scoring keeps missing evidence and geometry semantics."""

import numpy as np
import pytest
import shapely
import torch
from t4scene.data.objects import BoxObjects
from t4scene.data.route import RouteData, RouteSegment, RouteSequence

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _components,
    _prepare_scene,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    registration,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from e2e_devkit.maps.queries import exterior_rings
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.pdms_oracle import OracleScorer
from tests.fixtures.plans import plan_of


def test_polygon_partition_preserves_concave_area_and_holes():
    polygon = shapely.Polygon(
        [(0, 0), (8, 0), (8, 8), (5, 8), (5, 3), (3, 3), (3, 8), (0, 8)],
        [[(0.5, 0.5), (0.5, 2), (2, 2), (2, 0.5)]],
    )
    restored = shapely.union_all([shapely.Polygon(ring) for ring in exterior_rings(polygon)])
    assert restored.symmetric_difference(polygon).area < 1e-10
    assert not restored.covers(shapely.Point(1, 1))


def test_polygon_partition_keeps_both_self_crossing_parts():
    polygon = shapely.Polygon([(-5, -5), (5, 5), (-5, 5), (5, -5)])
    restored = shapely.union_all([shapely.Polygon(ring) for ring in exterior_rings(polygon)])
    assert restored.equals(shapely.make_valid(polygon))


def test_polygon_partition_keeps_nested_polygons_but_not_line_remnants():
    polygon = shapely.Polygon([(-5, -5), (5, 5), (-5, 5), (5, -5), (7, -5), (5, -5)])
    restored = shapely.union_all([shapely.Polygon(ring) for ring in exterior_rings(polygon)])
    assert restored.area == 50.0
    assert restored.symmetric_difference(shapely.make_valid(polygon)).area == 0


def test_area_partition_seams_do_not_create_at_fault_collisions():
    from e2e_devkit.sim.proposals.enums import StateIndex
    from tests.fixtures import pdms_reference as formulas
    from tests.fixtures.pdms_reference import ego_area_flags

    area = shapely.Polygon(
        [(-20, -20), (20, -20), (20, 20), (-20, 20)],
        [[(10, 10), (15, 10), (15, 15), (10, 15)]],
    )
    states = np.zeros((1, StateIndex.size()))
    states[0, :2] = [-10, -9]
    states[0, StateIndex.VELOCITY_X] = 1
    assert area.contains(shapely.box(-12, -10, -8, -8))
    rings = exterior_rings(area)
    flags = ego_area_flags(states, [], rings, 4, 2)
    np.testing.assert_array_equal(flags, [[False, False, True]])
    side_actor = [np.array([[-9.5, -7.5, 0, 2, 2, 1, 0, 1, 0]])]
    assert formulas.no_at_fault_collision(states, side_actor, 4, 2, area_flags=flags) == 1
    states[0, :2] = [12.5, 12.5]
    assert ego_area_flags(states, [], rings, 4, 2)[0, 1]


@pytest.mark.parametrize(
    "missing_route", [None, RouteData([RouteSegment([987654321])], timestamp_ns=0)]
)
def test_missing_or_unresolved_route_does_not_pass_direction_or_lane_keeping(missing_route):
    scene = scene_with_native_map()
    scene.routes = RouteSequence.from_samples([missing_route] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.5, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    selected = ["driving_direction_compliance", "lane_keeping"]
    cpu = OracleScorer(config)._score_components(trajectory, scene, metric_names=selected)
    prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
    plan = torch.from_numpy(np.vstack([[0.0, 0.0, 0.0], poses]))
    gpu = _components(plan[None], None, [prepared], config, None, selected, None)
    assert all(np.isnan(cpu[name]) for name in selected)
    assert all(torch.isnan(gpu[name]) for name in selected)


def test_native_only_gpu_checks_do_not_require_a_lane_centerline():
    from lanelet2.core import Area, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData
    from t4scene.data.objects import Objects, ObjectSequence

    boundary = LineString3d(
        1,
        [
            Point3d(i + 2, x, y, 0)
            for i, (x, y) in enumerate([(-50, -10), (50, -10), (50, 10), (-50, 10)])
        ],
    )
    area = Area(10, [boundary], [])
    area.attributes["subtype"] = "intersection"
    native = LaneletMap()
    native.add(area)
    scene = scene_with_native_map()
    scene.map = MapData(
        native, scope="full", has_elevation=True, global_origin_3d=scene.global_origin_3d
    )
    scene.routes = None
    empty = Objects(
        boxes=BoxObjects(
            positions=np.empty((0, 3)),
            dimensions=np.empty((0, 3)),
            headings=np.empty(0),
            velocities=np.empty((0, 2)),
            labels=np.empty(0, dtype=int),
        )
    )
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    selected = [
        "drivable_area_compliance",
        "no_at_fault_collisions",
        "time_to_collision_within_bound",
    ]
    prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
    from e2e_devkit.sim.proposals.enums import StateIndex

    states = torch.zeros((config.num_steps + 1, StateIndex.size()), dtype=torch.float64)
    plan = torch.zeros((config.num_steps + 1, 3), dtype=torch.float64)
    result = _components(plan[None], states[None], [prepared], config, None, selected, None)
    assert all(result[name] == 1 for name in selected)
    assert prepared.route_segments is None


def test_area_projection_uses_native_elevation():
    from lanelet2.core import Area, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData

    boundary = LineString3d(
        1,
        [Point3d(i + 2, x, y, 2) for i, (x, y) in enumerate([(-2, -2), (2, -2), (2, 2), (-2, 2)])],
    )
    area = Area(10, [boundary], [])
    area.attributes["subtype"] = "intersection"
    native = LaneletMap()
    native.add(area)
    scene = scene_with_native_map()
    frame = scene.current_frame
    angle = 0.2
    transform = np.array(
        [
            [np.cos(angle), 0, np.sin(angle), 0],
            [0, 1, 0, 0],
            [-np.sin(angle), 0, np.cos(angle), 0],
            [0, 0, 0, 1],
        ]
    )
    frame.map = MapData(native, scope="full", has_elevation=True, global_origin_3d=transform)
    frame.global_origin_3d = np.eye(4)
    rings = map_layers(frame, registration(frame))[3]
    polygon = shapely.Polygon(rings[0])
    assert polygon.centroid.x == pytest.approx(2 * np.sin(angle))


@pytest.mark.parametrize(
    "right_xy",
    [
        [(-5, 5), (5, -5)],
        [(5, -5), (7, -5), (5, -5), (-5, 5)],
    ],
)
def test_repaired_lane_parts_keep_their_route_membership(right_xy):
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData

    from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
        map_scene_arrays,
        registration,
    )

    left = LineString3d(1, [Point3d(2, -5, -5, 0), Point3d(3, 5, 5, 0)])
    right = LineString3d(4, [Point3d(i + 5, x, y, 0) for i, (x, y) in enumerate(right_xy)])
    lane = Lanelet(50, left, right)
    lane.attributes["subtype"] = "road"
    native = LaneletMap()
    native.add(lane)
    frame = scene_with_native_map().current_frame
    frame.map = MapData(native, scope="full", has_elevation=True, global_origin_3d=np.eye(4))
    frame.route = RouteData([RouteSegment([50])], timestamp_ns=0)
    arrays = map_scene_arrays(
        frame,
        registration(frame),
        [np.empty((0, 9))],
        [np.empty((0,), dtype=int)],
        interval_s=0.1,
        track_ids=None,
    )
    assert len(arrays["map_rings"]) == 2
    np.testing.assert_array_equal(arrays["map_on_route_idx"], [0, 1])


@pytest.mark.parametrize("scope", ["full", "local"])
def test_fault_metrics_do_not_assume_missing_local_area_is_offroad(scope):
    from t4scene.data.objects import Objects, ObjectSequence

    from tests.fixtures.pdms_oracle import _dense_poses, _simulate

    scene = scene_with_native_map()
    scene.map.scope = scope
    empty = Objects(
        boxes=BoxObjects(
            positions=np.empty((0, 3)),
            dimensions=np.empty((0, 3)),
            headings=np.empty((0,)),
            velocities=np.empty((0, 2)),
            labels=np.empty((0,), dtype=int),
        )
    )
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 2.0, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    selected = ["no_at_fault_collisions", "time_to_collision_within_bound"]
    cpu = OracleScorer(config)._score_components(trajectory, scene, metric_names=selected)
    prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
    states = torch.from_numpy(_simulate(_dense_poses(trajectory, config), scene, config))
    plan = torch.from_numpy(np.vstack([[0.0, 0.0, 0.0], poses]))
    gpu = _components(plan[None], states[None], [prepared], config, None, selected, None)
    for name in selected:
        assert cpu[name] == 1
        assert gpu[name] == 1


def test_public_scoring_preserves_missing_components_and_counts_them_as_passing():
    from t4scene.data.objects import Objects, ObjectSequence

    scene = scene_with_native_map()
    empty = Objects(
        boxes=BoxObjects(
            positions=np.empty((0, 3)),
            dimensions=np.empty((0, 3)),
            headings=np.empty(0),
            velocities=np.empty((0, 2)),
            labels=np.empty(0, dtype=int),
        )
    )
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    scene.routes = None
    recorded_lights = scene.traffic_lights
    scene.traffic_lights = None
    config = T4NavSimScorerConfig(device="cpu", version="v2", human_penalty_filter=False)
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.5, np.zeros((config.num_steps, 2))]
    )
    plan = plan_of(poses)
    scorer = T4NavSimScorer(config)
    selected = ["score", "driving_direction_compliance", "lane_keeping", "traffic_light_compliance"]
    result = scorer.score(plan, scene, metric_names=selected)
    assert result.score == pytest.approx(1.0)
    assert all(np.isnan(result.values[name]) for name in selected[1:3])
    assert result.values["traffic_light_compliance"] == 1
    # Missing route must not hide a known red-light violation.
    scene.traffic_lights = recorded_lights
    result = scorer.score_batch([plan], [scene], metric_names=selected)[0]
    assert result.values["traffic_light_compliance"] == 0.0
    assert result.score == 0.0
    assert np.isnan(result.values["driving_direction_compliance"])


@pytest.mark.parametrize("scope", ["full", "local"])
@pytest.mark.parametrize(
    ("border_y", "expected"),
    [(None, 1.0), (0.0, 0.0), (1.0, 0.0), (1.01, 1.0)],
)
def test_dac_uses_road_border_intersection_for_cpu_and_gpu(scope, border_y, expected):
    from lanelet2.core import LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData

    from tests.fixtures.pdms_oracle import _dense_poses, _simulate

    scene = scene_with_native_map()
    native = LaneletMap()
    if border_y is not None:
        border = LineString3d(
            500, [Point3d(501, -100, border_y, 0), Point3d(502, 100, border_y, 0)]
        )
        border.attributes["type"] = "road_border"
        native.add(border)
    # No lane polygons: DAC depends on supplied physical borders, not containment.
    scene.map = MapData(
        native, scope=scope, has_elevation=True, global_origin_3d=scene.global_origin_3d
    )
    scene.routes = None
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 0.5, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    selected = ["drivable_area_compliance"]
    cpu = OracleScorer(config)._score_components(trajectory, scene, metric_names=selected)
    prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
    plan = torch.from_numpy(np.vstack([[0.0, 0.0, 0.0], poses]))
    states = torch.from_numpy(_simulate(_dense_poses(trajectory, config), scene, config))
    gpu = _components(plan[None], states[None], [prepared], config, None, selected, None)
    assert cpu["drivable_area_compliance"] == expected
    assert gpu["drivable_area_compliance"] == expected
