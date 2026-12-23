"""Route evaluation uses supplied geometry and preserves unavailable observations."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, getId
from t4scene.data.ego import TurnIndicator
from t4scene.data.route import RouteData, RouteSegment, RouteSequence

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _components,
    _prepare_scene,
)
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import planar_matrix
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.pdms_oracle import OracleScorer
from tests.fixtures.plans import plan_of


def route_scores(
    scene, poses, selected=("driving_direction_compliance", "lane_keeping"), *, device="cpu"
):
    config = T4NavSimScorerConfig(device="cpu", version="v2", human_penalty_filter=False)
    trajectory = plan_of(poses)
    cpu = OracleScorer(config)._score_components(trajectory, scene, metric_names=selected)
    prepared = _prepare_scene(scene, config, torch.device(device), torch.float64, selected)
    plan = torch.as_tensor(np.vstack([[0.0, 0.0, 0.0], poses]), device=device)
    gpu = _components(plan[None], None, [prepared], config, None, selected, None)
    return [{name: result[name] for name in selected} for result in (cpu, gpu)]


def parallel_lane_scene(adjacent_subtype="road"):
    def boundary(y, xs=(30, -20)):
        # Store bounds backwards so adjacency also exercises inverted native lines.
        return LineString3d(getId(), [Point3d(getId(), x, y, 0) for x in xs]).invert()

    bounds = {y: boundary(y) for y in [-9, -3, 3, 9, 15, 21, 27, 33]}
    lanes = [
        Lanelet(getId(), bounds[3], bounds[-3]),
        Lanelet(getId(), bounds[9], bounds[3]),
        Lanelet(getId(), bounds[15], bounds[9]),
        Lanelet(getId(), bounds[-3], bounds[-9]),
        Lanelet(getId(), bounds[15].invert(), bounds[21].invert()),
        Lanelet(getId(), bounds[33], bounds[27]),
        Lanelet(getId(), boundary(3, (80, 30)), boundary(-3, (80, 30))),
    ]
    native = LaneletMap()
    for index, lane in enumerate(lanes):
        lane.attributes["subtype"] = adjacent_subtype if index == 1 else "road"
        native.add(lane)
    scene = scene_with_native_map()
    scene.map = replace(scene.map, lanelet_map=native)
    scene.routes = RouteSequence(
        rows=[RouteData([RouteSegment([lanes[0].id], lanes[0].id)], timestamp_ns=0)],
        indices=np.zeros(len(scene.timestamps_ns), dtype=np.int64),
    )
    return scene


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("tilted", [False, True])
@pytest.mark.parametrize(
    "ego_x, ego_y, expected_ddc, expected_lk",
    [
        (-10, 0, 1.0, 1.0),
        (-10, 6, 1.0, 0.0),
        (-10, 12, 1.0, 0.0),
        (-10, -6, 1.0, 0.0),
        (-10, 18, 0.5, 0.0),
        (-10, 30, 0.5, 0.0),
        (40, 0, 0.5, 0.0),
    ],
    ids=["route", "left", "second-left", "right", "opposite", "other-road", "successor"],
)
def test_ddc_uses_same_direction_road_section(
    device, tilted, ego_x, ego_y, expected_ddc, expected_lk
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    scene = parallel_lane_scene()
    angle = 0.2 if tilted else 0.0
    c, s = np.cos(angle), np.sin(angle)
    scene.map.global_origin_3d = np.array(
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float
    )
    scene.global_origin_3d[:2, 3] = [ego_x, ego_y * c]
    route = scene.current_frame.route
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))])
    for result in route_scores(scene, poses, device=device):
        assert result == {
            "driving_direction_compliance": expected_ddc,
            "lane_keeping": expected_lk,
        }
    assert scene.current_frame.route is route
    assert list(route.lane_ids) == list(route.preferred_lane_ids)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    ("subtype", "expected_ddc"), [("road_shoulder", 1.0), ("pedestrian_lane", 0.5)]
)
def test_ddc_counts_only_vehicle_lanes_beside_the_route(device, subtype, expected_ddc):
    """A road shoulder is a lane; a pedestrian lane is not one (`maps.lanes.is_lane`)."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    scene = parallel_lane_scene(adjacent_subtype=subtype)
    scene.global_origin_3d[1, 3] = 6
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))])
    for result in route_scores(scene, poses, device=device):
        assert result == {"driving_direction_compliance": expected_ddc, "lane_keeping": 0.0}


@pytest.mark.parametrize("scope", ["full", "local"])
def test_route_deviation_uses_supplied_geometry_for_both_scopes(scope):
    scene = scene_with_native_map()
    scene.map.scope = scope
    poses = np.column_stack([np.arange(1, 41) * 3.0, np.zeros((40, 2))])
    for result in route_scores(scene, poses):
        assert result == {"driving_direction_compliance": 0.0, "lane_keeping": 0.0}


def test_unresolved_route_id_does_not_hide_observed_on_route_positions():
    scene = scene_with_native_map()
    lane_id = scene.current_frame.route.lane_ids[0]
    scene.routes = RouteSequence(
        rows=[RouteData([RouteSegment([lane_id, 987654321])], timestamp_ns=0)],
        indices=np.zeros(len(scene.timestamps_ns), dtype=np.int64),
    )
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))])
    for result in route_scores(scene, poses):
        assert all(value == 1 for value in result.values())


def test_positions_far_from_supplied_route_are_deviations():
    scene = scene_with_native_map()
    scene.map.scope = "local"
    scene.map.global_origin_3d = planar_matrix(float64([1000.0, 0.0, 1.0, 0.0])).numpy()
    poses = np.column_stack([np.arange(1, 41) * 3.0, np.zeros((40, 2))])
    for result in route_scores(scene, poses):
        assert all(value == 0 for value in result.values())


def test_route_violations_persist_beyond_supplied_road_extent():
    scene = scene_with_native_map()
    scene.map.scope = "local"
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.full(40, 6.0), np.zeros(40)])
    poses[24:, 0] += 200
    for result in route_scores(scene, poses):
        assert all(value == 0 for value in result.values())


def test_positions_beyond_supplied_road_continue_lane_deviation():
    scene = scene_with_native_map()
    scene.map.scope = "local"
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.ones(40), np.zeros(40)])
    poses[14:27, 0] += 100
    for result in route_scores(scene, poses, ("lane_keeping",)):
        assert result["lane_keeping"] == 0


@pytest.mark.parametrize("masked_index", [30, 70])
def test_missing_indicator_does_not_clear_observed_lane_change(masked_index):
    scene = scene_with_native_map()
    scene.ego.turn_indicators = np.ma.array(
        np.full(len(scene.timestamps_ns), TurnIndicator.LEFT, dtype=int),
        mask=False,
    )
    scene.ego.turn_indicators.mask[masked_index] = True
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.ones(40), np.zeros(40)])
    for result in route_scores(scene, poses, ("lane_keeping",)):
        assert result["lane_keeping"] == 1


@pytest.mark.parametrize("known_disabled_count", [0, 2])
@pytest.mark.parametrize("unknown_encoding", ["mask", "public_code"])
def test_unknown_indicator_cannot_establish_continuous_lane_violation(
    known_disabled_count, unknown_encoding
):
    scene = scene_with_native_map()
    scene.ego.turn_indicators = np.ma.array(
        np.full(len(scene.timestamps_ns), TurnIndicator.DISABLED, dtype=int),
        mask=True,
    )
    scene.ego.turn_indicators.mask[
        scene.current_index : scene.current_index + known_disabled_count
    ] = False
    if unknown_encoding == "public_code":
        scene.ego.turn_indicators = scene.ego.turn_indicators.filled(TurnIndicator.UNKNOWN)
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.ones(40), np.zeros(40)])
    for result in route_scores(scene, poses, ("lane_keeping",)):
        assert result["lane_keeping"] == 1
