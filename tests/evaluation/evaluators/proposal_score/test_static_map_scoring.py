"""The same physical scene scores identically with shared map-space geometry."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from t4scene.data.ego import planar_pose_3d
from t4scene.data.objects import BoxObjects, CylinderObjects, Objects, ObjectSequence
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _components,
    _prepare_scene,
    _resolve_device_dtype,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    registration,
    static_map_geometry,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    NavSimScoringError,
    T4NavSimScorerConfig,
)
from e2e_devkit.maps.lane_index import evaluation_map_geometry
from e2e_devkit.maps.queries import map_queries
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.pdms_oracle import _dense_poses, _simulate
from tests.fixtures.plans import plan_of

METRICS = [
    "no_at_fault_collisions",
    "time_to_collision_within_bound",
    "driving_direction_compliance",
    "lane_keeping",
    "drivable_area_compliance",
    "traffic_light_compliance",
]


@pytest.mark.parametrize("configured_device", ["cuda", "cuda:2"])
def test_device_selection_tracks_current_gpu_unless_explicit(monkeypatch, configured_device):
    """A bare `cuda` scorer binds the constructing thread's GPU; an explicit card stays."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    for current in [0, 1]:
        monkeypatch.setattr(torch.cuda, "current_device", lambda index=current: index)
        device, _ = _resolve_device_dtype(T4NavSimScorerConfig(device=configured_device))
        assert device == torch.device("cuda", 2 if configured_device == "cuda:2" else current)


def obstacle(scene):
    value = Objects(
        boxes=BoxObjects(
            positions=np.array([[7.0, 0.0, 0.0]]),
            dimensions=np.array([[4.0, 2.0, 1.5]]),
            headings=np.array([0.0]),
            velocities=np.zeros((1, 2)),
            labels=np.array([PerceptionLabelV1.CAR]),
            track_ids=["stationary-car"],
        )
    )
    scene.annotations = ObjectSequence.from_frames([value] * len(scene.timestamps_ns))


def scores(scene, dtype):
    config = T4NavSimScorerConfig(device="cpu", version="v1", metric_names=METRICS)
    poses = np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))])
    plan = plan_of(poses)
    cpu = T4NavSimScorer(config).score(plan, scene).values
    prepared = _prepare_scene(scene, config, torch.device("cpu"), dtype, METRICS)
    states = torch.as_tensor(_simulate(_dense_poses(plan, config), scene, config), dtype=dtype)
    gpu = _components(
        torch.as_tensor(np.vstack([np.zeros(3), poses]), dtype=dtype)[None],
        states[None],
        [prepared],
        config,
        None,
        METRICS,
        None,
    )
    return cpu, {name: float(value) for name, value in gpu.items()}


def test_components_of_a_batch_equal_each_item_scored_alone():
    config = T4NavSimScorerConfig(device="cpu", version="v1", metric_names=METRICS)
    items = []
    for lateral in [0.0, 1.5, -2.0, 0.3]:
        scene = scene_with_native_map()
        obstacle(scene)
        poses = np.column_stack([np.arange(1, 41) * 0.5, np.full(40, lateral), np.zeros(40)])
        plan = plan_of(poses)
        prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, METRICS)
        states = torch.as_tensor(_simulate(_dense_poses(plan, config), scene, config))
        items.append((torch.as_tensor(np.vstack([np.zeros(3), poses])), states, prepared))

    def score(rows):
        poses, states, prepared = zip(*rows, strict=True)
        return _components(
            torch.stack(poses), torch.stack(states), list(prepared), config, None, METRICS, None
        )

    together = score(items)
    for index, item in enumerate(items):
        alone = score([item])
        for name in METRICS:
            torch.testing.assert_close(
                together[name][index], alone[name][0], rtol=0, atol=0, equal_nan=True
            )
    assert together["no_at_fault_collisions"].tolist() != [1.0] * len(items)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("angle", [0.7, -1.2])
def test_scene_coordinates_do_not_change_map_or_collision_scores(dtype, angle):
    scene = scene_with_native_map()
    obstacle(scene)
    baseline = scores(scene, dtype)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    translation = np.array([14.0, -23.0])
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, :2] = _planar_poses[:, :2] @ rotation.T + translation
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, 2] += angle
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    scene.ego.velocities_3d[:, :2] = scene.ego.velocities @ rotation.T
    scene.annotations.values.boxes.positions[:, :2] = (
        np.asarray(scene.annotations.values.boxes.positions[:, :2]) @ rotation.T + translation
    )
    scene.annotations.values.boxes.headings[:] += angle
    scene.annotations.values.boxes.velocities[:] = (
        np.asarray(scene.annotations.values.boxes.velocities) @ rotation.T
    )
    # New Scene coordinates describe the same physical world.
    scene.global_origin_3d[:2, 3] -= rotation.T @ translation
    scene.global_origin_3d[:2, :2] = rotation.T
    actual = scores(scene, dtype)
    for first, second in zip(baseline, actual, strict=True):
        for name in METRICS:
            assert second[name] == pytest.approx(first[name], nan_ok=True)
    assert actual[0]["no_at_fault_collisions"] == 0
    assert actual[1]["no_at_fault_collisions"] == 0


def test_geometry_and_device_buffers_are_reused_but_route_is_not_stale(tmp_path):
    first = scene_with_native_map()
    second = scene_with_native_map()
    second.map = first.map
    second.global_origin_3d[:2, :2] = [[0, -1], [1, 0]]
    second.global_origin_3d[:2, 3] = [100.0, -20.0]
    second.routes = None
    second.scene_metadata = replace(second.scene_metadata, scene_id="second")
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(first)
    writer.write(second)
    writer.finish()
    source = SceneSource(tmp_path)
    first = source.get_scene(0)
    second = source.get_scene(1)
    assert first.map is not second.map
    native = first.map.lanelet_map
    assert native is second.map.lanelet_map
    assert map_queries(first.map) is map_queries(second.map)
    assert evaluation_map_geometry(first.map) is evaluation_map_geometry(second.map)
    first_layers = map_layers(first.current_frame, registration(first.current_frame))
    second_layers = map_layers(second.current_frame, registration(second.current_frame))
    assert first_layers[0] is second_layers[0]
    assert first_layers[1] and not second_layers[1]
    config = T4NavSimScorerConfig(device="cpu", metric_names=["driving_direction_compliance"])
    one = _prepare_scene(first, config, torch.device("cpu"), torch.float32, config.metric_names)
    two = _prepare_scene(second, config, torch.device("cpu"), torch.float32, config.metric_names)
    assert (
        one.gpu_scene.map_tensors.edge_starts.data_ptr()
        == two.gpu_scene.map_tensors.edge_starts.data_ptr()
    )
    assert one.gpu_scene.map_tensors.on_route_lane_indices.numel() > 0
    assert two.gpu_scene.map_tensors.on_route_lane_indices.numel() == 0
    assert static_map_geometry(first.map) is static_map_geometry(second.map)


def test_map_translation_does_not_lose_float32_detail():
    scene = scene_with_native_map()
    obstacle(scene)
    baseline = scores(scene, torch.float32)
    shift = np.array([1_000_000.0, 2_000_000.0])
    # Mutate an unpublished copy, not the cached map.
    moved = scene_with_native_map()
    obstacle(moved)
    for point in moved.map.lanelet_map.pointLayer:
        point.x += shift[0]
        point.y += shift[1]
    moved.map = replace(moved.map)
    moved.global_origin_3d[:2, 3] += shift
    actual = scores(moved, torch.float32)
    for first, second in zip(baseline, actual, strict=True):
        for name in METRICS:
            assert second[name] == pytest.approx(first[name], nan_ok=True)


def test_direction_metric_does_not_invent_a_jump_from_map_origin():
    scene = scene_with_native_map()
    obstacle(scene)
    scene.global_origin_3d[:2, 3] = [-20.0, 0.0]  # Start exactly on the lane's entry boundary.
    cpu, gpu = scores(scene, torch.float64)
    assert cpu["driving_direction_compliance"] == 1.0
    assert gpu["driving_direction_compliance"] == 1.0


def test_route_lane_with_collapsed_boundaries_has_no_polygon():
    scene = scene_with_native_map()
    obstacle(scene)
    # A lossy map can retain a lane/centerline whose boundaries collapse in XY.
    # Prepare this unpublished map before it is used by any query or cache.
    for point in scene.map.lanelet_map.pointLayer:
        point.y = 0.0
    lanes, routes, centers, _, identities, _ = map_layers(
        scene.current_frame, registration(scene.current_frame)
    )
    assert not lanes
    assert not routes
    assert not identities
    assert len(centers) == 1
    cpu, gpu = scores(scene, torch.float64)
    assert np.isnan(cpu["driving_direction_compliance"])
    assert np.isnan(gpu["driving_direction_compliance"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_missing_obstacle_elevation_preserves_collision_evidence(dtype, angle):
    scene = scene_with_native_map()
    obstacle(scene)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    translation = np.array([14.0, -23.0])
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, :2] = _planar_poses[:, :2] @ rotation.T + translation
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[:, 2] += angle
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    scene.annotations.values.boxes.positions[:, :2] = (
        np.asarray(scene.annotations.values.boxes.positions[:, :2]) @ rotation.T + translation
    )
    scene.annotations.values.boxes.headings[:] += angle
    scene.global_origin_3d[:2, 3] -= rotation.T @ translation
    scene.global_origin_3d[:2, :2] = rotation.T
    baseline = scores(scene, dtype)
    positions = np.ma.array(scene.annotations.values.boxes.positions, copy=True)
    positions[:, 2] = np.ma.masked
    scene.annotations.values.boxes.positions = positions
    for expected, actual in zip(baseline, scores(scene, dtype), strict=True):
        for name in METRICS[:2]:
            assert expected[name] == actual[name] == 0.0


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "missing", ["none", "x", "y", "yaw", "z_height", "cylinder_extents", "cylinder_yaw"]
)
def test_stored_collision_scoring_requires_a_planar_footprint(tmp_path, backend, missing):
    scene = scene_with_native_map()
    if missing.startswith("cylinder_"):
        extents_missing = missing == "cylinder_extents"
        annotation = Objects(
            cylinders=CylinderObjects(
                positions=np.array([[7.0, 0.0, 0.0]]),
                dimensions=np.ma.array(
                    [[0.6, 0.6, 1.8]], mask=[[extents_missing, extents_missing, False]]
                ),
                headings=np.ma.array([0.0], mask=[not extents_missing]),
                velocities=np.zeros((1, 2)),
                labels=np.array([PerceptionLabelV1.PEDESTRIAN]),
                track_ids=["pedestrian"],
            )
        )
        scene.annotations = ObjectSequence.from_frames([annotation] * len(scene.timestamps_ns))
    else:
        obstacle(scene)
        boxes = scene.annotations.values.boxes
        if missing in {"x", "y", "z_height"}:
            boxes.positions = np.ma.array(boxes.positions, copy=True)
            boxes.positions[:, {"x": 0, "y": 1, "z_height": 2}[missing]] = np.ma.masked
        if missing == "yaw":
            boxes.headings = np.ma.masked_all_like(boxes.headings)
        if missing == "z_height":
            boxes.dimensions = np.ma.array(boxes.dimensions, copy=True)
            boxes.dimensions[:, 2] = np.ma.masked

    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene)
    writer.finish()
    source = SceneSource(tmp_path)
    try:
        scene = source.get_scene(0)
        device = "cpu" if backend == "cpu" else "cuda:0"
        config = T4NavSimScorerConfig(device=device, version="v1", metric_names=METRICS[:2])
        poses = np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))])
        plan = plan_of(poses)
        scorer = T4NavSimScorer(config)
        if missing in {"x", "y", "yaw", "cylinder_extents"}:
            with pytest.raises(NavSimScoringError, match="every tracked footprint"):
                scorer.score(plan, scene)
        else:
            result = scorer.score(plan, scene).values
            assert result[METRICS[0]] == result[METRICS[1]] == 0.0
    finally:
        source.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("missing_z", [False, True])
def test_public_cuda_scorer_matches_cpu(missing_z):
    scene = scene_with_native_map()
    obstacle(scene)
    if missing_z:
        positions = np.ma.array(scene.annotations.values.boxes.positions, copy=True)
        positions[:, 2] = np.ma.masked
        scene.annotations.values.boxes.positions = positions
    plan = plan_of(np.column_stack([np.arange(1, 41) * 0.5, np.zeros((40, 2))]))
    config = T4NavSimScorerConfig(device="cpu", version="v1", metric_names=METRICS)
    expected = T4NavSimScorer(config).score(plan, scene).values
    actual = T4NavSimScorer(replace(config, device="cuda:0")).score(plan, scene).values
    for name in METRICS:
        assert actual[name] == pytest.approx(expected[name], nan_ok=True)
    assert actual[METRICS[0]] == actual[METRICS[1]] == 0.0


@pytest.mark.parametrize("empty", [False, True])
def test_empty_drivable_geometry_keeps_large_coordinates_out_of_scoring(empty):
    from lanelet2.core import LaneletMap

    from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import registration
    from tests.fixtures.pdms_reference import scoring_poses

    scene = scene_with_native_map()
    obstacle(scene)
    if empty:
        scene.map = replace(scene.map, lanelet_map=LaneletMap())
        scene.routes = None
    else:
        for point in scene.map.lanelet_map.pointLayer:
            point.y = 0.0
    baseline = scores(scene, torch.float32)
    shift = np.array([1_000_000.0, 2_000_000.0])
    # Use a fresh native map: querying the baseline may cache native centerlines.
    moved = scene_with_native_map()
    if empty:
        moved.map = replace(moved.map, lanelet_map=LaneletMap())
    for point in moved.map.lanelet_map.pointLayer:
        point.x += shift[0]
        point.y = shift[1]
    scene.map = moved.map
    scene.global_origin_3d[:2, 3] += shift
    assert not registration(scene.current_frame).static
    poses = np.array([[0.01, 0.02, 0.3]])
    np.testing.assert_allclose(scoring_poses(scene.current_frame, poses), poses)
    for expected, actual in zip(baseline, scores(scene, torch.float32), strict=True):
        for name in METRICS:
            assert actual[name] == pytest.approx(expected[name], nan_ok=True)


def test_reflected_registration_uses_projected_geometry():
    from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import registration

    scene = scene_with_native_map()
    obstacle(scene)
    baseline = scores(scene, torch.float32)
    scene.map = replace(scene.map, global_origin_3d=np.diag([1.0, -1.0, -1.0, 1.0]))
    assert not registration(scene.current_frame).static
    # This road and its route are symmetric about X: reflecting the map
    # preserves the physical collision and road-compliance evidence.
    for expected, actual in zip(baseline, scores(scene, torch.float32), strict=True):
        for name in METRICS:
            assert actual[name] == pytest.approx(expected[name], nan_ok=True)


def test_static_origin_centers_the_drivable_bounds():
    scene = scene_with_native_map()
    bounds = np.asarray(map_queries(scene.map).drivable.bounds)
    offset = static_map_geometry(scene.map).offset
    np.testing.assert_allclose(bounds[:2] - offset, -(bounds[2:] - offset))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_partitioned_parent_lane_contains_all_corners(device):
    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.areas import ego_areas_torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Neither half contains all corners, but their shared parent lane does.
    rings = torch.tensor(
        [[[-2, -2], [0, -2], [0, 2], [-2, 2]], [[0, -2], [2, -2], [2, 2], [0, 2]]],
        dtype=torch.float32,
        device=device,
    )
    corners = torch.tensor(
        [[[[-1, -1], [1, -1], [1, 1], [-1, 1]]]], dtype=torch.float32, device=device
    )
    indices = torch.arange(2, device=device)
    multiple, outside = ego_areas_torch(
        corners,
        rings,
        rings.roll(-1, dims=1),
        indices,
        indices,
        (torch.zeros(2, dtype=torch.long, device=device), 1),
    )
    assert not multiple.item()
    assert not outside.item()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_relative_angle_aligned_objects_stays_finite(device, dtype, side):
    from e2e_devkit.evaluation.contacts.collisions import (
        _relative_angle,
    )

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    headings = torch.linspace(-torch.pi, torch.pi, 200001, device=device, dtype=dtype)
    direction = torch.stack([headings.cos(), headings.sin()], dim=-1)
    angles = _relative_angle(torch.zeros_like(direction), headings, side * 27 * direction)
    assert torch.isfinite(angles).all()
    expected = torch.zeros_like(angles) if side > 0 else torch.full_like(angles, torch.pi)
    torch.testing.assert_close(angles, expected, rtol=0, atol=1e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("speed, expected", [(0.995, 1.0), (1.005, 0.0)])
def test_lane_keeping_queue_is_independent_of_distant_map_geometry(device, dtype, speed, expected):
    from lanelet2.core import Lanelet, LineString3d, Point3d, getId

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import _lane_keeping

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    config = T4NavSimScorerConfig(device="cpu", metric_names=["lane_keeping"])
    poses = torch.zeros((41, 3), device=device, dtype=dtype)
    poses[:, 0] = torch.arange(41, device=device, dtype=dtype) * speed * config.interval_s
    poses[:, 1] = 1.0  # Outside the centreline tolerance, but within the road.
    for distant_road in [False, True]:
        scene = scene_with_native_map()
        if distant_road:
            # Another road changes the shared map centre, not the driven route.
            def boundary(y):
                return LineString3d(
                    getId(), [Point3d(getId(), x, y, 0) for x in [30000.0, 30050.0]]
                )

            lane = Lanelet(getId(), boundary(3), boundary(-3))
            lane.attributes["subtype"] = "road"
            scene.map.lanelet_map.add(lane)
        prepared = _prepare_scene(scene, config, torch.device(device), dtype, config.metric_names)
        assert _lane_keeping(poses[None], [prepared], config).item() == expected
