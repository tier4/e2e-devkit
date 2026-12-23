"""Renderers need public evidence, never a particular source's prepared cache.

An absent goal stays a missing observation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape, planar_pose_3d
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence, PolygonObjects

from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.viz.render.payload import EgoReadout
from e2e_devkit.viz.render.views import bev_image, goal_is_absent, prediction_bev
from tests.fixtures.datalist import identified
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.plans import plan_of
from tests.fixtures.scene import edit_recording, make_scene

SHAPE = EgoShape(length=4.0, width=2.0, base_link_to_front=3.0, base_link_to_rear_axle=0.0)
FACING = EgoReadout(0.0, 0.0, 1.0, 0.0, 0.0)  # the payload's ego facing right
NORTH = EgoReadout(0.0, 0.0, 0.0, 1.0, 0.0)  # facing up, north up


def _lane_scene(map_data: MapData, **kwargs) -> T4Scene:
    return T4Scene(
        SceneMetadata("map"),
        np.array([0]),
        0,
        ego=EgoSequence.from_planar(poses=np.zeros((1, 3)), shape=SHAPE),
        map=map_data,
        **kwargs,
    )


def test_a_map_must_be_registered_to_the_scene_and_keep_its_elevation():
    native = LaneletMap()
    left = LineString3d(10, [Point3d(1, 0, 0, 0), Point3d(2, 2, 0, 0)])
    right = LineString3d(11, [Point3d(3, 0, -2, 0), Point3d(4, 2, -2, 0)])
    native.add(Lanelet(20, left, right))
    geometry = MapData(
        native, scope="local", has_elevation=False, global_origin=np.array([10, 5, np.pi / 2])
    )
    scene_to_world = np.eye(4)
    scene_to_world[0, 3] = 10
    registered = _lane_scene(geometry, global_origin_3d=scene_to_world)
    assert bev_image(registered).shape == (800, 800, 3)
    with pytest.raises(ValueError, match="registration"):
        bev_image(_lane_scene(geometry))
    geometry.global_origin_3d = np.eye(4)
    angle = 0.2
    geometry.global_origin_3d[:3, :3] = [
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)],
    ]
    with pytest.raises(ValueError, match="observed elevation"):
        bev_image(registered)


def test_drawing_preserves_pose_masks_and_missing_history():
    scene = T4Scene(
        SceneMetadata("partial-history"),
        np.array([0, 500_000_000, 1_000_000_000]),
        1,
        ego=EgoSequence.from_planar(
            poses=np.array([[999.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            available=np.array([False, True, True]),
            shape=SHAPE,
        ),
    )
    before = scene.ego.poses.copy()
    bev_image(scene)
    np.testing.assert_array_equal(scene.ego.poses, before)


def test_masked_current_pose_is_rejected():
    scene = T4Scene(
        SceneMetadata("missing-current"),
        np.array([0]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.ma.array([[999.0, 0.0, 0.0]], mask=[[1, 0, 0]]), shape=SHAPE
        ),
    )
    with pytest.raises(ValueError, match="known ego poses"):
        bev_image(scene)


def test_public_scene_renders_short_future_without_speed_or_cache():
    scene = T4Scene(
        SceneMetadata("scene"),
        np.array([0, 500_000_000]),
        0,
        ego=EgoSequence.from_planar(
            poses=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            shape=EgoShape(
                length=4.65,
                width=1.85,
                wheel_base=2.75,
                base_link_to_front=3.55,
                base_link_to_rear_axle=0.0,
            ),
        ),
        map=MapData(
            LaneletMap(),
            map_id="metadata",
            scope="full",
            has_elevation=True,
            global_origin_3d=np.eye(4),
        ),
        global_origin_3d=np.eye(4),
    )
    plain = bev_image(scene)
    assert scene.model_data is None
    # The view follows the ego: the same drive far from the origin draws the same picture.
    poses = scene.ego.poses.copy()
    poses[:, :2] += [100, 200]
    scene.ego.poses_3d = planar_pose_3d(poses)
    np.testing.assert_array_equal(bev_image(scene), plain)


def test_2d_objects_do_not_need_height_or_speed():
    annotations = Objects(
        boxes=BoxObjects(
            positions=np.ma.array([[8.0, 2.0, 999.0]], mask=[[0, 0, 1]]),
            dimensions=np.ma.array([[2.0, 4.0, 999.0]], mask=[[0, 0, 1]]),
            headings=np.array([0.0]),
        )
    )
    scene = T4Scene(
        SceneMetadata("2d"),
        np.array([0]),
        0,
        ego=EgoSequence.from_planar(poses=np.zeros((1, 3)), shape=SHAPE),
        annotations=ObjectSequence.from_frames([annotations]),
    )
    empty = T4Scene(
        SceneMetadata("2d"),
        np.array([0]),
        0,
        ego=EgoSequence.from_planar(poses=np.zeros((1, 3)), shape=SHAPE),
    )
    assert (bev_image(scene) != bev_image(empty)).any()


def test_lidar_is_cropped_to_the_view_and_the_road_height_band():
    from e2e_devkit.viz.render.views import _lidar_points

    points = np.array(
        [
            [20.0, 0.0, 0.0, 10.0, 0.0],  # kept
            [20.0, 0.0, -3.0, 10.0, 0.0],  # ground far below the road
            [20.0, 0.0, 5.0, 10.0, 0.0],  # canopy
            [90.0, 0.0, 0.0, 10.0, 0.0],  # outside the view
            [np.nan, 0.0, 0.0, 10.0, 0.0],  # unobserved
        ]
    )
    scene = T4Scene(
        SceneMetadata("lidar"),
        np.array([0]),
        0,
        ego=EgoSequence.from_planar(poses=np.zeros((1, 3)), shape=SHAPE),
        lidar=[Lidar(points)],
    )
    np.testing.assert_array_equal(_lidar_points(scene, 60.0, FACING).numpy(), [[20.0, 0.0]])
    # in a view where the ego faces north, a point ahead is above it
    np.testing.assert_allclose(_lidar_points(scene, 60.0, NORTH).numpy(), [[0.0, 20.0]], atol=1e-12)
    assert (bev_image(scene, lidar=True) != bev_image(scene)).any()


def test_goal_is_absent_reads_all_four_columns():
    assert goal_is_absent(None)
    assert goal_is_absent(np.zeros(4, dtype=np.float32))
    # A goal the ego has already reached carries a real heading and is present.
    assert not goal_is_absent(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
    assert not goal_is_absent(np.array([180.0, 3.0, 1.0, 0.0], dtype=np.float32))


def _goal_matrix(pose: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:2, :2] = [[pose[2], -pose[3]], [pose[3], pose[2]]]
    matrix[:2, 3] = pose[:2]
    return matrix


def _scene_with_goal(root, goal: np.ndarray | None):
    """A fixture scene whose Scene goal is ``goal`` (a planar pose), or absent for None."""
    path = make_scene(root)
    edit_recording(
        path,
        lambda scene: replace(
            scene,
            goal_poses_3d=None
            if goal is None
            else np.tile(_goal_matrix(goal), (len(scene.timestamps_ns), 1, 1)),
        ),
    )
    return path


@pytest.fixture
def source_without_goal(tmp_path):
    root = tmp_path / "t4"
    path = _scene_with_goal(root, None)
    listing = identified(root=root, rows=[(path.relative_to(root).as_posix(), 20)])
    with SceneSource(listing, history=4, future=2, verify_scenes=False) as source:
        yield source


def test_source_keeps_an_absent_goal_missing(source_without_goal):
    scene = source_without_goal.get_scene(0, fields={"goal"})
    scene.validate()
    assert scene.goal_poses_3d is None
    assert scene.goal_pose_3d is None
    assert all(scene.frame_at(i).goal_pose_3d is None for i in range(len(scene.timestamps_ns)))
    sliced = scene.slice_time(0, scene.current_index + 1)
    assert sliced.goal_poses_3d is None


def test_absent_goal_survives_export(tmp_path, source_without_goal):
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    scene = source_without_goal.get_scene(0)
    output = tmp_path / "protobuf"
    writer = SceneDatasetWriter(
        output, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene)
    writer.finish()
    source = SceneSource(output)
    try:
        restored = source.get_scene(0)
    finally:
        source.close()
    assert restored.goal_poses_3d is None
    assert restored.goal_pose_3d is None


def test_bev_draws_nothing_for_an_absent_goal():
    scene = scene_with_native_map()
    bare = prediction_bev(None, None, scene=scene)
    absent = prediction_bev(None, None, scene=scene, goal_pose=np.zeros(4, dtype=np.float32))
    present = prediction_bev(
        None, None, scene=scene, goal_pose=np.array([12.0, 3.0, 1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(absent, bare)
    assert (present != bare).any()


def _turned(scene: T4Scene) -> T4Scene:
    """`scene` registered a quarter turn to the left on its map.

    Its +x, where its ego faces, then points north.
    """
    turn = np.eye(4)
    turn[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    return replace(scene, global_origin_3d=turn @ scene.global_origin_3d)


def _rich_turned_scene(turn: float, yaw: float) -> T4Scene:
    """The native-map Scene registered `turn` to the left on its map, its ego heading `yaw`.

    Every row has two tracked boxes, a polygon, a goal and a LiDAR sweep.
    """
    scene = scene_with_native_map()
    count = len(scene.timestamps_ns)
    registration = np.eye(4)
    registration[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    poses = scene.ego.poses.copy()
    poses[:, 2] = yaw
    scene.ego.poses_3d = planar_pose_3d(poses)
    objects = [
        Objects(
            boxes=BoxObjects(
                positions=np.array([[6.0 + 0.1 * row, 3.0, 0.5], [-4.0, -5.0, 0.5]]),
                dimensions=np.array([[2.0, 4.0, 1.5], [2.0, 4.0, 1.5]]),
                headings=np.array([0.4, -1.0]),
                track_ids=["a", "b"],
            ),
            polygons=PolygonObjects(
                positions=np.array([[10.0, -6.0, 0.0]]),
                vertices=np.array([[9.0, -7.0], [11.0, -7.0], [11.0, -5.0]]),
                offsets=np.array([0, 3]),
                footprint_available=np.array([True]),
            ),
        )
        for row in range(count)
    ]
    goal = np.eye(4)
    goal[:2, :2] = [[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]]
    goal[:2, 3] = [25.0, 4.0]
    sweep = np.array(
        [[20.0, 0.0, 0.0, 1.0, 0.0], [5.0, 8.0, 1.0, 1.0, 0.0], [-30.0, 10.0, 0.5, 1.0, 0.0]]
    )
    return replace(
        scene,
        global_origin_3d=registration @ scene.global_origin_3d,
        annotations=ObjectSequence.from_frames(objects),
        goal_poses_3d=np.tile(goal, (count, 1, 1)),
        lidar=[Lidar(sweep)] * count,
    )


def _turned_by(poses, heading):
    """Poses `(..., 4)` `[x, y, cos, sin]` turned by `heading` `[cos, sin]`."""
    import torch

    from e2e_devkit.geometry.transforms import rotate

    return torch.cat((rotate(poses[..., :2], heading), rotate(poses[..., 2:4], heading)), -1)


def test_north_up_turns_every_payload_layer_by_the_ego_heading_on_the_map():
    """North up, the ego stays at the origin facing its heading on the map.

    That heading is its yaw plus the registration's turn. Every layer is the ego view turned
    by that heading. Without a map registration it raises.
    """
    import torch

    from e2e_devkit.geometry.transforms import rotate
    from e2e_devkit.viz.render.scene import scene_payload
    from e2e_devkit.viz.trajectory import numpy_render_scene

    scene = numpy_render_scene(_rich_turned_scene(turn=0.7, yaw=0.2))
    plan = np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.3]])
    facing, up = scene_payload(scene, plan), scene_payload(scene, plan, north_up=True)
    heading = torch.tensor([np.cos(0.9), np.sin(0.9)], dtype=torch.float64)
    np.testing.assert_allclose(
        [up.ego.x, up.ego.y, up.ego.cos, up.ego.sin], [0, 0, *heading.tolist()], atol=1e-12
    )
    for name, ego_view, map_view in (
        ("lanes", facing.lanes.center, up.lanes.center),
        ("lane boundaries", facing.lane_boundaries.points, up.lane_boundaries.points),
        ("object polygons", facing.object_polygons.points, up.object_polygons.points),
    ):
        assert len(ego_view), name
        torch.testing.assert_close(rotate(ego_view, heading), map_view, equal_nan=True)
    for name, ego_view, map_view in (
        ("agents", facing.agents.history, up.agents.history),
        ("goal", facing.goal, up.goal),
        ("recorded future", facing.recorded_future, up.recorded_future),
        ("plan", facing.ego_plan, up.ego_plan),
    ):
        assert ego_view is not None and torch.isfinite(ego_view).any(), name
        torch.testing.assert_close(_turned_by(ego_view, heading), map_view, equal_nan=True)
    with pytest.raises(ValueError, match="map registration"):
        scene_payload(replace(scene, map=None), None, north_up=True)


def test_north_up_bev_turns_the_ego_history_the_plans_and_the_lidar(monkeypatch):
    """bev_image's own layers turn with the payload.

    They are the ego's past path, the line of each of several plans and the LiDAR points.
    """
    import torch

    from e2e_devkit.geometry.transforms import rotate
    from e2e_devkit.viz.render import views
    from e2e_devkit.viz.render.layers import SIM_LAYERS, LidarLayer, PathLayer

    drawn = []
    render = views.render_image
    monkeypatch.setattr(
        views,
        "render_image",
        lambda payload, layers: drawn.append(layers) or render(payload, layers),
    )
    scene = _rich_turned_scene(turn=0.7, yaw=0.2)
    lines = np.column_stack([np.linspace(0.25, 12.0, 40), np.zeros(40), np.linspace(0, 0.3, 40)])
    plans = {"a": plan_of(lines), "b": plan_of(lines + [0.0, 2.0, 0.0])}
    bev_image(scene, plans, lidar=True)
    bev_image(scene, plans, lidar=True, north_up=True)
    facing, up = (
        [layer for layer in layers[len(SIM_LAYERS) :] if isinstance(layer, (PathLayer, LidarLayer))]
        for layers in drawn
    )
    assert [type(layer) for layer in facing] == [PathLayer, LidarLayer, PathLayer, PathLayer]
    heading = torch.tensor([np.cos(0.9), np.sin(0.9)], dtype=torch.float64)
    for ego_view, map_view in zip(facing, up, strict=True):
        torch.testing.assert_close(
            rotate(ego_view.points[:, :2].double(), heading), map_view.points[:, :2].double()
        )


def test_north_up_of_a_scene_in_its_map_axes_is_the_ego_view():
    scene = scene_with_native_map()  # registered without a turn, its ego facing +x
    np.testing.assert_array_equal(bev_image(scene, north_up=True), bev_image(scene))
    turned = _turned(scene)
    assert (bev_image(turned, north_up=True) != bev_image(turned)).any()
