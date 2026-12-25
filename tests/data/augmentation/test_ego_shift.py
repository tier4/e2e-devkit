"""The rigid ego shift of a Scene, its checks and its joined future (e2e_devkit.data.augmentation.ego_shift)."""

import math
from dataclasses import replace
from itertools import count
from unittest import mock

import numpy as np
import pytest
import torch
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoShape, EgoStatus, TurnIndicator
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence, PolygonObjects

from e2e_devkit.data.augmentation import ego_shift
from e2e_devkit.data.augmentation.ego_shift import (
    JOIN_NEARS_AGENT,
    LEAVES,
    NO_JOIN,
    TOUCHES_AGENT,
    ShiftRules,
    _anchor_pose,
    _ego_to_map,
    _leaves_drivable,
    _recorded_future,
    _recorded_history,
    _road_borders,
    check_shifts,
    join_shifts,
    shift_offsets,
    shifted_scenes,
)
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.boxes import box_clearance, box_corners, ego_box_params
from e2e_devkit.geometry.transforms import planar_matrix, pose_to_local, pose_to_world
from e2e_devkit.maps import batch_borders
from e2e_devkit.maps.queries import frame_footprints, map_queries

# Rows of the test Scene: from row 10, a 5 s recorded future, long enough at 1 m/s for the join to end inside it.
FRAMES = 61
SHAPE = EgoShape(
    length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0, base_link_to_rear_axle=0.0
)


def mapped_scene(current_index=10, frames=FRAMES, map_data=None):
    """An ego driving 1 m/s along x from x = 0 on a lane spanning y in [-2, 2] over `frames` rows, anchored at `current_index`."""
    if map_data is None:
        map_data = lane_map()
    rows = []
    for i in range(frames):
        time = 1_000_000_000 + i * 100_000_000
        pose = np.eye(4)
        pose[0, 3] = i * 0.1
        ego = EgoStatus(
            ego_pose_3d=pose,
            ego_velocity_3d=np.array([1.0, 0.0, 0.0]),
            ego_acceleration_3d=np.array([0.1, 0.0, 0.0]),
            acceleration_timestamp_ns=time,
            angular_velocity_3d=np.zeros(3),
            turn_indicator=TurnIndicator.DISABLED,
            odometry_timestamp_ns=time,
            tire_steering_angle=0.0,
            tire_steering_timestamp_ns=time,
            turn_indicator_timestamp_ns=time,
            ego_shape=SHAPE,
        )
        rows.append(T4Frame(i, time, ego_status=ego, map=map_data, global_origin_3d=np.eye(4)))
    scene = T4Scene.from_frames(SceneMetadata("ego-shift"), rows)
    return replace(scene, current_index=current_index)


def lane_map(y=0.0):
    """One lane along x from -50 to 100 m spanning `y` ± 2 m."""
    ids = count(100)

    def line(offset):
        result = LineString3d(next(ids), [Point3d(next(ids), x, y + offset, 0) for x in (-50, 100)])
        result.attributes["type"] = "line_thin"
        return result

    lane = Lanelet(10, line(2), line(-2))
    lane.attributes["subtype"] = "road"
    native = LaneletMap()
    native.add(lane)
    return MapData(native, scope="full", has_elevation=True, global_origin_3d=np.eye(4))


def rules(**kwargs):
    return ShiftRules(
        **{
            "agent_gap_m": 0.0,
            "own_lane_centre_m": 1.0,
            "own_lane_heading_deg": 30.0,
            "lanes_radius_m": 5.0,
            "region": None,
            "device": torch.device("cpu"),
            **kwargs,
        }
    )


def quads(xy, yaw=0.0, length=4.0, width=2.0):
    """Agent boxes `(N, 4, 2)` centred at `xy` `(N, 2)`."""
    xy = torch.as_tensor(np.asarray(xy, dtype=np.float64))
    n = len(xy)
    poses = xy_yaw_to_xy_cos_sin(
        torch.column_stack([xy, torch.full((n,), yaw, dtype=torch.float64)])
    )
    return box_corners(
        poses,
        torch.zeros(n, dtype=torch.float64),
        *(torch.full((n,), v, dtype=torch.float64) for v in (length, width)),
    )


def with_agents(scene, placed, headings=None):
    """`scene` with the agent boxes `placed` `{row: [(x, y, length, width), ...]}` (Scene axes, heading 0 or `headings` `{row: [...]}`) as its annotations; a row not in `placed` has none."""

    def objects(row):
        found = placed.get(row, [])
        values = np.asarray(found, dtype=np.float64).reshape(-1, 4)
        n = len(values)
        return Objects(
            boxes=BoxObjects(
                positions=np.column_stack((values[:, :2], np.zeros(n))),
                dimensions=np.column_stack((values[:, 3], values[:, 2], np.ones(n))),
                headings=np.asarray((headings or {}).get(row, np.zeros(n)), dtype=np.float64),
                labels=np.ones(n, dtype=np.int64),
                track_ids=tuple(f"agent-{row}-{k}" for k in range(n)),
            ),
            timestamp_ns=int(scene.timestamps_ns[row]),
        )

    rows = range(len(scene.timestamps_ns))
    return replace(scene, annotations=ObjectSequence.from_frames([objects(row) for row in rows]))


def agent_x(row):
    """The x of the agent of `agent_ahead`: 10 m ahead of the ego, driving with it at 1 m/s."""
    return 10.0 + row * 0.1


def agent_ahead(scene):
    """`scene` with one agent 10 m ahead of the ego, driving with it at 1 m/s, on every row."""
    rows = range(len(scene.timestamps_ns))
    return with_agents(scene, {row: [(agent_x(row), 0.0, 4.0, 2.0)] for row in rows})


def checked(scene, moves, gaps=None, gap_region="own_lane", cap=5.0, **kwargs):
    moves = torch.tensor(moves, dtype=torch.float64)
    gaps = torch.zeros(len(moves), dtype=torch.bool) if gaps is None else torch.tensor(gaps)
    return check_shifts(
        scene,
        moves,
        rules(**kwargs),
        gaps=gaps,
        gap_region=gap_region,
        gap_cap_m=cap,
    )


def box_of(scene):
    """The ego box `(3,)` of `scene` as the checks take it."""
    return torch.tensor(ego_box_params(scene.ego.shape), dtype=torch.float64)


def live(scene, lateral, yaw):
    """The recorded and the displaced current pose `[x, y, cos, sin]` of `scene` in Scene axes."""
    anchor = _anchor_pose(scene)
    move = torch.tensor([[lateral, yaw]], dtype=torch.float64)
    return anchor, pose_to_world(shift_offsets(move)[0], anchor)


def test_a_gap_share_is_that_share_of_the_room_in_the_own_lane():
    # The lane spans y in [-2, 2] and the box is 2 m wide: 1 m of room on each side.
    check = checked(mapped_scene(), [[0.25, 0.0], [-0.75, 0.0]], gaps=[True, True])
    assert check.reasons == [None, None]
    np.testing.assert_allclose(check.gap_m, [1.0, 1.0])
    np.testing.assert_allclose(check.join.offsets[:, 1], [0.25, -0.75])
    capped = checked(mapped_scene(), [[0.5, 0.0]], gaps=[True], cap=0.4)
    np.testing.assert_allclose(capped.join.offsets[:, 1], [0.2])


def test_a_gap_share_needs_the_recorded_ego_inside_its_region():
    """An ego off every lane has no own lane: its gap shares are refused, its moves in metres are checked (off the road already, a move does not newly leave it)."""
    far = mapped_scene(map_data=lane_map(50.0))
    check = checked(far, [[0.5, 0.0], [0.1, 0.0]], gaps=[True, False])
    assert check.reasons == ["the recorded ego is not inside the own lane", None]
    assert check.join.rows.tolist() == [1]


def test_a_move_is_refused_where_the_ego_newly_leaves_the_drivable_area():
    check = checked(mapped_scene(), [[0.5, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, math.radians(10)]])
    assert check.reasons == [None, LEAVES, LEAVES, None]
    assert check.join.rows.tolist() == [0, 3]


def test_a_move_is_refused_where_its_box_leaves_the_lane_region():
    """The lane region is checked before the drivable area: 1.5 m to the side leaves both."""
    check = checked(mapped_scene(), [[0.9, 0.0], [1.5, 0.0]], region="own_lane")
    assert check.reasons == [None, "the displaced ego leaves the own lane"]


def test_the_road_tests_agree_with_the_maps_per_footprint_ones():
    """`_leaves_drivable`, every box in one call, gives what the map queries' drivable area and a footprint crossing a road border give footprint by footprint, with a road border beside and across the lane."""
    original = mapped_scene()
    native = original.current_frame.map.lanelet_map
    for first, points in ((900, [(-50, 1.6), (100, 1.6)]), (910, [(3.0, -1.9), (3.0, -1.2)])):
        border = LineString3d(
            first, [Point3d(first + 1 + i, x, y, 0) for i, (x, y) in enumerate(points)]
        )
        border.attributes["type"] = "road_border"
        native.add(border)
    frame, shape = original.current_frame, original.ego.shape
    queries = map_queries(frame.map)
    assert len(queries.borders) == 2
    generator = torch.Generator().manual_seed(0)
    moves = (torch.rand(200, 2, dtype=torch.float64, generator=generator) - 0.5) * torch.tensor(
        [5.0, 1.0], dtype=torch.float64
    )
    offsets = shift_offsets(moves)

    def road(offset):
        pose = [float(offset[0]), float(offset[1]), float(cos_sin_to_yaw(offset[2:4]))]
        (footprint,) = frame_footprints(frame, np.asarray([pose]), shape)
        crossing = any(footprint.intersects(border) for border in queries.borders)
        return not queries.drivable.covers(footprint), crossing

    out, touching = road(torch.tensor([0.0, 0.0, 1.0, 0.0]))
    expected = [(o and not out) or (t and not touching) for o, t in map(road, offsets)]
    recorded = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    found = _leaves_drivable(
        map_queries(frame.map),
        _road_borders(frame.map, route_of(original, recorded)),
        _ego_to_map(frame),
        planar_matrix(_anchor_pose(original)),
        box_of(original),
        recorded,
        offsets[:, None],
    )
    assert found[:, 0].tolist() == expected
    assert 10 < sum(expected) < 190  # both outcomes are exercised


def test_each_history_row_is_tested_against_its_recorded_row():
    """A turn swings the history rows far behind the ego out of the lane (y in [-2, 2]) while the near ones and the recorded ones stay inside."""
    original = mapped_scene()
    frame = original.current_frame
    history = torch.tensor(
        [[x, 0.0, 1.0, 0.0] for x in (-20.0, -10.0, -1.0, 0.0)], dtype=torch.float64
    )
    turn = shift_offsets(torch.tensor([[0.0, math.radians(10)]], dtype=torch.float64))
    found = _leaves_drivable(
        map_queries(frame.map),
        _road_borders(frame.map, route_of(original, history)),
        _ego_to_map(frame),
        planar_matrix(_anchor_pose(original)),
        box_of(original),
        history,
        pose_to_world(history[None], turn[:, None]),
    )
    assert found.tolist() == [[True, True, False, False]]


def route_of(scene, history):
    """The points `(P, 3)` `[x, y, height]` in Scene axes of the poses `history` `(P, 4)` in current-ego axes, at the current row's height."""
    anchor = _anchor_pose(scene)
    height = _recorded_history(scene, anchor)[1][-1, 2]
    xy = pose_to_world(history, anchor)[:, :2]
    return torch.column_stack((xy, height.expand(len(xy))))


@pytest.mark.parametrize(("height", "touches"), [(0.0, True), (10.0, False)])
def test_a_road_border_on_another_level_is_not_touched(height, touches):
    """A road border across the lane ahead touches a move that reaches it on the ego's road level, and not on a bridge 10 m above it."""
    original = mapped_scene()
    native = original.current_frame.map.lanelet_map
    border = LineString3d(920, [Point3d(921, 3.0, -1.9, height), Point3d(922, 3.0, -1.2, height)])
    border.attributes["type"] = "road_border"
    native.add(border)
    frame = original.current_frame
    recorded = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    reaches = shift_offsets(torch.tensor([[-0.6, 0.0]], dtype=torch.float64))
    found = _leaves_drivable(
        map_queries(frame.map),
        _road_borders(frame.map, route_of(original, recorded)),
        _ego_to_map(frame),
        planar_matrix(_anchor_pose(original)),
        box_of(original),
        recorded,
        reaches[:, None],
    )
    assert found.tolist() == [[touches]]


def wide_road_with_borders(*ys):
    """A Scene on a road 40 m wide (y in [-20, 20]) with a road border along x from -40 to -20 at each of `ys`."""
    ids = count(800)

    def line(points, kind):
        result = LineString3d(next(ids), [Point3d(next(ids), x, v, 0) for x, v in points])
        result.attributes["type"] = kind
        return result

    lane = Lanelet(
        10, line([(-50, 20), (100, 20)], "line_thin"), line([(-50, -20), (100, -20)], "line_thin")
    )
    lane.attributes["subtype"] = "road"
    native = LaneletMap()
    native.add(lane)
    for y in ys:
        native.add(line([(-40, y), (-20, y)], "road_border"))
    return mapped_scene(
        map_data=MapData(native, scope="full", has_elevation=True, global_origin_3d=np.eye(4))
    )


@pytest.mark.parametrize(("lateral", "touches"), [(4.0, True), (1.0, False)])
def test_a_border_beyond_the_box_s_reach_is_found_by_a_row_moved_far_from_its_recorded_pose(
    lateral, touches
):
    """A history row 30 m back, moved 4 m across, reaches a border 4.5 m beside its recorded pose, beyond the box's own reach (about 3.2 m) from it, while a nearer border 2.5 m on the other side, within that reach, is touched by neither box: the query's reach grows by the move, so the far border is kept. Moved 1 m, it does not reach the border."""
    original = wide_road_with_borders(4.5, -2.5)
    frame = original.current_frame
    recorded = torch.tensor([[-30.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    moved = recorded.clone()
    moved[:, 1] = lateral
    found = _leaves_drivable(
        map_queries(frame.map),
        _road_borders(frame.map, route_of(original, recorded)),
        _ego_to_map(frame),
        planar_matrix(_anchor_pose(original)),
        box_of(original),
        recorded,
        moved[None],
    )
    assert found.tolist() == [[touches]]


def test_more_borders_within_reach_than_the_query_keeps_raise(monkeypatch):
    """The border test raises, rather than miss a border, when more segments lie within a row's reach than `BatchBorders.near` keeps (`NEAREST_SEGMENTS`, here 0 so that the one border is too many)."""
    monkeypatch.setattr(batch_borders, "NEAREST_SEGMENTS", 0)
    original = wide_road_with_borders(2.0)
    frame = original.current_frame
    recorded = torch.tensor([[-30.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="reach"):
        _leaves_drivable(
            map_queries(frame.map),
            _road_borders(frame.map, route_of(original, recorded)),
            _ego_to_map(frame),
            planar_matrix(_anchor_pose(original)),
            box_of(original),
            recorded,
            recorded[None],
        )


def test_a_map_without_road_borders_has_none():
    original = mapped_scene()
    route = route_of(original, torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64))
    assert _road_borders(original.current_frame.map, route) is None


def test_a_move_whose_moved_history_leaves_the_road_is_noted():
    original = mapped_scene()
    real = ego_shift._leaves_drivable

    def oldest_row_off_road(*args):
        out = real(*args).clone()
        out[0, 0] = True  # the oldest history row of the first move checked
        return out

    with mock.patch.object(ego_shift, "_leaves_drivable", oldest_row_off_road):
        check = checked(original, [[0.5, 0.0], [-0.5, 0.0]])
    assert check.join.history_off_road.tolist() == [True, False]


def test_a_move_is_refused_where_its_box_newly_reaches_an_agent():
    original = agent_ahead(mapped_scene())
    anchor, _ = live(original, 0.0, 0.0)
    ego = box_corners(anchor[None], *box_of(original)[:, None].unbind())
    agent = quads([[agent_x(original.current_index), 0.0]])
    recorded = float(box_clearance(ego[:, None], agent[None]).min())
    # A turn brings the front corner closer to the agent ahead; a sideways shift keeps the gap.
    moves = [[0.0, math.radians(10)], [0.5, 0.0]]
    check = checked(original, moves, agent_gap_m=recorded - 1e-6)
    assert check.reasons[0] == TOUCHES_AGENT
    assert check.reasons[1] is None
    # An agent the recorded ego is already within the gap of does not refuse anything.
    assert checked(original, moves, agent_gap_m=recorded + 50.0).reasons == [
        None,
        None,
    ]


def test_a_scene_the_checks_cannot_read_gives_a_reason():
    last = mapped_scene(current_index=FRAMES - 1)
    assert checked(last, [[0.5, 0.0]]).reasons == ["the Scene has no recorded future to join onto"]
    original = mapped_scene()
    available = np.ones(len(original.timestamps_ns), bool)
    available[-1] = False
    missing = replace(original, ego=replace(original.ego, available=available))
    reason = "the recorded ego is missing rows from the current one on"
    assert checked(missing, [[0.5, 0.0]]).reasons == [reason]


def test_a_shape_without_its_width_gives_a_reason():
    original = mapped_scene()
    shape = replace(original.ego.shape, width=None)
    widthless = replace(original, ego=replace(original.ego, shape=shape))
    assert checked(widthless, [[0.5, 0.0]]).reasons == ["the ego shape does not give its box"]


def test_a_rear_axle_away_from_base_link_is_refused():
    """The ego poses are at base_link, the rear axle projected on the ground (`geometry.boxes.ego_shape_row`)."""
    original = mapped_scene()
    shape = replace(original.ego.shape, base_link_to_rear_axle=1.2)
    offset = replace(original, ego=replace(original.ego, shape=shape))
    with pytest.raises(ValueError, match="base_link_to_rear_axle must be 0"):
        checked(offset, [[0.5, 0.0]])


def test_a_gap_share_needs_its_region_and_cap():
    with pytest.raises(ValueError, match="gap_cap_m"):
        checked(mapped_scene(), [[0.5, 0.0]], gaps=[True], cap=None)


def test_a_joined_future_is_checked_against_the_agents_rows_after_the_current_one():
    """Two moves on a straight recorded future along x: an agent beside the first move's joined future at row 2 (and far from the recorded ego there) refuses the first only; an agent the recorded ego is already within the gap of refuses nothing."""
    steps = torch.arange(4, dtype=torch.float64)
    recorded = torch.stack((steps, torch.zeros(4), torch.ones(4), torch.zeros(4)), dim=-1)
    box = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64)
    displaced = torch.tensor([[0.0, 3.0, 1.0, 0.0], [0.0, -3.0, 1.0, 0.0]], dtype=torch.float64)
    # Each move keeps its lateral offset along the next three rows, in its own axes.
    future = torch.zeros(2, 3, 6, dtype=torch.float64)
    future[..., 0], future[..., 2] = steps[1:], 1.0

    def agent_at(y):
        return (box.numpy(), recorded.numpy(), quads([[3.0, y]]).numpy(), np.array([2]))

    near = ego_shift._joined_nears_agent
    (close,), (strays,) = near(
        [future], [[True, True]], [displaced.numpy()], [agent_at(6.0)], 1.0, "cpu"
    )
    assert (close, strays) == ([True, False], [False, False])
    (close,), _ = near([future], [[True, True]], [displaced.numpy()], [agent_at(1.5)], 1.0, "cpu")
    assert close == [False, False]
    # Scenes of one group are checked together, each against its own agents.
    close, _ = near(
        [future, future[1:]],
        [[True, True], [True]],
        [displaced.numpy(), displaced[1:].numpy()],
        [agent_at(1.5), agent_at(-6.0)],
        1.0,
        "cpu",
    )
    assert close == [[False, False], [True]]
    astray = displaced.clone()
    astray[0, 1] = ego_shift.FUTURE_AGENT_REACH_M + 1.0
    # A feasible future that strays beyond the reach is named; an infeasible one is not.
    _, strays = near(
        [future, future],
        [[True, True], [False, True]],
        [astray.numpy()] * 2,
        [agent_at(6.0)] * 2,
        1.0,
        "cpu",
    )
    assert strays == [[True, False], [False, False]]


def test_the_joined_future_starts_at_the_moved_ego_and_joins_the_recorded_one():
    original = mapped_scene()
    check = checked(original, [[0.5, 0.0]])
    (joined,) = join_shifts([check.join], 0.0, "cpu")
    assert joined.reasons == [None]
    assert joined.lateral_m == [0.5]
    assert joined.yaw_rad == [0.0]
    future = joined.futures[0].numpy()
    assert future.shape == (FRAMES - 11, 6)
    poses, _, _ = _recorded_future(original)
    _, moved = live(original, 0.5, 0.0)
    recorded = pose_to_local(poses[1:], moved).numpy()
    gap = np.linalg.norm(future[:, :2] - recorded[:, :2], axis=1)
    assert gap[0] == pytest.approx(0.5, abs=0.05)
    # The join ends inside the recorded future: on the recorded path by its last row.
    assert gap[-1] < 1e-3
    assert np.all(np.diff(gap) <= 1e-9)


def test_a_join_that_cannot_end_inside_the_recorded_future_is_refused():
    # 2 s of recorded future at 1 m/s: half a metre back onto the path would turn faster than the join allows.
    check = checked(mapped_scene(frames=31), [[0.5, 0.0]])
    (joined,) = join_shifts([check.join], 0.0, "cpu")
    assert joined.reasons == [NO_JOIN]


def test_a_joined_future_that_nears_an_agent_is_refused():
    """An agent beside the recorded ego two rows on, 0.4 m from its box: the future joined from 0.5 m to its side comes within 0.1 m of it, the one from 0.5 m to the other side does not."""
    original = mapped_scene()
    original = with_agents(original, {original.current_index + 2: [(2.2, 1.6, 1.0, 0.4)]})
    check = checked(original, [[0.5, 0.0], [-0.5, 0.0]])
    (joined,) = join_shifts([check.join], 0.1, "cpu")
    assert joined.reasons == [JOIN_NEARS_AGENT, None]


def test_the_joins_of_scenes_together_equal_each_scene_alone():
    # Two Scenes share a future length and are joined together; the third has its own.
    scenes = [mapped_scene(10), mapped_scene(12), mapped_scene(5)]
    moves = [[0.5, 0.0], [-0.5, math.radians(10)], [0.0, math.radians(-10)]]
    checks = [checked(agent_ahead(scene), moves) for scene in scenes]
    together = join_shifts([c.join for c in checks], 0.0, "cpu")
    for check, batched in zip(checks, together, strict=True):
        (alone,) = join_shifts([check.join], 0.0, "cpu")
        assert batched.reasons == alone.reasons
        assert batched.lateral_m == alone.lateral_m
        assert batched.yaw_rad == alone.yaw_rad
        torch.testing.assert_close(batched.futures, alone.futures, rtol=0, atol=0)


def test_no_join_is_an_empty_batch():
    assert join_shifts([], 0.0, "cpu") == []


def test_the_history_moves_with_the_ego_and_the_future_stays():
    original = mapped_scene(current_index=20)
    (out,) = shifted_scenes(original, torch.tensor([[0.5, 0.0]], dtype=torch.float64))
    before = np.ma.getdata(original.ego.poses_3d)
    after = np.ma.getdata(out.ego.poses_3d)
    np.testing.assert_allclose(after[:21, 1, 3] - before[:21, 1, 3], 0.5)
    np.testing.assert_allclose(after[:21, 0, 3], before[:21, 0, 3])
    np.testing.assert_array_equal(after[21:], before[21:])


def test_a_turn_rotates_the_history_about_the_current_pose():
    original = mapped_scene(current_index=20)
    move = torch.tensor([[0.0, math.radians(90)]], dtype=torch.float64)
    (out,) = shifted_scenes(original, move)
    after = np.ma.getdata(out.ego.poses_3d)
    current = np.ma.getdata(original.ego.poses_3d)[20, :2, 3]
    # One metre behind the ego ends up one metre to its right after a left turn of 90 degrees.
    np.testing.assert_allclose(after[10, :2, 3] - current, [0.0, -1.0], atol=1e-9)
    np.testing.assert_allclose(after[20, :2, 3], current, atol=1e-9)
    np.testing.assert_allclose(after[20, :2, :2], [[0.0, -1.0], [1.0, 0.0]], atol=1e-9)
    velocity = np.ma.getdata(out.ego.velocities_3d)[20]
    np.testing.assert_allclose(velocity, [0.0, 1.0, 0.0], atol=1e-9)


@pytest.mark.parametrize("move", [(math.nan, 0.0), (0.5, math.nan), (math.inf, 0.0)])
def test_a_move_that_is_not_finite_is_refused(move):
    scene = mapped_scene()
    with pytest.raises(ValueError, match="a move must be finite"):
        checked(scene, [move])
    with pytest.raises(ValueError, match="a move must be finite"):
        shifted_scenes(scene, torch.tensor([move], dtype=torch.float64))


def test_no_moves_give_no_shifted_scenes():
    assert shifted_scenes(mapped_scene(), torch.zeros((0, 2), dtype=torch.float64)) == []


def test_a_shifted_scene_takes_its_joined_future():
    original = mapped_scene()
    check = checked(original, [[0.5, 0.0]])
    (joined,) = join_shifts([check.join], 0.0, "cpu")
    future = joined.futures[0].numpy()
    (out,) = shifted_scenes(original, torch.tensor([[0.5, 0.0]], dtype=torch.float64), [future])
    pose = np.ma.getdata(out.ego.poses_3d)
    _, moved = live(original, 0.5, 0.0)
    np.testing.assert_allclose(pose[10, :2, 3], moved[:2].numpy(), atol=1e-9)
    world = pose_to_world(torch.as_tensor(future[:, :4]), moved).numpy()
    np.testing.assert_allclose(pose[11:, :2, 3], world[:, :2], atol=1e-6)
    # The join gives no accelerations: the joined rows' are masked, the history's are kept.
    acceleration = out.ego.accelerations_3d
    assert np.ma.getmaskarray(acceleration)[11:].all()
    assert not np.ma.getmaskarray(acceleration)[:11].any()
    np.testing.assert_allclose(np.ma.getdata(acceleration)[:11, 0], 0.1)


def test_an_agent_box_of_unknown_heading_is_refused():
    original = mapped_scene()
    now = original.current_index
    scene = with_agents(original, {now: [(6.0, 1.0, 4.0, 2.0)]}, headings={now: [np.nan]})
    with pytest.raises(ValueError, match="headings"):
        checked(scene, [[0.5, 0.0]])


def with_current_objects(scene, objects):
    """`scene` with `objects` as the annotations of its current row and none on the others, unvalidated so that a row the readers refuse can be built."""
    empty = with_agents(scene, {})
    frames = [empty.annotations.at(row) for row in range(len(scene.timestamps_ns))]
    frames[scene.current_index] = replace(
        objects, timestamp_ns=frames[scene.current_index].timestamp_ns
    )
    return replace(scene, annotations=ObjectSequence.from_frames(frames, validate=False))


def square_polygon(x0, x1, y0, y1, available=True):
    """One polygon agent, the rectangle `[x0, x1] x [y0, y1]` (Scene axes), without a heading; without its footprint unless `available`."""
    ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return PolygonObjects(
        positions=np.array([[(x0 + x1) / 2, (y0 + y1) / 2, 0.0]]),
        labels=np.zeros(1, dtype=np.int64),
        track_ids=("shape",),
        vertices=ring if available else np.zeros((0, 2)),
        offsets=np.array([0, 4 if available else 0]),
        footprint_available=np.array([available]),
    )


def test_a_move_into_a_polygon_agent_is_refused():
    """A polygon agent 0.3 m beside the ego (y in [1.3, 1.8]) is checked as its enclosing box: a move 0.5 m towards it is refused, one away from it is not."""
    scene = with_current_objects(
        mapped_scene(), Objects(polygons=square_polygon(1.0, 3.0, 1.3, 1.8))
    )
    assert checked(scene, [[0.5, 0.0], [-0.5, 0.0]]).reasons == [TOUCHES_AGENT, None]


def test_a_polygon_agent_without_its_footprint_is_left_out_and_the_others_are_checked():
    """A polygon without its footprint has no box to place: beside one (y in [-1.8, -1.3]) a move towards it passes, while a move towards a usable polygon on the other side is still refused."""
    usable = square_polygon(1.0, 3.0, 1.3, 1.8)
    missing = square_polygon(1.0, 3.0, -1.8, -1.3, available=False)
    polygons = PolygonObjects(
        positions=np.vstack((usable.positions, missing.positions)),
        labels=np.zeros(2, dtype=np.int64),
        track_ids=("shape", "unknown shape"),
        vertices=usable.vertices,
        offsets=np.array([0, 4, 4]),
        footprint_available=np.array([True, False]),
    )
    scene = with_current_objects(mapped_scene(), Objects(polygons=polygons))
    assert checked(scene, [[0.5, 0.0], [-0.5, 0.0]]).reasons == [TOUCHES_AGENT, None]


def test_an_agent_the_recorded_ego_is_within_the_gap_of_does_not_free_moves_towards_another():
    """The recorded ego is 0.05 m from one polygon agent (y in [-1.1, -1.05]) and 0.3 m from another (y in [1.3, 1.8]), with a gap of 0.1 m: a move 0.5 m towards the far one is refused, one towards the near one is not."""
    near = square_polygon(1.0, 3.0, -1.1, -1.05)
    far = square_polygon(1.0, 3.0, 1.3, 1.8)
    polygons = PolygonObjects(
        positions=np.vstack((far.positions, near.positions)),
        labels=np.zeros(2, dtype=np.int64),
        track_ids=("far", "near"),
        vertices=np.vstack((far.vertices, near.vertices)),
        offsets=np.array([0, 4, 8]),
        footprint_available=np.array([True, True]),
    )
    scene = with_current_objects(mapped_scene(), Objects(polygons=polygons))
    assert checked(scene, [[0.5, 0.0], [-0.5, 0.0]], agent_gap_m=0.1).reasons == [
        TOUCHES_AGENT,
        None,
    ]


@pytest.mark.parametrize("track_ids", [("far", ""), ("far", "far"), None])
def test_an_agent_box_without_its_track_id_or_sharing_one_is_checked(track_ids):
    """The agent check places boxes row by row and never follows one by track id: a box 0.3 m beside the ego (y in [1.3, 1.8]) refuses a move 0.5 m towards it whether it has no id, shares one with another box of the row, or the row has no ids at all."""
    boxes = BoxObjects(
        positions=np.array([[12.0, -6.0, 0.0], [2.0, 1.55, 0.0]]),
        dimensions=np.array([[2.0, 4.0, 1.0], [0.5, 2.0, 1.0]]),
        headings=np.zeros(2),
        labels=np.ones(2, dtype=np.int64),
        track_ids=track_ids,
    )
    scene = with_current_objects(mapped_scene(), Objects(boxes=boxes))
    assert checked(scene, [[0.5, 0.0], [-0.5, 0.0]]).reasons == [TOUCHES_AGENT, None]


def test_a_turned_agent_box_is_placed_at_its_heading():
    """A 4 m by 1 m agent turned across the lane (heading 90 degrees) centred 3.2 m beside the ego reaches to y = 1.2, 0.2 m from the ego's side: a move 0.5 m towards it is refused. Read at heading 0 it would lie 1.7 m off and the move would pass."""
    now = mapped_scene().current_index
    scene = with_agents(
        mapped_scene(), {now: [(2.0, 3.2, 4.0, 1.0)]}, headings={now: [math.pi / 2]}
    )
    assert checked(scene, [[0.5, 0.0], [-0.5, 0.0]]).reasons == [TOUCHES_AGENT, None]
