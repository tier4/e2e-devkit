"""Per-row gates read from a stored Scene's public fields (e2e_devkit.database.catalog.gates)."""

from __future__ import annotations

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.objects import ObjectSequence
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.traffic_light import SignalState, TrafficLightSequence

from e2e_devkit.data.t4.constants import (
    GREEN_WAIT_LAUNCH_HORIZON_S,
    ROUTE_START_LAUNCH_WITHIN_S,
)
from e2e_devkit.database.catalog.gates import SceneFacts, green_light_waits, route_start
from tests.fixtures.maps import lights, road
from tests.fixtures.objects import scene_boxes

S = 1_000_000_000  # ns


def _pose(x: float, y: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    pose[:2, 3] = x, y
    return pose


def _facts(x, *, routes, published, start=(0.0, 0.0), goal=(100.0, 0.0), start_column=True):
    """A scene whose ego is at ``x`` (one row a second), following ``routes`` (lane tuples)
    published at ``published`` seconds; the last route is the one the scene follows."""
    x = np.asarray(x, dtype=np.float64)
    count = len(x)
    times = np.arange(count, dtype=np.int64) * S
    rows = [
        RouteData([RouteSegment([lane], lane) for lane in lanes], timestamp_ns=int(at * S))
        for lanes, at in zip(routes, published, strict=True)
    ]
    indices = np.searchsorted(np.asarray(published) * S, times, side="right") - 1
    poses = np.stack([_pose(value) for value in x])
    scene = T4Scene(
        SceneMetadata("s"),
        times,
        0,
        ego=EgoSequence(poses_3d=poses),
        routes=RouteSequence(rows, indices),
        goal_poses_3d=np.tile(_pose(*goal), (count, 1, 1)),
        start_poses_3d=np.tile(_pose(*start), (count, 1, 1)) if start_column else None,
    )
    return SceneFacts(
        scene=scene,
        times_ns=times,
        sweep_rows=np.arange(count),
        xy=np.column_stack([x, np.zeros(count)]),
        yaw=np.zeros(count),
        speed=np.zeros(count),
        ego_width=2.0,
    )


def test_the_ego_is_at_its_route_start_until_it_first_leaves_it():
    # At the start for 3 s, 50 m away by 4 s, back within 3 m at 6 s: a stop along the route.
    facts = _facts([0, 1, 2, 50, 51, 1, 1], routes=[(1, 2)], published=[0])
    assert route_start(facts).tolist() == [True, True, True, False, False, False, False]


def test_a_republished_route_was_issued_at_its_first_publication():
    # The same route again at 5 s: the excursion at 1 s still counts after it.
    facts = _facts([0, 50, 1, 1, 1, 1, 1], routes=[(1, 2), (1, 2)], published=[0, 5])
    assert route_start(facts).tolist() == [True, False, False, False, False, False, False]


def test_rows_before_the_route_is_published_are_not_at_its_start():
    # Another route (other lanes) until 3 s; the scene's own from then on.
    facts = _facts([0, 0, 0, 0, 0], routes=[(7,), (1, 2)], published=[0, 3])
    assert route_start(facts).tolist() == [False, False, False, True, True]


def test_a_scene_without_a_start_pose_column_cannot_tell():
    assert route_start(_facts([0, 0], routes=[(1,)], published=[0], start_column=False)) is None


def test_a_scene_whose_ego_never_stands_at_the_start_is_never_at_it():
    facts = _facts([10, 11, 12], routes=[(1,)], published=[0], start=(0.0, 0.0))
    assert not route_start(facts).any()


ROWS, LAUNCH = 120, 60  # 10 Hz; the ego stands until row LAUNCH, then drives off


def _wait_facts(state=SignalState.GREEN, boxes=(), turn=False):
    """A scene stopped at a signalised route lane until ``LAUNCH``, then moving at 2 m/s;
    ``boxes`` are ``(x, y, z, w, l, h, yaw, vx, vy)`` rows in the (standing) ego's frame."""
    data, lane, light = road()
    times = np.arange(ROWS, dtype=np.int64) * (S // 10)
    run = np.concatenate([np.zeros(LAUNCH), np.cumsum(np.full(ROWS - LAUNCH, 0.3))])
    # A turn: a quarter circle of radius 10 m once moving.
    angle = np.clip(run / 10.0, 0.0, np.pi / 2) if turn else np.zeros(ROWS)
    xy = np.column_stack([10 * np.sin(angle), 10 * (1 - np.cos(angle))]) if turn else None
    xy = np.column_stack([run, np.zeros(ROWS)]) if xy is None else xy
    poses = np.stack([_pose(*point) for point in xy])
    frames = [scene_boxes(np.reshape(boxes, (-1, 9)), np.zeros(len(boxes), int))] * ROWS
    scene = T4Scene(
        SceneMetadata("s"),
        times,
        0,
        ego=EgoSequence(poses_3d=poses),
        annotations=ObjectSequence.from_frames(frames),
        map=data,
        routes=RouteSequence(
            [RouteData([RouteSegment([lane.id], lane.id)], timestamp_ns=0)],
            np.zeros(ROWS, dtype=np.int64),
        ),
        traffic_lights=TrafficLightSequence.from_frames([lights(light.id, state)] * ROWS),
    )
    return SceneFacts(
        scene=scene,
        times_ns=times,
        sweep_rows=np.arange(ROWS),
        xy=xy,
        yaw=angle,
        speed=np.where(np.arange(ROWS) >= LAUNCH, 2.0, 0.0),
        ego_width=2.0,
    )


def _rows(marked):
    return np.flatnonzero(marked).tolist()


def test_a_straight_clear_green_wait_is_marked_between_the_launch_window_bounds():
    near = round(ROUTE_START_LAUNCH_WITHIN_S * 10)  # rows within it of the launch are the launch
    far = round(GREEN_WAIT_LAUNCH_HORIZON_S * 10)  # beyond it the ego waits for something else
    marked = green_light_waits(_wait_facts())
    assert _rows(marked) == list(range(LAUNCH - far, LAUNCH - near))


@pytest.mark.parametrize(
    "state", [SignalState.YELLOW, SignalState.RED, SignalState.UNKNOWN], ids=lambda s: s.name
)
def test_any_other_light_is_not_marked(state):
    assert not green_light_waits(_wait_facts(state)).any()


def test_a_turning_path_is_not_marked():
    assert not green_light_waits(_wait_facts(turn=True)).any()


@pytest.mark.parametrize(
    "box",
    [
        [12.0, 0.0, 0.5, 1.8, 4.2, 1.5, 0.0, 0.0, 0.0],  # stopped lead
        [8.0, 3.5, 0.5, 0.6, 0.6, 1.7, 0.0, 0.0, -1.2],  # pedestrian stepping off the kerb
        [15.0, -3.2, 0.5, 1.8, 4.2, 1.5, 0.0, 2.0, 0.9],  # car cutting in from the next lane
    ],
    ids=["stopped-lead", "pedestrian", "cut-in"],
)
def test_a_road_user_in_or_heading_into_the_path_is_not_marked(box):
    assert not green_light_waits(_wait_facts(boxes=[box])).any()


@pytest.mark.parametrize(
    "box",
    [
        [10.0, 3.2, 0.5, 1.8, 4.2, 1.5, 0.0, 0.0, 0.0],  # stopped in the next lane
        [12.0, 0.0, 0.5, 1.8, 4.2, 1.5, 0.0, 2.5, 0.0],  # a queue that has started to move
    ],
    ids=["next-lane", "departing-queue"],
)
def test_traffic_that_does_not_explain_the_wait_leaves_it_marked(box):
    assert green_light_waits(_wait_facts(boxes=[box]))[LAUNCH - 20]
