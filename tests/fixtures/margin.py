"""Synthetic executed Scenes for the margin and lane-goal tests, and their judging.

They have two- and three-lane roads, routes and box road users.
"""

from dataclasses import replace

import numpy as np
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import LaneGoalEvaluator
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator, MarginReference

DT = 0.1
TICKS = 91
RIGHT, LEFT = -1.75, 1.75  # lane centres: the right lane is y in [-3.5, 0], the left one [0, 3.5]
# Posed at the rear axle: the front bumper is 3 m ahead of the pose, the box centre 1 m.
SHAPE = EgoShape(
    length=4.0, width=1.95, wheel_base=2.5, base_link_to_front=3.0, base_link_to_rear_axle=0.0
)


def road(oncoming=False):
    """Two side-by-side lanes from x = -100 to 300 m, each one lanelet.

    Both run +x; with `oncoming`, the left one (y in [0, 3.5]) runs -x.
    """
    ids = iter(range(1, 1000))
    native = LaneletMap()
    for y_left, y_right, start, end in ((0.0, -3.5, -100.0, 300.0), (3.5, 0.0, -100.0, 300.0)):
        if oncoming and y_left == 3.5:
            y_left, y_right, start, end = 0.0, 3.5, 300.0, -100.0
        bounds = [
            LineString3d(
                next(ids), [Point3d(next(ids), start, y, 0), Point3d(next(ids), end, y, 0)]
            )
            for y in (y_left, y_right)
        ]
        lane = Lanelet(next(ids), *bounds)
        lane.attributes["subtype"] = "road"
        native.add(lane)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


ROAD = road()
TWO_WAY = road(oncoming=True)


def three_lane_road():
    """Three side-by-side lanes from x = -100 to 300 m, each one lanelet.

    The right one (y in [-3.5, 0]) and the middle one ([0, 3.5]) run +x, the left
    one ([3.5, 7]) runs -x.
    """
    ids = iter(range(1, 1000))
    native = LaneletMap()
    for low, high, forward in ((-3.5, 0.0, True), (0.0, 3.5, True), (3.5, 7.0, False)):
        left, right = (high, low) if forward else (low, high)
        start, end = (-100.0, 300.0) if forward else (300.0, -100.0)
        bounds = [
            LineString3d(
                next(ids), [Point3d(next(ids), start, y, 0), Point3d(next(ids), end, y, 0)]
            )
            for y in (left, right)
        ]
        lane = Lanelet(next(ids), *bounds)
        lane.attributes["subtype"] = "road"
        native.add(lane)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def add_lanelet(native, ids, left, right):
    """Add a road lanelet between the bounds `left` and `right` to the map `native`.

    A bound is a list of points: (x, y) pairs, each a new point with an ID from `ids`, or
    a ``Point3d`` shared with a neighbouring lanelet (a seam or a fork).
    """
    bounds = [
        LineString3d(
            next(ids),
            [
                point if isinstance(point, Point3d) else Point3d(next(ids), *point, 0)
                for point in bound
            ],
        )
        for bound in (left, right)
    ]
    lane = Lanelet(next(ids), *bounds)
    lane.attributes["subtype"] = "road"
    native.add(lane)


def seamed_road(crossing=False):
    """``road()`` with each lane two consecutive lanelets that meet at x = 0.

    They share their bound points there, as consecutive lanelets do in Lanelet2 maps.
    With `crossing`, a road lanelet 3.5 m wide crosses both lanes over the seam
    (x in [-1.75, 1.75]), linked to neither: a junction.
    """
    ids = iter(range(1, 1000))
    native = LaneletMap()

    for y_left, y_right in ((0.0, -3.5), (3.5, 0.0)):
        seam = {y: Point3d(next(ids), 0.0, y, 0) for y in (y_left, y_right)}
        add_lanelet(
            native, ids, [(-100.0, y_left), seam[y_left]], [(-100.0, y_right), seam[y_right]]
        )
        add_lanelet(native, ids, [seam[y_left], (300.0, y_left)], [seam[y_right], (300.0, y_right)])
    if crossing:
        add_lanelet(native, ids, [(-1.75, -20.0), (-1.75, 20.0)], [(1.75, -20.0), (1.75, 20.0)])
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


#: Where the lanelets of ``route_road()`` meet (m).
SEAM = 30.0


def route_road():
    """Two lanes running +x, each two lanelets that meet at x = SEAM, with fixed IDs.

    The right lane (y in [-3.5, 0]) is 11 then 12, the left one ([0, 3.5]) 21 then 22.
    Side by side, the lanelets share their middle line, so the map reads them as lateral
    neighbours; one after the other, they share their bound points at the seam.
    """
    ids = iter(range(100, 1000))
    native = LaneletMap()
    points = {
        (x, y): Point3d(next(ids), x, y, 0) for x in (-100.0, SEAM, 300.0) for y in (-3.5, 0.0, 3.5)
    }
    for k, (start, end) in enumerate(((-100.0, SEAM), (SEAM, 300.0)), start=1):
        right, middle, left = (
            LineString3d(next(ids), [points[(start, y)], points[(end, y)]])
            for y in (-3.5, 0.0, 3.5)
        )
        for lane_id, left_bound, right_bound in ((10 + k, middle, right), (20 + k, left, middle)):
            lane = Lanelet(lane_id, left_bound, right_bound)
            lane.attributes["subtype"] = "road"
            native.add(lane)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


ROUTE_ROAD = route_road()


def route(*preferred, lanes=((11, 21), (12, 22))):
    """A route over ``route_road()``'s two segments, preferring one lanelet of each."""
    return RouteData(
        [
            RouteSegment(list(lane_ids), preferred_lane_id=lane)
            for lane_ids, lane in zip(lanes, preferred, strict=True)
        ],
        timestamp_ns=0,
    )


def lane_change(t, start_s=2.0, end_s=4.0):
    """The ego's lateral position: the right lane, then a smooth change to the left one."""
    u = np.clip((np.asarray(t) - start_s) / (end_s - start_s), 0.0, 1.0)
    return RIGHT + (LEFT - RIGHT) * (3 * u**2 - 2 * u**3)


def swerve(t, out_s=3.0, back_s=6.5, depth=1.5):
    """The ego's lateral position, from the right lane's centre.

    It goes `depth` m left over 2 s from `out_s`, and back over 2 s from `back_s`.

    The defaults go across the lane line, to y = -0.25 m, at 3-5 s and come back into
    the own lane at 6.5-8.5 s.
    """
    smooth = lambda u: 3 * u**2 - 2 * u**3  # noqa: E731
    out = np.clip((np.asarray(t) - out_s) / 2.0, 0.0, 1.0)
    back = np.clip((np.asarray(t) - back_s) / 2.0, 0.0, 1.0)
    return RIGHT + depth * (smooth(out) - smooth(back))


def ego_poses(speed=5.0, x0=0.0, lateral=None):
    """Rear-axle poses `(TICKS, 3)` driving +x at `speed`; lateral(t) gives y (default: the change)."""
    t = np.arange(TICKS) * DT
    y = lane_change(t) if lateral is None else lateral(t)
    yaw = np.arctan2(np.gradient(y), speed * DT) if speed > 0 else np.zeros(TICKS)
    return np.column_stack([x0 + speed * t, y, yaw])


def road_user(track_id, category, x, y, yaw=0.0, length=4.5, width=1.8, ticks=None):
    """One road user's rows: x, y and yaw broadcast to its ticks."""
    ticks = np.arange(TICKS) if ticks is None else np.asarray(ticks)
    x, y, yaw = (np.broadcast_to(np.asarray(v, float), ticks.shape) for v in (x, y, yaw))
    return track_id, int(category), ticks, x, y, yaw, length, width


def scene(poses, objects=(), map_data=None, shape=SHAPE, routes=None):
    """An executed Scene: the ego (of this ``EgoShape``) at `poses` with these road users.

    routes: a ``RouteData`` on every row, or one per row (a list); None for none.
    """
    frames = []
    for tick in range(len(poses)):
        rows = [
            (track_id, category, x[k], y[k], yaw[k], length, width)
            for track_id, category, ticks, x, y, yaw, length, width in objects
            for k in np.flatnonzero(ticks == tick)
        ]
        frames.append(
            Objects(
                boxes=BoxObjects(
                    positions=np.array([[r[2], r[3], 0.0] for r in rows]).reshape(-1, 3),
                    headings=np.array([r[4] for r in rows], dtype=float),
                    dimensions=np.array([[r[6], r[5], 1.5] for r in rows]).reshape(-1, 3),
                    labels=np.array([r[1] for r in rows], dtype=np.int64),
                    track_ids=tuple(r[0] for r in rows),
                )
            )
        )
    return T4Scene(
        SceneMetadata("margin"),
        np.arange(len(poses), dtype=np.int64) * round(DT * 1e9),
        0,
        ego=EgoSequence.from_planar(poses=np.asarray(poses, float), shape=shape),
        annotations=ObjectSequence.from_frames(frames),
        map=ROAD if map_data is None else map_data,
        routes=None if routes is None else _routes(routes, len(poses)),
        global_origin_3d=np.eye(4),
    )


def _routes(routes, rows):
    """A ``RouteSequence`` of one route on every row, or of one route per row."""
    per_row = list(routes) if isinstance(routes, list) else [routes] * rows
    return RouteSequence.from_samples(per_row)


def evaluate(
    executed,
    recorded=None,
    kind="lane_change",
    window_rows=None,
    ignored=(),
    trailing_vehicle=False,
    every_road_user=False,
    **config,
):
    poses = executed.ego.poses if recorded is None else recorded
    reference = MarginReference(
        kind=kind,
        recorded_poses=np.asarray(poses)[:, :3],
        window_rows=window_rows,
        ignored_track_ids=ignored,
        trailing_vehicle=trailing_vehicle,
        every_road_user=every_road_user,
    )
    return MarginEvaluator(**config).evaluate_episode(
        EpisodeEvaluatorInput(
            executed_scene=executed,
            references={"margin": reference},
        )
    )


def diag(result):
    return result.diagnostics["margin"]


def goal(
    executed,
    recorded=None,
    kind="lane_change",
    window_rows=None,
    ignored=(),
    every_road_user=False,
    **config,
):
    """Like ``evaluate``, but with a ``LaneGoalEvaluator(**config)`` on a reference of these fields."""
    poses = executed.ego.poses if recorded is None else recorded
    reference = MarginReference(
        kind=kind,
        recorded_poses=np.asarray(poses)[:, :3],
        window_rows=window_rows,
        ignored_track_ids=ignored,
        every_road_user=every_road_user,
    )
    return LaneGoalEvaluator(**config).evaluate_episode(
        EpisodeEvaluatorInput(
            executed_scene=executed,
            references={"margin": reference},
        )
    )


def goal_diag(result):
    return result.diagnostics["lane_goal"]


def roles(result):
    """The roles in which each road user counts, by track ID (a set: one can count in two)."""
    found = {}
    for record in diag(result)["road_users"]:
        found.setdefault(record["track_id"], set()).add(record["role"])
    return found


def counted(result):
    """Each road user's record by track ID, where every road user counts in one role."""
    records = diag(result)["road_users"]
    found = {record["track_id"]: record for record in records}
    assert len(found) == len(records), "a road user that counts in two roles has two records"
    return found


def recording():
    """Two five-row fragments form one vehicle hit by the ego on row eight."""
    pieces = [
        road_user("first", PerceptionLabelV1.CAR, 9.0, RIGHT, ticks=range(5)),
        road_user("last", PerceptionLabelV1.CAR, 9.0, RIGHT, ticks=range(5, 10)),
    ]
    poses = ego_poses(lateral=lambda t: np.full_like(t, RIGHT))
    return scene(poses, pieces)


SHOULDER = (
    -4.6
)  # a pull-out's stop: its box (1.95 m wide) wholly right of route_road()'s right lane


def pull_out_poses(y0, y1=RIGHT, speed=5.0):
    """A pull-out's poses `(TICKS, 3)`.

    The ego stands at x = 0 for 2 s, then drives +x at `speed` (m/s), moving sideways from y0
    to y1 over 2 s.
    """
    t = np.arange(TICKS) * DT
    x = np.where(t < 2.0, 0.0, speed * (t - 2.0))
    u = np.clip((t - 2.0) / 2.0, 0.0, 1.0)
    y = y0 + (y1 - y0) * (3 * u**2 - 2 * u**3)
    return np.column_stack([x, y, np.arctan2(np.gradient(y), np.maximum(np.gradient(x), 1e-6))])


def routed(run):
    """`run` on route_road() with a route whose preferred lane shifts left.

    Every lane change then has a lane goal, which the lane-goal evaluator reads.
    """
    return replace(
        run,
        map=ROUTE_ROAD,
        routes=RouteSequence.from_samples([route(11, 22)] * len(run.timestamps_ns)),
    )


def routed_recording():
    """``recording()`` (the ego hits a fragmented car on row eight), routed."""
    return routed(recording())
