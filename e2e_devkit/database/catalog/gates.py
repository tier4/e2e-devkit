"""The facts a data list selects windows by, read from a stored Scene's public fields.

One read of the whole recording (stored axes, no sensor payloads) gives each row's ego
position, heading and speed, and each gate below turns those and the Scene's routes,
lights, objects and map into a per-row mask. Rows are the Scene's 10 Hz grid; a list
names the LiDAR frame of a row that carries its own sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.data.traffic_light import SignalState

from e2e_devkit.common.timestamps import NS_PER_S, grid_steps, s_to_ns
from e2e_devkit.data.annotations import annotations_to_boxes, to_t4_boxes
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.data.t4.constants import (
    DEFAULT_MAX_EGO_ACCEL,
    GREEN_WAIT_LAUNCH_HORIZON_S,
    ROUTE_START_LAUNCH_WITHIN_S,
)
from e2e_devkit.data.t4.stored import StoredScene
from e2e_devkit.database.catalog import route_labels
from e2e_devkit.database.catalog.centers import (
    GREEN_WAIT_SIGNAL_RANGE_M,
    ego_discontinuities,
    path_turns,
    road_user_near,
)
from e2e_devkit.maps.lanes import missing_lane_ids
from e2e_devkit.maps.route import route_bounds, route_centerlines

if TYPE_CHECKING:
    import torch

__all__ = [
    "FACT_FIELDS",
    "SceneFacts",
    "bad_transitions",
    "camera_rows",
    "frame_cameras",
    "green_light_waits",
    "last_goal",
    "post_goal",
    "route_lights",
    "route_start",
    "route_start_waits",
    "scene_facts",
]

#: What the facts are read from: everything but sensor payloads.
FACT_FIELDS = ("ego", "annotations", "route", "traffic_lights", "map", "goal", "start")


@dataclass(frozen=True)
class SceneFacts:
    """One recording's rows as list building sees them.

    :ivar scene: the whole recording in its stored axes, without sensor payloads.
    :ivar times_ns: each row's time.
    :ivar sweep_rows: the rows that carry their own sweep; LiDAR frame ``k`` is
        ``sweep_rows[k]``.
    :ivar xy: ego position per row, NaN where the pose is unknown.
    :ivar yaw: ego heading per row, NaN where unknown.
    :ivar speed: planar ego speed per row (m/s), NaN where unknown.
    :ivar ego_width: the ego's width (m).
    """

    scene: T4Scene
    times_ns: np.ndarray
    sweep_rows: np.ndarray
    xy: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray
    ego_width: float


def scene_facts(stored: StoredScene, *, with_map: bool = True) -> SceneFacts:
    """Read ``stored`` once and derive its per-row facts.

    :param with_map: read the map too, for :func:`post_goal` and
        :func:`green_light_waits`; decoding a Lanelet2 map takes seconds.
    """
    fields = FACT_FIELDS if with_map else tuple(f for f in FACT_FIELDS if f != "map")
    scene = stored.read(0, stored.rows, 0, fields=fields)
    if scene.ego is None or scene.ego.poses_3d is None:
        raise ValueError(f"{stored.recording_id}: the Scene has no ego poses")
    poses = np.ma.asarray(scene.ego.poses_3d)
    known = np.asarray(~np.ma.getmaskarray(poses).reshape(len(poses), -1).any(axis=1))
    if scene.ego.available is not None:
        known = known & np.asarray(scene.ego.available, dtype=bool)
    matrices = np.asarray(poses.filled(np.nan), dtype=np.float64)
    xy = np.where(known[:, None], matrices[:, :2, 3], np.nan)
    yaw = np.where(known, np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0]), np.nan)
    velocities = scene.ego.velocities
    speed = (
        np.full(len(xy), np.nan)
        if velocities is None
        else np.hypot(*np.ma.asarray(velocities, dtype=np.float64).filled(np.nan).T[:2])
    )
    shape = scene.ego.shape
    return SceneFacts(
        scene=scene,
        times_ns=np.asarray(scene.timestamps_ns, dtype=np.int64),
        sweep_rows=np.asarray(stored.sweep_rows, dtype=np.int64),
        xy=xy,
        yaw=yaw,
        speed=speed,
        ego_width=float(shape.width) if shape is not None and shape.width is not None else np.nan,
    )


def bad_transitions(
    facts: SceneFacts, max_accel: Optional[float] = DEFAULT_MAX_EGO_ACCEL
) -> np.ndarray:
    """``[T-1]`` bool: row-to-row steps a window must not span.

    A step off the Scene's grid, one whose second difference of position exceeds
    ``max_accel`` (m/s²), and one into or out of a row without a known pose.
    """
    known = np.isfinite(facts.xy).all(axis=1)
    filled = np.where(known[:, None], facts.xy, 0.0)
    bad = ego_discontinuities(
        filled,
        frame_interval_ns=scene_step_ns(facts.scene),
        max_accel=max_accel,
        frame_times_ns=facts.times_ns,
    )
    unknown_step = ~(known[1:] & known[:-1])
    return unknown_step if bad is None else (bad | unknown_step)


def dynamics_recorded(scene: T4Scene) -> np.ndarray:
    """``[T]`` bool: the row records the ego dynamics a planner's state reads (planar velocity
    and acceleration, yaw rate, steering); a row without them reads as zeros. A Scene that
    lacks one of the columns records none."""
    ego = scene.ego
    if ego is None or ego.poses_3d is None:
        raise ValueError("the Scene has no ego poses")
    rows = len(ego.poses_3d)

    def masked(column: np.ndarray | torch.Tensor | None, width: slice | None = None) -> np.ndarray:
        if column is None:
            return np.ones((rows, 1), dtype=bool)
        mask = np.asarray(np.ma.getmaskarray(column))  # type: ignore[arg-type]  # numpy Scene
        return mask.reshape(rows, 1) if width is None else mask[:, width]

    used = [
        masked(ego.velocities_3d, slice(0, 2)),
        masked(ego.accelerations_3d, slice(0, 2)),
        masked(ego.angular_velocities_3d, slice(2, None)),
        masked(ego.tire_steering_angles),
    ]
    return np.asarray(~np.concatenate(used, axis=1).any(axis=1))


def route_start_waits(facts: SceneFacts, at_start: np.ndarray) -> np.ndarray:
    """``[T]`` bool: rows standing at the route's start that do not set off within
    ``ROUTE_START_LAUNCH_WITHIN_S``.

    :param at_start: ``[T]`` bool, whether each row is at its route's start
        (:func:`~e2e_devkit.database.catalog.route_labels.route_start`, a Scene's label).
    """
    moving = np.nan_to_num(facts.speed) > STANDSTILL_MPS
    within = s_to_ns(ROUTE_START_LAUNCH_WITHIN_S)
    stop = np.searchsorted(facts.times_ns, facts.times_ns + within, side="right")
    prefix = np.concatenate(([0], np.cumsum(moving)))
    sets_off = prefix[stop] > prefix[np.arange(len(moving)) + 1]
    return np.asarray(at_start, dtype=bool) & ~moving & ~sets_off


def _route_lanes(facts: SceneFacts, row: int) -> List[int]:
    routes = facts.scene.routes
    if routes is None:
        return []
    index = int(np.asarray(routes.indices)[row])
    return [] if index < 0 else [int(i) for i in routes.rows[index].preferred_lane_ids]


def last_goal(scene: T4Scene) -> Optional[np.ndarray]:
    """The route's destination: the last goal pose the Scene gives, ``[4, 4]`` in its
    axes, or None."""
    goals = scene.goal_poses_3d
    if goals is None:
        return None
    given = np.flatnonzero(
        ~np.ma.getmaskarray(np.ma.asarray(goals)).reshape(len(goals), -1).any(axis=1)
    )
    return np.asarray(goals[given[-1]], dtype=np.float64) if len(given) else None


def post_goal(facts: SceneFacts) -> np.ndarray:
    """``[T]`` bool: rows from the one where the ego reaches its route's goal
    (:func:`~e2e_devkit.database.catalog.route_labels.post_goal`). All False without a
    route, a goal or a map."""
    out = np.zeros(len(facts.times_ns), dtype=bool)
    scene = facts.scene
    destination = last_goal(scene)
    lanes = _route_lanes(facts, len(out) - 1) if len(out) else []
    if not lanes or destination is None or not isinstance(scene.map, MapData):
        return out
    goal = destination[:2, 3]
    if missing_lane_ids(scene.map, lanes):
        return out
    centers = [line[:, :2] for line in route_centerlines(scene.map, lanes)]
    left_bounds, right_bounds = route_bounds(scene.map, lanes)
    lefts = [line[:, :2] for line in left_bounds]
    rights = [line[:, :2] for line in right_bounds]
    # A row without a measured pose stands where the last known one did.
    xy = facts.xy.copy()
    known = np.flatnonzero(np.isfinite(xy).all(axis=1))
    if not len(known):
        return out
    last = np.maximum.accumulate(np.where(np.isfinite(xy).all(axis=1), np.arange(len(xy)), -1))
    xy = np.where((last >= 0)[:, None], xy[np.maximum(last, 0)], xy[known[0]])
    frames_per_s = grid_steps(NS_PER_S, scene_step_ns(scene), "one second")
    return route_labels.post_goal(xy, centers, lefts, rights, goal, frames_per_s)


def route_lights(facts: SceneFacts, rows: Sequence[int]) -> Dict[int, Optional[SignalState]]:
    """The state of the nearest signalised route lanelet ahead within
    ``GREEN_WAIT_SIGNAL_RANGE_M`` at each of ``rows``; None without one."""
    from e2e_devkit.maps.signals import interpret_lane_signals, lights_at

    scene = facts.scene
    out: Dict[int, Optional[SignalState]] = {int(row): None for row in rows}
    if not isinstance(scene.map, MapData) or scene.traffic_lights is None:
        return out
    for row in out:
        lanes = _route_lanes(facts, row)
        absent = missing_lane_ids(scene.map, lanes)
        lanes = [lane for lane in lanes if lane not in absent]
        if not lanes or not np.isfinite(facts.xy[row]).all():
            continue
        signals = interpret_lane_signals(scene.map, lights_at(scene, row), lane_ids=lanes)
        cos, sin = np.cos(facts.yaw[row]), np.sin(facts.yaw[row])
        best = np.inf
        for lane in lanes:
            signal = signals.get(lane)
            if signal is None or signal.state in (None, SignalState.NO_SIGNAL):
                continue
            points = route_centerlines(scene.map, [lane])[0][:, :2] - facts.xy[row]
            ahead_x = points[:, 0] * cos + points[:, 1] * sin
            ahead = points[ahead_x > -2.0]
            distance = np.linalg.norm(ahead, axis=1).min() if len(ahead) else np.inf
            if distance < best and distance < GREEN_WAIT_SIGNAL_RANGE_M:
                best, out[row] = distance, signal.state
    return out


def _boxes_in_ego(facts: SceneFacts, row: int) -> np.ndarray:
    """Row ``row``'s boxes as ``(x, y, z, w, l, h, yaw, vx, vy)`` in that row's ego frame;
    a box of unknown size, heading or velocity reads zero there."""
    annotations = facts.scene.annotations
    frame = None if annotations is None else annotations.at(row)
    if frame is None:
        return np.zeros((0, 9))
    pose = np.asarray(facts.scene.ego.poses_3d if facts.scene.ego else None, dtype=np.float64)[row]
    boxes = to_t4_boxes(
        annotations_to_boxes(frame, polygon_policy="filter"), pose, dtype=np.float64
    )
    boxes[:, 3:] = np.nan_to_num(boxes[:, 3:])
    return boxes


def green_light_waits(facts: SceneFacts) -> np.ndarray:
    """``[T]`` bool: rows stopped at a GREEN route light that wait for nothing the
    planner sees: the recorded path runs straight, no road user is in it or heading
    into it, and the ego sets off after ``ROUTE_START_LAUNCH_WITHIN_S`` but within
    ``GREEN_WAIT_LAUNCH_HORIZON_S``."""
    from e2e_devkit.database.catalog.centers import GREEN_WAIT_PATH_M

    moving = np.nan_to_num(facts.speed) > STANDSTILL_MPS
    later = np.flatnonzero(moving)
    candidates = []
    for index in np.flatnonzero(~moving & np.isfinite(facts.xy).all(axis=1)):
        row = int(index)
        after = later[np.searchsorted(later, row + 1) :]
        if not len(after):
            continue
        # In integer nanoseconds: on the 100 ms grid a launch 0.7 s later is exactly that.
        delay_ns = int(facts.times_ns[after[0]]) - int(facts.times_ns[row])
        if s_to_ns(ROUTE_START_LAUNCH_WITHIN_S) < delay_ns <= s_to_ns(GREEN_WAIT_LAUNCH_HORIZON_S):
            candidates.append(row)
    marked = np.zeros(len(moving), dtype=bool)
    lights = route_lights(facts, candidates)
    for row in candidates:
        if lights[row] != SignalState.GREEN:
            continue
        cos, sin = np.cos(facts.yaw[row]), np.sin(facts.yaw[row])
        ahead = facts.xy[row:][np.isfinite(facts.xy[row:]).all(axis=1)] - facts.xy[row]
        path = np.stack(
            (ahead[:, 0] * cos + ahead[:, 1] * sin, -ahead[:, 0] * sin + ahead[:, 1] * cos), 1
        )
        travelled = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        )
        path = path[travelled <= GREEN_WAIT_PATH_M]
        if path_turns(path) or road_user_near(_boxes_in_ego(facts, row), path, facts.ego_width):
            continue
        marked[row] = True
    return marked


def frame_cameras(stored: StoredScene, names: Sequence[str]) -> np.ndarray:
    """``[F, C]`` bool: LiDAR frame ``f``'s row records camera ``c``."""
    recorded = stored.camera_records(list(names))[2]
    if not len(recorded):
        return np.zeros((stored.rows, len(names)), dtype=bool)[stored.sweep_rows]
    return np.asarray(recorded[stored.sweep_rows], dtype=bool)


def camera_rows(stored: StoredScene, names: Sequence[str]) -> Dict[str, np.ndarray]:
    """``name -> [T]`` bool: the row's image of the camera can be read here: the camera
    is stored readably (a JPEG directory, or a mapped mp4 when PyAV is installed), and
    the row's frame has it (:func:`frame_cameras`); a row without a sweep of its own
    takes its neighbour's frame."""
    from e2e_devkit.data.t4.sensors.camera_source import available_cameras

    readable = available_cameras(stored.path)
    by_frame = frame_cameras(stored, names)
    if not len(by_frame):
        return {name: np.zeros(stored.rows, dtype=bool) for name in names}
    available = by_frame[np.clip(stored.frame_indices, 0, len(by_frame) - 1)]
    return {name: available[:, i] & (name in readable) for i, name in enumerate(names)}


def _last_given(column: np.ndarray | torch.Tensor | None) -> Optional[np.ndarray]:
    """The last unmasked ``[4, 4]`` of a pose column, or None."""
    if column is None:
        return None
    column = np.ma.asarray(column)
    given = np.flatnonzero(~np.ma.getmaskarray(column).reshape(len(column), -1).any(axis=1))
    return np.asarray(column[given[-1]], dtype=np.float64) if len(given) else None


def route_start(facts: SceneFacts) -> Optional[np.ndarray]:
    """``[T]`` bool: the ego is at the start of the route it follows
    (:func:`route_labels.route_start`): within ``ROUTE_START_RADIUS_M`` of the route's
    start pose, and not farther from it since the route was issued, as far as the Scene
    saw.

    The route is the one at the Scene's last LiDAR frame, with the Scene's last start
    pose and goal; it was issued at its first publication in the Scene (a route is
    republished unchanged). A Scene without a route, a start pose or a goal is never at a
    route start. None for a Scene with no start-pose column.
    """
    scene = facts.scene
    if scene.start_poses_3d is None:
        return None
    out = np.zeros(len(facts.times_ns), dtype=bool)
    start, goal, routes = _last_given(scene.start_poses_3d), last_goal(scene), scene.routes
    if start is None or goal is None or routes is None or not len(facts.sweep_rows):
        return out
    used = int(np.asarray(routes.indices)[facts.sweep_rows[-1]])
    if used < 0 or routes.rows[used].timestamp_ns is None:
        return out
    lanes = tuple(routes.rows[used].preferred_lane_ids)
    published = sorted(
        (int(row.timestamp_ns), tuple(row.preferred_lane_ids) == lanes)
        for row in routes.rows
        if row.timestamp_ns is not None
    )
    issued = next(stamp for stamp, same in published if same)
    start_xy = (float(start[0, 3]), float(start[1, 3]))
    goal_xy = (float(goal[0, 3]), float(goal[1, 3]))
    # Each publication is the active route from its stamp; another route is not this
    # one (no goal matches it).
    active = [
        (stamp, issued, start_xy, goal_xy) if same else (stamp, stamp, start_xy, (np.inf, np.inf))
        for stamp, same in published
    ]
    known = np.isfinite(facts.xy).all(axis=1)
    poses = np.column_stack([facts.times_ns[known].astype(np.float64), facts.xy[known]])
    return route_labels.route_start(facts.times_ns, facts.xy, goal_xy, active, poses)
