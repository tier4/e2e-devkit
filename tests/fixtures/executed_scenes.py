"""Synthetic executed Scenes on a straight two-lane road, shared by closed-loop evaluator tests.

The ego drives +x along the centre of the right lane; ``road_user`` describes a road
user's track and ``executed`` builds the Scene with the map registered at the origin.
"""

import numpy as np
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from tests.fixtures.margin import SHAPE

TICKS, DT = 91, 0.1
LANE_Y = -1.75  # The ego drives along the centre of the right lane, y in [-3.5, 0].


def road():
    ids = iter(range(1, 1000))
    native = LaneletMap()
    for y_left, y_right in ((0.0, -3.5), (3.5, 0.0)):
        left = LineString3d(
            next(ids), [Point3d(next(ids), -100.0, y_left, 0), Point3d(next(ids), 100.0, y_left, 0)]
        )
        right = LineString3d(
            next(ids),
            [Point3d(next(ids), -100.0, y_right, 0), Point3d(next(ids), 100.0, y_right, 0)],
        )
        lane = Lanelet(next(ids), left, right)
        lane.attributes["subtype"] = "road"
        native.add(lane)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


ROAD = road()


def road_user(track_id, category, x, y, yaw, length, width, ticks=None):
    ticks = np.arange(TICKS) if ticks is None else np.asarray(ticks)
    x, y, yaw = (np.broadcast_to(np.asarray(v, float), ticks.shape) for v in (x, y, yaw))
    return track_id, int(category), ticks, x, y, yaw, length, width


def executed(front0=-21.05, speed=5.0, objects=(), lateral=0.0):
    """An ego driving +x at `speed` from its front at `front0`, with the given road users."""
    t = np.arange(TICKS)
    poses = np.column_stack(
        [front0 - 3.0 + speed * t * DT, np.full(TICKS, LANE_Y + lateral), np.zeros(TICKS)]
    )
    frames = []
    for tick in range(TICKS):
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
        SceneMetadata("yielding"),
        np.arange(TICKS, dtype=np.int64) * 100_000_000,
        0,
        ego=EgoSequence.from_planar(poses=poses, shape=SHAPE),
        annotations=ObjectSequence.from_frames(frames),
        map=ROAD,
        global_origin_3d=np.eye(4),
    )
