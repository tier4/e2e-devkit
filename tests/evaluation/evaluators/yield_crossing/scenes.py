"""Synthetic recorded drives for the target-picking tests: an ego along +x at y = 0 and box road users."""

import numpy as np
from lanelet2.core import LaneletMap
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from tests.fixtures.margin import SHAPE

DT = 0.1
TICKS = 160
IDENTITY = np.eye(4)


def road_user(track_id, category, ticks, x, y, yaw, length, width):
    """One road user's rows: x, y and yaw broadcast to its ticks."""
    ticks = np.asarray(ticks)
    x, y, yaw = (np.broadcast_to(np.asarray(v, float), ticks.shape) for v in (x, y, yaw))
    return track_id, int(category), ticks, x, y, yaw, length, width


def crossing(track_id, category, ticks, x, y_at_tick0, speed, length, width, heading=np.pi / 2):
    """A road user moving along `heading` that is at (x, y_at_tick0) on tick 0."""
    ticks = np.asarray(ticks)
    s = speed * ticks * DT
    return road_user(
        track_id,
        category,
        ticks,
        x + s * np.cos(heading),
        y_at_tick0 + s * np.sin(heading),
        heading,
        length,
        width,
    )


def scene(front_x, objects=(), map_data=None):
    """An ego whose front bumper is at front_x `(T,)` along y = 0, with these road users."""
    front_x = np.asarray(front_x, float)
    count = len(front_x)
    poses = np.column_stack([front_x - 3.0, np.zeros(count), np.zeros(count)])
    frames = []
    for tick in range(count):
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
        np.arange(count, dtype=np.int64) * round(DT * 1e9),
        0,
        ego=EgoSequence.from_planar(poses=poses, shape=SHAPE),
        annotations=ObjectSequence.from_frames(frames),
        map=MapData(LaneletMap(), global_origin_3d=IDENTITY, scope="full", has_elevation=False)
        if map_data is None
        else map_data,
        global_origin_3d=IDENTITY,
    )


def driving():
    """A front bumper at 5 m/s that does not wait: past x = 10 m at 6.2 s."""
    return -21.05 + 5.0 * np.arange(TICKS) * DT


def waiting():
    """The human's front bumper: up to 5 m by 2 s, waits there until 8 s, then 5 m/s."""
    t = np.arange(TICKS) * DT
    return np.where(t < 2.0, -5.0 + 5.0 * t, np.where(t < 8.0, 5.0, 5.0 + 5.0 * (t - 8.0)))
