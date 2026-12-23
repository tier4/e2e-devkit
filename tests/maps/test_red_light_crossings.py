"""`red_light_crossings` reads a batch of segments as `red_light_crossing` read each one."""

import numpy as np
import shapely
import torch
from shapely.geometry import LineString
from t4scene.data.traffic_light import SignalState

from e2e_devkit.geometry.segments import MIN_SEGMENT_M, same_level
from e2e_devkit.maps.queries import _STEADY, MapQueries, _forward_crossing
from e2e_devkit.maps.signals import interpret_lane_signal
from tests.fixtures.maps import lights, road


def _one_by_one(q, a, b, lights_of, height, level, signals):
    """The verdict of the segment `a` to `b`, queried alone through a `LineString` (the reading before the batch)."""
    if not np.isfinite([a, b]).all():
        raise ValueError("traffic-light evaluation requires finite front positions")
    if np.linalg.norm(b - a) < MIN_SEGMENT_M:
        return False
    if q.drivable.is_empty:
        return None
    path = LineString([a, b])
    unknown = bool(len(q.unlocated_signal_index.query(path, predicate="intersects")))
    observed = False
    for index in q.stop_index.query(path, predicate="intersects"):
        lane, line, direction = q._stops[index]
        if height is not None and not bool(
            same_level(
                torch.tensor(q.stop_heights[index]),
                torch.tensor(height),
                torch.tensor(line.distance(shapely.Point(b))),
                *level,
            )
        ):
            continue
        if np.dot(b - a, direction) <= 0 or not _forward_crossing(a, b, line, direction):
            continue
        if lane.id not in signals:
            signals[lane.id] = interpret_lane_signal(lane, lights_of)
        signal = signals[lane.id]
        state = signal.state if signal.status in _STEADY else None
        if state == SignalState.RED:
            return True
        if state in {SignalState.GREEN, SignalState.YELLOW}:
            observed = True
        else:
            unknown = True
    return False if observed or not unknown else None


def test_a_batch_of_segments_is_read_as_each_alone():
    data, _, light = road()
    q = MapQueries(data)
    served_lights = [lights(light.id), lights(light.id, SignalState.GREEN), None]
    rng = np.random.default_rng(3)
    count = 400
    a = rng.uniform(-4, 4, (count, 2))
    b = a + rng.uniform(-3, 3, (count, 2)) * (rng.random((count, 1)) > 0.1)  # some stand still
    b[::50] = a[::50]
    served = rng.integers(0, len(served_lights), count).tolist()
    level = q.stop_heights[0]
    heights = level + rng.choice([0.0, 1.0, 8.0, np.nan], count)
    caches = {}
    got = q.red_light_crossings(
        a,
        b,
        served,
        served_lights.__getitem__,
        heights=heights,
        level=(4.0, 0.05),
        signal_caches=caches,
    )
    alone_caches: dict = {}
    want = [
        _one_by_one(
            q,
            a[i],
            b[i],
            served_lights[served[i]],
            None if np.isnan(heights[i]) else float(heights[i]),
            (4.0, 0.05),
            alone_caches.setdefault(served[i], {}),
        )
        for i in range(count)
    ]
    assert got == want
    assert {True, False, None} <= set(got) and sum(g is True for g in got) > 10
    assert caches == alone_caches
    assert q.red_light_crossings(a[:0], b[:0], [], lambda _: None) == []
