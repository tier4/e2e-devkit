"""Frame labels of a data list, computed from the public columns of Scenes.

``post_goal``: the frames past a route's goal, which a list drops (``--drop-post-goal``):
once the ego has reached its goal it is no longer driving its route. From the route's
lanelets, the goal and the ego's path of one Scene.

``route_start``: the frames where the ego stands at the start of its mission route,
whose launch may be re-timed in training. From the route's start pose and the ego poses
of one Scene.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch

from e2e_devkit.geometry.polygons import polygon_edges, polygons_distance
from e2e_devkit.geometry.segments import segment_projection

ROUTE_CATCH_UP_S = 1.0  # a stretch ahead must stay nearer this long to take progress
ROUTE_CATCH_UP_SKIP_M = 8.0  # the route progress skips must lie this close to the ego's track
ROUTE_GOAL_RADIUS_M = 10.0  # the goal is reached this close to it
ROUTE_GOAL_STAY_S = 1.0  # near the corridor this long from the goal frame
ROUTE_GOAL_SUSTAIN_S = 5.0  # ... or after this long past it
ROUTE_OFF_DIST_M = 5.0
ROUTE_PASS_TOL_M = 1.0  # a pass of the route this close to the nearest one is a pass too
ROUTE_PROBE_MIN_MOVE_M = 5.0  # the probe starts once the ego has moved this far
ROUTE_PROBE_TIE_M = 0.5  # probe errors this close are a tie, decided towards the earliest


def _corridor_distance(
    pts: np.ndarray, lefts: Sequence[np.ndarray], rights: Sequence[np.ndarray]
) -> np.ndarray:
    """Metres outside the union of the route lanelets' polygons (each its left bound and
    its reversed right bound); 0 inside."""
    rings = [
        np.vstack([left[:, :2], right[::-1, :2]])
        for left, right in zip(map(np.asarray, lefts), map(np.asarray, rights), strict=True)
        if len(left) >= 2 and len(right) >= 2
    ]
    if not rings:
        return np.full(len(pts), np.inf)
    counts = np.array([len(ring) for ring in rings])
    points = np.zeros((len(rings), counts.max(), 2))
    for k, ring in enumerate(rings):
        points[k, : len(ring)] = ring
    edges = polygon_edges(torch.as_tensor(points, dtype=torch.float64), torch.as_tensor(counts))
    queries = torch.tensor(pts, dtype=torch.float64)
    return polygons_distance(queries, *edges).numpy()


class _Projections:
    """The offset along (metres) and distance from each point ``[N, 2]`` to each segment of the
    polyline ``poly``.

    Projections are computed lazily, for every point at once, per block of ``block`` segments.
    A block is computed the first time any point asks for one of its segments: a frame looks
    only at the stretch of route near its progress, so most of a long route is never projected.
    """

    def __init__(self, pts: np.ndarray, poly: np.ndarray, block: int = 256) -> None:
        self.starts, self.ends, self.block = poly[:-1], poly[1:], block
        self.pts = torch.tensor(pts, dtype=torch.float64)
        self.start_t = torch.as_tensor(self.starts, dtype=torch.float64)
        self.end_t = torch.as_tensor(self.ends, dtype=torch.float64)
        self.along = np.empty((len(pts), len(self.starts)))
        self.distance = np.empty((len(pts), len(self.starts)))
        self.done = np.zeros(-(-len(self.starts) // block), dtype=bool)

    def __call__(self, row: int, segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(along, distance)`` of the point ``row`` to the segments ``segments``."""
        for k in np.unique(segments // self.block):
            if not self.done[k]:
                part = slice(k * self.block, (k + 1) * self.block)
                starts, ends = self.starts[part], self.ends[part]
                along_t, distance_t = segment_projection(
                    self.pts, self.start_t[part], self.end_t[part]
                )
                along, distance = along_t.numpy(), distance_t.numpy()
                self.along[:, part] = np.clip(along, 0.0, 1.0) * np.hypot(*(ends - starts).T)
                self.distance[:, part] = distance
                self.done[k] = True
        return self.along[row, segments], self.distance[row, segments]


def _driven_alongside(
    track: np.ndarray,
    poly: np.ndarray,
    arc: np.ndarray,
    a: float,
    b: float,
    max_m: float = ROUTE_CATCH_UP_SKIP_M,
) -> bool:
    """Whether the route from arc length ``a`` to ``b``, sampled every metre, lies
    within ``max_m`` of the track all along."""
    at = np.linspace(a, b, int(b - a) + 2)
    xy = np.c_[np.interp(at, arc, poly[:, 0]), np.interp(at, arc, poly[:, 1])]
    return bool((np.hypot(*(xy[:, None] - track[None]).T).min(0) <= max_m).all())


def _progress_from(
    pts: np.ndarray,
    poly: np.ndarray,
    arc: np.ndarray,
    projections: _Projections,
    start: float,
    frames_per_s: int,
    slack_m: float = 5.0,
    window_m: float = 60.0,
) -> np.ndarray:
    """Arc length along the route of each point, never decreasing.

    Each point is projected onto the segments from ``slack_m`` behind the progress so far to
    ``slack_m`` beyond it plus the ego's step (at most ``slack_m``), at the earliest pass near
    it. Progress therefore does not jump to a later stretch running close by, such as the way
    back of a U-turn.

    While the ego moves and progress stalls, a stretch up to ``window_m`` ahead is taken
    instead (a U-turn made early). That stretch must run the ego's way and have been clearly
    nearer on the same pass for ROUTE_CATCH_UP_S, and the route it skips must lie alongside
    where the ego drove since progress stalled.

    ``frames_per_s`` is the Scene's rows per second. ``projections`` are the
    :class:`_Projections` of ``pts`` (or of points they begin).
    """
    s = np.zeros(len(pts))
    cur = float(start)
    streak, last = 0, 0.0
    for i, p in enumerate(pts):
        step = min(float(np.hypot(*(p - pts[max(i - 1, 0)]))), slack_m)
        reach = cur + slack_m + step
        idx = np.flatnonzero((arc[1:] >= cur - slack_m) & (arc[:-1] <= reach))
        if idx.size == 0:
            idx = np.arange(len(arc) - 1)
        along, d = projections(i, idx)
        motion = p - pts[max(i - frames_per_s, 0)]
        moved = float(np.hypot(*motion))
        ahead = None
        # Only progress that has stalled while the ego moved needs catching up.
        if moved > 2.0 and cur - s[max(i - frames_per_s, 0)] < 0.5 * moved:
            far = np.flatnonzero((arc[:-1] > reach) & (arc[:-1] <= cur + window_m))
            # Runs its way: within 60 degrees of the ego's motion over the last second.
            seg = poly[far + 1] - poly[far]
            far = far[(seg @ motion) > 0.5 * np.hypot(*seg.T) * moved]
            if far.size:
                far_along, far_d = projections(i, far)
                if far_d.min() < d.min() - 2.0:
                    k = _passes(far_d)[0]
                    ahead = far, far_along, far_d, arc[far[k]] + far_along[k]
        if ahead is None:
            streak = 0
        else:
            # The same pass moves on by about the ego's step; another pass restarts the count.
            streak = streak + 1 if streak and abs(ahead[3] - last) <= slack_m + step else 1
            last = ahead[3]
            # the track since progress came within slack_m of where it stalled
            track = pts[np.searchsorted(s[:i], cur - slack_m) : i + 1]
            if streak >= round(ROUTE_CATCH_UP_S * frames_per_s) and _driven_alongside(
                track, poly, arc, cur, ahead[3]
            ):
                idx, along, d = ahead[:3]
                streak = 0
        j = _passes(d)[0]
        cur = s[i] = max(cur, arc[idx[j]] + along[j])
    return s


def _passes(distance: np.ndarray) -> list[int]:
    """Each pass of the route near a point, from its ``distance`` to each segment, in
    route order: the runs of consecutive segments within ROUTE_PASS_TOL_M of the
    nearest, as the index of the nearest segment of each run. A loop passes its start
    twice."""
    close = np.flatnonzero(distance <= distance.min() + ROUTE_PASS_TOL_M)
    runs = np.split(close, np.flatnonzero(np.diff(close) > 1) + 1)
    return [int(run[np.argmin(distance[run])]) for run in runs]


def _monotone_progress(
    pts: np.ndarray, poly: np.ndarray, arc: np.ndarray, frames_per_s: int
) -> np.ndarray:
    """Progress along the route, started from the candidate projection of the first frame.

    The candidate is chosen by probing the 10 s after the ego starts moving: the one whose
    progress best matches the distance driven. So the start of a loop route is not taken for
    its end, nor the other side of a U-turn for the side the ego is on.
    """
    # The first frame against the whole route: one point, not every point's table.
    along, d = _Projections(pts[:1], poly)(0, np.arange(len(poly) - 1))
    projections = _Projections(pts, poly)
    passes = [arc[j] + along[j] for j in _passes(d)]
    starts = list(passes)
    for j in np.argsort(d):
        if len(starts) >= 4 or d[j] > d.min() + 25.0:
            break
        if all(abs(arc[j] + along[j] - s) > 50.0 for s in starts):
            starts.append(arc[j] + along[j])
    moved = np.flatnonzero(np.hypot(*(pts - pts[0]).T) >= ROUTE_PROBE_MIN_MOVE_M)
    if moved.size == 0:
        # Never moving, nothing tells the candidates apart: start at the
        # earliest pass near the ego, so a loop's end does not win.
        return _progress_from(pts, poly, arc, projections, passes[0], frames_per_s)
    # A probe of a standing ego tells nothing either: probe the 10 s after it
    # has moved.
    head = pts[: int(moved[0]) + 10 * frames_per_s]
    driven = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(head, axis=0), axis=1))]

    def err(start: float) -> float:
        sp = _progress_from(head, poly, arc, projections, start, frames_per_s)
        return float(np.mean(np.abs(sp - sp[0] - driven)[int(moved[0]) :]))

    errs = [err(start) for start in starts]
    # Candidates the probe cannot tell apart (stretches of the route that lie
    # on top of each other) are decided towards the earliest, not by rounding.
    best = min(errs) + ROUTE_PROBE_TIE_M
    return _progress_from(
        pts,
        poly,
        arc,
        projections,
        min(s for s, e in zip(starts, errs, strict=True) if e <= best),
        frames_per_s,
    )


def _runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return zip(edges[::2], edges[1::2], strict=True)


def _sustained(mask: np.ndarray, need: int) -> np.ndarray:
    """The frames of every run of at least ``need`` True frames."""
    out = np.zeros_like(mask)
    for a, b in _runs(mask):
        if b - a >= need:
            out[a:b] = True
    return out


def post_goal(
    xy: np.ndarray,
    centerlines: Sequence[np.ndarray],
    lefts: Sequence[np.ndarray],
    rights: Sequence[np.ndarray],
    goal_xy: np.ndarray,
    frames_per_s: int,
) -> np.ndarray:
    """``[N]`` bool: the frames of the ego path ``xy`` ``[N, 2]`` from the one where it reaches its goal.

    ``frames_per_s`` is the path's rows per second. Nothing is marked unless the ego stays by the
    route there.

    The goal is reached at the first frame past the goal's place on the route and
    within ``ROUTE_GOAL_RADIUS_M`` of it, or after ``ROUTE_GOAL_SUSTAIN_S`` past it.
    A loop passes its start too, so the goal's place is its last pass of the route.

    :param centerlines: each route lanelet's centre line ``[P, 2+]``, in route order.
    :param lefts, rights: their bounds, for the corridor the route covers.
    """
    out = np.zeros(len(xy), dtype=bool)
    poly = np.vstack([np.asarray(line, dtype=np.float64)[:, :2] for line in centerlines])
    if len(poly) < 2:
        return out
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    along, distance = _Projections(np.asarray(goal_xy)[None], poly)(0, np.arange(len(poly) - 1))
    j = _passes(distance)[-1]
    past = _monotone_progress(xy, poly, arc, frames_per_s) >= arc[j] + along[j] - 1.0
    near = past & (np.hypot(*(xy - goal_xy).T) <= ROUTE_GOAL_RADIUS_M)
    if not near.any():
        near = _sustained(past, round(ROUTE_GOAL_SUSTAIN_S * frames_per_s))
    goal = np.flatnonzero(near)[:1]
    # Only the frames just after the goal ask whether the ego stays by the route.
    if goal.size:
        stay = xy[goal[0] : goal[0] + round(ROUTE_GOAL_STAY_S * frames_per_s) + 1]
        if (_corridor_distance(stay, lefts, rights) <= ROUTE_OFF_DIST_M).all():
            out[goal[0] :] = True
    return out


#: Ego-to-start distance, and the largest excursion allowed since the route was issued, in
#: metres: wider than the ego's offset at a start, well below its distance elsewhere.
ROUTE_START_RADIUS_M = 3.0


def route_start(
    times_ns: np.ndarray,
    xy: np.ndarray,
    goal_xy: Sequence[float],
    routes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
    poses: np.ndarray,
    radius_m: float = ROUTE_START_RADIUS_M,
) -> np.ndarray:
    """``[N]`` bool: is the ego at the start of its mission route at each frame?

    True when the ego is within ``radius_m`` of the start pose of the route active at the
    frame, has not been farther from it since that route was issued, and that route is
    the one the scene follows (same goal). Only a launch that starts a route is a route
    start: a stop further along has a reason.

    :param times_ns, xy: the scene's frames, ``[N]`` and ``[N, 2]``.
    :param goal_xy: the goal of the scene's route.
    :param routes: ``(stamp_ns, issued_ns, start_xy, goal_xy)`` of each route publication,
        in time order; the active route at a frame is the latest at or before it.
    :param poses: ``[M, 3]`` of (time ns, x, y), the ego poses the excursion is checked
        over, time-sorted.
    """
    out = np.zeros(len(times_ns), dtype=bool)
    stamps = np.array([r[0] for r in routes], dtype=np.int64)
    active = np.searchsorted(stamps, times_ns, side="right") - 1  # the route at each frame
    for k in np.unique(active[active >= 0]):
        _, issued, start, goal = routes[k]
        if np.hypot(goal[0] - goal_xy[0], goal[1] - goal_xy[1]) > 0.01:
            continue  # not the route this scene follows
        # its frames at the start (a frame without a measured pose is at none)
        at = np.flatnonzero(
            (active == k) & (np.hypot(xy[:, 0] - start[0], xy[:, 1] - start[1]) <= radius_m)
        )
        if not at.size:
            continue
        # The farthest the ego has been from the start since the route was issued, after
        # each count of the Scene's poses since then (none: 0 m); a frame reads it at the count
        # up to its time. One that left the start since is at a stop further along.
        since = poses[int(np.searchsorted(poses[:, 0], float(issued), side="left")) :]
        farthest = np.r_[
            0.0, np.maximum.accumulate(np.hypot(since[:, 1] - start[0], since[:, 2] - start[1]))
        ]
        seen = np.searchsorted(since[:, 0], np.asarray(times_ns, np.float64)[at], side="right")
        out[at[farthest[seen] <= radius_m]] = True
    return out
