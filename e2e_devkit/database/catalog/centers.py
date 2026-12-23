"""T4 window eligibility shared by direct sources and data-list generation."""

from __future__ import annotations

from collections import Counter
from typing import (
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import torch

from e2e_devkit.common.timestamps import FRAME_MATCH_TOLERANCE_NS, NOMINAL_INTERVAL_NS, ns_to_s
from e2e_devkit.data.t4.constants import (
    DEFAULT_MAX_EGO_ACCEL,
    TAG_SCOPES,
)
from e2e_devkit.data.t4.stored import SensorRequest
from e2e_devkit.geometry.angles import cos_sin_to_yaw, unwrapped_yaws, yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import box_point_distance


def camera_step_offsets(
    sensors: SensorRequest,
    require_cameras: Sequence[str],
    slot_of: Mapping[str, int],
) -> Dict[int, List[int]]:
    """Map camera-presence columns to required offsets from a window's center.

    Required cameras without requested steps default to current (offset 0).
    Channel names are matched case-insensitively through slot_of.
    """
    required = {name.upper() for name in require_cameras}
    steps: Dict[int, List[int]] = {}
    for name, offsets in sensors.cameras.items():
        if name in required:
            steps[slot_of[name]] = list(offsets)
    for channel in required:
        steps.setdefault(slot_of[channel], [0])
    return steps


def _overlaps(first: int, last: int, spans: Iterable[Tuple[int, int]]) -> bool:
    """Whether the frames ``[first, last]`` meet any half-open span ``[s, e)``."""
    # ``first > last`` is a scope the window has no frames for -- ``history`` of a
    # window built without history -- and nothing can be found in no frames.
    return first <= last and any(first < end and last >= start for start, end in spans)


def ego_discontinuities(
    trajectory: Optional[np.ndarray],
    *,
    frame_interval_ns: int = NOMINAL_INTERVAL_NS,
    max_accel: Optional[float] = DEFAULT_MAX_EGO_ACCEL,
    frame_times_ns: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Mark invalid transitions in a fixed-rate recording: bool [N-1], or None.

    Timestamp intervals outside the cadence tolerance mark gaps even at rest.
    With max_accel > 0, changes in XY step length also reject implausible motion;
    both transitions used in an excessive second difference are marked.
    max_accel=None or <=0 disables only the acceleration check.

    trajectory is [N,>=2] with XY in metres; frame_interval_ns is the recording's
    interval; frame_times_ns is optional [N] integer nanoseconds.
    """
    holes = None
    if frame_times_ns is not None and len(frame_times_ns) >= 2:
        interval = np.diff(np.asarray(frame_times_ns, dtype=np.int64))
        holes = np.abs(interval - frame_interval_ns) > FRAME_MATCH_TOLERANCE_NS
    if trajectory is None or max_accel is None or max_accel <= 0:
        return holes
    xy = np.asarray(trajectory, dtype=np.float64)[:, :2]
    if len(xy) < 3:
        return holes
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    accel = np.abs(np.diff(step)) / (ns_to_s(frame_interval_ns) ** 2)
    # ``accel[i]`` is differenced from the two transitions i and i+1, so it
    # condemns both: a window covering either one covers the jump itself.
    bad = np.zeros(len(step), dtype=bool)
    over = accel > float(max_accel)
    bad[:-1] |= over
    bad[1:] |= over
    if holes is not None and len(holes) == len(bad):
        bad |= holes
    return bad


def accepted_centers(
    centers: Iterable[int],
    *,
    history_frames: int,
    future_frames: int,
    cam_presence: Optional[np.ndarray] = None,
    camera_steps: Optional[Mapping[int, Sequence[int]]] = None,
    bad_transitions: Optional[np.ndarray] = None,
    unrecorded_dynamics: Optional[np.ndarray] = None,
    route_start_waits: Optional[np.ndarray] = None,
    green_light_waits: Optional[np.ndarray] = None,
    post_goal: Optional[np.ndarray] = None,
    include_tag_spans: Sequence[Sequence[Tuple[int, int]]] = (),
    exclude_tag_spans: Sequence[Tuple[int, int]] = (),
    tag_scope: str = "window",
    limit: Optional[int] = None,
    dropped: Optional[MutableMapping[str, int]] = None,
) -> List[int]:
    """Filter candidate centers using coverage, observations and authored tags.

    history_frames includes current; future_frames excludes current.
    cam_presence is [N,C]; camera_steps maps columns to center-relative offsets.
    bad_transitions is [N-1] and rejects every window spanning a flagged step.
    unrecorded_dynamics, route_start_waits, green_light_waits and post_goal are optional [N] center masks.
    Tag spans are half-open: every include group must overlap the selected
    tag_scope, and no exclude span may overlap it. An empty include group
    rejects all candidates. limit caps the returned centers; dropped receives
    rejection counts. Candidate order is preserved.
    """
    counters: MutableMapping[str, int] = Counter() if dropped is None else dropped
    # Centre-relative, so one lookup answers for every window of the scene.
    offsets = {
        "current": (0, 0),
        "history": (1 - history_frames, -1),
        "future": (1, future_frames),
        "window": (1 - history_frames, future_frames),
    }
    if tag_scope not in offsets:
        raise ValueError(f"unsupported tag scope {tag_scope!r}; expected one of {TAG_SCOPES}")
    scope_first, scope_last = offsets[tag_scope]

    kept: List[int] = []
    for center in centers:
        if limit is not None and len(kept) >= limit:
            break

        if cam_presence is not None and not all(
            bool(cam_presence[center + offset, slot])
            for slot, offsets in (camera_steps or {}).items()
            for offset in offsets
        ):
            counters["rows_dropped_by_camera"] = counters.get("rows_dropped_by_camera", 0) + 1
            continue

        if bad_transitions is not None:
            # Transition ``i`` is frames ``i -> i + 1``, so the window spanning
            # frames ``[first, last]`` spans transitions ``[first, last)``.
            first = max(0, center + 1 - history_frames)
            if bool(bad_transitions[first : center + future_frames].any()):
                counters["rows_dropped_by_ego_discontinuity"] = (
                    counters.get("rows_dropped_by_ego_discontinuity", 0) + 1
                )
                continue

        if unrecorded_dynamics is not None and bool(unrecorded_dynamics[center]):
            counters["rows_dropped_by_unrecorded_dynamics"] = (
                counters.get("rows_dropped_by_unrecorded_dynamics", 0) + 1
            )
            continue

        if route_start_waits is not None and bool(route_start_waits[center]):
            counters["rows_dropped_by_route_start_wait"] = (
                counters.get("rows_dropped_by_route_start_wait", 0) + 1
            )
            continue
        if green_light_waits is not None and bool(green_light_waits[center]):
            counters["rows_dropped_by_green_light_wait"] = (
                counters.get("rows_dropped_by_green_light_wait", 0) + 1
            )
            continue

        if post_goal is not None and bool(post_goal[center]):
            counters["rows_dropped_by_post_goal"] = counters.get("rows_dropped_by_post_goal", 0) + 1
            continue

        tag_first, tag_last = center + scope_first, center + scope_last
        if scope_first > scope_last:
            tag_first, tag_last = 1, 0
        if not all(
            _overlaps(tag_first, tag_last, group) for group in include_tag_spans
        ) or _overlaps(tag_first, tag_last, exclude_tag_spans):
            counters["rows_dropped_by_tag"] = counters.get("rows_dropped_by_tag", 0) + 1
            continue

        kept.append(int(center))
    return kept


#: A stop at a green light is a reaction delay only if nothing the planner sees
#: explains it: the recorded path runs straight (a turn yields to oncoming
#: traffic and crossing pedestrians) and no road user of any class is in it or
#: heading into it. Each box is extrapolated at its own velocity for
#: GREEN_WAIT_LOOKAHEAD_S, so a queued lead, a pedestrian stepping off the kerb
#: and a car cutting in all count, while the traffic stopped in the next lane --
#: present at nearly every junction -- does not. Lengths in metres, the heading
#: change in degrees.
GREEN_WAIT_PATH_M = 30.0
GREEN_WAIT_STRAIGHT_DEG = 30.0
GREEN_WAIT_CORRIDOR_M = 0.5
GREEN_WAIT_LOOKAHEAD_S = 3.0
#: A road user ahead moving away along the ego's heading faster than this (m/s,
#: absolute: gt_boxes velocities are the box's own, in the ego frame) is a
#: queue that has started to move. The wait behind it is the same reaction
#: delay, and closing on it stays the trajectory modifier's ObstacleStop. Higher
#: than the ego's `STANDSTILL_MPS`: a box's velocity carries the tracker's jitter.
GREEN_WAIT_DEPARTING_MPS = 1.0
#: The route light the ego stops for: the nearest signalised route lanelet ahead
#: within this range (m).
GREEN_WAIT_SIGNAL_RANGE_M = 60.0


def path_turns(path: np.ndarray) -> bool:
    """Whether the heading along `path` `(N, 2)` [m] turns away from its first heading.

    True when it differs by more than `GREEN_WAIT_STRAIGHT_DEG` anywhere along the path. Steps
    of 0.05 m or less are ignored; fewer than two remaining steps is not a turn.
    """
    steps = np.diff(path, axis=0)
    steps = steps[np.linalg.norm(steps, axis=1) > 0.05]
    if len(steps) < 2:
        return False

    headings = float64(steps)
    start = cos_sin_to_yaw(headings[0])
    turned = (unwrapped_yaws(start, headings) - start).abs().max()
    return bool(np.degrees(float(turned)) > GREEN_WAIT_STRAIGHT_DEG)


def road_user_near(boxes: np.ndarray, path: np.ndarray, ego_width: float) -> bool:
    """Any box whose footprint is in the corridor of ``path`` now or within the lookahead.

    ``boxes`` are ``(x, y, z, w, l, h, yaw, vx, vy)`` in the frame's ego frame.
    """

    values = np.asarray(boxes, dtype=np.float64).reshape(-1, 9)
    # Departing along the path, not across it: a cut-in moves forward too.
    departing = (values[:, 0] > 0.0) & (values[:, 7] > GREEN_WAIT_DEPARTING_MPS)
    kept = float64(values[~(departing & (np.abs(values[:, 8]) < 0.5))])
    if not len(kept):
        return False
    times = float64(np.arange(0.0, GREEN_WAIT_LOOKAHEAD_S + 1e-9, 0.5))
    # Every box at every lookahead time, moving at constant velocity: poses (N, K, 4).
    position = kept[:, None, :2] + kept[:, None, 7:9] * times[None, :, None]
    heading = yaw_to_cos_sin(kept[:, 6])[:, None].expand_as(position)
    poses = torch.cat((position, heading), dim=-1)
    length = kept[:, None, 4].expand(-1, len(times))
    width = kept[:, None, 3].expand(-1, len(times))
    points = float64(path)[None].expand(len(kept), -1, -1)
    distance = box_point_distance(points, poses, torch.zeros_like(length), length, width)
    return bool((distance.clamp_min(0.0) < ego_width / 2 + GREEN_WAIT_CORRIDOR_M).any())
