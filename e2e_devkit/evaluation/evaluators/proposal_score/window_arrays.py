"""Everything a metric needs from one window, as numpy.

Device-independent, so it lives outside ``proposal_score.kernels``. The extraction does not
depend on the proposals.
"""

from __future__ import annotations

from itertools import chain
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from t4scene.data.ego import TurnIndicator

from e2e_devkit.evaluation.object_kinds import ROAD_USER_KINDS
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import (
    AGENT_TYPES,
    TrackedObjectType,
)

_KIND_OF_ID = {int(kind): kind for kind in TrackedObjectType}
# The fallback association's coarse classes: vehicle-like, vulnerable road user, other. A tracker
# relabels within a class (pedestrian <-> bicycle), so the gate is the class, not the kind. The
# kinds are ``object_kinds``', as everywhere else: MOTORCYCLE is vehicle-like, so an ID-less
# motorcycle relabelled as a bicycle changes class and opens a new track. Boxes with a Scene track
# ID never meet this gate. UNKNOWN is a generic object here (``OBJECT_KIND``), so it is "other".
_COARSE_OF_KIND = np.full(max(_KIND_OF_ID) + 1, 2, dtype=np.int64)
_COARSE_OF_KIND[int(TrackedObjectType.VEHICLE)] = 0
_COARSE_OF_KIND[int(TrackedObjectType.BICYCLE)] = 1
_COARSE_OF_KIND[int(TrackedObjectType.PEDESTRIAN)] = 1
# A Scene track ID and an association-made token never meet: the prefixes differ.
_SCENE_TOKEN = "t4-scene-"
_ASSOCIATED_TOKEN = "t4-agent-"
_ASSOCIATION_MAX_GAP_FRAMES = 3
_ASSOCIATION_BASE_GATE_M = 4.0
_TURN_INDICATOR_SIGNALLED = (TurnIndicator.LEFT, TurnIndicator.RIGHT)


def split_rows(values: np.ndarray, cuts: Sequence[int] | np.ndarray) -> list[np.ndarray]:
    """`np.split(values, cuts)` along the first axis, as views, without its per-call Python overhead (about 100 us each)."""
    bounds = [0, *cuts, len(values)]
    return [values[start:stop] for start, stop in zip(bounds, bounds[1:], strict=False)]


def pack_rings_numpy(rings: list) -> np.ndarray:
    """Pad variable-length exterior rings into one [L, E+1, 2] buffer.

    Padding repeats the closing vertex; a zero-length edge can never satisfy
    the crossing predicate, so padded edges contribute nothing.
    """

    arrays = [np.asarray(ring, dtype=np.float64) for ring in rings]
    max_vertices = max(a.shape[0] + (a[0] != a[-1]).any() for a in arrays) + 0
    padded = np.empty((len(arrays), int(max_vertices), 2), dtype=np.float64)
    for index, ring in enumerate(arrays):
        length = ring.shape[0]
        padded[index, :length] = ring
        if (ring[0] != ring[-1]).any():
            padded[index, length] = ring[0]
            length += 1
        padded[index, length:] = padded[index, length - 1]
    return padded


def ring_bounds(packed: np.ndarray) -> np.ndarray:
    """`(min_x, min_y, max_x, max_y)` of each packed ring `[L, E+1, 2]`; padding repeats a vertex, so it never widens one."""
    return np.concatenate((packed.min(axis=1), packed.max(axis=1)), axis=1)


def lane_change_exempt(
    indicators: np.ndarray,
    interval_s: float,
    pre_s: float,
    post_s: float,
) -> np.ma.MaskedArray:
    """[T] exemption booleans; masked where missing indicators prevent a decision.

    The windows where the turn indicator is active are widened by `pre_s` before and `post_s`
    after and merged. Any lane keeping sample inside one is exempt: deviating from the current
    lane's centerline is the point of a signalled manoeuvre. The reference implementation
    (``trajectory_metrics.cpp``) does the same with ``lane_change_pre_grace_time`` and
    ``lane_change_post_grace_time``.

    It also collects hazard-lights windows. T4 carries no hazard channel, so only the
    turn-indicator half exists here.

    The mask is index-aligned with the scored poses.
    """

    values = np.ma.asarray(indicators).reshape(-1)
    missing = np.ma.getmaskarray(values) | (values.data == TurnIndicator.UNKNOWN)
    active = np.isin(values.data, _TURN_INDICATOR_SIGNALLED) & ~missing
    before = max(0, round(float(pre_s) / float(interval_s)))
    after = max(0, round(float(post_s) / float(interval_s)))
    exempt = active.copy()
    unknown = missing.copy()
    for offset in range(1, before + 1):
        exempt[:-offset] |= active[offset:]
        unknown[:-offset] |= missing[offset:]
    for offset in range(1, after + 1):
        exempt[offset:] |= active[:-offset]
        unknown[offset:] |= missing[:-offset]
    return np.ma.array(exempt, mask=unknown & ~exempt)


def associate_boxes(
    boxes_per_frame: Sequence[np.ndarray],
    labels_per_frame: Sequence[np.ndarray],
    *,
    interval_s: float,
) -> list[list[str]]:
    """Greedy nearest-neighbour tracking over a window's annotation frames.

    Track state lives in parallel arrays, not a dict per box: the frame loop is sequential, so
    the cost is the Python done per box per frame. Tracks past the gap can never match again
    (``frame_index`` only grows), so they are dropped instead of refiltered every frame.

    ``labels_per_frame`` are ``TrackedObjectType`` values; a box continues a track only of the same
    coarse class (vehicle-like, vulnerable road user, other).

    Order matters and is preserved: candidate rows keep first-appearance order,
    which is what decides how ``linear_sum_assignment`` breaks ties.
    """

    if len(boxes_per_frame) != len(labels_per_frame):
        raise ValueError("T4 box/label frame counts differ")
    next_token = 0
    tokens: list[str] = []
    states: np.ndarray = np.empty((0, 9), dtype=np.float64)
    seen: np.ndarray = np.empty(0, dtype=np.float64)
    kinds: np.ndarray = np.empty(0, dtype=np.int64)
    output: list[list[str]] = []
    for frame_index, (raw_boxes, raw_labels) in enumerate(
        zip(boxes_per_frame, labels_per_frame, strict=True)
    ):
        boxes = np.asarray(raw_boxes, dtype=np.float64).reshape(-1, 9)
        labels = _COARSE_OF_KIND[np.asarray(raw_labels, dtype=np.int64).reshape(-1)]
        if boxes.shape[0] != labels.shape[0]:
            raise ValueError(f"T4 frame {frame_index} box/label count mismatch")
        live = np.flatnonzero(frame_index - seen <= _ASSOCIATION_MAX_GAP_FRAMES)
        if live.shape[0] != len(tokens):
            tokens = [tokens[index] for index in live]
            states, seen, kinds = states[live], seen[live], kinds[live]
        # ``-1`` marks a box that matched no track and so opens one.
        assigned = np.full(boxes.shape[0], -1, dtype=np.int64)
        if len(tokens) and boxes.shape[0]:
            elapsed = frame_index - seen
            predicted = states[:, :2] + states[:, 7:9] * (elapsed * interval_s)[:, None]
            speed = np.hypot(states[:, 7], states[:, 8])
            gate = np.maximum(
                _ASSOCIATION_BASE_GATE_M,
                2.0 + speed * elapsed * interval_s * 2.0,
            )
            distance = np.linalg.norm(boxes[None, :, :2] - predicted[:, None, :], axis=-1)
            eligible = (kinds[:, None] == labels[None, :]) & (distance <= gate[:, None])
            rows, columns = linear_sum_assignment(np.where(eligible, distance, 1.0e6))
            # The solver may still pair an ineligible box (another class, or beyond the gate) at
            # its high cost; only an eligible pair continues a track.
            matched = eligible[rows, columns]
            assigned[columns[matched]] = rows[matched]

        hit = assigned >= 0
        continuing = assigned[hit]
        states[continuing] = boxes[hit]
        seen[continuing] = frame_index
        kinds[continuing] = labels[hit]

        frame_tokens: list[str] = []
        opened = np.flatnonzero(~hit)
        for box_index in range(boxes.shape[0]):
            row = int(assigned[box_index])
            if row >= 0:
                frame_tokens.append(tokens[row])
            else:
                frame_tokens.append(f"{_ASSOCIATED_TOKEN}{next_token:08d}")
                next_token += 1
        if opened.shape[0]:
            tokens = tokens + [frame_tokens[index] for index in opened]
            states = np.concatenate((states, boxes[opened]))
            seen = np.concatenate((seen, np.full(opened.shape[0], frame_index, dtype=np.float64)))
            kinds = np.concatenate((kinds, labels[opened]))
        output.append(frame_tokens)
    return output


def track_tokens(
    boxes_per_frame: Sequence[np.ndarray],
    labels_per_frame: Sequence[np.ndarray],
    track_ids_per_frame: Sequence[Sequence[str | None] | None] | None,
    *,
    interval_s: float,
) -> list[list[str]]:
    """One token per box and frame: the Scene's own track ID where the box has one.

    A box with an ID keeps its token across frames and class changes (a tracker that flips a
    pedestrian to a bicycle and back is still one actor, as in NavSim, which reads the dataset's
    tokens). Only the boxes without an ID -- missing, empty, or the second use of an ID within a
    frame -- go through ``associate_boxes``, so the two kinds of token never share a prefix.
    ``track_ids_per_frame`` is ``None``, or one ``None``, per frame when the Scene has no IDs.
    """

    if track_ids_per_frame is None:
        track_ids_per_frame = [None] * len(labels_per_frame)
    if len(track_ids_per_frame) != len(labels_per_frame):
        raise ValueError("T4 track-id/label frame counts differ")
    counts: list[int] = []
    flat: list[str | None] = []
    for frame_index, (ids, labels) in enumerate(
        zip(track_ids_per_frame, labels_per_frame, strict=True)
    ):
        count = np.asarray(labels).reshape(-1).shape[0]
        if ids is not None and len(ids) != count:
            raise ValueError(f"T4 frame {frame_index} track-id/label count mismatch")
        counts.append(count)
        flat.extend([None] * count if ids is None else ids)
    frames = len(counts)
    stops = np.cumsum(counts, dtype=np.int64)
    starts = stops - np.array(counts, dtype=np.int64)
    # Each ID as a number in order of first use; -1 for a box without one (None or empty).
    number = {track_id: i for i, track_id in enumerate(k for k in dict.fromkeys(flat) if k)}
    lookup: dict[str | None, int] = {None: -1, "": -1}
    lookup.update(number)
    numbers = np.fromiter(map(lookup.__getitem__, flat), dtype=np.int64, count=len(flat))
    # The first use of an ID within a frame keeps it; any later one is anonymous.
    named = np.flatnonzero(numbers >= 0)
    frame_of = np.repeat(np.arange(frames), counts)
    first = named[np.unique(frame_of[named] * len(number) + numbers[named], return_index=True)[1]]
    tokens = np.full(len(flat), None, dtype=object)
    tokens[first] = np.array([f"{_SCENE_TOKEN}{track_id}" for track_id in number], dtype=object)[
        numbers[first]
    ]
    keeps_id = np.zeros(len(flat), dtype=bool)
    keeps_id[first] = True
    anonymous = np.flatnonzero(~keeps_id)
    # Refuses a number of box frames other than the label frames.
    box_frames = list(zip(boxes_per_frame, range(frames), strict=True))
    if len(anonymous):
        columns = np.split(anonymous, np.searchsorted(anonymous, stops[:-1]))
        columns = [column - start for column, start in zip(columns, starts, strict=True)]
        associated = associate_boxes(
            [
                np.asarray(b, dtype=np.float64).reshape(-1, 9)[a]
                for (b, _), a in zip(box_frames, columns, strict=True)
            ],
            [
                np.asarray(lab, dtype=np.int64).reshape(-1)[a]
                for lab, a in zip(labels_per_frame, columns, strict=True)
            ],
            interval_s=interval_s,
        )
        tokens[anonymous] = [token for row in associated for token in row]
    scene_tokens = tokens.tolist()
    return [scene_tokens[a:b] for a, b in zip(starts.tolist(), stops.tolist(), strict=True)]


def extract_track_arrays(
    boxes: list[np.ndarray],
    labels: list[np.ndarray],
    *,
    interval_s: float,
    track_ids: Sequence[Sequence[str | None] | None] | None,
) -> dict[str, np.ndarray]:
    """Per-token box corners over the observation horizon.

    Tokens come from ``track_tokens``; the per-token snapshot (velocity, class) is taken at first
    appearance, exactly like ``unique_objects``.
    """
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.arrays import float64
    from e2e_devkit.geometry.boxes import box_corners

    tokens_per_frame = track_tokens(boxes, labels, track_ids, interval_s=interval_s)

    n_frames = len(boxes)
    frame_rows = [np.asarray(frame_boxes, dtype=np.float64).reshape(-1, 9) for frame_boxes in boxes]
    # All frames are placed at once below, so a frame's count is checked here, not by its slice.
    if [len(rows) for rows in frame_rows] != [len(tokens) for tokens in tokens_per_frame]:
        raise ValueError("every frame needs one track token per box row")
    # Every frame's T4 rows (x, y, z, w, l, h, yaw, vx, vy) and labels at once.
    rows = np.concatenate(frame_rows) if frame_rows else np.zeros((0, 9))
    values = (
        np.concatenate([np.asarray(frame, dtype=np.int64).reshape(-1) for frame in labels])
        if labels
        else np.zeros(0, dtype=np.int64)
    )
    # Columns in order of each token's first appearance; its snapshot is that first row.
    flat = list(chain.from_iterable(tokens_per_frame))
    column_of = {token: i for i, token in enumerate(dict.fromkeys(flat))}
    column = np.fromiter(map(column_of.__getitem__, flat), dtype=np.int64, count=len(flat))
    n_tracks = len(column_of)
    first = np.unique(column, return_index=True)[1]
    frame = np.repeat(np.arange(n_frames), [len(tokens) for tokens in tokens_per_frame])
    corners = np.zeros((n_frames, n_tracks, 4, 2), dtype=np.float64)
    valid = np.zeros((n_frames, n_tracks), dtype=bool)
    # Sizes at least 1 mm.
    lengths, widths = np.maximum(rows[:, 4], 1.0e-3), np.maximum(rows[:, 3], 1.0e-3)
    poses = xy_yaw_to_xy_cos_sin(float64(rows[:, [0, 1, 6]]))
    all_corners = box_corners(
        poses, float64(np.zeros_like(lengths)), float64(lengths), float64(widths)
    ).numpy()
    corners[frame, column] = all_corners
    valid[frame, column] = True

    snapshot_rows = rows[first] if n_tracks else np.zeros((0, 9))
    snapshot_labels = values[first].tolist()
    velocity = np.hypot(snapshot_rows[:, 7], snapshot_rows[:, 8]) if n_tracks else np.zeros(0)
    object_types = [_KIND_OF_ID[label] for label in snapshot_labels]
    is_agent_instance = np.array([t in ROAD_USER_KINDS for t in object_types], dtype=bool)
    is_agent_type = np.array([t in AGENT_TYPES for t in object_types], dtype=bool)

    # Each track's box over its valid frames: the nan-ignoring extremes (what `np.nanmin` and
    # `np.nanmax` reduce with). Frames first, then corners: one reduction over both axes at once
    # is about 15 times slower on these shapes.
    masked = np.where(valid[..., None, None], corners, np.nan)
    bboxes = (
        np.concatenate(
            (
                np.fmin.reduce(np.fmin.reduce(masked, axis=0), axis=1),
                np.fmax.reduce(np.fmax.reduce(masked, axis=0), axis=1),
            ),
            axis=-1,
        )
        if n_tracks
        else np.zeros((0, 4))
    )

    return {
        "track_corners": corners,
        "track_valid": valid,
        "track_is_agent_instance": is_agent_instance,
        "track_velocity": velocity,
        "track_is_agent_type": is_agent_type,
        "track_bboxes": np.ascontiguousarray(bboxes),
    }
