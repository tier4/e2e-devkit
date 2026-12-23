"""window_arrays reads tokens and track arrays as the per-box loops it replaced did."""

from collections.abc import Sequence

import numpy as np
import pytest

from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
    _ASSOCIATED_TOKEN,
    _KIND_OF_ID,
    _SCENE_TOKEN,
    AGENT_TYPES,
    ROAD_USER_KINDS,
    associate_boxes,
    extract_track_arrays,
    track_tokens,
)

# The per-box code the vectorised readers replaced, to prove them identical.


def _old_track_tokens(
    boxes_per_frame: Sequence[np.ndarray],
    labels_per_frame: Sequence[np.ndarray],
    track_ids_per_frame: Sequence[Sequence[str | None] | None] | None,
    *,
    interval_s: float,
) -> list[list[str]]:

    if track_ids_per_frame is None:
        track_ids_per_frame = [None] * len(labels_per_frame)
    if len(track_ids_per_frame) != len(labels_per_frame):
        raise ValueError("T4 track-id/label frame counts differ")
    scene_tokens: list[list[str | None]] = []
    for frame_index, (ids, labels) in enumerate(
        zip(track_ids_per_frame, labels_per_frame, strict=True)
    ):
        count = np.asarray(labels).reshape(-1).shape[0]
        if ids is not None and len(ids) != count:
            raise ValueError(f"T4 frame {frame_index} track-id/label count mismatch")
        row: list[str | None] = [None] * count
        used: set[str] = set()
        for index, track_id in enumerate(() if ids is None else ids):
            if track_id and track_id not in used:
                used.add(track_id)
                row[index] = f"{_SCENE_TOKEN}{track_id}"
        scene_tokens.append(row)
    anonymous = [[i for i, token in enumerate(row) if token is None] for row in scene_tokens]
    associated = associate_boxes(
        [
            np.asarray(b, dtype=np.float64).reshape(-1, 9)[a]
            for b, a in zip(boxes_per_frame, anonymous, strict=True)
        ],
        [
            np.asarray(lab, dtype=np.int64).reshape(-1)[a]
            for lab, a in zip(labels_per_frame, anonymous, strict=True)
        ],
        interval_s=interval_s,
    )
    for row, indices, tokens in zip(scene_tokens, anonymous, associated, strict=True):
        for index, token in zip(indices, tokens, strict=True):
            row[index] = token
    return scene_tokens  # type: ignore[return-value]  # every None was replaced above


def _old_extract_track_arrays(
    boxes: list[np.ndarray],
    labels: list[np.ndarray],
    *,
    interval_s: float,
    track_ids: Sequence[Sequence[str | None] | None] | None,
) -> dict[str, np.ndarray]:
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.arrays import float64
    from e2e_devkit.geometry.boxes import box_corners

    tokens_per_frame = _old_track_tokens(boxes, labels, track_ids, interval_s=interval_s)

    # One pass to assign columns and record first-appearance snapshots.
    token_index: dict[str, int] = {}
    snapshots: list[tuple[np.ndarray, int]] = []
    frame_rows: list[np.ndarray] = []
    frame_labels_list: list[np.ndarray] = []
    for frame_boxes, frame_labels, tokens in zip(boxes, labels, tokens_per_frame, strict=True):
        rows = np.asarray(frame_boxes, dtype=np.float64).reshape(-1, 9)
        values = np.asarray(frame_labels, dtype=np.int64).reshape(-1)
        frame_rows.append(rows)
        frame_labels_list.append(values)
        for row_idx, token in enumerate(tokens):
            if token not in token_index:
                token_index[token] = len(snapshots)
                snapshots.append((rows[row_idx].copy(), int(values[row_idx])))

    n_frames = len(boxes)
    n_tracks = len(snapshots)
    corners = np.zeros((n_frames, n_tracks, 4, 2), dtype=np.float64)
    valid = np.zeros((n_frames, n_tracks), dtype=bool)
    # Every frame's T4 rows (x, y, z, w, l, h, yaw, vx, vy) at once, sizes at least 1 mm.
    rows = np.concatenate(frame_rows) if frame_rows else np.zeros((0, 9))
    lengths, widths = np.maximum(rows[:, 4], 1.0e-3), np.maximum(rows[:, 3], 1.0e-3)
    poses = xy_yaw_to_xy_cos_sin(float64(rows[:, [0, 1, 6]]))
    all_corners = box_corners(
        poses, float64(np.zeros_like(lengths)), float64(lengths), float64(widths)
    ).numpy()
    starts = np.cumsum([0] + [len(frame) for frame in frame_rows])
    for frame_idx, tokens in enumerate(tokens_per_frame):
        if starts[frame_idx] == starts[frame_idx + 1]:
            continue
        columns = np.fromiter(
            (token_index[token] for token in tokens), dtype=np.int64, count=len(tokens)
        )
        corners[frame_idx, columns] = all_corners[starts[frame_idx] : starts[frame_idx + 1]]
        valid[frame_idx, columns] = True

    snapshot_rows = np.stack([row for row, _ in snapshots]) if snapshots else np.zeros((0, 9))
    snapshot_labels = [label for _, label in snapshots]
    velocity = np.hypot(snapshot_rows[:, 7], snapshot_rows[:, 8]) if n_tracks else np.zeros(0)
    object_types = [_KIND_OF_ID[label] for label in snapshot_labels]
    is_agent_instance = np.array([t in ROAD_USER_KINDS for t in object_types], dtype=bool)
    is_agent_type = np.array([t in AGENT_TYPES for t in object_types], dtype=bool)

    masked = np.where(valid[..., None, None], corners, np.nan)
    with np.errstate(invalid="ignore"):
        bboxes = (
            np.stack(
                [
                    np.nanmin(masked[..., 0], axis=(0, 2)),
                    np.nanmin(masked[..., 1], axis=(0, 2)),
                    np.nanmax(masked[..., 0], axis=(0, 2)),
                    np.nanmax(masked[..., 1], axis=(0, 2)),
                ],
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


def frames(seed, *, count=40, tracks=18, anonymous=0.0, empty=0.15, duplicate=0.0, ids_as="tuple"):
    """Ragged frames of T4 box rows, labels and track IDs: boxes come and go, some have no ID
    (None or empty), some repeat an ID within a frame, whole frames hold none."""
    rng = np.random.default_rng(seed)
    boxes, labels, track_ids = [], [], []
    for _ in range(count):
        present = [] if rng.random() < empty else [i for i in range(tracks) if rng.random() < 0.6]
        n = len(present)
        rows = np.zeros((n, 9))
        rows[:, :2] = rng.normal(size=(n, 2)) * 20 + np.array(present)[:, None] * 2.0
        rows[:, 2] = rng.normal(size=n)
        rows[:, 3:6] = rng.uniform(0.0, 5.0, size=(n, 3))  # also sizes under a millimetre
        rows[rng.random(n) < 0.1, 3] = 0.0
        rows[:, 6] = rng.uniform(-3, 3, size=n)
        rows[:, 7:9] = rng.normal(size=(n, 2)) * 5
        ids = [f"id{i}" for i in present]
        for k in range(n):
            draw = rng.random()
            if draw < anonymous / 2:
                ids[k] = None
            elif draw < anonymous:
                ids[k] = ""
            elif draw < anonymous + duplicate and k:
                ids[k] = ids[k - 1]
        boxes.append(rows)
        labels.append(rng.choice([0, 1, 2, 3, 4], size=n).astype(np.int64))
        track_ids.append(np.array(ids) if ids_as == "array" and None not in ids else tuple(ids))
    return boxes, labels, track_ids


def assert_same_arrays(new, old):
    assert new.keys() == old.keys()
    for key, value in old.items():
        assert new[key].dtype == value.dtype and new[key].shape == value.shape, key
        assert new[key].tobytes() == value.tobytes(), key


CASES = [
    {},
    {"anonymous": 0.3},
    {"anonymous": 1.0},
    {"duplicate": 0.3},
    {"anonymous": 0.2, "duplicate": 0.2},
    {"ids_as": "array"},
    {"empty": 1.0},
    {"count": 1},
    {"count": 0},
]


@pytest.mark.parametrize("settings", CASES, ids=str)
@pytest.mark.parametrize("seed", range(4))
def test_tokens_and_arrays_match_the_per_box_loops(settings, seed):
    boxes, labels, ids = frames(seed, **settings)
    for track_ids in (ids, None):
        assert track_tokens(boxes, labels, track_ids, interval_s=0.1) == _old_track_tokens(
            boxes, labels, track_ids, interval_s=0.1
        )
        assert_same_arrays(
            extract_track_arrays(boxes, labels, interval_s=0.1, track_ids=track_ids),
            _old_extract_track_arrays(boxes, labels, interval_s=0.1, track_ids=track_ids),
        )


def test_a_window_of_ids_only_is_read_without_the_association():
    boxes, labels, ids = frames(1)
    tokens = track_tokens(boxes, labels, ids, interval_s=0.1)
    assert all(t.startswith(_SCENE_TOKEN) for row in tokens for t in row)
    assert not any(t.startswith(_ASSOCIATED_TOKEN) for row in tokens for t in row)


def test_a_second_use_of_an_id_in_a_frame_is_anonymous_and_a_mix_matches():
    boxes, labels, ids = frames(2, anonymous=0.2, duplicate=0.3)
    tokens = track_tokens(boxes, labels, ids, interval_s=0.1)
    assert any(t.startswith(_ASSOCIATED_TOKEN) for row in tokens for t in row)
    assert any(t.startswith(_SCENE_TOKEN) for row in tokens for t in row)
    assert tokens == _old_track_tokens(boxes, labels, ids, interval_s=0.1)


@pytest.mark.parametrize("seed", range(3))
def test_frames_that_do_not_agree_are_refused_the_same_way(seed):
    boxes, labels, ids = frames(seed, anonymous=0.2)
    wrong_ids = [*ids[:-1], (*ids[-1], "extra")]
    cases = {
        "ids": (boxes, labels, wrong_ids),
        "fewer ids": (boxes, labels, ids[:-1]),
        "fewer labels": (boxes, labels[:-1], ids),
        "fewer boxes": (boxes[:-1], labels, ids),
        "more boxes": ([*boxes, boxes[0]], labels, ids),
    }
    for name, (b, lab, track_ids) in cases.items():
        with pytest.raises((ValueError, IndexError)) as old:
            _old_extract_track_arrays(b, lab, interval_s=0.1, track_ids=track_ids)
        with pytest.raises((ValueError, IndexError)) as new:
            extract_track_arrays(b, lab, interval_s=0.1, track_ids=track_ids)
        assert type(new.value) is type(old.value), name
        assert str(new.value) == str(old.value), name


def test_a_box_row_moved_to_another_frame_is_refused():
    """Totals that agree do not hide frames that do not: the old per-frame placement refused it."""
    boxes, labels, ids = frames(0, count=4, empty=0.0)
    boxes = [np.vstack((boxes[0], boxes[1][:1])), boxes[1][1:], *boxes[2:]]
    with pytest.raises(ValueError):
        _old_extract_track_arrays(boxes, labels, interval_s=0.1, track_ids=ids)
    with pytest.raises(ValueError, match="one track token per box row"):
        extract_track_arrays(boxes, labels, interval_s=0.1, track_ids=ids)
