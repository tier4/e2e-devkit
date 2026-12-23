"""Shared object observations for conversion and evaluation tests."""

import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    ObjectSequence,
    PolygonObjects,
)
from t4scene.taxonomy import PerceptionLabelV1

#: The legacy scorer's five classes (car, truck, bus, bicycle, pedestrian) as public categories.
LEGACY_CATEGORIES = np.array([2, 3, 4, 6, 7], dtype=np.int32)


def scene_boxes(rows, legacy_labels, track_ids=None) -> Objects:
    """Objects of boxes from ``(x, y, z, w, l, h, yaw, vx, vy)`` rows and legacy class indices.

    `track_ids` are the Scene's, one per row, None for a box without.
    """
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 9)
    return Objects(
        boxes=BoxObjects(
            positions=rows[:, :3],
            dimensions=rows[:, 3:6],
            headings=rows[:, 6],
            velocities=rows[:, 7:9],
            labels=LEGACY_CATEGORIES[np.asarray(legacy_labels, dtype=np.int64)],
            track_ids=track_ids,
        )
    )


def polygon(heading=0.7):
    # The footprint stays rotated even when its measured yaw is unavailable.
    rotation = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    ring = np.array([[-2, -1], [2, -1], [1, 1], [-2, 1]]) @ rotation.T + [100, 200]
    return PolygonObjects(
        positions=np.array([[99.0, 199.0, 3.0]]),
        headings=None if heading is None else np.array([heading]),
        vertices=ring,
        offsets=np.array([0, 4]),
        footprint_available=np.array([True]),
        heights=np.array([2.0]),
        velocities=np.array([[3.0, 4.0]]),
        labels=np.array([PerceptionLabelV1.HAZARD]),
        track_ids=("hazard",),
    )


def stitch_scene_tracks(scene, **kwargs):
    """``scene`` with the track pieces ``find_track_aliases`` joins merged into one track each."""
    from e2e_devkit.evaluation.contacts.track_pieces import (
        find_track_aliases,
        merge_scene_tracks,
    )

    return merge_scene_tracks(scene, find_track_aliases(scene, **kwargs))


CATEGORIES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]  # road users, then others


def ragged_scene(
    seed, ticks=40, tracks=14, unavailable=(), flaw=None, anonymous=0.0, polygons=False
):
    """Frames with ragged counts: boxes and cylinders, masked labels, gaps, non-road tracks.

    `anonymous` is the share of boxes without a track id and `polygons` adds a polygon per frame
    that carries a track id. `flaw` is None, "duplicate", "anonymous", "no_heading" or
    "masked_size", planted at tick 20.
    """
    rng = np.random.default_rng(seed)
    kinds = rng.choice(CATEGORIES, size=(tracks, ticks // 7 + 1))  # each track's label per phase
    frames = []
    for tick in range(ticks):
        if tick in unavailable:
            frames.append(None)
            continue
        here = [i for i in rng.permutation(tracks) if rng.random() < 0.6]
        if flaw == "duplicate" and tick == 20:
            here = [*here, here[0]] if here else [0, 0]
        as_box = [bool(i % 2) for i in here]
        groups = {}
        for name, is_box in (("boxes", True), ("cylinders", False)):
            chosen = [i for i, b in zip(here, as_box, strict=True) if b == is_box]
            if not chosen:
                continue
            labels = np.ma.array([kinds[i, tick // 7] for i in chosen], dtype=np.int64)
            if len(chosen) > 1:
                labels[1] = np.ma.masked  # an unknown category
            ids = tuple(None if rng.random() < anonymous else f"t{i}" for i in chosen)
            if flaw == "anonymous" and tick == 20 and is_box:
                ids = ("", *ids[1:])
            kwargs = {
                "positions": rng.normal(size=(len(chosen), 3)) * 30,
                "labels": labels,
                "track_ids": ids,
            }
            sizes = rng.uniform(0.02, 5.0, size=(len(chosen), 3))
            if is_box:
                sizes = np.ma.array(sizes)
                if flaw == "masked_size" and tick == 20:
                    sizes[0, 0] = np.ma.masked
                groups[name] = BoxObjects(
                    **kwargs,
                    headings=None
                    if flaw == "no_heading" and tick == 20
                    else rng.uniform(-3, 3, len(chosen)),
                    dimensions=sizes,
                )
            else:
                groups[name] = CylinderObjects(
                    **kwargs, headings=rng.uniform(-3, 3, len(chosen)), dimensions=sizes
                )
        if polygons:
            groups["polygons"] = PolygonObjects(
                positions=np.array([[5.0, 5.0, 0.0]]),
                labels=np.array([PerceptionLabelV1.CAR]),
                track_ids=(f"t{tick % tracks}" if tracks else "p",),
                vertices=np.array([[4.0, 4.0], [6.0, 4.0], [6.0, 6.0]]),
                offsets=np.array([0, 3]),
                footprint_available=np.array([True]),
            )
        frames.append(Objects(**groups))
    sequence = ObjectSequence.from_frames(frames, validate=False)
    return T4Scene(
        SceneMetadata("ragged"),
        np.arange(ticks, dtype=np.int64) * 100_000_000,
        0,
        annotations=sequence,
    )
