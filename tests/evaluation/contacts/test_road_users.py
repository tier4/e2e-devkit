"""contacts.road_users: the ego and road users of a Scene, read once into tensors."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape
from t4scene.data.objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    ObjectSequence,
    PolygonObjects,
)
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType
from tests.fixtures.objects import ragged_scene

TICKS = 4
CPU = torch.device("cpu")
SHAPE = EgoShape(
    length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0, base_link_to_rear_axle=0.0
)


def frame(tick):
    """A car box, a motorcycle box (a bicycle from tick 2), a pedestrian cylinder, a polygon."""
    boxes = BoxObjects(
        positions=np.array([[10.0 + tick, 0.0, 0.0], [0.0, 5.0, 0.0]]),
        headings=np.array([0.0, np.pi / 2]),
        dimensions=np.array([[1.8, 4.5, 1.5], [0.05, 2.0, 1.2]]),
        labels=np.array(
            [
                PerceptionLabelV1.CAR,
                PerceptionLabelV1.MOTORCYCLE if tick < 2 else PerceptionLabelV1.BICYCLE,
            ]
        ),
        track_ids=("car", "moto"),
    )
    cylinders = CylinderObjects(
        positions=np.array([[3.0, -2.0, 0.0]]),
        labels=np.array([PerceptionLabelV1.PEDESTRIAN]),
        track_ids=("ped",),
        dimensions=np.ma.array([[0.6, 0.6, 0.0]], mask=[[False, False, True]]),
    )
    polygons = PolygonObjects(
        positions=np.array([[5.0, 5.0, 0.0]]),
        labels=np.array([PerceptionLabelV1.CAR]),
        track_ids=("shape",),
        vertices=np.array([[4.0, 4.0], [6.0, 4.0], [6.0, 6.0]]),
        offsets=np.array([0, 3]),
        footprint_available=np.array([True]),
    )
    return Objects(boxes=boxes, cylinders=cylinders, polygons=polygons)


def scene(velocities=None, interval_ns=100_000_000):
    poses = np.column_stack([np.arange(TICKS) * 0.5, np.zeros(TICKS), np.zeros(TICKS)])
    return T4Scene(
        SceneMetadata("road-users"),
        np.arange(TICKS, dtype=np.int64) * interval_ns,
        0,
        ego=EgoSequence.from_planar(poses=poses, velocities=velocities, shape=SHAPE),
        annotations=ObjectSequence.from_frames([frame(t) for t in range(TICKS)]),
    )


def test_boxes_and_cylinders_are_read_and_polygons_left_out():
    road = scene_road_users(scene(), min_side_m=0.1, device=CPU)
    assert road.track_ids == ("car", "moto", "ped")
    names = [{int(kind): kind for kind in TrackedObjectType}[int(v)] for v in road.types]
    # The motorcycle is a vehicle on two of its four rows and a bicycle on two: the tie
    # goes to the first name in alphabetical order.
    assert names == [
        TrackedObjectType.VEHICLE,
        TrackedObjectType.BICYCLE,
        TrackedObjectType.PEDESTRIAN,
    ]
    assert bool(road.valid.all()) and road.xy[3, 0].tolist() == [13.0, 0.0]
    widths = torch.linalg.vector_norm(road.corners[0, :, 0] - road.corners[0, :, 3], dim=-1)
    assert widths.tolist() == pytest.approx([1.8, 0.1, 0.6])  # 0.05 m clamped to 0.1 m


def test_ego_speed_from_the_scene_velocities_or_the_position_steps():
    # 0.5 m per 0.2 s row: 2.5 m/s from the steps; the velocities say 5 m/s.
    stepped = scene_ego(scene(interval_ns=200_000_000), CPU)
    assert stepped.speeds.tolist() == pytest.approx([2.5] * TICKS)
    velocities = np.tile([3.0, 4.0], (TICKS, 1))
    measured = scene_ego(scene(velocities=velocities, interval_ns=200_000_000), CPU)
    assert measured.speeds.tolist() == pytest.approx([5.0] * TICKS)
    assert measured.states[0, 3:5].tolist() == pytest.approx([5.0, 0.0])  # along the heading
    assert measured.rear_bumper_m == pytest.approx(-1.0)
    assert measured.corners[0, 0].tolist() == pytest.approx([3.0, 1.0])  # front-left


def test_counted_drops_ignored_and_short_tracks_and_keeps_the_order():
    road = scene_road_users(scene(), min_side_m=0.1, device=CPU)
    valid = road.valid.clone()
    valid[1:, 1] = False  # the motorcycle is seen on one row only
    road = replace(road, valid=valid)
    kept = road.counted(("ped", "absent"), 2)
    assert kept.track_ids == ("car",)
    kept = road.counted((), 2)
    assert kept.track_ids == ("car", "ped")
    assert torch.equal(kept.types, road.types[[0, 2]])
    assert torch.equal(kept.corners, road.corners[:, [0, 2]])
    assert road.counted((), 1).track_ids == ("car", "moto", "ped")
    assert road.counted((), TICKS + 1).track_ids == ()


def test_tensors_of_other_shapes_are_refused():
    # Every helper reads these fields together; one of another shape would broadcast.
    road = scene_road_users(scene(), min_side_m=0.1, device=CPU)
    with pytest.raises(ValueError, match="RoadUsers has fields of the wrong shape: xy"):
        replace(road, xy=road.xy[:1])
    with pytest.raises(ValueError, match="bool"):
        replace(road, valid=road.valid.float())
    with pytest.raises(ValueError, match="track_ids"):
        replace(road, track_ids=road.track_ids[:1])
    ego = scene_ego(scene(), CPU)
    with pytest.raises(ValueError, match="EgoTensors has fields of the wrong shape: speeds"):
        replace(ego, speeds=ego.speeds[:1])


def _reference_scene_road_users(scene, *, min_side_m, device):
    """The per-tick reader `scene_road_users` replaced: `row_boxes` once per tick, a table per track."""
    from e2e_devkit.data.scene_boxes import row_boxes
    from e2e_devkit.evaluation.contacts.road_users import RoadUsers, _corners
    from e2e_devkit.evaluation.object_kinds import ROAD_USER_TYPES

    ticks = len(scene.timestamps_ns)
    rows = {}
    for tick in range(ticks):
        boxes = row_boxes(scene.annotations.at(tick))
        for row, track_id in enumerate(boxes.track_ids):
            if boxes.label[row] < 0:
                continue
            rows.setdefault(track_id, []).append(
                (
                    tick,
                    float(boxes.xy[row, 0]),
                    float(boxes.xy[row, 1]),
                    float(boxes.heading[row]),
                    float(boxes.length[row]),
                    float(boxes.width[row]),
                    int(boxes.label[row]),
                )
            )
    kept = {
        track_id: observed
        for track_id, observed in rows.items()
        if any(label in ROAD_USER_TYPES for *_, label in observed)
    }
    count = len(kept)
    xy, yaw = np.zeros((ticks, count, 2)), np.zeros((ticks, count))
    length, width = np.zeros((ticks, count)), np.zeros((ticks, count))
    valid = np.zeros((ticks, count), dtype=bool)
    kinds = []
    for column, observed in enumerate(kept.values()):
        table = np.array([row[:6] for row in observed], dtype=np.float64)
        at = table[:, 0].astype(np.int64)
        xy[at, column] = table[:, 1:3]
        yaw[at, column] = table[:, 3]
        length[at, column] = np.maximum(table[:, 4], min_side_m)
        width[at, column] = np.maximum(table[:, 5], min_side_m)
        valid[at, column] = True
        types = [ROAD_USER_TYPES[label] for *_, label in observed if label in ROAD_USER_TYPES]
        kinds.append(max(sorted(set(types), key=lambda kind: kind.name), key=types.count))
    centres, yaws = torch.from_numpy(xy).to(device), torch.from_numpy(yaw).to(device)
    ok = torch.from_numpy(valid).to(device)
    corners = _corners(
        centres, yaws, 0.0, torch.from_numpy(length).to(device), torch.from_numpy(width).to(device)
    )
    return RoadUsers(
        track_ids=tuple(kept),
        types=torch.tensor([int(kind) for kind in kinds], dtype=torch.long, device=device),
        xy=centres,
        yaw=yaws,
        corners=torch.where(ok[..., None, None], corners, 0.0),
        valid=ok,
    )


def _same(a, b):
    assert a.track_ids == b.track_ids
    for name in ("types", "xy", "yaw", "corners", "valid"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x, y), name


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("unavailable", [(), (0, 5, 6, 39), tuple(range(40))])
def test_road_users_match_the_per_tick_reader(seed, unavailable):
    scene = ragged_scene(seed, unavailable=unavailable)
    _same(
        scene_road_users(scene, min_side_m=0.3, device=CPU),
        _reference_scene_road_users(scene, min_side_m=0.3, device=CPU),
    )


def test_road_users_of_a_scene_without_boxes_match():
    scene = ragged_scene(0, ticks=3, tracks=0)
    road = scene_road_users(scene, min_side_m=0.3, device=CPU)
    assert road.track_ids == () and road.valid.shape == (3, 0)
    _same(road, _reference_scene_road_users(scene, min_side_m=0.3, device=CPU))


@pytest.mark.parametrize("flaw", ["duplicate", "anonymous", "no_heading", "masked_size"])
def test_road_users_refuse_what_the_per_tick_reader_refuses(flaw):
    scene = ragged_scene(1, flaw=flaw)
    with pytest.raises(ValueError) as expected:
        _reference_scene_road_users(scene, min_side_m=0.3, device=CPU)
    with pytest.raises(ValueError) as got:
        scene_road_users(scene, min_side_m=0.3, device=CPU)
    assert str(got.value) == str(expected.value)


@pytest.mark.parametrize("same_row", [True, False])
def test_road_users_keep_ids_that_differ_only_in_a_trailing_nul(same_row):
    """`"car"` and `"car\\x00"` are two tracks, on one row or on different rows, as the per-tick reader keeps them."""
    frames = []
    for tick in range(TICKS):
        objects = frame(tick)
        later = "car" if tick < TICKS // 2 else "car\x00"
        track_ids = ("car", "car\x00") if same_row else (later, "moto")
        frames.append(replace(objects, boxes=replace(objects.boxes, track_ids=track_ids)))
    raw = replace(scene(), annotations=ObjectSequence.from_frames(frames))
    road = scene_road_users(raw, min_side_m=0.3, device=CPU)
    _same(road, _reference_scene_road_users(raw, min_side_m=0.3, device=CPU))
    assert {"car", "car\x00"} <= set(road.track_ids)
