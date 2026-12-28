"""Shared approximations preserve source evidence and existing box behavior; the one reader of a row's placeable boxes."""

import numpy as np
import pytest
from t4scene.data.objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    PolygonObjects,
)
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.data.annotations import annotations_to_boxes, to_t4_boxes
from e2e_devkit.data.scene_boxes import row_boxes, sequence_row_boxes
from tests.fixtures.objects import polygon


def test_enclosing_polygons_uses_each_footprint_and_heading_without_changing_it():
    source = polygon()
    rotated = source.vertices.copy()
    source = PolygonObjects(
        positions=np.array([[99.0, 199.0, 3.0], [4.0, 12.0, 2.0]]),
        vertices=np.vstack((rotated, [[0.0, 5.0], [6.0, 5.0], [1.0, 7.0]])),
        offsets=np.array([0, 4, 7]),
        footprint_available=np.ones(2, bool),
        headings=np.ma.array([0.7, 1.3], mask=[False, True]),
        heights=np.ma.array([2.0, 0.0], mask=[False, True]),
        labels=np.array([10, 9]),
        source_label=np.array([0, 624]),
        track_ids=("hazard", "triangle"),
    )
    original = source.positions.copy()
    boxes = annotations_to_boxes(Objects(polygons=source), polygon_policy="enclose")
    np.testing.assert_allclose(boxes.positions, [[100, 200, 3], [3, 6, 2]])
    np.testing.assert_allclose(boxes.dimensions[:, :2], [[2, 4], [2, 6]])
    np.testing.assert_array_equal(boxes.dimensions[:, 2].mask, [False, True])
    np.testing.assert_allclose(boxes.headings, [0.7, 0.0])
    assert boxes.track_ids == source.track_ids
    np.testing.assert_array_equal(boxes.labels, source.labels)
    np.testing.assert_array_equal(boxes.source_label, source.source_label)
    np.testing.assert_array_equal(source.positions, original)
    np.testing.assert_array_equal(source.vertices[:4], rotated)


def test_enclose_leaves_out_a_polygon_without_its_footprint():
    unknown = Objects(polygons=PolygonObjects(positions=np.zeros((1, 3))))
    assert not len(annotations_to_boxes(unknown, polygon_policy="enclose"))
    mixed = PolygonObjects(
        positions=np.array([[0.0, 0.0, 0.0], [9.0, 9.0, 0.0], [5.0, 5.0, 0.0]]),
        vertices=np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]),
        offsets=np.array([0, 4, 4, 4]),
        footprint_available=np.array([True, False, False]),
        labels=np.array([10, 9, 8]),
        track_ids=("kept", "unknown", "also unknown"),
    )
    boxes = annotations_to_boxes(Objects(polygons=mixed), polygon_policy="enclose")
    assert boxes.track_ids == ("kept",)
    np.testing.assert_allclose(boxes.positions[:, :2], [[1.0, 0.5]])
    np.testing.assert_array_equal(boxes.labels, [10])


def test_mixed_geometry_drops_polygons_and_keeps_original_labels():
    boxes = BoxObjects(
        positions=np.array([[1.0, 2.0, 0.0]]),
        dimensions=np.array([[2.0, 4.0, 1.0]]),
        labels=np.array([8]),
        track_ids=("trailer",),
    )
    cylinders = CylinderObjects(
        positions=np.array([[3.0, 4.0, 0.0]]),
        dimensions=np.array([[2.0, 2.0, 1.0]]),
        labels=np.array([7]),
        track_ids=("person",),
    )
    result = annotations_to_boxes(
        Objects(boxes=boxes, cylinders=cylinders, polygons=polygon()), polygon_policy="filter"
    )
    assert len(result) == 2
    assert result.track_ids == ("trailer", "person")
    assert result.labels.tolist() == [8, 7]
    np.testing.assert_array_equal(result.dimensions[:2], [[2.0, 4.0, 1.0], [2.0, 2.0, 1.0]])


@pytest.mark.parametrize(
    "heading, first_box, output_heading",
    [
        (0.7, [2.0, 0.5, 1.8], 0.7),
        (None, [2.0, 2.0, 1.8], 0.0),
        (np.ma.masked, [2.0, 2.0, 1.8], 0.0),
        (np.nan, [2.0, 2.0, 1.8], 0.0),
    ],
)
def test_cylinder_boxes_use_reported_dimensions_when_oriented(heading, first_box, output_heading):
    dimensions = np.ma.array(
        [[2.0, 0.5, 1.8], [3.0, 0.0, 1.8], [0.0, 5.0, 1.8], [0.0, 0.0, 1.8]],
        mask=[[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]],
    )
    headings = None
    if heading is not None:
        headings = np.ma.array(np.full(4, 0.7))
        headings[0] = heading
    annotations = Objects(
        cylinders=CylinderObjects(
            positions=np.zeros((4, 3)), dimensions=dimensions, headings=headings
        )
    )
    boxes = annotations_to_boxes(annotations)
    assert boxes.headings[0] == output_heading
    np.testing.assert_array_equal(
        boxes.dimensions[:3], [first_box, [3.0, 3.0, 1.8], [5.0, 5.0, 1.8]]
    )
    np.testing.assert_array_equal(annotations.cylinders.dimensions[0], [2.0, 0.5, 1.8])
    assert np.ma.getmaskarray(boxes.dimensions[3, :2]).all()
    assert boxes.dimensions[3, 2] == 1.8
    assert np.ma.getmaskarray(annotations.cylinders.dimensions)[1, 1]


@pytest.mark.parametrize("other_axis", [0.0, -0.25])
def test_cylinder_footprints_use_only_positive_diameters(other_axis):
    """An unmeasured axis can be supplied by the other positive diameter."""
    sizes = [[0.6, other_axis, 1.8], [other_axis, 0.6, 1.8], [other_axis, 0.0, 1.8]]
    group = CylinderObjects(
        positions=np.zeros((3, 3)), dimensions=np.array(sizes), headings=np.zeros(3)
    )
    boxes = annotations_to_boxes(Objects(cylinders=group))
    np.testing.assert_allclose(boxes.dimensions[:2, :2], [[0.6, 0.6], [0.6, 0.6]])
    assert np.ma.getmaskarray(boxes.dimensions)[2].tolist() == [True, True, False]
    np.testing.assert_array_equal(group.dimensions, sizes)


def test_existing_boxes_unchanged():
    labels = np.array([2, 3, 4, 6, 7])
    source = Objects(
        boxes=BoxObjects(positions=np.zeros((5, 3)), dimensions=np.ones((5, 3)), labels=labels)
    )
    np.testing.assert_equal(
        to_t4_boxes(annotations_to_boxes(source, polygon_policy="filter")), to_t4_boxes(source)
    )


def test_empty_annotations():
    assert len(annotations_to_boxes(Objects())) == 0


def test_filter_drops_polygons_without_requiring_geometry():
    source = Objects(polygons=PolygonObjects(positions=np.zeros((1, 3))))
    assert len(annotations_to_boxes(source, polygon_policy="filter")) == 0


@pytest.mark.parametrize("policy", [None, "include", [], 0])
def test_invalid_polygon_policy_fails(policy):
    with pytest.raises(ValueError, match="polygon_policy"):
        annotations_to_boxes(Objects(), polygon_policy=policy)


def test_default_polygon_policy_preserves_existing_error():
    source = Objects(polygons=polygon())
    with pytest.raises(ValueError, match="box-only consumers"):
        annotations_to_boxes(source)


def test_filter_keeps_box_cylinder_labels_and_ids_aligned():
    source = Objects(
        boxes=BoxObjects(positions=np.zeros((1, 3)), labels=np.array([2]), track_ids=("box",)),
        cylinders=CylinderObjects(
            positions=np.zeros((1, 3)),
            labels=np.array([7]),
            track_ids=("cylinder",),
            dimensions=np.array([[2.0, 2.0, 1.0]]),
        ),
        polygons=polygon(),
    )
    result = annotations_to_boxes(source, polygon_policy="filter")
    assert result.labels.tolist() == [2, 7]
    assert result.track_ids == ("box", "cylinder")
    assert len(result.positions) == len(result.labels) == 2


def test_a_row_without_annotations_has_no_boxes():
    assert len(row_boxes(None)) == 0
    assert len(row_boxes(Objects())) == 0


def _row(headings=(0.5, 0.0), track_ids=("a", "b"), lost_shape=False):
    """One row of two boxes, a cylinder and a polygon; with `lost_shape`, a polygon without its footprint before that one."""
    boxes = BoxObjects(
        positions=np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]),
        headings=np.array(headings),
        dimensions=np.array([[1.8, 4.5, 1.5], [2.0, 5.0, 2.0]]),
        labels=np.array([PerceptionLabelV1.CAR, PerceptionLabelV1.TRUCK]),
        track_ids=track_ids,
        velocities=np.array([[1.0, 0.0], [9.0, 9.0]]),
    )
    cylinders = CylinderObjects(
        positions=np.array([[0.0, 9.0, 0.0]]),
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
    if lost_shape:
        polygons = PolygonObjects(
            positions=np.array([[7.0, 7.0, 0.0], [5.0, 5.0, 0.0]]),
            labels=np.array([PerceptionLabelV1.CAR, PerceptionLabelV1.CAR]),
            track_ids=("lost", "shape"),
            vertices=polygons.vertices,
            offsets=np.array([0, 0, 3]),
            footprint_available=np.array([False, True]),
        )
    return Objects(boxes=boxes, cylinders=cylinders, polygons=polygons)


def test_a_row_reads_a_polygon_as_its_enclosing_box_when_asked():
    """With `"enclose"`, a row's polygon follows its boxes and cylinders as its enclosing box (here at yaw 0, it has none)."""
    found = row_boxes(_row(), "enclose")
    assert found.track_ids == ("a", "b", "ped", "shape")
    np.testing.assert_allclose(found.xy[3], [5.0, 5.0])
    np.testing.assert_allclose([found.width[3], found.length[3], found.heading[3]], [2.0, 2.0, 0.0])


def test_a_row_gives_its_boxes_and_cylinders_and_leaves_polygons_out():
    found = row_boxes(_row())
    assert found.track_ids == ("a", "b", "ped")
    np.testing.assert_array_equal(found.xy, [[1.0, 2.0], [3.0, 4.0], [0.0, 9.0]])
    np.testing.assert_array_equal(found.width, [1.8, 2.0, 0.6])
    np.testing.assert_array_equal(found.length, [4.5, 5.0, 0.6])
    np.testing.assert_array_equal(found.velocity[0], [1.0, 0.0])
    assert found.label.tolist() == [
        int(PerceptionLabelV1.CAR),
        int(PerceptionLabelV1.TRUCK),
        int(PerceptionLabelV1.PEDESTRIAN),
    ]


@pytest.mark.parametrize(
    "row, refusal",
    [
        (lambda: _row(headings=(0.5, np.nan)), "object headings"),
        (lambda: _row(track_ids=("a", None)), "track id on every box"),
        (lambda: _row(track_ids=("a", "")), "track id on every box"),
        (lambda: _row(track_ids=("a", "a")), "names two boxes"),
    ],
)
def test_a_row_with_an_unknown_box_or_track_id_is_refused(row, refusal):
    """A box of unknown place, one without its track id, or a track id naming two boxes of one
    row is a data error: the reader refuses the row instead of dropping the box."""
    with pytest.raises(ValueError, match=refusal):
        row_boxes(row())


def _per_row(sequence, start, stop, polygon_policy="filter"):
    """The boxes of rows `[start, stop)` read one row at a time, and the row of each."""
    found = [row_boxes(sequence.at(r), polygon_policy) for r in range(start, stop)]
    rows = [r for r, one in zip(range(start, stop), found, strict=True) for _ in range(len(one))]
    return found, rows


@pytest.mark.parametrize("polygon_policy", ["filter", "enclose"])
def test_a_window_of_rows_reads_as_each_row_does(polygon_policy):
    """`sequence_row_boxes` gives the boxes `row_boxes` gives row by row, in order, with the row of each, under either polygon policy; a row without annotations holds none, a polygon without its footprint holds none, a track id may recur across rows, and the refusals are the same."""
    from t4scene.data.objects import ObjectSequence

    frames = [
        _row(),
        None,
        _row(track_ids=("b", "a"), lost_shape=True),
        Objects(),
        _row(lost_shape=True),
        None,
    ]
    sequence = ObjectSequence.from_frames(frames)
    for start, stop in ((0, 6), (1, 5), (2, 3), (3, 4), (5, 6), (4, 4)):
        found, rows = sequence_row_boxes(sequence, start, stop, polygon_policy)
        expected, expected_rows = _per_row(sequence, start, stop, polygon_policy)
        assert found.track_ids == tuple(i for one in expected for i in one.track_ids)
        assert rows.tolist() == expected_rows
        for name in ("xy", "heading", "width", "length", "velocity", "label", "z", "height"):
            got = getattr(found, name)
            want = np.concatenate([getattr(one, name) for one in expected] or [got[:0]])
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
    assert len(sequence_row_boxes(None, 0, 3)[0]) == 0


@pytest.mark.parametrize(
    "row, refusal",
    [
        (lambda: _row(headings=(0.5, np.nan)), "object headings"),
        (lambda: _row(track_ids=("a", None)), "track id on every box"),
        (lambda: _row(track_ids=("a", "")), "track id on every box"),
        (lambda: _row(track_ids=("a", "a")), "names two boxes"),
    ],
)
def test_a_window_refuses_what_a_row_refuses(row, refusal):
    from t4scene.data.objects import ObjectSequence

    sequence = ObjectSequence.from_frames([_row(), row(), _row()], validate=False)
    with pytest.raises(ValueError, match=refusal):
        sequence_row_boxes(sequence, 0, 3)
    assert len(sequence_row_boxes(sequence, 2, 3)[0]) == 3


@pytest.mark.parametrize("track_ids", [("a", None), ("a", ""), ("a", "a")])
def test_a_reader_that_does_not_follow_track_ids_keeps_every_placeable_box(track_ids):
    """With `track_ids="unused"` a box without its track id, or two boxes of a row with one id, are kept with the geometry the required reading gives, a missing id read as empty; a box of unknown place is still refused."""
    from t4scene.data.objects import ObjectSequence

    sequence = ObjectSequence.from_frames([_row(), _row(track_ids=track_ids)], validate=False)
    found, rows = sequence_row_boxes(sequence, 0, 2, track_ids="unused")
    expected, expected_rows = sequence_row_boxes(ObjectSequence.from_frames([_row(), _row()]), 0, 2)
    assert rows.tolist() == expected_rows.tolist()
    assert found.track_ids[3:5] == tuple("" if i is None else i for i in track_ids)
    for name in ("xy", "heading", "width", "length", "velocity", "label"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))
    unknown = ObjectSequence.from_frames([_row(headings=(0.5, np.nan))], validate=False)
    with pytest.raises(ValueError, match="object headings"):
        sequence_row_boxes(unknown, 0, 1, track_ids="unused")


def test_an_unknown_category_is_minus_one_and_stays():
    boxes = BoxObjects(
        positions=np.array([[1.0, 2.0, 0.0]]),
        headings=np.array([0.0]),
        dimensions=np.array([[1.8, 4.5, 1.5]]),
        labels=np.ma.array([0], mask=[True]),
        track_ids=("x",),
    )
    assert row_boxes(Objects(boxes=boxes)).label.tolist() == [-1]


def test_a_window_of_rows_converts_as_each_row_does():
    """`window_boxes` gives each row's boxes and cylinders, in the row's own order, as
    converting the rows one by one does; polygons are left out, and an empty row holds none."""
    from t4scene.data.objects import ObjectSequence

    from e2e_devkit.data.annotations import window_boxes

    def frame(row, boxes, cylinders, polygons=False):
        return Objects(
            boxes=BoxObjects(
                positions=np.arange(3.0 * boxes).reshape(boxes, 3) + 10 * row,
                dimensions=np.full((boxes, 3), 2.0),
                headings=np.full(boxes, 0.1 * row),
                track_ids=tuple(f"b{row}.{i}" for i in range(boxes)),
            )
            if boxes
            else None,
            cylinders=CylinderObjects(
                positions=np.full((cylinders, 3), -row - 1.0),
                dimensions=np.full((cylinders, 3), 0.6),
                headings=np.full(cylinders, 0.3),
                track_ids=tuple(f"c{row}.{i}" for i in range(cylinders)),
            )
            if cylinders
            else None,
            polygons=polygon() if polygons else None,
        )

    frames = [frame(0, 2, 1), frame(1, 0, 2, True), frame(2, 0, 0), frame(3, 3, 0), frame(4, 1, 1)]
    sequence = ObjectSequence.from_frames(frames)
    for start, stop in ((0, 5), (1, 4), (2, 3)):
        boxes, rows = window_boxes(sequence, start, stop)
        expected = [
            annotations_to_boxes(sequence.at(r), polygon_policy="filter")
            for r in range(start, stop)
        ]
        assert boxes.track_ids == tuple(t for one in expected for t in one.track_ids)
        assert rows.tolist() == [
            r for r, one in zip(range(start, stop), expected, strict=True) for _ in range(len(one))
        ]
        np.testing.assert_array_equal(
            boxes.positions,
            np.concatenate([one.positions for one in expected] or [np.empty((0, 3))]),
        )
        np.testing.assert_array_equal(
            boxes.dimensions,
            np.concatenate([one.dimensions for one in expected] or [np.empty((0, 3))]),
        )
        np.testing.assert_array_equal(
            boxes.headings, np.concatenate([one.headings for one in expected] or [np.empty(0)])
        )


def test_a_window_counts_its_boxes_and_refuses_a_missing_row():
    """`window_box_count` gives the number `window_boxes` converts, from the offsets alone, and
    both refuse a window with a row that has no annotations (it would read as an empty row)."""
    from t4scene.data.objects import ObjectSequence

    from e2e_devkit.data.annotations import window_box_count, window_boxes

    def frame(boxes, cylinders):
        return Objects(
            boxes=BoxObjects(positions=np.zeros((boxes, 3)), dimensions=np.ones((boxes, 3)))
            if boxes
            else None,
            cylinders=CylinderObjects(
                positions=np.zeros((cylinders, 3)), dimensions=np.ones((cylinders, 3))
            )
            if cylinders
            else None,
            polygons=polygon(),
        )

    sequence = ObjectSequence.from_frames(
        [frame(2, 1), None, frame(0, 3), frame(0, 0), frame(1, 0)]
    )
    for start, stop in ((2, 5), (3, 4), (4, 5), (2, 2)):
        assert window_box_count(sequence, start, stop) == len(
            window_boxes(sequence, start, stop)[0]
        )
    assert window_box_count(sequence, 2, 5) == 4
    for helper in (window_box_count, window_boxes):
        with pytest.raises(ValueError, match="without annotations"):
            helper(sequence, 0, 3)


def test_a_nonfinite_value_is_unknown_in_a_tensor_as_in_an_array():
    """`row_values` flags a row with a NaN or an infinity whether the column is an array or a
    tensor, so a box of unknown place is refused either way."""
    import torch

    from e2e_devkit.data.scene_boxes import known_box_geometry, row_values

    for column in (np.array([[1.0, 2.0], [np.nan, 0.0], [np.inf, 1.0]]),):
        for value in (column, torch.as_tensor(column)):
            assert row_values(value)[1].tolist() == [False, True, True]
    boxes = BoxObjects(
        positions=torch.zeros(1, 3),
        headings=torch.tensor([float("nan")]),
        dimensions=torch.ones(1, 3),
    )
    with pytest.raises(ValueError, match="object headings"):
        known_box_geometry(boxes)


def test_a_window_raises_the_first_refusing_row_s_error():
    """A missing track id on one row and an unknown heading on a later one: the earlier row's error, as reading row by row raises it; a window starting after it raises the later one."""
    from t4scene.data.objects import ObjectSequence

    frames = [_row(), _row(track_ids=("a", None)), _row(), _row(headings=(0.5, np.nan)), _row()]
    sequence = ObjectSequence.from_frames(frames, validate=False)
    with pytest.raises(ValueError, match="track id on every box"):
        sequence_row_boxes(sequence, 0, 5)
    with pytest.raises(ValueError, match="object headings"):
        sequence_row_boxes(sequence, 2, 5)


def test_a_placed_box_replaces_its_track_on_its_row_only():
    """Track a placed on row 0 and track b on row 1 of rows that both hold a and b: the other car of each row keeps its recorded box."""
    from t4scene.data.objects import ObjectSequence

    from e2e_devkit.data.annotations import with_track_boxes

    placed = BoxObjects(
        positions=np.array([[50.0, 50.0, 0.0], [60.0, 60.0, 0.0]]),
        headings=np.zeros(2),
        dimensions=np.ones((2, 3)),
        labels=np.array([PerceptionLabelV1.CAR, PerceptionLabelV1.CAR]),
        track_ids=("a", "b"),
    )
    sequence = with_track_boxes(ObjectSequence.from_frames([_row(), _row()]), placed, [0, 1])
    rows = [row_boxes(sequence.at(row)) for row in (0, 1)]
    assert [sorted(boxes.track_ids) for boxes in rows] == [["a", "b", "ped"]] * 2
    where = [dict(zip(b.track_ids, b.xy.tolist(), strict=True)) for b in rows]
    assert [{car: row[car] for car in "ab"} for row in where] == [
        {"a": [50.0, 50.0], "b": [3.0, 4.0]},
        {"a": [1.0, 2.0], "b": [60.0, 60.0]},
    ]
