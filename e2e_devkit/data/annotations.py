"""Convert Scene annotations for consumers with box-shaped geometry.

``annotations_to_boxes`` turns boxes and cylinders into boxes, ``window_boxes`` does so for a
window, ``with_track_boxes`` replaces some tracks' objects in a sequence by boxes, and
``to_t4_boxes`` gives T4 box rows (used by the camera view, the catalog gates and the NAVSIM
scorer).
"""

from collections.abc import Iterator
from dataclasses import fields, replace
from typing import Literal

import numpy as np
import numpy.typing as npt
from t4scene import Array
from t4scene.data.objects import BoxObjects, ObjectAttributes, Objects, ObjectSequence


def cylinder_box_extents(dimensions: Array) -> np.ma.MaskedArray:
    """Use reported width and length, with a circular estimate for one missing axis."""
    sizes = np.ma.asarray(dimensions)[:, :2]
    sizes = np.ma.masked_where(~np.isfinite(sizes) | (sizes <= 0), sizes)
    return np.ma.where(np.ma.getmaskarray(sizes), sizes[:, ::-1], sizes)


def cylinder_box_headings(headings: Array | None, count: int) -> np.ma.MaskedArray:
    """Report finite cylinder headings, masking every unavailable yaw."""
    return np.ma.masked_all(count) if headings is None else np.ma.masked_invalid(headings)


def annotations_to_boxes(
    annotations: Objects,
    *,
    polygon_policy: Literal["error", "filter", "enclose"] = "error",
) -> BoxObjects:
    """Return detached box/cylinder rows with an explicit polygon policy.

    ``error`` (default) preserves strict box-only behavior. ``filter`` drops
    polygons. ``enclose`` bounds each available footprint at its reported yaw,
    or in the Scene axes when yaw is missing, and leaves out a polygon without
    its footprint: there is no box to place. Polygon vertices already locate the
    footprint in those axes. A cylinder provides only diameters, so a missing
    heading uses the longer diameter on both axes. The enclosing box keeps the
    source track, labels and motion.
    """
    if polygon_policy not in ("error", "filter", "enclose"):
        raise ValueError("polygon_policy must be error, filter or enclose")
    if polygon_policy == "error" and annotations.polygons is not None and len(annotations.polygons):
        raise ValueError("box-only consumers do not support polygon annotations")
    groups = []
    for name, group in annotations.iter_groups():
        attrs = {field.name: getattr(group, field.name) for field in fields(ObjectAttributes)}
        if name == "boxes":
            box = group
        elif name == "cylinders":
            headings = cylinder_box_headings(group.headings, len(group))
            dims = np.ma.masked_all((len(group), 3))
            if group.dimensions is not None:
                dimensions = np.ma.asarray(group.dimensions)
                extents = cylinder_box_extents(dimensions)
                unoriented = np.ma.getmaskarray(headings)
                # A square with the longer extent encloses a cylinder of unknown yaw.
                extents[unoriented] = extents[unoriented].max(axis=1, keepdims=True)
                dims[:, :2] = extents
                dims[:, 2] = dimensions[:, 2]
            attrs["headings"] = headings.filled(0.0)
            box = BoxObjects(**attrs, dimensions=dims)
        elif polygon_policy == "enclose" and len(group):
            import torch

            from e2e_devkit.geometry.arrays import float64
            from e2e_devkit.geometry.boxes import enclosing_boxes_at_yaw

            group.validate()
            if group.footprint_available is None:
                continue
            group = group.take(np.flatnonzero(np.asarray(group.footprint_available, dtype=bool)))
            if not len(group):
                continue
            attrs = {field.name: getattr(group, field.name) for field in fields(ObjectAttributes)}
            polygon_yaws = (
                np.zeros(len(group))
                if group.headings is None
                else np.ma.asarray(group.headings, dtype=np.float64).filled(0.0)
            )
            if not np.isfinite(polygon_yaws).all():
                raise ValueError("box approximation requires finite polygon headings")
            centres, sides = enclosing_boxes_at_yaw(
                float64(group.vertices),
                torch.tensor(group.offsets, dtype=torch.long),
                float64(polygon_yaws),
            )
            positions = np.ma.array(group.positions, dtype=np.float64, copy=True)
            positions[:, :2] = centres.numpy()
            dims = np.ma.masked_all((len(group), 3))
            dims[:, :2] = sides.numpy()[:, ::-1]  # Scene stores width, length.
            if group.heights is not None:
                dims[:, 2] = group.heights
            attrs.update(positions=positions, headings=polygon_yaws, orientations=None)
            box = BoxObjects(**attrs, dimensions=dims)
        else:
            continue
        groups.append(box)
    result = BoxObjects.concatenate(groups)
    if not len(result) and result.labels is None:
        result.labels = np.empty(0, dtype=np.int64)
    return result


def window_boxes(
    sequence: ObjectSequence,
    start: int,
    stop: int,
    polygon_policy: Literal["filter", "enclose"] = "filter",
) -> tuple[BoxObjects, np.ndarray]:
    """The boxes of rows `[start, stop)` of `sequence` and the row of each `(K,)`.

    The rows are converted in one call.

    The result is what `annotations_to_boxes(..., polygon_policy=polygon_policy)` gives row by row.
    The boxes are in row order, each row's boxes before its cylinders and, with `"enclose"`, its
    polygons' enclosing boxes after them (a polygon without its footprint left out), as
    `sequence.at(row)` holds them; with `"filter"` polygons are left out. A row that is not
    available is refused: its empty slice would read as a row without objects.
    """
    _require_available(sequence, start, stop)
    taken, rows = {}, []
    for name, offsets in _box_offsets(sequence, polygons=polygon_policy == "enclose"):
        group = getattr(sequence.values, name).take(slice(int(offsets[start]), int(offsets[stop])))
        taken[name] = group
        row = np.repeat(np.arange(start, stop), np.diff(offsets[start : stop + 1]))
        if name == "polygons":
            # `annotations_to_boxes` leaves out a polygon without its footprint.
            known = group.footprint_available
            row = row[np.zeros(len(row), bool) if known is None else np.asarray(known, bool)]
        rows.append(row)
    boxes = annotations_to_boxes(Objects(**taken), polygon_policy=polygon_policy)
    row = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    if (np.diff(row) >= 0).all():
        # Already in row order (boxes alone, or rows that hold only one group): skip the sort,
        # whose take copies every field, track IDs one by one.
        return boxes, row
    order = np.argsort(row, kind="stable")
    return boxes.take(order), row[order]


def window_box_count(sequence: ObjectSequence, start: int, stop: int) -> int:
    """How many boxes and cylinders rows `[start, stop)` of `sequence` hold, from the offsets alone.

    It is the count `window_boxes` would convert with polygons left out.
    """
    _require_available(sequence, start, stop)
    return sum(int(offsets[stop] - offsets[start]) for _, offsets in _box_offsets(sequence))


def with_track_boxes(sequence: ObjectSequence, boxes: BoxObjects, rows) -> ObjectSequence:
    """`sequence` with the object of track `boxes.track_ids[i]` on row `rows[i]` `(K,)`, whether a box, cylinder or polygon, replaced by box `i` of `boxes` (placed there when the row lacks it); every such row must have annotations, and the other objects of each row stay."""
    rows = np.asarray(rows, dtype=np.int64)
    total = len(sequence.available)
    if len(rows) != len(boxes) or not np.asarray(sequence.available, dtype=bool)[rows].all():
        raise ValueError("every placed box needs one row with annotations")
    boxes.validate()
    if boxes.track_ids is None or None in boxes.track_ids:
        raise ValueError("every placed box needs its track id")
    placed = set(zip(rows.tolist(), boxes.track_ids, strict=True))

    def row_offsets(frame_of):
        return np.concatenate(([0], np.cumsum(np.bincount(frame_of, minlength=total))))

    def kept(group, offsets):
        frame_of = np.repeat(np.arange(total), np.diff(np.asarray(offsets, dtype=np.int64)))
        if group.track_ids is None:
            return group, frame_of
        pairs = zip(frame_of.tolist(), group.track_ids, strict=True)
        keep = np.fromiter((pair not in placed for pair in pairs), bool, len(frame_of))
        return group.take(np.flatnonzero(keep)), frame_of[keep]

    values, offsets = sequence.values, {}
    for name, offsets_name in (("cylinders", "cylinder_offsets"), ("polygons", "polygon_offsets")):
        group = getattr(values, name)
        if group is not None:
            group, frame_of = kept(group, getattr(sequence, offsets_name))
            values, offsets[offsets_name] = replace(values, **{name: group}), row_offsets(frame_of)
    if values.boxes is None:
        old, old_rows = boxes.take(np.zeros(0, dtype=np.int64)), np.zeros(0, dtype=np.int64)
    else:
        old, old_rows = kept(values.boxes, sequence.box_offsets)
    frame_of = np.concatenate((old_rows, rows))
    order = np.argsort(frame_of, kind="stable")
    return replace(
        sequence,
        values=replace(values, boxes=BoxObjects.concatenate([old, boxes]).take(order)),
        box_offsets=row_offsets(frame_of),
        cylinder_offsets=offsets.get("cylinder_offsets", sequence.cylinder_offsets),
        polygon_offsets=offsets.get("polygon_offsets", sequence.polygon_offsets),
    )


def _box_offsets(
    sequence: ObjectSequence, polygons: bool = False
) -> Iterator[tuple[str, np.ndarray]]:
    """`(group name, row offsets)` of the box and cylinder groups the sequence holds.

    With `polygons` its polygon group is included.
    """
    groups = [("boxes", "box_offsets"), ("cylinders", "cylinder_offsets")]
    if polygons:
        groups.append(("polygons", "polygon_offsets"))
    for name, offsets_name in groups:
        if getattr(sequence.values, name) is not None:
            yield name, np.asarray(getattr(sequence, offsets_name), dtype=np.int64)


def _require_available(sequence: ObjectSequence, start: int, stop: int) -> None:
    """Refuse rows `[start, stop)` of `sequence` unless every one has annotations.

    The offsets of a row without annotations are an empty slice, which would read as a row without
    objects.
    """
    if not np.asarray(sequence.available[start:stop], dtype=bool).all():
        raise ValueError(f"rows {start} to {stop - 1} include a row without annotations")


def to_t4_boxes(
    annotations: Objects | BoxObjects,
    ego_pose: np.ndarray | None = None,
    *,
    dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Box rows ``(x, y, z, w, l, h, yaw, vx, vy)``, one per box; missing values remain NaN,
    never zero. Polygon annotations are unsupported (``annotations_to_boxes`` filters them).
    Labels are not converted: a consumer maps the public categories itself (evaluation uses
    ``evaluation.object_kinds``).

    The rows are in the Scene's axes, or in the body axes of the ego at ``ego_pose`` (its
    ``[4, 4]`` pose in those axes): positions and velocities are rotated into it, and the
    yaw is the object's heading seen from it, from its orientation when the Scene has one
    (a tilted ego sees the heading differently from the angle in the plane of the Scene).
    """
    if isinstance(annotations, Objects):
        annotations = annotations_to_boxes(annotations)
    n = len(annotations.positions)
    out = np.full((n, 9), np.nan, dtype=np.float64)
    out[:, :3] = np.ma.asarray(annotations.positions, dtype=np.float64).filled(np.nan)
    for value, cols in (
        (annotations.dimensions, slice(3, 6)),
        (annotations.headings, 6),
        (annotations.velocities, slice(7, 9)),
    ):
        if value is not None:
            out[:, cols] = np.ma.asarray(value, dtype=np.float64).filled(np.nan)
    if ego_pose is not None and n:
        from scipy.spatial.transform import Rotation

        body = np.asarray(ego_pose, dtype=np.float64)
        turn = body[:3, :3]
        yaw = np.arctan2(body[1, 0], body[0, 0])
        heading = out[:, 6] - yaw
        orientations = getattr(annotations, "orientations", None)
        if orientations is not None:
            quaternions = np.ma.asarray(orientations, dtype=np.float64).filled(np.nan)
            known = np.isfinite(quaternions).all(axis=1)
            forward = Rotation.from_quat(quaternions[known]).apply([1.0, 0.0, 0.0]) @ turn
            heading[known] = np.arctan2(forward[:, 1], forward[:, 0])
        out[:, :3] = (out[:, :3] - body[:3, 3]) @ turn
        out[:, 6] = np.arctan2(np.sin(heading), np.cos(heading))
        out[:, 7:9] = out[:, 7:9] @ turn[:2, :2]
    return out.astype(dtype)
