"""Exact, batched and differentiable box geometry: corners, overlap, signed clearance, and distances to points and borders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.segments import MIN_SEGMENT_M, parts_between, segment_projection
from e2e_devkit.geometry.transforms import to_local, to_world, unit

MIN_BOX_SIDE_M = 0.1
"""Box sides shorter than this are widened to it wherever boxes are judged, ego and road users alike."""

if TYPE_CHECKING:
    from t4scene.data.ego import EgoShape


def enclosing_boxes_at_yaw(
    vertices: torch.Tensor, offsets: torch.Tensor, yaws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return XY centres and (length, width) of the tight boxes at the given yaws for packed nonempty polygon rings."""
    offsets = offsets.long()
    origins = vertices[offsets[:-1]]
    headings = yaw_to_cos_sin(yaws)
    owner = torch.repeat_interleave(offsets.diff(), output_size=len(vertices))
    local = to_local(vertices, origins[owner], headings[owner])
    lower = torch.segment_reduce(local, "min", offsets=offsets)
    upper = torch.segment_reduce(local, "max", offsets=offsets)
    return to_world((lower + upper) / 2, origins, headings), upper - lower


def box_corners(
    poses: torch.Tensor,
    center_offsets: torch.Tensor,
    lengths: torch.Tensor,
    widths: torch.Tensor,
) -> torch.Tensor:
    """Return the corners `(..., 4, 2)` (front-left, rear-left, rear-right, front-right) of boxes posed `(..., 4)` as `[x, y, cos, sin]` whose centre is `center_offsets` `(...)` ahead of the pose."""
    heading = unit(poses[..., 2:4])
    normal = torch.stack((-heading[..., 1], heading[..., 0]), dim=-1)
    center = poses[..., :2] + heading * center_offsets[..., None]
    along = heading * (lengths / 2)[..., None]
    across = normal * (widths / 2)[..., None]
    return torch.stack(
        (
            center + along + across,
            center - along + across,
            center - along - across,
            center + along - across,
        ),
        dim=-2,
    )


def box_corners_3d(
    poses: torch.Tensor,
    z: torch.Tensor,
    lengths: torch.Tensor,
    widths: torch.Tensor,
    heights: torch.Tensor,
) -> torch.Tensor:
    """Return the eight corners `(..., 8, 3)` of boxes centred on poses `(..., 4)` `[x, y, cos, sin]` at height `z` `(...)`: the bottom face in the `box_corners` order, then the top face in the same order."""
    footprint = box_corners(poses, torch.zeros_like(lengths), lengths, widths)
    half = (heights / 2)[..., None, None].expand(*footprint.shape[:-1], 1)
    base = z[..., None, None].expand_as(half)
    return torch.cat(
        (
            torch.cat((footprint, base - half), dim=-1),
            torch.cat((footprint, base + half), dim=-1),
        ),
        dim=-2,
    )


def ego_shape_row(shape: EgoShape | None) -> tuple[float, float, float] | None:
    """Return the ego box of a Scene's `EgoShape` as the row `[base_link_to_front, length, width]` in metres.

    The row is None when one of them or `base_link_to_rear_axle` is unstated. Poses are at base_link,
    the rear axle projected on the ground, so a shape must state `base_link_to_rear_axle` as 0.

    :raises ValueError: when `base_link_to_rear_axle` is stated and not 0.
    """
    if shape is None:
        return None
    if shape.base_link_to_rear_axle not in (None, 0.0):
        raise ValueError(
            "ego poses are at the rear axle; base_link_to_rear_axle must be 0, "
            f"got {shape.base_link_to_rear_axle!r}"
        )
    row = (shape.base_link_to_front, shape.length, shape.width)
    if shape.base_link_to_rear_axle is None or any(
        value is None or not math.isfinite(value) for value in row
    ):
        return None
    return (float(row[0]), float(row[1]), float(row[2]))  # type: ignore[arg-type]


def ego_box_params(shape: EgoShape | None) -> tuple[float, float, float]:
    """Return the centre offset ahead of the pose, the length and the width of the ego box of `shape`.

    :raises ValueError: when the front, length or width is unknown.
    """
    row = ego_shape_row(shape)
    if row is None:
        raise ValueError(
            "the ego box needs base_link_to_front, length, width and base_link_to_rear_axle"
        )
    front, length, width = row
    return front - length / 2, length, width


def ego_shape_corners(poses: torch.Tensor, shape: EgoShape | None) -> torch.Tensor:
    """Return the corners `(..., 4, 2)` (front-left, rear-left, rear-right, front-right) of the ego box of
    `shape` (`ego_box_params`) at base_link `[x, y, yaw]` poses `(..., 3)`.

    The result has the poses' floating dtype (float64 for integer poses) and their device.

    :raises ValueError: when the shape's front, length or width is unknown.
    """
    if not poses.is_floating_point():  # an integer dtype would truncate the box's metres
        poses = poses.double()
    offset, length, width = (poses.new_tensor(value) for value in ego_box_params(shape))
    pose = torch.cat((poses[..., :2], yaw_to_cos_sin(poses[..., 2])), dim=-1)
    return box_corners(pose, offset, length, width)


def ego_box(ego_shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the centre offset, length and width `(...)` of the ego box for the `ego_shape` `(..., 3+)` `[base_link_to_front, length, width, ...]`: the box reaches `base_link_to_front` ahead of the pose."""
    front, length, width = ego_shape[..., 0], ego_shape[..., 1], ego_shape[..., 2]
    return front - length / 2, length, width


def ego_box_centres(
    ego_shape: torch.Tensor, poses: torch.Tensor, *, inverse: bool = False
) -> torch.Tensor:
    """Return the poses `(..., 4)` `[x, y, cos, sin]` of the centre of the ego box of `ego_shape` (`ego_box`) at base_link poses `poses` `(..., 4)`, or with `inverse` the base_link poses of the boxes centred at `poses`: each moved along its heading by the box's centre offset."""
    offset = ego_box(ego_shape)[0].to(poses)
    ahead = (-offset if inverse else offset)[..., None] * poses[..., 2:4]
    return torch.cat((poses[..., :2] + ahead, poses[..., 2:4]), dim=-1)


def ego_box_reach(ego_shape: torch.Tensor) -> torch.Tensor:
    """Return the distance `(...)` from the pose to the farthest corner of the ego box of each `ego_shape` `(..., 3+)`."""
    offset, length, width = ego_box(ego_shape)
    pose = ego_shape.new_zeros(*ego_shape.shape[:-1], 4)
    pose[..., 2] = 1.0
    corners = box_corners(pose, offset, length, width)
    return torch.linalg.vector_norm(corners, dim=-1).amax(-1)


def _separation(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return the largest gap `(...)` between boxes with corners `(..., 4, 2)` projected on their unit side directions.

    A box's sides are each other's normals. The gap is positive when an axis separates the boxes,
    else minus their smallest penetration depth.
    """
    axes = torch.stack(
        (
            first[..., 0, :] - first[..., 1, :],
            first[..., 1, :] - first[..., 2, :],
            second[..., 0, :] - second[..., 1, :],
            second[..., 1, :] - second[..., 2, :],
        ),
        dim=-2,
    )
    axes = axes / torch.linalg.vector_norm(axes, dim=-1, keepdim=True).clamp_min(1e-6)
    first_projection = torch.einsum("...ad,...pd->...ap", axes, first)
    second_projection = torch.einsum("...ad,...pd->...ap", axes, second)
    return torch.cat(
        (
            first_projection.amin(-1) - second_projection.amax(-1),
            second_projection.amin(-1) - first_projection.amax(-1),
        ),
        dim=-1,
    ).amax(-1)


def boxes_intersect(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return whether boxes with corners `(..., 4, 2)`, broadcast against each other, overlap or touch.

    This is the separating-axis test of `box_clearance` without its distances. Boxes must have
    positive length and width: a degenerate box loses a separating axis and can read as touching a
    box it is apart from.
    """
    first, second = torch.broadcast_tensors(first, second)
    return _separation(first, second) <= 0.0


def box_clearance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return the signed clearance `(...)` between boxes with corners `(..., 4, 2)`, broadcast against each other.

    It is the closest-point distance when apart, exactly 0 when touching, and minus the
    separating-axis penetration depth when overlapping.
    """
    first, second = torch.broadcast_tensors(first, second)
    overlap = _separation(first, second)
    distance = torch.minimum(
        segment_projection(first, second, second.roll(-1, dims=-2))[1].flatten(-2).amin(-1),
        segment_projection(second, first, first.roll(-1, dims=-2))[1].flatten(-2).amin(-1),
    )
    return torch.where(overlap < 0.0, overlap, distance)


PAIR_CHUNK = 1 << 20
"""The most box pairs `grouped_box_clearance` measures in one `box_clearance` call."""


def grouped_box_clearance(
    first: torch.Tensor,
    second: torch.Tensor,
    first_index: torch.Tensor,
    second_index: torch.Tensor,
    group: torch.Tensor,
    groups: int,
) -> torch.Tensor:
    """Return the smallest `box_clearance` `(groups,)` of each group over its pairs; inf for a group with no pair.

    The pairs are the boxes `first[first_index]` and `second[second_index]` (corners `(N, 4, 2)` and
    `(M, 4, 2)`, indices `(P,)`), and `group` `(P,)` gives the group of each pair. They are measured
    `PAIR_CHUNK` pairs at a time.
    """
    out = torch.full(
        (groups,), math.inf, dtype=torch.result_type(first, second), device=first.device
    )
    for start in range(0, len(group), PAIR_CHUNK):
        part = slice(start, start + PAIR_CHUNK)
        clearance = box_clearance(first[first_index[part]], second[second_index[part]])
        out.scatter_reduce_(0, group[part], clearance, "amin")
    return out


def boxes_near(first: torch.Tensor, second: torch.Tensor, distance: float) -> torch.Tensor:
    """Return whether boxes with corners `(..., 4, 2)`, broadcast against each other, may come within `distance` of each other.

    The test is that their circumscribed circles do. It never misses a pair `box_clearance` puts
    below `distance` and costs one distance per pair, so it can drop far pairs before the exact test.
    """
    first_centre, second_centre = first.mean(-2), second.mean(-2)
    first_radius = torch.linalg.vector_norm(first - first_centre[..., None, :], dim=-1).amax(-1)
    second_radius = torch.linalg.vector_norm(second - second_centre[..., None, :], dim=-1).amax(-1)
    between = torch.linalg.vector_norm(first_centre - second_centre, dim=-1)
    return between - first_radius - second_radius < distance


def box_point_distance(
    points: torch.Tensor,
    poses: torch.Tensor,
    center_offsets: torch.Tensor,
    lengths: torch.Tensor,
    widths: torch.Tensor,
) -> torch.Tensor:
    """Return the signed distances `(B, T, P)` from points `(B, P, 2)` to boxes posed `(B, T, 4)`, negative inside."""
    heading = unit(poses[..., 2:4])
    center = poses[..., :2] + heading * center_offsets[..., None]
    local = to_local(points[:, None], center[:, :, None], heading[:, :, None])
    return _local_box_distance(local, (lengths / 2)[..., None], (widths / 2)[..., None])


def _local_box_distance(
    local: torch.Tensor, half_length: torch.Tensor, half_width: torch.Tensor
) -> torch.Tensor:
    """Return the signed distances `(...)` of points `(..., 2)`, given in a box's own axes, to that box; negative inside.

    The box has its centre at the origin, its length along x, and half sides `half_length` and
    `half_width`.
    """
    dx = local[..., 0].abs() - half_length
    dy = local[..., 1].abs() - half_width
    outside = torch.linalg.vector_norm(torch.stack((F.relu(dx), F.relu(dy)), dim=-1), dim=-1)
    inside = torch.maximum(dx, dy)
    return torch.where(inside > 0.0, outside, inside)


def box_border_distance(
    poses: torch.Tensor,
    center_offsets: torch.Tensor,
    lengths: torch.Tensor,
    widths: torch.Tensor,
    borders: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Return the signed distance `(B, T)` between boxes posed `(B, T, 4)` and border polylines `(B, S, P, 2)` with point validity `(B, S, P)`.

    It is measured as `box_clearance` measures two boxes: the closest-point distance when apart, 0
    when touching, and minus the separating-axis penetration depth of the deepest segment when a
    border crosses or enters the box. It is infinite without borders. Segments shorter than
    `MIN_SEGMENT_M` are not borders.
    """
    length_m = torch.linalg.vector_norm(borders[:, :, 1:] - borders[:, :, :-1], dim=-1)
    linked = valid[:, :, :-1] & valid[:, :, 1:] & (length_m > MIN_SEGMENT_M)
    if linked.numel() == 0:
        return torch.full(poses.shape[:2], math.inf, dtype=poses.dtype, device=poses.device)
    heading = unit(poses[..., 2:4])
    center = poses[..., :2] + heading * center_offsets[..., None]
    local = to_local(
        borders.flatten(1, 2)[:, None], center[:, :, None], heading[:, :, None]
    ).unflatten(2, borders.shape[1:3])
    half_length, half_width = (lengths / 2)[..., None, None], (widths / 2)[..., None, None]
    point_gap = _local_box_distance(local, half_length, half_width)
    start, end = local[..., :-1, :], local[..., 1:, :]
    corners = box_corners(poses, center_offsets, lengths, widths)
    corner_gap = (
        segment_projection(
            corners.flatten(1, 2), borders[:, :, :-1].flatten(1, 2), borders[:, :, 1:].flatten(1, 2)
        )[1]
        .unflatten(1, corners.shape[1:3])
        .amin(-2)
        .unflatten(-1, linked.shape[1:])
    )
    apart = torch.minimum(corner_gap, torch.minimum(point_gap[..., :-1], point_gap[..., 1:]))
    across, along = end[..., 1] - start[..., 1], end[..., 0] - start[..., 0]
    across_size, along_size = across.abs(), along.abs()
    offset = along * start[..., 1] - across * start[..., 0]
    # Clamped before the root: `hypot`'s gradient is NaN at a masked zero-length segment.
    normal_gap = (offset.abs() - across_size * half_length - along_size * half_width) / (
        across.square() + along.square()
    ).clamp_min(1e-12).sqrt()
    length_gap = 0.5 * ((start[..., 0] + end[..., 0]).abs() - along_size) - half_length
    width_gap = 0.5 * ((start[..., 1] + end[..., 1]).abs() - across_size) - half_width
    overlap = torch.maximum(torch.maximum(length_gap, width_gap), normal_gap)
    return (
        torch.where(overlap < 0.0, overlap, apart)
        .masked_fill(~linked[:, None], math.inf)
        .flatten(2)
        .amin(-1)
    )


def box_lateral_room(
    poses: torch.Tensor,
    center_offsets: torch.Tensor,
    lengths: torch.Tensor,
    widths: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Return how far `(..., 2)` `[left, right]` boxes posed `(..., 4)` can slide along their own lateral axis before touching segments `(..., S, 2)` with validity `(..., S)`.

    The room is the gap between each box side and the nearest segment part alongside the box:
    within the box's length, counting a segment that touches its front or rear line with one end.
    It is infinite where no segment lies alongside. A segment through the box gives a negative room
    on the side it lies on, and on both sides when it crosses or lies on the box's axis.

    Closed form, no search: a segment part alongside the box is linear in it, so its extreme
    lateral offsets are at the ends of the part.
    """
    if starts.shape[-2] == 0:
        return torch.full((*poses.shape[:-1], 2), math.inf, dtype=poses.dtype, device=poses.device)
    heading = unit(poses[..., 2:4])
    center = poses[..., :2] + heading * center_offsets[..., None]
    a = to_local(starts, center[..., None, :], heading[..., None, :])
    b = to_local(ends, center[..., None, :], heading[..., None, :])
    half = (lengths / 2)[..., None]
    # The part of each segment with |x| <= half length (`parts_between`): all or none of one running straight across.
    low, high, within = parts_between(a[..., 0], b[..., 0], -half, half, MIN_SEGMENT_M)
    alongside = valid & within
    y_low = a[..., 1] + low * (b[..., 1] - a[..., 1])
    y_high = a[..., 1] + high * (b[..., 1] - a[..., 1])
    nearest, farthest = torch.minimum(y_low, y_high), torch.maximum(y_low, y_high)
    side = (widths / 2)[..., None]
    left = torch.where(alongside & (farthest >= 0.0), nearest - side, math.inf)
    right = torch.where(alongside & (nearest <= 0.0), -farthest - side, math.inf)
    return torch.stack((left.amin(-1), right.amin(-1)), dim=-1)
