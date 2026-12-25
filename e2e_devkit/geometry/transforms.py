"""Batched frame transforms on the pose layout `[x, y, cos, sin]`: rotations, local and world frames, column pairs, 4×4 matrices."""

from __future__ import annotations

import numpy as np
import torch

from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin


def unit(headings: torch.Tensor) -> torch.Tensor:
    """Return the headings `(..., 2)` `[cos, sin]` scaled to unit length.

    A zero heading (padding) faces +x, as its yaw `atan2(0, 0) = 0` does. A nonfinite one stays nonfinite.
    """
    norm = torch.linalg.vector_norm(headings, dim=-1, keepdim=True)
    facing_x = torch.zeros_like(headings)
    facing_x[..., 0] = 1.0
    return torch.where(norm == 0, facing_x, headings / torch.where(norm > 0, norm, 1.0))


def unit_poses(poses: torch.Tensor) -> torch.Tensor:
    """Return the poses `(..., 4+)` `[x, y, cos, sin, ...]` with unit headings (`unit`)."""
    return torch.cat((poses[..., :2], unit(poses[..., 2:4]), poses[..., 4:]), dim=-1)


def rotate(vectors: torch.Tensor, headings: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Return the vectors `(..., 2)` rotated by the unit headings `(..., 2)` `[cos, sin]`.

    With `inverse`, rotate by the inverse, into the frames facing the headings. A heading rotated by
    a heading is their composed heading.
    """
    cos, sin = headings[..., 0], headings[..., 1]
    if inverse:
        sin = -sin
    x, y = vectors[..., 0], vectors[..., 1]
    return torch.stack((x * cos - y * sin, x * sin + y * cos), dim=-1)


def to_local(points: torch.Tensor, positions: torch.Tensor, headings: torch.Tensor) -> torch.Tensor:
    """Return the points `(..., 2)` in the frames at `positions` `(..., 2)` facing the unit `headings` `(..., 2)`."""
    return rotate(points - positions, headings, inverse=True)


def to_world(points: torch.Tensor, positions: torch.Tensor, headings: torch.Tensor) -> torch.Tensor:
    """Return the points `(..., 2)` given in the frames at `positions` `(..., 2)` facing the unit `headings` `(..., 2)` in the outer frame."""
    return rotate(points, headings) + positions


def pose_to_local(poses: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    """Return the poses `(..., 4)` `[x, y, cos, sin]` in the frames of the origin poses `(..., 4)`.

    The origin heading is normalised; the pose heading keeps its length.
    """
    headings = unit(origins[..., 2:4])
    return torch.cat(
        (
            to_local(poses[..., :2], origins[..., :2], headings),
            rotate(poses[..., 2:4], headings, inverse=True),
        ),
        dim=-1,
    )


def pose_to_world(poses: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    """Return the poses `(..., 4)` `[x, y, cos, sin]` given in the frames of the origin poses `(..., 4)`, in the outer frame.

    The origin heading is normalised; the pose heading keeps its length.
    """
    headings = unit(origins[..., 2:4])
    return torch.cat(
        (
            to_world(poses[..., :2], origins[..., :2], headings),
            rotate(poses[..., 2:4], headings),
        ),
        dim=-1,
    )


def columns_to_local(
    values: torch.Tensor,
    positions: torch.Tensor,
    headings: torch.Tensor,
    points: tuple[int, ...],
    vectors: tuple[int, ...],
) -> torch.Tensor:
    """Return the rows `(..., C)` with their point and vector columns moved into a frame.

    The frames are at `positions` `(..., 2)` and face the unit `headings` `(..., 2)`. The column
    pairs starting at `points` are moved and turned; those starting at `vectors` are only turned.
    Other columns stay as they are. The result keeps the rows' dtype.
    """
    pairs = sorted([(col, True) for col in points] + [(col, False) for col in vectors])
    # frames may hold more leading dimensions than the rows (one row set seen from several frames):
    # the untouched spans and the turned vectors broadcast to them as the moved points do
    # (torch.broadcast_shapes imports sympy on its first call, which takes most of a second)
    lead = np.broadcast_shapes(values.shape[:-1], positions.shape[:-1], headings.shape[:-1])
    parts = []
    end = 0
    for col, is_point in pairs:
        if col < end or col + 2 > values.shape[-1]:
            raise ValueError(
                f"column pairs {pairs} overlap or run past the {values.shape[-1]} columns"
            )
        if col > end:
            parts.append(values[..., end:col].expand(*lead, col - end))
        pair = values[..., col : col + 2]
        if is_point:
            moved = to_local(pair, positions, headings)
        else:
            moved = rotate(pair, headings.expand(*lead, 2), inverse=True)
        parts.append(moved.to(values.dtype))
        end = col + 2
    if end < values.shape[-1]:
        parts.append(values[..., end:].expand(*lead, values.shape[-1] - end))
    # A single moved pair is already a new tensor; `torch.cat` would only copy it once more.
    if len(parts) == 1 and pairs:
        return parts[0]
    return torch.cat(parts, dim=-1)


def on_ground(vectors: torch.Tensor, ups: torch.Tensor) -> torch.Tensor:
    """Return the 3D vectors `(..., 3)` lying on the ground of the up axes `ups` `(..., 3)` whose x, y components are the planar `vectors` `(..., 2)`.

    A planar velocity becomes the velocity of a body moving on that ground.
    """
    rise = -(vectors * ups[..., :2]).sum(dim=-1, keepdim=True) / ups[..., 2:]
    return torch.cat((vectors, rise), dim=-1)


def planar_matrix(
    poses: torch.Tensor, heights: torch.Tensor | None = None, ups: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the rigid transforms `(..., 4, 4)` of the frames at poses `(..., 4)` `[x, y, cos, sin]`.

    The heading is normalised. The frames are at `heights` `(...)` (0 without) and stand on the
    ground of the up axes `ups` `(..., 3)` (normalised; +Z without). The third column is the up
    axis and the first lies on that ground along the heading seen from above, so `matrix_to_pose`
    gives the pose back.
    """
    cos, sin = unit(poses[..., 2:4]).unbind(-1)
    zero, one = torch.zeros_like(cos), torch.ones_like(cos)
    x, y = poses[..., 0], poses[..., 1]
    z = zero if heights is None else heights
    if ups is None:
        rows = (
            (cos, -sin, zero, x),
            (sin, cos, zero, y),
            (zero, zero, one, z),
            (zero, zero, zero, one),
        )
        return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)
    ups = ups / torch.linalg.vector_norm(ups, dim=-1, keepdim=True)
    forward = on_ground(torch.stack((cos, sin), dim=-1), ups)
    forward = forward / torch.linalg.vector_norm(forward, dim=-1, keepdim=True)
    rotation = torch.stack((forward, torch.linalg.cross(ups, forward, dim=-1), ups), dim=-1)
    top = torch.cat((rotation, torch.stack((x, y, z), dim=-1)[..., None]), dim=-1)
    bottom = torch.stack((zero, zero, zero, one), dim=-1)[..., None, :]
    return torch.cat((top, bottom), dim=-2)


def yaw_matrix(
    poses: torch.Tensor, heights: torch.Tensor | None = None, ups: torch.Tensor | None = None
) -> torch.Tensor:
    """Return `planar_matrix` `(..., 4, 4)` of planar poses `(..., 3)` `[x, y, yaw]`, at `heights` on `ups`."""
    return planar_matrix(xy_yaw_to_xy_cos_sin(poses), heights, ups)


def matrix_points(
    points: torch.Tensor, matrices: torch.Tensor, translate: bool = True
) -> torch.Tensor:
    """Return points `(..., D)` moved by homogeneous transforms `(..., 4, 4)` (or `(..., 3, 3)` for `D = 2`).

    The transforms broadcast against the points' leading shape. Each applies its top-left D×D block
    and its translation; with `translate` off the points are free vectors and only the block applies.
    For `D = 3` this is the rigid 3D transform. For `D = 2` with a 4×4 it is the planar block: exact
    for a planar transform, the transform's action on the plane for a tilted one.
    """
    size = points.shape[-1]
    # One einsum: a matmul over the broadcast leading shape runs one tiny product per point.
    moved = torch.einsum("...ij,...j->...i", matrices[..., :size, :size], points)
    return moved + matrices[..., :size, -1] if translate else moved


def matrix_to_pose(matrices: torch.Tensor) -> torch.Tensor:
    """Return the planar poses `(..., 4)` `[x, y, cos, sin]` of rigid transforms `(..., 4, 4)` (or `(..., 3, 3)` planar ones): the translation and the normalised first column."""
    return torch.cat((matrices[..., :2, -1], unit(matrices[..., :2, 0])), dim=-1)


def is_planar(transforms: torch.Tensor) -> torch.Tensor:
    """Return whether each 4×4 transform `(..., 4, 4)` keeps height out of the plane: its z axis has no x or y part (to 1e-8, the `torch.isclose` default); `(...,)` bool."""
    z_axis = transforms[..., :2, 2]
    return torch.isclose(z_axis, torch.zeros_like(z_axis)).all(dim=-1)


def frame_square_bounds(
    transforms: torch.Tensor, half_m: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the lower and upper corners `(..., 2)` of the axis-aligned box that bounds a square around each frame.

    The square has half-size `half_m` and is centred on the origin of each planar frame
    `transforms` `(..., 4, 4)`. The box is in the axes the transforms map from and is widened by 1e-6 m.
    """
    corners = transforms.new_tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]) * half_m
    shifted = (corners - transforms[..., None, :2, 3])[..., None]
    xy = torch.linalg.solve(transforms[..., None, :2, :2], shifted)[..., 0]
    return xy.amin(dim=-2) - 1e-6, xy.amax(dim=-2) + 1e-6
