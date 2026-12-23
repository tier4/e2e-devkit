"""Batched angles: wrapping, yaw and `[cos, sin]` headings, quaternion yaw, and pose layout conversions."""

from __future__ import annotations

import math

import torch


def wrap_angle(angles: torch.Tensor) -> torch.Tensor:
    """Return the angles wrapped to `[-pi, pi)`."""
    return torch.remainder(angles + math.pi, 2.0 * math.pi) - math.pi


def cos_sin_to_yaw(headings: torch.Tensor) -> torch.Tensor:
    """Return the yaws `(...)` of headings `(..., 2)` `[cos, sin]`, which need not be unit length."""
    return torch.atan2(headings[..., 1], headings[..., 0])


def yaw_to_cos_sin(yaws: torch.Tensor) -> torch.Tensor:
    """Return the unit headings `(..., 2)` `[cos, sin]` of yaws `(...)`."""
    return torch.stack((yaws.cos(), yaws.sin()), dim=-1)


def turn(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return the signed angle `(...)` in `(-pi, pi]` from headings `first` to `second` `(..., 2)` `[cos, sin]`.

    The headings need not be unit length.
    """
    cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    dot = (first * second).sum(-1)
    return torch.atan2(cross, dot)


def unwrapped_yaws(starts: torch.Tensor, headings: torch.Tensor) -> torch.Tensor:
    """Return continuous yaws `(..., N)` for headings `(..., N, 2)`, as a vehicle model that integrates yaw needs.

    The first yaw is measured from the yaw `starts` `(...)` of the preceding heading, each next one
    by its turn from the one before.
    """
    previous = torch.cat((yaw_to_cos_sin(starts)[..., None, :], headings[..., :-1, :]), dim=-2)
    return starts[..., None] + turn(previous, headings).cumsum(-1)


def unwrap_yaws(yaws: torch.Tensor) -> torch.Tensor:
    """Return yaws `(..., N)` made continuous from the first one on, by ``numpy.unwrap``'s algorithm.

    A step of exactly +-pi keeps its sign. Use it before interpolating stored yaw sequences.
    """
    if yaws.shape[-1] == 0:
        return yaws.clone()
    steps = yaws.diff(dim=-1)
    wrapped = torch.remainder(steps + math.pi, 2.0 * math.pi) - math.pi
    wrapped = torch.where((wrapped == -math.pi) & (steps > 0), math.pi, wrapped)
    correction = torch.where(steps.abs() < math.pi, 0.0, wrapped - steps)
    return torch.cat((yaws[..., :1], yaws[..., 1:] + correction.cumsum(-1)), dim=-1)


def quaternion_to_yaw(quaternions: torch.Tensor) -> torch.Tensor:
    """Return the headings about +Z `(...)` of unit quaternions `(..., 4)` `[x, y, z, w]`."""
    x, y, z, w = quaternions.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def matrix_to_quaternion(matrices: torch.Tensor) -> torch.Tensor:
    """Return the unit quaternions `(..., 4)` `[x, y, z, w]` of rotation matrices `(..., 3, 3)`.

    The sign follows scipy ``Rotation.from_matrix``: the quaternion is built from the largest of
    the diagonal entries and the trace.
    """
    diagonal = torch.diagonal(matrices, dim1=-2, dim2=-1)
    trace = diagonal.sum(-1)
    choice = torch.cat((diagonal, trace[..., None]), dim=-1).argmax(-1)
    candidates = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        q = [trace] * 4
        q[i] = 1 - trace + 2 * matrices[..., i, i]
        q[j] = matrices[..., j, i] + matrices[..., i, j]
        q[k] = matrices[..., k, i] + matrices[..., i, k]
        q[3] = matrices[..., k, j] - matrices[..., j, k]
        candidates.append(torch.stack(q, dim=-1))
    candidates.append(
        torch.stack(
            (
                matrices[..., 2, 1] - matrices[..., 1, 2],
                matrices[..., 0, 2] - matrices[..., 2, 0],
                matrices[..., 1, 0] - matrices[..., 0, 1],
                1 + trace,
            ),
            dim=-1,
        )
    )
    stacked = torch.stack(candidates, dim=-2)
    index = choice[..., None, None].expand(*choice.shape, 1, 4)
    quaternion = stacked.gather(-2, index)[..., 0, :]
    return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)


def yaw_to_quaternion(yaws: torch.Tensor) -> torch.Tensor:
    """Return the unit quaternions `(..., 4)` `[x, y, z, w]` of turns about +Z by `yaws` `(...)`."""
    half = yaws / 2
    zero = torch.zeros_like(half)
    return torch.stack((zero, zero, half.sin(), half.cos()), dim=-1)


def xy_yaw_to_xy_cos_sin(poses: torch.Tensor) -> torch.Tensor:
    """Return poses `(..., 3)` `[x, y, yaw]` as `(..., 4)` `[x, y, cos, sin]`."""
    return torch.cat((poses[..., :2], yaw_to_cos_sin(poses[..., 2])), dim=-1)


def xy_cos_sin_to_xy_yaw(poses: torch.Tensor) -> torch.Tensor:
    """Return poses `(..., 4)` `[x, y, cos, sin]` as `(..., 3)` `[x, y, yaw]`."""
    return torch.cat((poses[..., :2], cos_sin_to_yaw(poses[..., 2:4])[..., None]), dim=-1)
