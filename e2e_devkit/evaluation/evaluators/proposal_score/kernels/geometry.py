"""The GPU oracle's ego footprints from state arrays and its reference path, on ``e2e_devkit.geometry``.

Ports of ``state_array_to_coords_array`` (ego corner/center coordinates from
state arrays) and shapely's ``line_locate_point`` (arc-length projection onto
a polyline) with ``PDMPath`` interpolation.
"""

from __future__ import annotations

import torch

from e2e_devkit.geometry.angles import cos_sin_to_yaw, unwrap_yaws, wrap_angle, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import box_corners
from e2e_devkit.geometry.polylines import arc_lengths, interpolate_at_arc, project_onto_segments
from e2e_devkit.sim.proposals.enums import StateIndex


def state_array_to_coords_torch(
    states: torch.Tensor,  # [..., 11]
    half_length: float,
    half_width: float,
    center_offset: float,
) -> torch.Tensor:  # [..., 5, 2]
    """Ego bounding-box corners and center from state arrays (``geometry.boxes.box_corners``)."""
    heading = yaw_to_cos_sin(states[..., StateIndex.HEADING])
    pose = torch.cat((states[..., :2], heading), dim=-1)
    offset = torch.full_like(states[..., 0], center_offset)
    corners = box_corners(
        pose, offset, torch.full_like(offset, 2.0 * half_length), torch.full_like(offset, 2.0 * half_width)
    )
    center = states[..., :2] + heading * center_offset
    return torch.cat((corners, center[..., None, :]), dim=-2)


class TorchPolyline:
    """Arc-length projection onto a polyline (shapely ``project`` semantics).

    The nearest point over all segments wins; exact ties resolve to the first
    segment along the line, which is also GEOS's convention.
    """

    def __init__(self, vertices: torch.Tensor, headings: torch.Tensor | None = None):  # [P, 2]
        if vertices.ndim != 2 or vertices.shape[-1] != 2 or vertices.shape[0] < 2:
            raise ValueError("polyline needs at least two 2-D vertices")
        self.vertices = vertices
        self._cumulative = arc_lengths(vertices)
        if headings is None:
            segments = torch.diff(vertices, dim=0)
            # Each vertex faces along its outgoing segment, the last one along the last
            # segment; the yaws are made continuous.
            headings = unwrap_yaws(cos_sin_to_yaw(torch.cat((segments, segments[-1:]), dim=0)))
        else:
            if headings.ndim != 1 or headings.shape[0] != vertices.shape[0]:
                raise ValueError("polyline headings must have shape [P]")
            headings = headings.to(device=vertices.device, dtype=vertices.dtype)
        self._headings = headings

    def project(self, points: torch.Tensor) -> torch.Tensor:  # [..., 2] -> [...]
        arc = project_onto_segments(
            points.reshape(-1, 2), self.vertices[:-1], self.vertices[1:], min_length=0.0
        )
        return arc.reshape(points.shape[:-1])

    @property
    def length(self) -> torch.Tensor:
        """Total arc length as a scalar device tensor."""

        return self._cumulative[-1]

    @property
    def headings(self) -> torch.Tensor:
        """Unwrapped heading at every discrete vertex."""

        return self._headings

    def interpolate(self, distances: torch.Tensor) -> torch.Tensor:
        """Interpolate ``(x, y, heading)`` as ``PDMPath`` does: arc lengths clipped to the path, from 1e-5 m. At a repeated vertex it takes the last of the tied knots where ``PDMPath`` takes the first, so the heading there (and an interpolated heading of exactly pi, returned as -pi) can differ; x and y are the same."""

        values = torch.as_tensor(distances, device=self.vertices.device, dtype=self.vertices.dtype)
        clipped = values.clamp(min=1.0e-5, max=self.length)
        knots = torch.cat((self.vertices, self._headings[:, None]), dim=-1).T  # [3, P]
        result = interpolate_at_arc(
            self._cumulative.expand_as(knots),
            knots,
            clipped.expand(3, *clipped.shape),
        )
        return torch.stack((result[0], result[1], wrap_angle(result[2])), dim=-1)
