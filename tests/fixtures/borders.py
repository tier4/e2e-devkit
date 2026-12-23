"""Road-border batches for the closed-loop observer tests."""

import torch

from e2e_devkit.maps.batch_borders import BatchBorders


def polyline_borders(polylines: torch.Tensor) -> BatchBorders:
    """The border batch of polylines `(B, P, N, 2)`.

    Row `b` has the two-point segments between consecutive points of the polylines of row `b`.
    A polyline of all zeros gives none. The poses of its rows are the origin.
    """
    rows, routes = [], []
    for row in polylines.double():
        lines = [line for line in row if bool(line.abs().sum() > 0)]
        segments = torch.cat(
            [torch.stack((line[:-1], line[1:]), 1) for line in lines]
            or [torch.zeros(0, 2, 2, dtype=torch.float64)]
        )
        rows.append(segments)
        routes.append(segments.reshape(-1, 2) if len(segments) else torch.zeros(1, 2).double())
    return BatchBorders(rows, routes)


def no_borders(count: int = 1) -> BatchBorders:
    """A batch of `count` rows with no border anywhere."""
    return polyline_borders(torch.zeros(count, 1, 2, 2))
