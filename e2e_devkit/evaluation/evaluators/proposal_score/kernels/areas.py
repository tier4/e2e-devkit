# Scoring kernels adapted for the devkit's native-map representation.
# Parent-lane grouping preserves lane identity across polygon partitions.

"""Torch port of ego-area classification, DAC and DDC.

Containment is computed exactly on the GPU with ``geometry.polygons.points_in_polygons``
(an even-odd ray cast per (point, polygon) pair) instead of shapely's STRtree -- at
oracle scale (~10k proposal corners x ~200 polygons x ~100 edges) that is a small
batched tensor op.  Interior points agree with shapely's ``within``; points exactly on
a boundary are the only divergence surface, and those flips are what the
CPU-judge harness measures.

The mask logic below mirrors ``PDMScorer._calculate_ego_area``,
``_calculate_drivable_area_compliance`` and
``_calculate_driving_direction_compliance`` line for line.
"""

from __future__ import annotations

import torch

from e2e_devkit.geometry.polygons import points_in_polygons


def ego_areas_torch(
    corners: torch.Tensor,  # [N, T, 4, 2] FL/RL/RR/FR
    edge_starts: torch.Tensor,  # [L, E, 2] all map polygons
    edge_ends: torch.Tensor,  # [L, E, 2]
    drivable_area_indices: torch.Tensor,  # [Ld] long (ROADBLOCK-group polygons)
    lane_indices: torch.Tensor,  # [Ll] long (exact LANE polygons)
    lane_groups: tuple[torch.Tensor, int] | None = None,  # [Ll] group indices, group count
) -> tuple[torch.Tensor, torch.Tensor]:
    """(multiple_lanes, non_drivable), each [N, T] bool."""

    n_proposals, n_time = corners.shape[:2]
    corner_points = corners.reshape(-1, 2)
    corner_hits = points_in_polygons(
        corner_points[None], edge_starts[:, None], edge_ends[:, None]
    )
    corner_hits = corner_hits.reshape(-1, n_proposals, n_time, 4)  # [L, N, T, 4]
    corner_hits = corner_hits.permute(1, 2, 0, 3)  # [N, T, L, 4]

    lane_hits = corner_hits[:, :, lane_indices]  # [N, T, Ll, 4]
    if lane_groups is not None:
        groups, group_count = lane_groups
        # CUDA scatter amax supports uint8, but not bool.
        grouped_hits = torch.zeros(
            (*lane_hits.shape[:2], group_count, 4), dtype=torch.uint8, device=lane_hits.device
        )
        grouped_hits.scatter_reduce_(
            2, groups[None, None, :, None].expand_as(lane_hits), lane_hits.to(torch.uint8), reduce="amax"
        )
        lane_hits = grouped_hits.bool()
    multiple_lanes = (lane_hits.sum(dim=-1) > 0).sum(dim=-1) > 1
    not_single_lane = (lane_hits.sum(dim=-1) != 4).all(dim=-1)
    in_multiple_lanes = multiple_lanes & not_single_lane

    drivable_hits = corner_hits[:, :, drivable_area_indices]  # [N, T, Ld, 4]
    corner_covered = drivable_hits.sum(dim=-2) > 0  # [N, T, 4]
    non_drivable = corner_covered.sum(dim=-1) < 4

    return in_multiple_lanes, non_drivable
