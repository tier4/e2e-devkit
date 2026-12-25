"""The collision metrics of the PDM score: no-at-fault collision and time to collision.

Batched over a window's proposals on the selected device; the other components live beside the
scorer, which combines them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch

from e2e_devkit.evaluation.evaluators.proposal_score.kernels.areas import ego_areas_torch
from e2e_devkit.evaluation.contacts.collisions import (
    TrackTensors,
    no_at_fault_collision_torch,
    ttc_projection_steps,
    ttc_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.geometry import (
    state_array_to_coords_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.scene import MapTensors
from e2e_devkit.geometry.polygons import points_in_polygons


@dataclass
class VehicleTensors:
    half_length: float
    half_width: float
    center_offset: float


@dataclass
class WindowScene:
    """Everything one window contributes to the metric stage."""

    tracks: TrackTensors
    map_tensors: MapTensors


@dataclass(frozen=True)
class _WindowGeometry:
    """One window's scene-dependent intermediates, ready for the metric stage."""

    corners: torch.Tensor  # [P, T, 4, 2]
    fault_area: torch.Tensor  # [P, T] multiple-lanes OR non-drivable
    in_intersection: torch.Tensor  # [P, T]
    tracks: TrackTensors  # reach-filtered


def _window_geometry(
    simulated: torch.Tensor,  # [P, T+1, 11]
    scene: WindowScene,
    vehicle: VehicleTensors,
) -> _WindowGeometry:
    """The per-window half: ego geometry, the reach prefilter, and the area masks.

    Split out so both entry points run *this* code rather than two copies of it.
    The reach prefilter's compute reduction is load-bearing: scoring unfiltered costs 3-7x at
    ``P=64`` on real windows, which keep a median 13 of 121 map polygons and 5 of 109 tracks.
    """
    n_proposals, n_time = simulated.shape[:2]
    device = simulated.device

    coords = state_array_to_coords_torch(
        simulated,
        vehicle.half_length,
        vehicle.half_width,
        vehicle.center_offset,
    )  # [P, T, 5, 2]
    corners = coords[..., :4, :]

    # Exact reach prefilter.  Containment can only change for points inside a
    # polygon and SAT intersection implies bbox overlap, so map polygons and
    # tracks whose bbox misses the reach bbox cannot influence any metric.
    # The TTC projection displaces ego corners by less than 1.0 s at the fastest
    # simulated speed, which is the track margin.
    flat_corners = corners.reshape(-1, 2)
    reach_min = flat_corners.amin(dim=0)
    reach_max = flat_corners.amax(dim=0)
    scene_tracks = scene.tracks
    map_tensors = scene.map_tensors
    if map_tensors.bboxes is not None:
        boxes = map_tensors.bboxes
        keep = (
            (boxes[:, 0] <= reach_max[0])
            & (boxes[:, 2] >= reach_min[0])
            & (boxes[:, 1] <= reach_max[1])
            & (boxes[:, 3] >= reach_min[1])
        )
        map_tensors = map_tensors.restricted_to(keep)
    if scene_tracks.bboxes is not None and scene_tracks.bboxes.shape[0]:
        from e2e_devkit.sim.proposals.enums import (
            StateIndex,
        )

        margin = (
            torch.hypot(
                simulated[..., StateIndex.VELOCITY_X],
                simulated[..., StateIndex.VELOCITY_Y],
            ).amax()
            * 1.0
        )
        boxes = scene_tracks.bboxes
        keep = (
            (boxes[:, 0] <= reach_max[0] + margin)
            & (boxes[:, 2] >= reach_min[0] - margin)
            & (boxes[:, 1] <= reach_max[1] + margin)
            & (boxes[:, 3] >= reach_min[1] - margin)
        )
        scene_tracks = scene_tracks.restricted_to(keep)

    multiple_lanes, non_drivable = ego_areas_torch(
        corners,
        map_tensors.edge_starts,
        map_tensors.edge_ends,
        map_tensors.drivable_area_indices,
        map_tensors.lane_indices,
        map_tensors.lane_groups,
    )
    fault_area = multiple_lanes | non_drivable

    if map_tensors.intersection_indices.numel():
        rear_axle_hits = points_in_polygons(
            simulated[..., :2].reshape(1, -1, 2),
            map_tensors.edge_starts[map_tensors.intersection_indices][:, None],
            map_tensors.edge_ends[map_tensors.intersection_indices][:, None],
        )
        in_intersection = rear_axle_hits.any(dim=0).reshape(n_proposals, n_time)
    else:
        in_intersection = torch.zeros((n_proposals, n_time), dtype=torch.bool, device=device)

    return _WindowGeometry(
        corners=corners,
        fault_area=fault_area,
        in_intersection=in_intersection,
        tracks=scene_tracks,
    )


def contact_metrics(
    simulated: torch.Tensor,  # [B, T+1, 11] one simulated ego plan per item
    scenes: Sequence[WindowScene],
    vehicles: Sequence[VehicleTensors],
    interval_s: float,
    area_known: Sequence[torch.Tensor | None],  # per item [T+1] map coverage, None: all known
) -> tuple[torch.Tensor, torch.Tensor]:  # no-at-fault collision [B], time to collision [B]
    """Score each item's plan in its own window.

    Time to collision is judged at each pose whose whole projection has observed rows, and is NaN
    without such a pose.

    The geometry is per window; the collision kernels then run once per group of items with the
    same number of reachable tracks and the same kind of ``area_known``, so no item is padded:
    unknown map-dependent contacts cannot settle a track.
    """
    geometries = [
        _window_geometry(simulated[index : index + 1], scene, vehicle)
        for index, (scene, vehicle) in enumerate(zip(scenes, vehicles, strict=True))
    ]
    groups: dict[tuple[int, bool], list[int]] = {}
    for index, (geometry, known) in enumerate(zip(geometries, area_known, strict=True)):
        key = (geometry.tracks.corners.shape[-3], known is None)
        groups.setdefault(key, []).append(index)
    nc = torch.empty(len(geometries), dtype=simulated.dtype, device=simulated.device)
    ttc = torch.full_like(nc, float("nan"))
    for rows in groups.values():
        members = [geometries[row] for row in rows]
        tracks = TrackTensors(
            corners=torch.stack([m.tracks.corners for m in members]),
            valid=torch.stack([m.tracks.valid for m in members]),
            is_agent_instance=torch.stack([m.tracks.is_agent_instance for m in members]),
            velocity=torch.stack([m.tracks.velocity for m in members]),
            is_agent_type=torch.stack([m.tracks.is_agent_type for m in members]),
        )
        corners = torch.stack([m.corners for m in members])  # [G, 1, T, 4, 2]
        states = simulated[rows][:, None]
        fault_area = torch.stack([m.fault_area for m in members])
        known = None
        if area_known[rows[0]] is not None:
            known = torch.stack([cast(torch.Tensor, area_known[row]) for row in rows])[:, None]
        nc[rows] = no_at_fault_collision_torch(
            corners, states, fault_area, tracks, area_known=known
        )[:, 0].to(simulated.dtype)
        judged = tracks.valid.shape[-2] - ttc_projection_steps(interval_s)[-1]
        if judged <= 0:
            continue
        ttc[rows] = ttc_torch(
            corners[:, :, :judged],
            states[:, :, :judged],
            fault_area[:, :, :judged],
            torch.stack([m.in_intersection for m in members])[:, :, :judged],
            tracks,
            interval_s,
            area_known=None if known is None else known[:, :, :judged],
        )[:, 0].to(simulated.dtype)
    return nc, ttc
