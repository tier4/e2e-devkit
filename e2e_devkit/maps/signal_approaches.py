"""Where a map's traffic lights stop traffic, and which way it drives there."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from t4scene.data.map import MapData

from e2e_devkit.geometry.angles import cos_sin_to_yaw
from e2e_devkit.geometry.segments import nearest_segment
from e2e_devkit.geometry.transforms import unit

from .lanes import native_lanes
from .native import TRAFFIC_LIGHT_SUBTYPE, attribute, points

if TYPE_CHECKING:
    from lanelet2.core import Lanelet


@dataclass(frozen=True)
class SignalApproaches:
    """The `K` traffic-light groups of a map that hold a stop line, by rising ID: `group_ids` `(K,)`, the middle of the stop line `stop_middle` `(K, 2)` and the mean `heading` `(K,)` [rad] of the lanes under the light where they meet it, in the map's axes."""

    group_ids: np.ndarray
    stop_middle: np.ndarray
    heading: np.ndarray


def signal_approaches(data: MapData, lanes: Iterable[Lanelet] | None = None) -> SignalApproaches:
    """Where the traffic lights over `lanes` (default: every lane of the map) stop traffic, and which way it drives there."""
    ruled: dict[int, list[np.ndarray]] = {}
    middles: dict[int, np.ndarray] = {}
    for lane in native_lanes(data.lanelet_map) if lanes is None else lanes:
        for element in lane.regulatoryElements:
            if (
                attribute(element, "subtype") == TRAFFIC_LIGHT_SUBTYPE
                and "ref_line" in element.parameters
            ):
                stop = points(element.parameters["ref_line"][0])
                if len(stop) < 2:
                    continue
                ruled.setdefault(int(element.id), []).append(points(lane.centerline)[:, :2])
                middles[int(element.id)] = stop[[0, -1], :2].mean(0)
    groups = sorted(ruled)
    headings = []
    for group in groups:
        steps = []
        for centre in map(torch.as_tensor, ruled[group]):
            middle = torch.as_tensor(middles[group])[None]
            at = int(nearest_segment(middle, centre[:-1], centre[1:])[0])
            steps.append(unit(centre[at + 1] - centre[at]))
        headings.append(float(cos_sin_to_yaw(torch.stack(steps).sum(0))))
    return SignalApproaches(
        np.array(groups, np.int64),
        np.array([middles[group] for group in groups], np.float64).reshape(-1, 2),
        np.array(headings, np.float64),
    )
