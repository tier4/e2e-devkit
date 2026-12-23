"""Validate the IDs stored alongside a resolved dataset map."""

from __future__ import annotations

from t4scene import T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.map import MapData

from e2e_devkit.maps.lanes import missing_lane_ids
from e2e_devkit.maps.signals import traffic_light_group_ids


def validate_map_associations(scene: T4Scene) -> None:
    """Check the loaded observation blocks against the Scene's resolved map."""
    if scene.map is None:
        return
    if not isinstance(scene.map, MapData):
        raise ValueError("Scene map associations require loaded map geometry")
    if scene.routes is not None:
        lane_ids = {
            lane_id
            for route in scene.routes.rows
            for lane_id in (*route.lane_ids, *route.preferred_lane_ids)
        }
        missing = missing_lane_ids(scene.map, lane_ids)
        if missing:
            raise ValueError(f"route lane ID {missing[0]} is absent from the Scene map")
    if scene.traffic_lights is not None:
        ids = scene.traffic_lights.values.group_ids
        if ids is not None and len(ids):
            absent = set(to_numpy(ids, copy_arrays=False).tolist()).difference(
                traffic_light_group_ids(scene.map)
            )
            if absent:
                raise ValueError(
                    f"traffic-light group ID {min(absent)} is absent from the Scene map"
                )
