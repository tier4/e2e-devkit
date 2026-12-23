"""The payload of a T4Scene, in the planar axes of its anchor ego or, north up, of its map.

It holds the map, traffic lights, objects and goal at the anchor, the recorded ego future and a
plan.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import compress, pairwise
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from t4scene import T4Scene
from t4scene.data.array_ops import Array as SceneArray
from t4scene.data.ego import planar_pose
from t4scene.data.map import MapData
from t4scene.data.objects import CylinderObjects, Objects
from t4scene.data.traffic_light import SignalState
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.data.annotations import annotations_to_boxes, cylinder_box_headings
from e2e_devkit.data.plans import anchor_ego_pose
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import ego_shape_row
from e2e_devkit.geometry.transforms import (
    matrix_to_pose,
    pose_to_local,
    pose_to_world,
    yaw_matrix,
)
from e2e_devkit.maps.frame_lines import (
    crosswalk_outlines,
    intersection_areas,
    pack,
    road_borders,
    stop_lines,
)
from e2e_devkit.maps.frames import map_to_frame
from e2e_devkit.maps.lane_index import evaluation_map_geometry, within_window
from e2e_devkit.maps.route import route_lane_ids
from e2e_devkit.maps.signals import interpret_lane_signals
from e2e_devkit.viz.render import style
from e2e_devkit.viz.render.payload import (
    AgentSet,
    EgoReadout,
    FramePayload,
    LaneSet,
    PolySet,
    no_polys,
    valid_steps,
)
from e2e_devkit.viz.trajectory import recorded_poses

Array = NDArray[Any]
AGENT_HISTORY_S = 3.0
POLY_KEYS = ("road_borders", "stop_lines", "intersection_areas", "crosswalks")
OBJECT_CLASS = {
    int(PerceptionLabelV1.PEDESTRIAN): style.PEDESTRIAN_CLASS,
    int(PerceptionLabelV1.BICYCLE): style.BICYCLE_CLASS,
    int(PerceptionLabelV1.MOTORCYCLE): style.BICYCLE_CLASS,
}
LIGHT_CLASS: dict[SignalState | None, int] = {
    SignalState.GREEN: style.GREEN_LIGHT,
    SignalState.YELLOW: style.AMBER_LIGHT,
    SignalState.RED: style.RED_LIGHT,
    SignalState.UNKNOWN: style.UNKNOWN_LIGHT,
}


def filled(values: Any, shape: tuple[int, ...]) -> Array:
    """A possibly masked column as float64 of `shape`, NaN where masked or absent."""
    if values is None:
        return np.full(shape, np.nan)
    return np.ma.asarray(values, dtype=np.float64).filled(np.nan).reshape(shape)


def anchor_poses(poses: Array, anchor: Array) -> torch.Tensor:
    """World poses `(..., 3)` `[x, y, yaw]` as poses `(..., 4)` `[x, y, cos, sin]`.

    The result is in the frame of the world pose `anchor` `[x, y, yaw]`.
    """
    origin = xy_yaw_to_xy_cos_sin(float64(anchor[:3]))
    return pose_to_local(xy_yaw_to_xy_cos_sin(float64(poses)), origin)


def view_pose(scene: T4Scene, north_up: bool) -> Array:
    """The pose `[x, y, yaw]` whose planar axes a payload of `scene` is drawn in.

    It is the anchor ego's pose. With `north_up` it is the anchor ego's position with the axes of
    the Scene's map (east right, north up), which needs the map's registration.
    """
    anchor = anchor_ego_pose(scene)
    if not north_up:
        return anchor
    east = matrix_to_pose(float64(map_to_frame(scene.current_frame)))[2:]
    return np.array([anchor[0], anchor[1], float(cos_sin_to_yaw(east))])


def recorded_future(
    scene: T4Scene, *, include_current: bool = False, north_up: bool = False
) -> torch.Tensor | None:
    """The recorded ego poses after the current row as poses `(T, 4)` `[x, y, cos, sin]`.

    With `include_current` they start at the current row. They are in the anchor frame or, with
    `north_up`, in the map's axes around the anchor ego (`view_pose`). Unrecorded poses are NaN.
    Returns None when none is recorded.
    """
    poses = recorded_poses(scene, slice(scene.current_index + (not include_current), None))
    return None if poses is None else anchor_poses(poses[:, :3], view_pose(scene, north_up))


def ragged_polys(lines: Sequence[Array]) -> PolySet:
    """Polylines of any lengths as a polyline set, each padded with its last point."""
    values = float64(pack(list(lines), 2))
    rows, count = values.shape[:2]
    return PolySet(
        values, torch.ones(rows, dtype=torch.bool), torch.ones(rows, count, dtype=torch.bool)
    )


def ragged_lanes(rows: Sequence[Array], light: torch.Tensor | None = None) -> LaneSet:
    """Lane rows `(P, 8)` `[x, y, 1, 0, left_dx, left_dy, right_dx, right_dy]` as a lane set."""
    values = float64(pack(list(rows), 8))
    center = values[..., :2]
    count, points_ = values.shape[:2]
    return LaneSet(
        center=center,
        left=center + values[..., 4:6],
        right=center + values[..., 6:8],
        valid=torch.ones(count, dtype=torch.bool),
        point_valid=torch.ones(count, points_, dtype=torch.bool),
        light=light,
    )


def lanes_and_crosswalks(
    frame: Any, geometry: Any, transform: Array, half: float
) -> tuple[list[Array], list[int], list[Array], list[Array]]:
    """The lane rows near the anchor, their lanelet IDs, boundaries and the crosswalk rings.

    Returns `(lanes, ids, boundaries, crosswalks)`, the left and right boundaries of each lane
    in `boundaries`. They come from the lanelets the map's spatial index finds near the anchor,
    kept when they meet the window (a lane does when its centre row or a boundary does). All are
    window-tested in one call.
    """
    rings = crosswalk_outlines(frame, geometry, transform, half)
    lane_ids, rows, _ = geometry.lane_window(transform, half)
    lane_lines = [(row[:, :2], row[:, :2] + row[:, 4:6], row[:, :2] + row[:, 6:8]) for row in rows]
    inside = within_window(rings + [line for lines in lane_lines for line in lines], half)
    bounds = np.cumsum([len(rings)] + [len(lines) for lines in lane_lines]).tolist()
    lane_inside = [any(inside[start:end]) for start, end in pairwise(bounds)]
    lanes = list(compress(rows, lane_inside))
    ids = [int(identity) for identity in compress(lane_ids, lane_inside)]
    boundaries = [
        side
        for lines, keep in zip(lane_lines, lane_inside, strict=True)
        if keep
        for side in lines[1:]
    ]
    crosswalks = list(compress(rings, inside[: len(rings)]))
    return lanes, ids, boundaries, crosswalks


def map_sets(scene: T4Scene, half: float, view: Array) -> dict[str, Any]:
    """The map sets around the anchor, in the frame of the pose `view` `[x, y, yaw]`.

    They are the lanes with their lights, route lanes, road borders, stop lines, intersection
    areas and crosswalks. All are empty without a map.
    """
    frame = scene.current_frame
    if frame.map is None:
        empty = {key: no_polys() for key in POLY_KEYS}
        return {
            "lanes": ragged_lanes([]),
            "lane_boundaries": no_polys(),
            "route": ragged_lanes([]),
            **empty,
        }
    if not isinstance(frame.map, MapData):
        raise ValueError("map rendering requires a resolved Scene map")
    transform = np.linalg.solve(yaw_matrix(float64(view)).numpy(), map_to_frame(frame))
    geometry = evaluation_map_geometry(frame.map)
    lanes, ids, boundaries, crosswalks = lanes_and_crosswalks(frame, geometry, transform, half)
    signals = interpret_lane_signals(frame.map, frame.traffic_lights, lane_ids=ids)
    route = set() if frame.route is None else set(map(int, route_lane_ids(frame.route)))
    light = torch.tensor([LIGHT_CLASS.get(signals[i].state, -1) for i in ids], dtype=torch.long)
    return {
        "lanes": ragged_lanes(lanes, light),
        "lane_boundaries": ragged_polys(boundaries),
        "route": ragged_lanes([row for row, i in zip(lanes, ids, strict=True) if i in route]),
        "road_borders": ragged_polys(road_borders(frame, transform, half)),
        "stop_lines": ragged_polys(stop_lines(frame, geometry, transform, half, ids)),
        "intersection_areas": ragged_polys(intersection_areas(frame, geometry, transform, half)),
        "crosswalks": ragged_polys(crosswalks),
    }


def object_poses(positions: SceneArray, headings: SceneArray | None, anchor: Array) -> torch.Tensor:
    """Anchor-frame poses of a batch of observed objects."""
    count = len(positions)
    xy_yaw = np.column_stack((filled(positions, (count, 3))[:, :2], filled(headings, (count,))))
    return anchor_poses(xy_yaw, anchor).reshape(count, 4)


def observed_boxes(scene: T4Scene, index: int, anchor: Array) -> dict[str, Any]:
    """Poses and display attributes of the boxes and cylinders at Scene row `index`."""
    frame = None if scene.annotations is None else scene.annotations.at(index)
    if frame is None:
        frame = Objects()
    boxes = annotations_to_boxes(frame, polygon_policy="filter")
    count = len(boxes)
    cylinders = 0 if frame.cylinders is None else len(frame.cylinders)
    size = float64(filled(boxes.dimensions, (count, 3)))
    labels = np.zeros(count, dtype=int) if boxes.labels is None else np.ma.filled(boxes.labels, 0)
    return {
        "poses": object_poses(boxes.positions, boxes.headings, anchor),
        "length": size[:, 1],
        "width": size[:, 0],
        "label": torch.tensor(
            [OBJECT_CLASS.get(int(c), style.VEHICLE_CLASS) for c in labels], dtype=torch.long
        ),
        "ids": [None] * count if boxes.track_ids is None else list(boxes.track_ids),
        "round": torch.arange(count) >= count - cylinders,
        "oriented": torch.as_tensor(
            np.concatenate((np.ones(count - cylinders, dtype=bool), cylinder_headings(frame)))
        ),
    }


def cylinder_headings(frame: Any) -> Array:
    """Which cylinders of an annotation frame `(C,)` report a heading."""
    cylinders = frame.cylinders
    if cylinders is None:
        return np.zeros(0, dtype=bool)
    if cylinders.headings is None:
        return np.zeros(len(cylinders), dtype=bool)
    return ~np.ma.getmaskarray(cylinders.headings)


def agent_history(
    scene: T4Scene, first: int, anchor: Array, current: dict[str, Any], slots: torch.Tensor
) -> torch.Tensor:
    """Gather the visible tracks from the packed history, preserving gaps and anchor slot order."""
    last = scene.current_index
    history = torch.zeros(len(slots), last - first + 1, 4, dtype=torch.float64)
    history[:, -1] = current["poses"][slots]
    visible = {current["ids"][slot]: row for row, slot in enumerate(slots.tolist())}
    visible.pop(None, None)
    sequence = scene.annotations
    if not visible or sequence is None or first == last:
        return history

    for group, offsets in (
        (sequence.values.boxes, sequence.box_offsets),
        (sequence.values.cylinders, sequence.cylinder_offsets),
    ):
        if group is None or group.track_ids is None:
            continue
        if offsets is None:
            raise ValueError("object history requires time offsets")
        bounds = np.asarray(offsets[first : last + 1], dtype=np.int64)
        start, stop = bounds[0], bounds[-1]
        rows = np.fromiter(
            (visible.get(track, -1) for track in group.track_ids[start:stop]), dtype=np.int64
        )
        selected = np.flatnonzero(rows >= 0)
        if selected.size:
            steps = np.searchsorted(bounds[1:] - start, selected, side="right")
            indices = start + selected
            headings = None if group.headings is None else group.headings[indices]
            if isinstance(group, CylinderObjects):
                headings = cylinder_box_headings(headings, len(indices)).filled(0.0)
            history[rows[selected], steps] = object_poses(
                group.positions[indices], headings, anchor
            )
    return history


def anchor_agents(scene: T4Scene, anchor: Array, half: float) -> AgentSet:
    """The boxes and cylinders at the anchor inside the viewport.

    Each has its tracked history over the last `AGENT_HISTORY_S` seconds.
    """
    back = (
        0
        if len(scene.timestamps_ns) < 2
        else round(s_to_ns(AGENT_HISTORY_S) / scene_step_ns(scene))
    )
    first = max(0, scene.current_index - back)
    current = observed_boxes(scene, scene.current_index, anchor)
    keep = (
        valid_steps(current["poses"])
        & (current["poses"][:, :2].abs().amax(-1) <= half)
        & (current["length"] > 0)
        & (current["width"] > 0)
    )
    slots = torch.nonzero(keep).flatten()
    history = agent_history(scene, first, anchor, current, slots)
    label = current["label"]
    return AgentSet(
        slots=slots,
        history=history,
        step_valid=valid_steps(history) & history[..., :2].isfinite().all(-1),
        length=current["length"][keep],
        width=current["width"][keep],
        label=label[keep],
        colors=[
            style.agent_color(int(label[s]), str(current["ids"][s] or f"slot{s}"))
            for s in slots.tolist()
        ],
        round=current["round"][keep],
        oriented=current["oriented"][keep],
    )


def object_polygons(scene: T4Scene, anchor: Array) -> PolySet:
    """The footprints of the polygon objects observed at the anchor, in its frame."""
    annotations = scene.annotations
    if annotations is None or not annotations.available[scene.current_index]:
        return no_polys()
    polygons = annotations.at(scene.current_index).polygons
    if polygons is None or polygons.footprint_available is None:
        return no_polys()
    vertices, offsets = np.asarray(polygons.vertices, dtype=np.float64), polygons.offsets
    headings = np.zeros((len(vertices), 1))
    local = anchor_poses(np.concatenate((vertices, headings), -1), anchor)[:, :2].numpy()
    return ragged_polys(
        [
            local[start:stop]
            for start, stop, available in zip(
                offsets[:-1], offsets[1:], polygons.footprint_available, strict=True
            )
            if available
        ]
    )


def scene_goal(scene: T4Scene, anchor: Array) -> torch.Tensor | None:
    """The anchor row's goal pose as an anchor-frame row `[x, y, cos, sin]`, None when unknown."""
    pose = planar_pose(scene.goal_pose_3d)
    if pose is None:
        return None
    goal = anchor_poses(filled(pose, (3,)), anchor)
    return goal if bool(goal.isfinite().all()) else None


def scene_payload(
    scene: T4Scene,
    trajectory: np.ndarray | None,
    *,
    title: str = "",
    notes: tuple[str, ...] = (),
    view_half_m: float = style.OPEN_LOOP_VIEW_HALF_M,
    north_up: bool = False,
) -> FramePayload:
    """The payload of a T4Scene in its anchor ego's planar axes.

    With `north_up` the axes are the map's, around the anchor ego (`view_pose`). The anchor-frame
    plan poses `trajectory` `(T, 3)`, if any, are the ego plan.
    """
    status = scene.current_frame.ego_status
    if status is not None:
        shape = status.ego_shape
    else:
        shape = None if scene.ego is None else scene.ego.shape
    ego_shape = ego_shape_row(shape)
    view = view_pose(scene, north_up)
    # the anchor ego in the view: at its origin, facing its own heading less the view's (exactly right without north_up)
    turn = float(anchor_ego_pose(scene)[2] - view[2])
    ego = torch.tensor([0.0, 0.0, math.cos(turn), math.sin(turn)], dtype=torch.float64)
    plan = (
        None
        if trajectory is None
        else pose_to_world(
            xy_yaw_to_xy_cos_sin(
                float64(np.ma.asarray(trajectory, dtype=np.float64).filled(np.nan)[:, :3])
            ),
            ego,
        )
    )
    return FramePayload(
        ego=EgoReadout(
            0.0,
            0.0,
            math.cos(turn),
            math.sin(turn),
            np.nan
            if status is None or status.longitudinal_speed is None
            else status.longitudinal_speed,
            np.nan if status is None or status.yaw_rate is None else status.yaw_rate,
            0 if status is None or status.turn_indicator is None else int(status.turn_indicator),
        ),
        ego_shape=ego_shape,
        **map_sets(scene, view_half_m, view),
        agents=anchor_agents(scene, view, view_half_m),
        object_polygons=object_polygons(scene, view),
        ego_plan=plan,
        recorded_future=recorded_future(scene, include_current=True, north_up=north_up),
        goal=scene_goal(scene, view),
        title=title,
        notes=notes,
        view_half_m=view_half_m,
    )
