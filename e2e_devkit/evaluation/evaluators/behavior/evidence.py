"""Public Scene evidence for existing behavior formulae, never model_data.

All geometry is explicitly projected into the Scene anchor's planar ego axes.
Lane padding uses masked zero rows; routes and stop lines repeat the last vertex.
Map boundaries and route geometry are read from the public Scene map.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from t4scene import T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.map import MapData

from e2e_devkit.common.timestamps import ns_to_s, s_to_ns
from e2e_devkit.data.annotations import window_box_count, window_boxes
from e2e_devkit.data.plans import (
    anchor_ego_pose,
    anchor_ego_poses,
    future_plan,
)
from e2e_devkit.data.scene_boxes import known_box_geometry
from e2e_devkit.data.scene_times import scene_step_ns
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.boxes import ego_shape_row
from e2e_devkit.geometry.polylines import polylines_meet_square
from e2e_devkit.geometry.segments import segment_projection
from e2e_devkit.geometry.transforms import (
    frame_square_bounds,
    matrix_points,
    pose_to_local,
    yaw_matrix,
)
from e2e_devkit.maps.frame_lines import road_border_parts, route_stop_lines
from e2e_devkit.maps.frames import map_to_frame
from e2e_devkit.maps.lane_index import (
    LANE_POINTS,
    EvaluationMapGeometry,
    evaluation_map_geometry,
)
from e2e_devkit.maps.lanes import LINE_TYPES
from e2e_devkit.maps.route import route_lane_ids

#: The polyline fields `(1, L, P, D)` of the map evidence. Past its end a line repeats its last
#: point, except the lines of `ZERO_FILLED`, which are zero. A line of all-zero points is absent.
POLYLINES = frozenset({"lanes", "route_lanes", "stop_lines", "road_borders"})
ZERO_FILLED = frozenset({"lanes"})


def tensor(value: np.typing.ArrayLike) -> torch.Tensor:
    return float64(value)[None]


def line_types(geometry: EvaluationMapGeometry, lane_ids: np.ndarray) -> torch.Tensor:
    """The `[left, right]` one-hot `(K, 2 * len(LINE_TYPES))` of selected route boundaries."""
    return float64(np.eye(len(LINE_TYPES))[geometry.bound_types(lane_ids)]).reshape(
        len(lane_ids), 2 * len(LINE_TYPES)
    )


#: Geometry read from the map alone; any other key also needs the current route.
ROUTE_FREE_KEYS = frozenset({"road_borders"})


def needs_route(keys: Collection[str] | None) -> bool:
    """Whether the geometry `keys` (None: all of them) need the current route."""
    return keys is None or bool(set(keys) - ROUTE_FREE_KEYS)


#: How far (metres) a Scene's anchor may be from the anchor of the Scene whose map window it reads.
SHARED_WITHIN_M = 2.0


def evidence_bases(scenes: list[T4Scene]) -> tuple[list[int], torch.Tensor]:
    """The map-window base of each Scene, and the planar transform of each Scene's anchor axes.

    Returns the position in `scenes` of the Scene whose map window each Scene reads, and the
    transform of every Scene anchor's ego axes in the Scene's own axes `(N, 4, 4)`. The base is the
    first Scene with the same map and route objects in the same Scene axes and its anchor within
    `SHARED_WITHIN_M`, or the Scene itself when there is none. So copies of one Scene that differ
    in the ego (edited variants) share one read of the map, around the first.
    """
    poses = float64(anchor_ego_poses(scenes))
    offsets = poses[:, None, :2] - poses[None, :, :2]
    near = torch.linalg.vector_norm(offsets, dim=-1) <= SHARED_WITHIN_M
    groups: dict[tuple, list[int]] = {}
    for index, scene in enumerate(scenes):
        if scene.map is None:
            continue
        origin = to_numpy(scene.global_origin_3d, detach=True, copy_arrays=False)
        axes = None if origin is None else np.asarray(origin, dtype=np.float64).tobytes()
        groups.setdefault((id(scene.map), id(scene.route), axes), []).append(index)
    bases = torch.arange(len(scenes))
    for members in groups.values():
        if len(members) == 1:
            continue
        member_rows = torch.tensor(members)
        free = torch.ones(len(members), dtype=torch.bool)
        # One pass per base, not per Scene: the first free Scene takes every free one near it.
        while free.any():
            first = member_rows[free][0]
            taken = free & near[first, member_rows]
            bases[member_rows[taken]] = first
            free &= ~taken
    return bases.tolist(), yaw_matrix(poses)


@dataclass(frozen=True)
class MapLines:
    """Map lines in one frame's planar axes: their rows laid end to end `(N, C)` (positions `C = 2`, or lane rows `C = 8`), each line's row count `(L,)` and its bounds `(L, 4)` `[min x, min y, max x, max y]` in map axes, as the map's spatial index holds them."""

    rows: torch.Tensor
    lengths: torch.Tensor
    bounds: torch.Tensor

    @property
    def starts(self) -> torch.Tensor:
        """The position `(L,)` in `rows` of each line's first row."""
        return self.lengths.cumsum(0) - self.lengths

    @property
    def ends(self) -> torch.Tensor:
        """Whether each of `rows` `(N,)` is its line's last."""
        ends = torch.zeros(len(self.rows), dtype=torch.bool)
        ends[self.lengths.cumsum(0) - 1] = True
        return ends


def line_set(rows: Sequence[np.ndarray], bounds: Sequence[np.ndarray], width: int) -> MapLines:
    """The `MapLines` of lines with `rows` (each `(P, width)`) and `bounds` (each `(4,)`)."""
    return MapLines(
        float64(np.concatenate(rows) if rows else np.empty((0, width))),
        torch.tensor([len(row) for row in rows], dtype=torch.long),
        float64(np.stack(bounds) if bounds else np.empty((0, 4))),
    )


@dataclass(frozen=True)
class MapWindow:
    """What `shared_map_evidence` reads of the map around one frame, its anchor, before each frame's own window test: the candidate lines in the frame's planar ego axes, in the map's ID order.

    `transform` `(4, 4)` takes map points to the frame's axes. `lanes` are the lanelets (all, or
    only the route's when no key asks for the others). `route_lane` `(K,)` is the position in
    `lanes` of each lanelet ID the route is judged along, in route order, -1 for one that is not
    a candidate. `lane_ids` names the candidate lanes for bound type lookup after route cropping.
    `stop_lines` are the `stop_line` line strings (`stop_native` `(S,)`) and the `ref_line`s of
    the route's lanelets (`stop_owners` `(S, L)`: which lanelets refer to each).
    """

    transform: torch.Tensor
    geometry: EvaluationMapGeometry
    lanes: MapLines
    route_lane: torch.Tensor
    lane_ids: np.ndarray
    stop_lines: MapLines
    stop_native: torch.Tensor
    stop_owners: torch.Tensor
    road_borders: MapLines


def checked_keys(keys: Collection[str] | None) -> Collection[str] | None:
    """`keys`, refused when one is not a geometry `shared_map_evidence` gives."""
    known_keys = {"lanes", "route_lanes", "route_lane_types", "stop_lines", "road_borders"}
    unknown = set(keys or ()) - known_keys
    if unknown:
        raise KeyError(f"behavior geometry has no {sorted(unknown)}")
    return keys


def map_window(
    scene: T4Scene, anchor: torch.Tensor, *, keys: Collection[str] | None, reach_m: float | None
) -> MapWindow:
    """The `MapWindow` of the geometry `keys` (None: all) around the ego axes `anchor` `(4, 4)`.

    `anchor` is in `scene`'s Scene axes. The window holds the map's primitives whose bounds meet
    the square of half-size `reach_m` (None: the whole map). It is read on the CPU, where the
    Lanelet2 map gives the points.
    """
    frame = scene.current_frame
    if not isinstance(frame.map, MapData):
        raise ValueError("behavior geometry requires a map")
    transform = np.linalg.solve(anchor.numpy(), map_to_frame(frame))
    geometry = evaluation_map_geometry(frame.map)

    def wanted(key: str) -> bool:
        return keys is None or key in keys

    borders = line_set([], [], 2)
    if wanted("road_borders"):
        border_parts, border_bounds = road_border_parts(frame, transform, reach_m)
        borders = line_set(border_parts, border_bounds, 2)
    lanes, route_lane, lane_ids = line_set([], [], 8), [], np.empty(0, dtype=np.int64)
    stops = line_set([], [], 2)
    stop_native: list[bool] = []
    stop_owners: np.ndarray | list[Any] = []
    if needs_route(keys):
        if frame.route is None:
            raise ValueError("behavior geometry requires map and current route")
        ids = route_lane_ids(frame.route)
        if not len(ids):
            raise ValueError("route has no preferred lanes")
        route_ids = set(map(int, ids))
        # Validate route references, including those outside the local window.
        if not geometry.drivable_route(route_ids):
            raise ValueError("route references missing/non-drivable lanelets")
        lane_ids, rows, lane_bounds = geometry.lane_window(
            transform, reach_m, None if wanted("lanes") else route_ids
        )
        lanes = MapLines(
            float64(rows.reshape(-1, 8)),
            torch.full((len(lane_ids),), LANE_POINTS, dtype=torch.long),
            float64(lane_bounds),
        )
        position = {int(identity): index for index, identity in enumerate(lane_ids)}
        route_lane = [position.get(int(identity), -1) for identity in ids]
        if wanted("stop_lines"):
            parts, bounds, stop_native, owners = route_stop_lines(
                frame,
                geometry,
                transform,
                reach_m,
                {
                    index: int(identity)
                    for index, identity in enumerate(lane_ids)
                    if int(identity) in route_ids
                },
            )
            stops = line_set(parts, bounds, 2)
            owned = np.zeros((len(parts), len(lane_ids)), dtype=bool)
            for row, positions in enumerate(owners):
                owned[row, positions] = True
            stop_owners = owned
    return MapWindow(
        transform=float64(transform),
        geometry=geometry,
        lanes=lanes,
        route_lane=torch.tensor(route_lane, dtype=torch.long),
        lane_ids=lane_ids,
        stop_lines=stops,
        stop_native=torch.tensor(stop_native, dtype=torch.bool),
        stop_owners=torch.as_tensor(np.asarray(stop_owners, dtype=bool)).reshape(
            len(stop_native), len(lanes.lengths)
        ),
        road_borders=borders,
    )


def moved_rows(rows: torch.Tensor, frames: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """Line rows `(N, C)` in the axes reached by the planar transforms `frames` `(V, 4, 4)`: `(V, N, C)`.

    Positions are moved, the boundary offsets of lane rows are turned and their constant columns
    kept. The frames marked `own` `(V,)` keep the rows as they are.
    """
    count = len(frames)
    if bool(own.all()):
        return rows.expand(count, -1, -1)
    parts = [matrix_points(rows[:, :2], frames[:, None])]
    if rows.shape[-1] == 8:
        # Lane rows: the centre, a constant [1, 0], then the left and right boundary offsets.
        parts += [rows[:, 2:4].expand(count, -1, -1)]
        parts += [
            matrix_points(rows[:, columns], frames[:, None], translate=False)
            for columns in (slice(4, 6), slice(6, 8))
        ]
    return torch.where(own[:, None, None], rows, torch.cat(parts, dim=-1))


def lines_meet_window(
    lines: MapLines, positions: torch.Tensor, range_m: float | None
) -> torch.Tensor:
    """Whether each of `lines` meets each frame's square of half-size `range_m`: `(V, L)`.

    This is the window test, all frames in one call. The rows of `lines` are at `positions`
    `(V, N, 2)` in the V frames' axes. With no `range_m` every line meets it.
    """
    count, total = len(positions), len(lines.lengths)
    if range_m is None or not total:
        return torch.ones(count, total, dtype=torch.bool)
    meets = polylines_meet_square(positions.reshape(-1, 2), lines.ends.repeat(count), range_m)
    return meets.reshape(count, total)


def lines_in_search(lines: MapLines, to_frames: torch.Tensor, range_m: float) -> torch.Tensor:
    """Whether `EvaluationMapGeometry.nearby` around each of V frames gives each of `lines`: `(V, L)`.

    A line is given when its bounds in map axes meet the box `frame_square_bounds` gives the search
    around the frame. `to_frames` `(V, 4, 4)` take map points to the frames' planar axes.
    """
    lower, upper = frame_square_bounds(to_frames, range_m)
    return (lines.bounds[None, :, :2] <= upper[:, None]).all(-1) & (
        lines.bounds[None, :, 2:] >= lower[:, None]
    ).all(-1)


def route_sections(
    present: torch.Tensor, lane: torch.Tensor, lanes: MapLines, positions: torch.Tensor
) -> torch.Tensor:
    """Which of a route's lanelets each frame reads: `(V, K)`.

    Of the runs of consecutive lanelets `present` `(V, K)` in a frame's window, the frame reads the
    run nearest to its origin (the first of equally near ones). `lane` `(K,)` is the position of
    each lanelet in `lanes`, whose rows are at `positions` `(V, N, 2)` in the frames' axes.
    Cropping must not join route sections across an omitted excursion.
    """
    first = present & ~F.pad(present[:, :-1], (1, 0))
    if not present.shape[1] or int(first.sum(1).max()) <= 1:
        return present
    inner = ~lanes.ends[:-1]
    _, distance = segment_projection(
        positions.new_zeros(len(positions), 1, 2),
        positions[:, :-1][:, inner],
        positions[:, 1:][:, inner],
    )
    line = torch.repeat_interleave(torch.arange(len(lanes.lengths)), lanes.lengths)[:-1][inner]
    count = len(positions)
    nearest = distance.new_full((count, len(lanes.lengths)), torch.inf).scatter_reduce(
        1, line.expand(count, -1), distance[:, 0], "amin"
    )
    section = first.cumsum(1) * present
    reach = torch.where(present, nearest[:, lane.clamp(min=0)], torch.inf)
    best = nearest.new_full((count, present.shape[1] + 1), torch.inf).scatter_reduce(
        1, section, reach, "amin"
    )
    best[:, 0] = torch.inf
    return present & (section == best.argmin(1, keepdim=True))


def packed(
    rows: torch.Tensor, lines: MapLines, index: torch.Tensor, width: int, *, repeat_last: bool
) -> torch.Tensor:
    """The lines `index` `(n,)` of `lines`, with their `rows` `(V, N, C)` in V frames, packed `(V, n, width, C)`.

    Past its end a line repeats its last row (`repeat_last`) or is zero.
    """
    if not len(index):
        return rows.new_empty(len(rows), 0, width, rows.shape[-1])
    lengths = lines.lengths[index]
    steps = torch.arange(width)
    out = rows[:, lines.starts[index][:, None] + torch.minimum(steps, lengths[:, None] - 1)]
    return out if repeat_last else torch.where((steps < lengths[:, None])[..., None], out, 0.0)


def window_evidence(
    window: MapWindow,
    relative: torch.Tensor,
    own: torch.Tensor,
    *,
    keys: Collection[str] | None,
    map_range_m: float | None,
) -> list[dict[str, torch.Tensor]]:
    """The map evidence `(1, ...)` of each of V frames from one `MapWindow`.

    `relative` `(V, 4, 4)` take the window's axes to each frame's; `own` `(V,)` marks the frames
    that are the window's. Every frame reads what is in its own window of `map_range_m` and its
    own route section, as a read of the map around that frame alone gives. The lines are packed to
    the longest line any of the frames reads, so the frames differ only in their number of lines.
    Frames that read the same lines are built together.
    """
    count = len(relative)
    to_frames = relative @ window.transform
    # A window read around its only frames holds just what the map search around them gives.
    searched = (
        map_range_m is not None
        and not bool(own.all())
        and not bool((window.transform[:2, 2] != 0).any())
    )

    def wanted(key: str) -> bool:
        return keys is None or key in keys

    def read(lines: MapLines, full: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | bool]:
        """The rows of `lines` in every frame's axes, whether each meets the frame's window, and whether a map search around the frame gives it."""
        rows = moved_rows(lines.rows if full else lines.rows[:, :2], relative, own)
        meets = lines_meet_window(lines, rows[..., :2], map_range_m)
        found = lines_in_search(lines, to_frames, map_range_m) if searched else True  # type: ignore[arg-type]
        return rows, meets, found

    masks: dict[str, torch.Tensor] = {}
    sources: dict[str, tuple[torch.Tensor, MapLines, torch.Tensor | None]] = {}
    lane_rows, meets, found = read(window.lanes, wanted("lanes") or wanted("route_lanes"))
    lane_in = meets & found
    if wanted("lanes"):
        masks["lanes"], sources["lanes"] = lane_in, (lane_rows, window.lanes, None)
    route = None
    if wanted("route_lanes") or wanted("route_lane_types"):
        lane = window.route_lane
        # Route lanes outside this search have index -1, the added false column.
        present = F.pad(lane_in, (1, 0))[:, lane + 1]
        route = route_sections(present, lane, window.lanes, lane_rows[..., :2])
        if wanted("route_lanes"):
            masks["route_lanes"], sources["route_lanes"] = route, (lane_rows, window.lanes, lane)
    if wanted("stop_lines"):
        rows, meets, found = read(window.stop_lines, True)
        # A stop line is read when the map search finds it, or a route lanelet read refers to it.
        owned = (window.stop_owners[None] & lane_in[:, None]).any(-1)
        inside = meets & ((window.stop_native & found) | owned)
        masks["stop_lines"], sources["stop_lines"] = inside, (rows, window.stop_lines, None)
    if wanted("road_borders"):
        rows, meets, found = read(window.road_borders, True)
        masks["road_borders"] = meets & found
        sources["road_borders"] = (rows, window.road_borders, None)
    if route is not None and wanted("route_lane_types"):
        masks["route_lane_types"] = route
    order = [key for key in (masks if keys is None else keys) if key in sources]
    order += ["route_lane_types"] if "route_lane_types" in masks else []
    out: list[dict] = [{}] * count
    if not order or not count:
        return out
    reads = torch.cat([masks[key] for key in order], dim=1)
    if reads.shape[1]:
        patterns, member = torch.unique(reads, dim=0, return_inverse=True)
        pattern_count = len(patterns)
    else:
        # There is one shared empty selection when the map window has no candidates.
        member = torch.zeros(count, dtype=torch.long)
        pattern_count = 1
    for pattern in range(pattern_count):
        frames = torch.nonzero(member == pattern)[:, 0]
        built = {}
        for key in order:
            line = torch.nonzero(masks[key][frames[0]])[:, 0]
            if key == "route_lane_types":
                types = line_types(
                    window.geometry, window.lane_ids[window.route_lane[line].numpy()]
                )
                built[key] = types.expand(len(frames), *types.shape)
                continue
            rows, lines, positions = sources[key]
            # One width for all the frames: the longest line any of them reads (2 without one).
            read_at = torch.nonzero(masks[key].any(0))[:, 0]
            read_at = read_at if positions is None else positions[read_at]
            built[key] = packed(
                rows[frames],
                lines,
                line if positions is None else positions[line],
                int(lines.lengths[read_at].max()) if len(read_at) else 2,
                repeat_last=key not in ZERO_FILLED,
            )
        for position, frame in enumerate(frames.tolist()):
            out[frame] = {key: value[position : position + 1] for key, value in built.items()}
    return out


def shared_map_evidence(
    scene: T4Scene,
    anchor: torch.Tensor,
    frames: torch.Tensor,
    *,
    keys: Collection[str] | None = None,
    map_range_m: float | None = 200.0,
) -> list[dict[str, torch.Tensor]]:
    """The map evidence `(1, ...)` in each of the ego axes `frames` `(V, 4, 4)` of `scene`'s Scene axes.

    The map is read once, around the ego axes `anchor` `(4, 4)`, over a square that reaches every
    frame's window. Each frame gets what a read around that frame alone (`frames` = `anchor[None]`)
    gives: the lines of its own window and its own route section.
    """
    checked_keys(keys)
    own = (frames == anchor).all(-1).all(-1)
    relative = torch.eye(4, dtype=frames.dtype).repeat(len(frames), 1, 1)
    reach_m = map_range_m
    if not bool(own.all()):
        relative[~own] = torch.linalg.solve(frames[~own], anchor.expand_as(frames[~own]))
    if map_range_m is not None and not bool(own.all()):
        corners = anchor.new_tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        outward = torch.linalg.solve(anchor.expand_as(frames), frames)
        reach_m = float(matrix_points(corners * map_range_m, outward[:, None]).abs().max()) + 1e-6
        reach_m = max(reach_m, map_range_m)
    window = map_window(scene, anchor, keys=keys, reach_m=reach_m)
    return window_evidence(window, relative, own, keys=keys, map_range_m=map_range_m)


def evidence(
    scene: T4Scene,
    steps: int,
    *,
    reference: bool = False,
    map_data: dict[str, torch.Tensor] | None = None,
    shape: bool = False,
    objects: bool = False,
    object_time_tolerance_s: float = 0.0,
) -> dict[str, torch.Tensor]:
    """The evidence `(1, ...)` of one Scene in its anchor's planar ego axes, with its map evidence `map_data` (its entry of `shared_map_evidence`) when the formula reads geometry."""
    step_ns = scene_step_ns(scene)
    data = {
        "ego_current_state": tensor(np.array([0.0, 0.0, 1.0, 0.0])),
        "step_s": tensor(ns_to_s(step_ns)),
    }
    if reference:
        future = future_plan(scene, steps, step_ns, current_ego_local=True)
        data["ego_agent_future"] = xy_yaw_to_xy_cos_sin(float64(future.poses[0]))[None]
    if map_data is not None:
        data.update(map_data)
    if shape:
        ego = scene.current_frame.ego_status
        row = ego_shape_row(None if ego is None else ego.ego_shape)
        if row is None:
            raise ValueError("ego shape required")
        data["ego_shape"] = tensor(np.array(row))
    if objects:
        data.update(object_evidence(scene, steps, object_time_tolerance_s, step_ns))
    return data


def object_evidence(
    scene: T4Scene, steps: int, tolerance_s: float, step_ns: int
) -> dict[str, torch.Tensor]:
    """The recorded neighbour boxes and cylinders observed within the judged window, at their own clocks.

    The window is `steps` Scene steps of `step_ns`. Polygons are no road users to avoid and are
    left out, as in the other consumers.

    The window's rows must be recorded. A row is kept when its observation time lies within the
    window, so rows up to `tolerance_s` past it are read too (a row's clock may place it inside).
    A row observed after the window is left out: nothing past the window is projected or checked,
    and its clock is not checked against the tolerance either. The kept rows' clocks must be
    within `tolerance_s` of their rows, ordered, and come before every row left out. A clock may
    fall slightly before the anchor (the perception clock jitters around the row's by up to the
    tolerance); the prediction is held at its origin there.

    Whether any neighbour is recorded is asked of the Scene's whole recorded future instead
    (`recorded_objects`), so a window without one is judged as nothing measured, and a Scene
    without any raises. `object_window_s` is the window's length, the time judged whatever the
    number of rows kept.
    """
    annotations = scene.annotations
    start, stop = scene.current_index + 1, scene.current_index + steps + 1
    if annotations is None or stop > len(scene.timestamps_ns):
        raise ValueError("object avoidance requires full recorded future annotations")
    if not annotations.available[start:stop].all():
        raise ValueError("missing recorded future annotations")
    tolerance_ns = s_to_ns(tolerance_s)
    extra = -(-tolerance_ns // step_ns)
    more = np.asarray(annotations.available[stop : stop + extra], dtype=bool)
    stop += len(more) if more.all() else int(np.argmin(more))
    row_times = scene.timestamps_ns[start:stop]
    observation_times = row_times.copy()  # type: ignore[union-attr]
    if annotations.timestamps_ns is not None:
        times = np.ma.asarray(annotations.timestamps_ns[start:stop])
        available = ~np.ma.getmaskarray(times)
        observation_times[available] = times.data[available]
    anchor_ns = int(scene.timestamps_ns[scene.current_index])
    offsets = np.array([int(t) - anchor_ns for t in observation_times], dtype=np.int64)
    skew = np.array([int(a) - int(b) for a, b in zip(observation_times, row_times, strict=True)])
    # Only the rows observed within the window are evidence; the clocks of the others are not
    # checked. The kept rows must be the first ones, so none is observed out of order.
    kept = offsets <= steps * step_ns
    rows = int(np.count_nonzero(kept))
    if np.any(np.abs(skew[kept]) > tolerance_ns):
        raise ValueError("object timestamps exceed configured alignment tolerance")
    if kept[rows:].any() or (np.diff(offsets[:rows]) < 0).any():
        raise ValueError("object timestamps must be ordered")
    stop = start + rows
    origin = xy_yaw_to_xy_cos_sin(float64(anchor_ego_pose(scene)))
    # Every row's boxes at once, row by row: slots are local to each frame, as collision checks
    # need no track identity, and each observation keeps its dimensions.
    boxes, row = window_boxes(annotations, start, stop)
    if not len(boxes) and not recorded_objects(scene, stop):
        raise ValueError("object avoidance has no observed objects")
    t = row - start
    first = np.searchsorted(t, t)  # each box's row starts here: `window_boxes` keeps row order
    slot = np.arange(len(t)) - first
    slots = int(slot.max()) + 1 if len(slot) else 0
    future = np.zeros((slots, rows, 4))
    sizes = np.zeros((slots, rows, 2))
    if len(boxes):
        positions, headings, dimensions = known_box_geometry(boxes)
        world = np.column_stack((positions, headings))
        if (dimensions <= 0).any():
            raise ValueError("object sizes must be positive")
        future[slot, t] = pose_to_local(xy_yaw_to_xy_cos_sin(float64(world)), origin).numpy()
        sizes[slot, t] = dimensions
    return {
        "object_times_s": tensor(ns_to_s(offsets[:rows])),
        "object_window_s": tensor(ns_to_s(steps * step_ns)),
        "neighbor_agents_future": tensor(future),
        "agent_shape": tensor(sizes),
        "neighbor_recorded": tensor(True),
    }


def recorded_objects(scene: T4Scene, start: int) -> bool:
    """Whether the Scene records any box or cylinder from row `start` on, while annotations are available.

    Only whether one is there is read; nothing is projected or checked.
    """
    annotations = scene.annotations
    available = np.asarray(annotations.available[start:], dtype=bool)  # type: ignore[union-attr]
    stop = start + (len(available) if available.all() else int(np.argmin(available)))
    return window_box_count(annotations, start, stop) > 0  # type: ignore[arg-type]
