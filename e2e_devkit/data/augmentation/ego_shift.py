"""A rigid shift of a Scene's ego, with the checks that decide whether the shifted Scene is usable.

The ego is moved sideways and turned at its current pose, as a planner's training displaces it. Its
recorded future is then joined back onto the recording.

A move `(lateral, yaw)` is taken in current-ego axes: shifted across, then turned (`shift_offsets`).
The recorded history moves rigidly with the current pose.

`check_shifts` reads one Scene and says, per move, why its shifted Scene is not usable, or None. A
move is refused when the displaced footprint, turned too,

- leaves the lane region of a gap-share move or the lane `region` of the rules,
- newly leaves the drivable area or newly touches a road border, or
- comes within `agent_gap_m` of an agent at the current row that the recorded ego keeps that gap
  from.

A lateral move given as a share of the room the ego has on that side (how far its unturned
footprint can slide and stay in the region, `box_lateral_room`) is resolved to metres there. The
moves that pass carry what their join needs (`ShiftJoin`), and a note whether a row of the moved
history newly leaves the drivable area or touches a road border.

`join_shifts` joins the recorded futures of those moves (`FrenetJoin`) in batches over many Scenes.
It refuses a join that is infeasible, that strays more than `FUTURE_AGENT_REACH_M` from the recorded
ego, or that comes within `agent_gap_m` of an agent's recorded box at a later row while the recorded
ego keeps that gap from it.

`shifted_scenes` builds the shifted Scenes: the moved history and, where a move has one, the joined
future. The map, the agents, the route and the goal are not touched.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from t4scene import T4Frame, T4Scene
from t4scene.data.map import MapData

from e2e_devkit.data.scene_boxes import sequence_row_boxes
from e2e_devkit.geometry.angles import cos_sin_to_yaw, xy_yaw_to_xy_cos_sin, yaw_to_cos_sin
from e2e_devkit.geometry.boxes import (
    box_border_distance,
    box_clearance,
    box_corners,
    box_lateral_room,
    ego_box_params,
    ego_shape_row,
    grouped_box_clearance,
)
from e2e_devkit.geometry.transforms import (
    matrix_to_pose,
    planar_matrix,
    pose_to_local,
    pose_to_world,
    rotate,
)
from e2e_devkit.maps.batch_borders import SAME_LEVEL_GRADE, SAME_LEVEL_M, BatchBorders
from e2e_devkit.maps.borders import border_heights, border_segments
from e2e_devkit.maps.frames import ego_transform, origin_matrix
from e2e_devkit.maps.lane_queries import (
    LaneEdges,
    lane_centres_beside,
    lane_edges,
    lanes_containing,
    lanes_near,
    lanes_union_outline,
)
from e2e_devkit.maps.queries import MapQueries, map_queries

from .frenet_join import FrenetJoin

REGIONS = ("own_lane", "lanes")
"""The lane regions a shift is checked against: the ego's own lane, or every lane around it."""
LEAVES = "the displaced ego leaves the drivable area or touches a road border"
TOUCHES_AGENT = "the displaced ego comes within agent_gap_m of an agent"
NO_JOIN = "no feasible Frenet join back onto the recorded future"
JOIN_NEARS_AGENT = "the joined future comes within agent_gap_m of an agent"
JOIN_STRAYS = "the joined future strays more than FUTURE_AGENT_REACH_M from the recorded ego, beyond the agent check"
FUTURE_AGENT_REACH_M = 15.0
"""Distance (m) past the agent gap beyond which an agent row is left out of the agent check.

The check is that of the joined futures.

An agent row whose box is farther than the agent gap plus this distance from the recorded ego box of
the same row is left out. A move whose feasible joined future strays this far from the recorded ego
is refused (`JOIN_STRAYS`).
"""


@dataclass(frozen=True)
class ShiftRules:
    """The checks of a shift.

    - `agent_gap_m`: the least clearance to an agent.
    - `region`: the lane region the displaced footprint must stay in (None: no lane check).
      `"own_lane"` is the ego's own lane: a lane touching its footprint whose centreline, where it
      runs alongside the box, comes within `own_lane_centre_m` of the ego's longitudinal axis and
      heads within `own_lane_heading_deg` of it there. `"lanes"` is every lane within
      `lanes_radius_m` of the recorded footprint.
    - `device`: where the lane outlines are drawn.
    """

    agent_gap_m: float
    own_lane_centre_m: float
    own_lane_heading_deg: float
    lanes_radius_m: float
    region: str | None
    device: torch.device

    def __post_init__(self) -> None:
        if self.region is not None and self.region not in REGIONS:
            raise ValueError(f"region takes one of {REGIONS}")


@dataclass(frozen=True)
class ShiftJoin:
    """What the join of one Scene's moves that passed `check_shifts` needs, all arrays.

    - `rows` `(J,)`: the index of each move into the moves.
    - `offsets` `(J, 4)`: the displaced poses in current-ego axes; `live` `(J, 4)`: in Scene axes.
    - `states` `(J, T + 1, 6)` `[x, y, cos, sin, speed, yaw_rate]`: the recorded ego from the
      current row on, in each displaced ego's axes.
    - `history_off_road` `(J,)`: whether a row of the moved history newly leaves the drivable area
      or touches a road border.
    - `agents`: the agent check's inputs, in Scene axes: the ego box `(3,)` (`ego_box_params`), the
      recorded ego poses `(T + 1, 4)` from the current row on, the agent boxes `(N, 4, 2)` of the
      rows after the current one, and the row of each `(N,)` (1 = the row after the current one).
    """

    rows: np.ndarray
    offsets: np.ndarray
    live: np.ndarray
    states: np.ndarray
    history_off_road: np.ndarray
    agents: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class ShiftCheck:
    """`check_shifts` of one Scene.

    - `reasons` `[V]`: why each move is refused, None where it passed and waits for its join.
    - `gap_m` `(V,)`: the room a gap share is of (NaN for a move in metres).
    - `join`: the join of the moves that passed, None without one.
    """

    reasons: list[str | None]
    gap_m: np.ndarray
    join: ShiftJoin | None


@dataclass(frozen=True)
class JoinedShifts:
    """`join_shifts` of one `ShiftJoin`.

    - `reasons` `[J]`: why each move is refused, None where it is usable.
    - `lateral_m` `[J]` (m) and `yaw_rad` `[J]` (rad): the moves' lateral offsets and yaws.
    - `futures` `(J, T, 6)` `[x, y, cos, sin, speed, yaw_rate]`: the joined futures in the displaced
      ego's axes, on the CPU.
    """

    reasons: list[str | None]
    lateral_m: list[float]
    yaw_rad: list[float]
    futures: torch.Tensor


def shift_offsets(moves: torch.Tensor) -> torch.Tensor:
    """The displaced poses `(V, 4)` `[x, y, cos, sin]` of the moves `(V, 2)` `(lateral, yaw)`.

    The poses are in current-ego axes. A move follows the training displacement rule: the pose
    `[0, 0, 1, 0]` is shifted across, then turned.
    """
    if not torch.isfinite(moves).all():
        raise ValueError(f"a move must be finite, got (lateral, yaw) {moves.tolist()}")
    zero = torch.zeros_like(moves[:, 0])
    return torch.cat(
        (torch.stack((zero, moves[:, 0]), dim=-1), yaw_to_cos_sin(moves[:, 1])), dim=-1
    )


def _anchor_pose(scene: T4Scene) -> torch.Tensor:
    """The recorded ego pose `(4,)` `[x, y, cos, sin]` at the Scene's current row, in Scene axes."""
    ego = scene.ego
    if ego is None or ego.poses is None:
        raise ValueError("the Scene has no ego poses to anchor at")
    if ego.available is not None and not bool(ego.available[scene.current_index]):
        raise ValueError("the Scene's current ego observation is unavailable")
    pose = np.ma.asarray(ego.poses[scene.current_index], dtype=np.float64)
    if np.ma.getmaskarray(pose).any() or not np.isfinite(pose.filled(np.nan)).all():
        raise ValueError("the Scene's current ego pose is not fully known")
    return xy_yaw_to_xy_cos_sin(torch.as_tensor(np.ma.getdata(pose)))


def _ego_to_map(frame: T4Frame) -> torch.Tensor:
    """The rigid transform `(4, 4)` from current-ego axes to the native map's axes."""
    if frame.map is None:
        raise ValueError("the Scene has no map")
    return torch.as_tensor(
        np.linalg.solve(origin_matrix(frame.map), origin_matrix(frame) @ ego_transform(frame)),
        dtype=torch.float64,
    )


def _region_lanes(
    geometry: LaneEdges, region: str, to_map: torch.Tensor, box: torch.Tensor, rules: ShiftRules
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor] | None:
    """The lanes of the recorded ego's `region` and their union's outline, or None without a lane.

    Returns the lane IDs `[K]` (of the map's prepared lanes `geometry`, `lane_edges`) and the
    outline's starts and ends `(E, 2)` in map axes. `region` is the ego's own lane or every lane
    within `rules.lanes_radius_m` of its footprint (`ShiftRules`). The outline is drawn on
    `rules.device` and returned on the CPU.
    """
    pose = matrix_to_pose(
        to_map @ planar_matrix(torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64))
    )
    offset, length, width = box.unbind()
    corners = box_corners(pose, offset, length, width)
    if region == "own_lane":
        ids = lanes_near(geometry, corners.numpy(), 0.0)
        if len(ids):
            offsets, headings = lane_centres_beside(
                geometry, ids, pose, float(offset - length / 2), float(offset + length / 2)
            )
            aligned = headings[:, 0] >= math.cos(math.radians(rules.own_lane_heading_deg))
            ids = ids[(aligned & (offsets <= rules.own_lane_centre_m)).numpy()]
    else:
        ids = lanes_near(geometry, corners.numpy(), rules.lanes_radius_m)
    if not len(ids):
        return None
    starts, ends = lanes_union_outline(geometry, ids, rules.device)
    return ids, starts.cpu(), ends.cpu()


def _lateral_room(
    to_map: torch.Tensor,
    box: torch.Tensor,
    offsets: torch.Tensor,
    lanes: tuple[np.ndarray, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """How far `(V, 2)` `[left, right]` the ego boxes at `offsets` `(V, 4)` can slide sideways.

    The offsets are in current-ego axes. A box slides until it touches the outline of the region
    `lanes` (`_region_lanes`). It is one batched `box_lateral_room` in map axes.
    """
    poses = matrix_to_pose(to_map @ planar_matrix(offsets))
    _, starts, ends = lanes
    count = len(poses)
    offset, length, width = (v.expand(count) for v in box.unbind())
    return box_lateral_room(
        poses,
        offset,
        length,
        width,
        starts.expand(count, -1, -1),
        ends.expand(count, -1, -1),
        torch.ones(count, len(starts), dtype=torch.bool),
    )


def _fits(
    geometry: LaneEdges,
    to_map: torch.Tensor,
    box: torch.Tensor,
    offsets: torch.Tensor,
    lanes: tuple[np.ndarray, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Whether `(V,)` the ego boxes at `offsets` `(V, 4)` lie inside the region `lanes`.

    The region is `_region_lanes` of the map's prepared lanes `geometry`. A box is inside when no
    part of the outline lies alongside it within its width and every corner is in one of the
    region's lanes (one batched `lanes_containing` of all the corners).
    """
    poses = matrix_to_pose(to_map @ planar_matrix(offsets))
    count = len(poses)
    offset, length, width = (v.expand(count) for v in box.unbind())
    corners = box_corners(poses, offset, length, width).reshape(-1, 2)
    hits = lanes_containing(geometry, corners.numpy(), lane_ids=lanes[0])
    covered = np.zeros(len(corners), dtype=bool)
    covered[hits.point_index] = True
    inside = torch.as_tensor(covered.reshape(count, 4).all(1))
    return inside & (_lateral_room(to_map, box, offsets, lanes) >= 0).all(-1)


def _unusable(scene: T4Scene) -> str | None:
    """Why no shift of `scene` can be checked, or None.

    The checks and the join need the map, the ego box and a fully recorded ego from the current row
    to the last, with velocities and yaw rates.
    """
    frame, ego = scene.current_frame, scene.ego
    if frame.map is None:
        return "the Scene has no map"
    if ego is None or ego.poses_3d is None:
        return "the Scene has no recorded ego"
    if ego_shape_row(ego.shape) is None:
        return "the ego shape does not give its box"
    if scene.current_index + 1 >= len(scene.timestamps_ns):
        return "the Scene has no recorded future to join onto"
    if ego.velocities_3d is None or ego.angular_velocities_3d is None:
        return "the recorded ego has no velocities or yaw rates"
    rows = slice(scene.current_index, None)
    if ego.available is not None and not np.asarray(ego.available[rows]).all():
        return "the recorded ego is missing rows from the current one on"
    for values in (ego.poses_3d, ego.velocities_3d, ego.angular_velocities_3d):
        if np.ma.getmaskarray(np.ma.asarray(values[rows])).any():
            return "the recorded ego is not fully known from the current row on"
    return None


@dataclass(frozen=True)
class _Frame:
    """What every check of one Scene's moves shares.

    The Scene; the rigid transform `to_map` `(4, 4)` from current-ego axes to the map's; the ego box
    `box` `(3,)` (`ego_box_params`); the lane regions drawn once (`lanes_of`); the agent boxes
    `agent_boxes` `(N, 4, 2)` and the row of each `agent_rows` counted from the current one
    (`_agent_boxes`); the rules; and the `reasons` and `gap_m` being written.
    """

    scene: Any
    to_map: torch.Tensor
    box: torch.Tensor
    lanes_of: Callable[[str], tuple | None]
    agent_boxes: torch.Tensor
    agent_rows: np.ndarray
    rules: ShiftRules
    reasons: list[str | None]
    gap_m: np.ndarray


def check_shifts(
    scene: T4Scene,
    moves: torch.Tensor,
    rules: ShiftRules,
    *,
    gaps: torch.Tensor,
    gap_region: str | None,
    gap_cap_m: float | None,
) -> ShiftCheck:
    """The `ShiftCheck` of the moves `(V, 2)` `(lateral, yaw)` of `scene` under `rules`.

    A move whose `gaps` `(V,)` entry is set takes its lateral size as a share of the room of
    `gap_region` on its side, the room capped at `gap_cap_m` (the room of a side with no outline
    alongside the ego is the cap). Both are needed when a move is a share. The agent boxes are the
    Scene's own (`_agent_boxes`). The region outlines are drawn once.
    """
    count = len(moves)
    sharing = bool(gaps.any())
    if sharing:
        if gap_region is None or gap_region not in REGIONS or gap_cap_m is None:
            raise ValueError(f"a gap-share move needs gap_region (one of {REGIONS}) and gap_cap_m")
        region_name, cap = gap_region, gap_cap_m
    gap_m = np.full(count, np.nan)
    reason = _unusable(scene)
    if reason is not None:
        return ShiftCheck([reason] * count, gap_m, None)
    frame = scene.current_frame
    to_map = _ego_to_map(frame)
    if scene.ego is None:
        raise ValueError("the Scene has no recorded ego")
    box = torch.tensor(ego_box_params(scene.ego.shape), dtype=torch.float64)
    drawn: dict[str, tuple | None] = {}

    def lanes_of(region: str) -> tuple[np.ndarray, torch.Tensor, torch.Tensor] | None:
        """`_region_lanes` of `region`, drawn once for this frame."""
        if region not in drawn:
            drawn[region] = _region_lanes(lane_edges(frame.map), region, to_map, box, rules)
        return drawn[region]

    reasons: list[str | None] = [None] * count
    agent_boxes, agent_rows = _agent_boxes(scene)
    at = _Frame(scene, to_map, box, lanes_of, agent_boxes, agent_rows, rules, reasons, gap_m)
    sizes, yaws = moves[:, 0], moves[:, 1]
    chosen = torch.arange(count)
    in_gap = torch.ones(count, dtype=torch.bool)
    gap_reason = None
    lateral = sizes
    gap_lanes: tuple[np.ndarray, torch.Tensor, torch.Tensor] | None = None
    if sharing:
        gap_reason = f"the displaced ego leaves the {region_name.replace('_', ' ')}"
        gap_lanes = lanes_of(region_name)
        still = shift_offsets(torch.zeros(1, 2, dtype=torch.float64))
        if gap_lanes is not None:
            room = _lateral_room(to_map, box, still, gap_lanes)[0].clamp(max=cap)
        if gap_lanes is None or not _fits(lane_edges(frame.map), to_map, box, still, gap_lanes)[0]:
            not_inside = f"the recorded ego is not inside the {region_name.replace('_', ' ')}"
            for k in torch.nonzero(gaps).flatten().tolist():
                reasons[k] = not_inside
            chosen = torch.nonzero(~gaps).flatten()
            if not len(chosen):
                return ShiftCheck(reasons, gap_m, None)
            return _checked(
                at,
                chosen,
                shift_offsets(moves[chosen]),
                torch.ones(len(chosen), dtype=torch.bool),
                None,
            )
        side = torch.where(sizes > 0, room[0], room[1])
        lateral = torch.where(gaps, sizes.abs() * side * sizes.sign(), sizes)
        gap_m[gaps.numpy()] = side[gaps].numpy()
    offsets = shift_offsets(torch.stack((lateral, yaws), dim=-1))
    if gap_lanes is not None:
        in_gap = ~gaps | _fits(lane_edges(frame.map), to_map, box, offsets, gap_lanes)
    return _checked(at, chosen, offsets, in_gap, gap_reason)


def _checked(
    at: _Frame,
    chosen: torch.Tensor,
    offsets: torch.Tensor,
    in_gap: torch.Tensor,
    gap_reason: str | None,
) -> ShiftCheck:
    """`check_shifts` of the moves `chosen`, displaced to `offsets` `(C, 4)`.

    The reasons are written into `at.reasons`.

    A move is refused by the first check it fails, in this order: the gap region (`in_gap`, with
    `gap_reason`), the lane region, the drivable area and road borders, the agents at the current
    row.
    """
    scene, to_map, box, rules = at.scene, at.to_map, at.box, at.rules
    frame = scene.current_frame
    in_region = torch.ones(len(chosen), dtype=torch.bool)
    region_reason = None
    if rules.region is not None:
        lanes = at.lanes_of(rules.region)
        region_reason = f"the displaced ego leaves the {rules.region.replace('_', ' ')}"
        if lanes is None:
            in_region = torch.zeros(len(chosen), dtype=torch.bool)
        else:
            in_region = _fits(lane_edges(frame.map), to_map, box, offsets, lanes)
    anchor = _anchor_pose(scene)
    live = pose_to_world(offsets, anchor)
    # The history moves rigidly with the current pose: its rows in current-ego axes, re-expressed
    # from each displaced pose. The current row is the last.
    history, route = _recorded_history(scene, anchor)
    newly = _leaves_drivable(
        map_queries(frame.map),
        _road_borders(frame.map, route),
        to_map,
        planar_matrix(anchor),
        box,
        history,
        pose_to_world(history[None], offsets[:, None]),
    )
    leaves, history_leaves = newly[:, -1].tolist(), newly[:, :-1].any(1).tolist()
    agent_boxes, agent_rows = at.agent_boxes, at.agent_rows
    now = agent_rows == 0
    touches = _touches_agent(
        box, anchor, live, agent_boxes[torch.as_tensor(now)], rules.agent_gap_m
    )
    reasons = at.reasons
    passed = []
    for k, move in enumerate(chosen.tolist()):
        if not in_gap[k]:
            reasons[move] = gap_reason
        elif not in_region[k]:
            reasons[move] = region_reason
        elif leaves[k]:
            reasons[move] = LEAVES
        elif touches[k]:
            reasons[move] = TOUCHES_AGENT
        else:
            passed.append(k)
    if not passed:
        return ShiftCheck(reasons, at.gap_m, None)
    later = torch.as_tensor(agent_rows > 0)
    poses, _, _ = _recorded_future(scene)
    agents = (box.numpy(), poses.numpy(), agent_boxes[later].numpy(), agent_rows[agent_rows > 0])
    return ShiftCheck(
        reasons,
        at.gap_m,
        ShiftJoin(
            rows=chosen[passed].numpy(),
            offsets=offsets[passed].numpy(),
            live=live[passed].numpy(),
            states=_join_states(scene, live[passed]).numpy(),
            history_off_road=np.asarray([history_leaves[k] for k in passed], dtype=bool),
            agents=agents,
        ),
    )


def _road_borders(data: MapData, route: torch.Tensor) -> BatchBorders | None:
    """The road borders of the map `data` along the recorded ego's `route`.

    The route is the points `(P, 3)` `[x, y, height]` in Scene axes. The result is `BatchBorders` of
    one row, holding the borders on the route's road level (`SAME_LEVEL_M`, `SAME_LEVEL_GRADE`); None for a map without borders.
    """
    segments = border_segments(data)
    if not len(segments):
        return None
    return BatchBorders(
        [segments],
        [route[:, :2]],
        [(border_heights(data), route[:, 2])],
        (SAME_LEVEL_M, SAME_LEVEL_GRADE),
    )


def _leaves_drivable(
    queries: MapQueries,
    borders: BatchBorders | None,
    to_map: torch.Tensor,
    to_scene: torch.Tensor,
    box: torch.Tensor,
    recorded: torch.Tensor,
    displaced: torch.Tensor,
) -> torch.Tensor:
    """Which displaced ego boxes `(V, P)` newly leave the drivable area or touch a road border.

    The boxes are at `displaced` `(V, P, 4)`. "Newly" is against the recorded box at `recorded`
    `(P, 4)` of the same row (all poses in current-ego axes). The result is on the CPU. Two checks are made:

    - Whether the drivable area of `queries` (`map_queries`, map axes, through `to_map`) covers each
      box (`MapQueries.covered`, one call over them all; a map without drivable geometry leaves
      none).
    - Each box's distance to the road borders `borders` (`_road_borders`, Scene axes, through
      `to_scene`; None means no border) within reach of its recorded row (`BatchBorders.near`, one
      query per row), by one `box_border_distance` call.
    """
    rows = recorded.shape[0]
    planar = planar_matrix(torch.cat((recorded[None], displaced)).reshape(-1, 4))
    count = len(planar)
    offset, length, width = (v.expand(count) for v in box.unbind())
    out = torch.zeros(count, dtype=torch.bool)
    corners = box_corners(matrix_to_pose(to_map @ planar), offset, length, width)
    covered = queries.covered(corners.numpy())
    if covered is not None:
        out = torch.from_numpy(~covered)
    out = out.reshape(-1, rows)
    touching = torch.zeros_like(out)
    if borders is not None:
        # Each history row is queried once, at its recorded pose, with a reach that holds every
        # displaced box of the row: the box's own reach plus the farthest a displaced pose lies from
        # the recorded one.
        poses = matrix_to_pose(to_scene @ planar).reshape(-1, rows, 4).transpose(0, 1)
        origin = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=planar.dtype)
        reach = torch.linalg.vector_norm(box_corners(origin, *box[:, None]), dim=-1).amax()
        moved = torch.linalg.vector_norm(poses[:, :, :2] - poses[:, :1, :2], dim=-1).amax(1)
        polylines, valid = borders.near(
            torch.zeros(rows, dtype=torch.long),
            poses[:, 0],
            reach=reach + moved,
            within_reach=True,
        )
        shape = poses.shape[:2]
        distance = box_border_distance(
            pose_to_local(poses, poses[:, :1]),
            offset[0].expand(shape),
            length[0].expand(shape),
            width[0].expand(shape),
            polylines,
            valid,
        )
        touching = distance.transpose(0, 1) <= 0
    return (out[1:] & ~out[0]) | (touching[1:] & ~touching[0])


def _agent_boxes(scene: T4Scene) -> tuple[torch.Tensor, np.ndarray]:
    """The agent boxes `(N, 4, 2)` of the available rows of `scene` from the current one on.

    The boxes are in Scene axes. The result also holds the row of each `(N,)`, counted from the
    current one. The boxes are read as
    `sequence_row_boxes` reads them. A polygon agent is read as its enclosing box
    (`polygon_policy="enclose"`): a shifted ego must not pass through one either. The checks compare
    boxes row by row and never follow one by track id, so a box without its id is kept
    (`track_ids="unused"`).
    """
    found, rows = sequence_row_boxes(
        scene.annotations, scene.current_index, polygon_policy="enclose", track_ids="unused"
    )
    poses = xy_yaw_to_xy_cos_sin(torch.as_tensor(np.column_stack((found.xy, found.heading))))
    zero = torch.zeros(len(found), dtype=torch.float64)
    corners = box_corners(poses, zero, torch.as_tensor(found.length), torch.as_tensor(found.width))
    return corners, rows - scene.current_index


def _recorded_history(scene: T4Scene, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The fully known recorded ego poses of the rows up to the current one (last).

    Returns the poses `(P, 4)` `[x, y, cos, sin]` in current-ego axes (`anchor` is the current pose
    in Scene axes), and their points `(P, 3)` `[x, y, height]` in Scene axes.
    """
    past = slice(0, scene.current_index + 1)
    ego = scene.ego
    if ego is None or ego.poses_3d is None:
        raise ValueError("the Scene has no recorded ego poses")
    poses = np.ma.asarray(ego.poses_3d[past], dtype=np.float64)
    known = ~np.ma.getmaskarray(poses).reshape(len(poses), -1).any(1)
    if ego.available is not None:
        known &= np.asarray(ego.available[past], dtype=bool)
    matrices = torch.as_tensor(np.ma.getdata(poses)[known])
    return pose_to_local(matrix_to_pose(matrices), anchor), matrices[:, :3, 3]


def _touches_agent(
    box: torch.Tensor,
    anchor: torch.Tensor,
    live: torch.Tensor,
    agents: torch.Tensor,
    gap_m: float,
) -> list[bool]:
    """Which displaced ego boxes `(V,)` at `live` `(V, 4)` come within `gap_m` of an agent box.

    The ego box is `box` (`ego_box_params`). Only agent boxes of `agents` `(N, 4, 2)` that the
    recorded ego at `anchor` keeps the gap from count. All are in Scene axes. It is one batched
    `box_clearance`.
    """
    if not len(agents):
        return [False] * len(live)
    poses = torch.cat((anchor[None], live))
    count = len(poses)
    ego = box_corners(poses, *(v.expand(count) for v in box.unbind()))
    clearance = box_clearance(ego[:, None], agents[None])
    return ((clearance[1:] <= gap_m) & (clearance[0] > gap_m)).any(1).tolist()


def _joined_nears_agent(
    futures: tuple[torch.Tensor, ...],
    feasible: Sequence[Sequence[bool]],
    live: Sequence[np.ndarray],
    agents: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    gap_m: float,
    device: torch.device,
) -> tuple[list[list[bool]], list[list[bool]]]:
    """Which joined futures come within `gap_m` of an agent, and which stray from the recorded ego.

    The inputs are lists over the Scenes `[S]` of one join group (all with T future rows), each
    holding `[V]` moves: the joined futures `(V, T, 6)` (`_join_futures`, displaced-ego axes),
    `feasible` `[V]`, the displaced poses `live` `(V, 4)` and the agent inputs of
    `ShiftJoin.agents` (see `ShiftJoin`). Everything is processed on `device` at once.

    Returns two lists of lists `[S]` of `[V]` flags. The first marks the joined futures that come
    within `gap_m` of an agent at a row after the current one, where the recorded ego keeps the gap
    from that agent. The recorded ego box is measured against every agent row of the group in one
    `box_clearance` call, and the agent rows farther than `gap_m` plus `FUTURE_AGENT_REACH_M` from
    it are left out. Every (move, remaining agent row) pair of the group then goes through one
    `grouped_box_clearance`.

    The second marks the feasible joined futures that stray more than `FUTURE_AGENT_REACH_M` from
    the recorded ego at some row. A left-out agent row could come within the gap of those, so they
    are refused.
    """
    counts = [len(f) for f in futures]

    def as_device(values: Sequence[np.ndarray]) -> torch.Tensor:
        """The arrays `values` end to end, on `device`."""
        return torch.as_tensor(np.concatenate(values), device=device)

    future = torch.cat(futures).to(device=device, dtype=torch.float64)
    origin = as_device(live)
    ok = torch.as_tensor([v for frame in feasible for v in frame], device=device)
    of_variant = torch.repeat_interleave(
        torch.arange(len(futures), device=device), torch.as_tensor(counts, device=device)
    )
    boxes = torch.as_tensor(np.stack([a[0] for a in agents]), device=device)
    recorded = torch.as_tensor(np.stack([a[1] for a in agents]), device=device)
    world = pose_to_world(future[..., :4], origin[:, None])
    stray = torch.linalg.vector_norm(world[..., :2] - recorded[of_variant, 1:, :2], dim=-1)
    strays = (stray.amax(1) > FUTURE_AGENT_REACH_M) & ok
    steps = world.shape[1]
    ego = box_corners(world, *(v[:, None].expand(-1, steps) for v in boxes[of_variant].unbind(-1)))
    quads = as_device([a[2] for a in agents])
    rows = as_device([a[3] for a in agents])
    of_agent = torch.repeat_interleave(
        torch.arange(len(agents), device=device),
        torch.as_tensor([len(a[3]) for a in agents], device=device),
    )
    recorded_box = box_corners(recorded[of_agent, rows], *boxes[of_agent].unbind(-1))
    clearance = box_clearance(recorded_box, quads)
    new = torch.nonzero((clearance > gap_m) & (clearance <= gap_m + FUTURE_AGENT_REACH_M)).squeeze(
        1
    )
    # Every (move, new agent row) pair of the same Scene: Scene s has V_s * A_s of them.
    per_frame = torch.bincount(of_agent[new], minlength=len(agents))
    variants = torch.as_tensor(counts, device=device)
    pairs = variants * per_frame
    pair_frame = torch.repeat_interleave(torch.arange(len(agents), device=device), pairs)
    within = (
        torch.arange(len(pair_frame), device=device) - (torch.cumsum(pairs, 0) - pairs)[pair_frame]
    )
    width = per_frame[pair_frame]
    pair_rows = (torch.cumsum(variants, 0) - variants)[pair_frame] + within // width
    pair_agents = new[(torch.cumsum(per_frame, 0) - per_frame)[pair_frame] + within % width]
    near = (
        grouped_box_clearance(
            ego.flatten(0, 1),
            quads,
            pair_rows * steps + rows[pair_agents] - 1,
            pair_agents,
            pair_rows,
            len(future),
        )
        <= gap_m
    )
    return (
        [part.tolist() for part in near.cpu().split(counts)],
        [part.tolist() for part in strays.cpu().split(counts)],
    )


def _recorded_future(scene: T4Scene) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The recorded ego from the current row to the last, in Scene axes.

    Returns planar poses `(T + 1, 4)` `[x, y, cos, sin]`, speeds and yaw rates `(T + 1,)`.
    """
    rows = slice(scene.current_index, None)
    ego = scene.ego
    if ego is None:
        raise ValueError("the Scene has no recorded ego")

    def column(values: Any) -> np.ndarray:
        """The rows of one ego column, without its mask."""
        return np.ma.getdata(values)[rows]

    matrices = torch.tensor(column(ego.poses_3d), dtype=torch.float64)
    velocities = torch.tensor(column(ego.velocities_3d), dtype=torch.float64)
    rates = torch.tensor(column(ego.angular_velocities_3d)[:, 2], dtype=torch.float64)
    return matrix_to_pose(matrices), torch.linalg.vector_norm(velocities[:, :2], dim=-1), rates


def _join_states(scene: T4Scene, live: torch.Tensor) -> torch.Tensor:
    """The recorded ego `(V, T + 1, 6)` from the current row to the last: the input of `_join_futures`.

    Each row is `[x, y, cos, sin, speed, yaw_rate]` in the axes of a displaced ego pose of `live`
    `(V, 4)`.
    """
    poses, speed, rate = _recorded_future(scene)
    local = pose_to_local(poses[None], live[:, None])
    count = len(live)
    return torch.cat(
        (local, speed.expand(count, -1)[..., None], rate.expand(count, -1)[..., None]), dim=-1
    )


def _join_futures(
    join: FrenetJoin, states: Sequence[np.ndarray], device: torch.device
) -> tuple[tuple[torch.Tensor, ...], list[list[bool]]]:
    """The joined futures of the `_join_states` `[S]` of `(V, T + 1, 6)` (all with T future rows).

    Returns the futures `[S]` of `(V, T, 6)` `[x, y, cos, sin, speed, yaw_rate]` (on the CPU), each
    in the axes of its displaced ego pose, and whether each join is feasible `[S]` of `[V]`. It is
    one batched `FrenetJoin` on `device` over them all.
    """
    counts = [len(s) for s in states]
    stacked = torch.as_tensor(np.concatenate(states), device=device)
    poses, speeds, rates, feasible = join(
        stacked[..., :4], stacked[..., 4], stacked[..., 5], stacked[:, 0, 4]
    )
    labels = torch.cat((poses, speeds[..., None], rates[..., None]), dim=-1).cpu()
    flags = feasible.cpu().tolist()
    starts = np.cumsum([0, *counts])
    return labels.split(counts), [flags[a:b] for a, b in pairwise(starts)]


def join_shifts(
    joins: Sequence[ShiftJoin], agent_gap_m: float, device: torch.device
) -> list[JoinedShifts]:
    """The `JoinedShifts` of each `ShiftJoin` of `joins`.

    The joins of every Scene with the same number of future rows share one batched `FrenetJoin` and
    one agent check (`_joined_nears_agent`) on `device`. A move is refused where its join is
    infeasible, strays or nears an agent.
    """
    join = FrenetJoin()
    out: dict[int, JoinedShifts] = {}
    by_length: defaultdict[int, list[int]] = defaultdict(list)
    for index, item in enumerate(joins):
        by_length[item.states.shape[1]].append(index)
    for group in by_length.values():
        futures, feasible = _join_futures(join, [joins[i].states for i in group], device)
        near, strays = _joined_nears_agent(
            futures,
            feasible,
            [joins[i].live for i in group],
            [joins[i].agents for i in group],
            agent_gap_m,
            device,
        )
        for index, joined, ok, close, far in zip(
            group, futures, feasible, near, strays, strict=True
        ):
            offsets = joins[index].offsets
            reasons = [
                NO_JOIN
                if not ok[k]
                else JOIN_STRAYS
                if far[k]
                else JOIN_NEARS_AGENT
                if close[k]
                else None
                for k in range(len(offsets))
            ]
            out[index] = JoinedShifts(
                reasons,
                offsets[:, 1].tolist(),
                cos_sin_to_yaw(torch.as_tensor(offsets[:, 2:4])).tolist(),
                joined,
            )
    return [out[index] for index in range(len(joins))]


def shifted_scenes(
    scene: T4Scene,
    moves: torch.Tensor,
    futures: Sequence[np.ndarray | torch.Tensor | None] | None = None,
) -> list[T4Scene]:
    """The Scenes `[V]` of `scene` with its ego shifted by each move `(V, 2)` `(lateral, yaw)`.

    All moves (`shift_offsets`) are computed at once. The rows up to the current one keep their path
    relative to the ego: planar positions and headings are moved, heights kept, and velocities,
    accelerations and angular velocities turned with it.

    For each move whose entry of `futures` `[V]` is not None, a `(T, 6)` future
    `[x, y, cos, sin, speed, yaw_rate]` in the axes of its displaced pose, the T rows after the
    current one become that future: planar poses with heights kept, velocities along the heading,
    and the yaw rate as the angular velocity. Their accelerations are masked, because the join gives
    none and the recorded ones belong to the recorded heading and speed.

    The other rows, the agents and the rest of the Scene are not touched.
    """
    anchor = _anchor_pose(scene)
    live = pose_to_world(shift_offsets(moves), anchor)
    count = len(live)
    past = slice(0, scene.current_index + 1)
    ego = scene.ego
    if ego is None or ego.poses_3d is None:
        raise ValueError("the Scene has no recorded ego poses")
    if not count:
        return []
    turn = pose_to_local(live, anchor)[:, 2:4]
    yaw_matrices = planar_matrix(
        torch.cat((torch.zeros(count, 2, dtype=torch.float64), turn), dim=-1)
    )
    columns: dict[str, tuple[np.ndarray, Any]] = {}

    def stacked(values: Any) -> tuple[np.ndarray, Any]:
        """`values` as float64 data `(V, ...)` (one copy per move) and its mask, or `nomask`."""
        values = np.ma.asarray(values, dtype=np.float64)
        data = np.repeat(np.ma.getdata(values)[None], count, axis=0)
        mask = np.ma.getmask(values)
        return data, mask if mask is np.ma.nomask else np.repeat(mask[None], count, axis=0)

    data, mask = stacked(ego.poses_3d)
    matrices = torch.as_tensor(data[0, past])
    planar = pose_to_world(pose_to_local(matrix_to_pose(matrices), anchor)[None], live[:, None])
    moved = yaw_matrices[:, None] @ matrices[None]
    moved[..., :2, 3] = planar[..., :2]
    data[:, past] = moved.numpy()
    columns["poses_3d"] = (data, mask)
    for name in ("velocities_3d", "accelerations_3d", "angular_velocities_3d"):
        values = getattr(ego, name)
        if values is None:
            continue
        data, mask = stacked(values)
        vectors = torch.as_tensor(data[0, past, :2])
        data[:, past, :2] = rotate(
            vectors[None].expand(count, -1, -1), turn[:, None].expand(-1, len(vectors), -1)
        ).numpy()
        columns[name] = (data, mask)
    # Moves with a joined future, grouped by its length (one batched write per length).
    lengths: defaultdict[int, list[int]] = defaultdict(list)
    given = {k: future for k, future in enumerate(futures or ()) if future is not None}
    for k, future in given.items():
        lengths[len(future)].append(k)
    for length, chosen in lengths.items():
        ahead = slice(scene.current_index + 1, scene.current_index + 1 + length)
        future = torch.as_tensor(np.stack([given[k] for k in chosen]), dtype=torch.float64)
        world = pose_to_world(future[..., :4], live[chosen][:, None])
        poses = planar_matrix(world)
        poses[..., 2, 3] = torch.as_tensor(columns["poses_3d"][0][chosen][:, ahead, 2, 3])
        zero = torch.zeros(future.shape[:2], dtype=torch.float64)
        rows = {
            "poses_3d": poses,
            "velocities_3d": torch.cat(
                (world[..., 2:4] * future[..., 4:5], zero[..., None]), dim=-1
            ),
            "angular_velocities_3d": torch.stack((zero, zero, future[..., 5]), dim=-1),
        }
        for name, new in rows.items():
            data, mask = columns[name]
            data[chosen, ahead] = new.numpy()
            if mask is not np.ma.nomask:
                mask[chosen, ahead] = False
        if "accelerations_3d" in columns:
            data, mask = columns["accelerations_3d"]
            if mask is np.ma.nomask:
                mask = np.zeros(data.shape, dtype=bool)
                columns["accelerations_3d"] = (data, mask)
            mask[chosen, ahead] = True

    def moved_columns(k: int) -> dict[str, Any]:
        """The ego columns of move `k`, each in its recorded form."""
        return {
            name: _like(
                getattr(ego, name),
                np.ma.array(data[k], mask=mask if mask is np.ma.nomask else mask[k]),
            )
            for name, (data, mask) in columns.items()
        }

    return [replace(scene, ego=replace(ego, **moved_columns(k))) for k in range(count)]


def _like(original: np.ndarray, result: np.ndarray) -> np.ndarray:
    """`result` in the float dtype of `original`.

    It is a plain array when `original` was one and nothing of `result` is masked.
    """
    dtype = np.asarray(original).dtype
    dtype = dtype if dtype.kind == "f" else np.dtype(np.float64)
    if isinstance(original, np.ma.MaskedArray) or np.ma.getmaskarray(result).any():
        return result.astype(dtype)
    return np.ma.getdata(result).astype(dtype)
